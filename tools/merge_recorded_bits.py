"""Merge a recorded-bits entry.json into tests/recorded_bits.py using only the standard library."""

import argparse
import ast
import hashlib
import json
import re
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

SHA256 = re.compile(r"[0-9a-f]{64}")
NO_FIELD_KEYS = {
    "position_coeffs", "boundary_endpoint", "boundary_bands", "compartment",
    "comp_events", "qv_positions", "qv_boundary",
}
FIELD_KEYS = NO_FIELD_KEYS | {
    "bound_start", "bound_events", "field_coeffs", "qv_field", "qv_field_increments",
}
FIXED_STEP_KEYS = (FIELD_KEYS - {"bound_start", "bound_events", "comp_events"}) | {"block"}
# Signal, starting compartments, compartment histories, log weights and phases.
FORWARD_OUTPUT_COUNT = 5


def unique_object(pairs):
    """Build a JSON object and refuse repeated field names."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def require_keys(value, expected, name):
    """Require a JSON object with exactly the named fields."""
    if not isinstance(value, dict):
        raise ValueError(f"{name}: expected an object")
    missing, extra = expected - value.keys(), value.keys() - expected
    if missing or extra:
        raise ValueError(f"{name}: missing keys {sorted(missing)}, unexpected keys {sorted(extra)}")


def require_hash(value, name):
    """Require a lowercase hexadecimal SHA-256 digest."""
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"{name}: expected a lowercase SHA-256 digest (64 hex digits)")


def validate_entry(entry, recorded_with):
    """Validate metadata and both reference entries against the recorded-bits schema."""
    require_keys(entry, {"canary", "jax", "jaxlib", "cpu_model", "FAMILIES", "FIXED_STEP_DEFAULT"}, "entry")
    require_hash(entry["canary"], "canary")
    if not isinstance(entry["cpu_model"], str) or not entry["cpu_model"].strip():
        raise ValueError("cpu_model: expected a non-empty string")
    build = (entry["jax"], entry["jaxlib"])
    if build != recorded_with:
        raise ValueError(f"jax / jaxlib {build!r} do not match RECORDED_WITH {recorded_with!r}")

    family = entry["FAMILIES"]
    require_keys(family, {"field", "no_field", "forward"}, "FAMILIES")
    for value, keys, name in (
        (family["field"], FIELD_KEYS, "FAMILIES.field"),
        (family["no_field"], NO_FIELD_KEYS, "FAMILIES.no_field"),
        (entry["FIXED_STEP_DEFAULT"], FIXED_STEP_KEYS, "FIXED_STEP_DEFAULT"),
    ):
        require_keys(value, keys, name)
        for key, digest in value.items():
            require_hash(digest, f"{name}.{key}")

    forward = family["forward"]
    if not isinstance(forward, list) or len(forward) != FORWARD_OUTPUT_COUNT:
        raise ValueError(f"FAMILIES.forward: expected {FORWARD_OUTPUT_COUNT} output hashes")
    for index, digest in enumerate(forward):
        require_hash(digest, f"FAMILIES.forward[{index}]")


def replace_entry(lines, mapping, canary, values):
    """Replace one canary or insert it in key order, preserving other source lines."""
    for key, value in zip(mapping.keys, mapping.values):
        existing = ast.literal_eval(key)
        if existing == canary and ast.literal_eval(value) == values:
            return
        if existing >= canary:
            start = key.lineno - 1
            stop = value.end_lineno if existing == canary else start
            break
    else:
        start = stop = mapping.end_lineno - 1

    rendered = json.dumps(values, indent=4, sort_keys=True).splitlines()
    rendered[0] = f'"{canary}": {{'
    rendered[-1] += ","
    lines[start:stop] = [f"    {line}\n" for line in rendered]


def merge(entry_path, target):
    """Merge a validated artifact into the source file and return the artifact's SHA-256."""
    raw_entry = entry_path.read_bytes()
    try:
        entry = json.loads(raw_entry, object_pairs_hook=unique_object)
    except ValueError as error:
        raise ValueError(f"{entry_path.name}: {error}") from error

    source = target.read_text(encoding="utf-8")
    assignments = {
        node.targets[0].id: node.value
        for node in ast.parse(source, filename=str(target)).body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    }
    validate_entry(entry, ast.literal_eval(assignments["RECORDED_WITH"]))
    names = ("FAMILIES", "FIXED_STEP_DEFAULT")
    lines = source.splitlines(keepends=True)
    for name in sorted(names, key=lambda name: assignments[name].lineno, reverse=True):
        replace_entry(lines, assignments[name], entry["canary"], entry[name])

    updated = "".join(lines)
    if updated != source:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as pending:
            pending_path = Path(pending.name)
            try:
                pending.write(updated)
                pending.close()
                pending_path.chmod(stat.S_IMODE(target.stat().st_mode))
                pending_path.replace(target)
            finally:
                pending_path.unlink(missing_ok=True)
    return hashlib.sha256(raw_entry).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry_json", type=Path)
    args = parser.parse_args()
    target = Path(__file__).resolve().parents[1] / "tests" / "recorded_bits.py"
    try:
        digest = merge(args.entry_json, target)
    except (OSError, ValueError, SyntaxError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(f"entry.json SHA-256: {digest}")


if __name__ == "__main__":
    main()
