"""Merge a recorded-bits entry.json into the test references using only the standard library."""

import argparse
import ast
import hashlib
import json
import re
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile

SHA256 = re.compile(r"[0-9a-f]{64}")
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
NO_FIELD_KEYS = {
    "position_coeffs", "boundary_endpoint", "boundary_bands", "compartment",
    "comp_events", "qv_positions", "qv_boundary",
}
FIELD_KEYS = NO_FIELD_KEYS | {
    "bound_start", "bound_events", "field_coeffs", "qv_field", "qv_field_increments",
}
FIXED_STEP_KEYS = (FIELD_KEYS - {"bound_start", "bound_events", "comp_events"}) | {"block"}
#: Optional members of the record=true artifact; each replaces tests/data/<member>.json.
BASELINE_MEMBERS = ("weighted_field_baseline", "salted_hash_1_walk_baseline")
TABLE_MEMBERS = ("FAMILIES", "FIXED_STEP_DEFAULT")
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
    """Validate the metadata and reference tables, including the dispatch-only field name."""
    members = set(TABLE_MEMBERS)
    if isinstance(entry, dict):
        members.update(member for member in BASELINE_MEMBERS if member in entry)
    fields = members | {"canary", "jax", "jaxlib", "cpu_model", "recorded_at", "run_id"}
    require_keys(entry, fields, "entry")
    require_hash(entry["canary"], "canary")
    cpu_model = entry["cpu_model"]
    if not isinstance(cpu_model, str) or not cpu_model.strip() or not cpu_model.isprintable():
        raise ValueError("cpu_model: expected a non-empty single line of printable text")
    run_id = entry["run_id"]
    if not isinstance(run_id, str) or not re.fullmatch(r"[1-9][0-9]*", run_id):
        raise ValueError("run_id: expected a positive decimal run ID string")
    recorded_at = entry["recorded_at"]
    require_keys(recorded_at, members, "recorded_at")
    for member, commit in recorded_at.items():
        if not isinstance(commit, str) or not COMMIT_SHA.fullmatch(commit):
            raise ValueError(f"recorded_at.{member}: expected a full commit SHA (40 lowercase hex digits)")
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


def validate_salted_hash_1_baseline(entry, digest_keys):
    """Require the salted-hash/1 fixture schema ({canary, digests, jax}) and bind it to the artifact's runner."""
    name = "salted_hash_1_walk_baseline"
    baseline = entry[name]
    require_keys(baseline, {"canary", "digests", "jax"}, name)
    if baseline["canary"] != entry["canary"]:
        raise ValueError(f"{name}.canary: expected the artifact canary")
    if baseline["jax"] != [entry["jax"], entry["jaxlib"]]:
        raise ValueError(f"{name}.jax: expected the artifact's jax / jaxlib versions")
    digests = baseline["digests"]
    require_keys(digests, digest_keys, f"{name}.digests")
    for key, digest in digests.items():
        require_hash(digest, f"{name}.digests.{key}")


def render_salted_hash_1_baseline(baseline):
    """Render the fixture as sorted, indented JSON."""
    return json.dumps(baseline, indent=2, sort_keys=True) + "\n"


def validate_weighted_field_baseline(entry, digest_keys):
    """Require the fixture schema and bind the baseline to the artifact's runner."""
    name = "weighted_field_baseline"
    baseline = entry[name]
    require_keys(baseline, {"canary", "digests", "half_threshold_rows", "jax"}, name)
    if baseline["canary"] != entry["canary"]:
        raise ValueError(f"{name}.canary: expected the artifact canary")
    if baseline["jax"] != [entry["jax"], entry["jaxlib"]]:
        raise ValueError(f"{name}.jax: expected the artifact's jax / jaxlib versions")
    digests = baseline["digests"]
    require_keys(digests, digest_keys, f"{name}.digests")
    for key, digest in digests.items():
        require_hash(digest, f"{name}.digests.{key}")
    rows = baseline["half_threshold_rows"]
    if (not isinstance(rows, list) or any(type(row) is not int or row < 0 for row in rows)
            or any(left >= right for left, right in zip(rows, rows[1:]))):
        raise ValueError(f"{name}.half_threshold_rows: expected strictly increasing non-negative integer indices")


def render_weighted_field_baseline(baseline):
    """Render the fixture as sorted JSON with its row indices on one line."""
    rows = json.dumps(baseline["half_threshold_rows"])
    rendered = json.dumps({**baseline, "half_threshold_rows": None}, indent=2, sort_keys=True)
    return rendered.replace('  "half_threshold_rows": null', f'  "half_threshold_rows": {rows}') + "\n"


def replace_entry(lines, mapping, canary, values, provenance):
    """Replace one canary and its provenance or insert both in key order."""
    comments = []
    for key, value in zip(mapping.keys, mapping.values):
        existing = ast.literal_eval(key)
        if existing >= canary:
            start = key.lineno - 1
            while start > mapping.lineno and lines[start - 1].startswith("    #"):
                start -= 1
            stop = start
            if existing == canary:
                stop = value.end_lineno
                comments = [
                    line for line in lines[start:key.lineno - 1]
                    if not line.lower().startswith(("    # recorded at ", "    # from the default walk at "))
                ]
            break
    else:
        start = stop = mapping.end_lineno - 1

    # Keep the recorder's walk and array order.
    rendered = json.dumps(values, indent=4).splitlines()
    rendered[0] = f'"{canary}": {{'
    rendered[-1] += ","
    lines[start:stop] = comments + [f"    {line}\n" for line in (provenance, *rendered)]


def replace_text(target, updated):
    """Replace a reference file atomically, preserving its permissions."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as pending:
        pending_path = Path(pending.name)
        try:
            pending.write(updated)
            pending.close()
            pending_path.chmod(stat.S_IMODE(target.stat().st_mode))
            pending_path.replace(target)
        finally:
            pending_path.unlink(missing_ok=True)


def merge(entry_path, target):
    """Merge a validated artifact into the reference files and return the artifact's SHA-256."""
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
    cpu_model, run_id = entry["cpu_model"], entry["run_id"]
    provenance = {
        name: f"# recorded at {commit} on {cpu_model} (Tests run {run_id})"
        for name, commit in entry["recorded_at"].items()
    }
    updates = {}
    if "weighted_field_baseline" in entry:
        baseline_path = target.parent / "data" / "weighted_field_baseline.json"
        baseline_source = baseline_path.read_text(encoding="utf-8")
        digest_keys = json.loads(baseline_source)["digests"].keys()
        validate_weighted_field_baseline(entry, digest_keys)
        baseline_updated = render_weighted_field_baseline(
            {**entry["weighted_field_baseline"], "provenance": provenance["weighted_field_baseline"]}
        )
        if baseline_updated != baseline_source:
            updates[baseline_path] = baseline_updated

    if "salted_hash_1_walk_baseline" in entry:
        salted_path = target.parent / "data" / "salted_hash_1_walk_baseline.json"
        salted_source = salted_path.read_text(encoding="utf-8")
        validate_salted_hash_1_baseline(entry, json.loads(salted_source)["digests"].keys())
        salted_updated = render_salted_hash_1_baseline(
            {**entry["salted_hash_1_walk_baseline"], "provenance": provenance["salted_hash_1_walk_baseline"]}
        )
        if salted_updated != salted_source:
            updates[salted_path] = salted_updated

    lines = source.splitlines(keepends=True)
    for name in sorted(TABLE_MEMBERS, key=lambda name: assignments[name].lineno, reverse=True):
        replace_entry(lines, assignments[name], entry["canary"], entry[name], provenance[name])

    updated = "".join(lines)
    if updated != source:
        updates[target] = updated
    for path, contents in updates.items():
        replace_text(path, contents)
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
