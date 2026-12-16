"""Check the recorded-bits transport and merge with stubbed walk results."""

import ast
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import recorded_bits
from tools import record_recorded_bits

ROOT = Path(__file__).resolve().parents[1]
EXISTING_CANARY = next(iter(recorded_bits.FIXED_STEP_DEFAULT))


@pytest.fixture
def entry():
    jax, jaxlib = recorded_bits.RECORDED_WITH
    return {
        "canary": EXISTING_CANARY,
        "jax": jax,
        "jaxlib": jaxlib,
        "cpu_model": "Test CPU",
        "FAMILIES": copy.deepcopy(recorded_bits.FAMILIES[EXISTING_CANARY]),
        "FIXED_STEP_DEFAULT": recorded_bits.FIXED_STEP_DEFAULT[EXISTING_CANARY].copy(),
    }


@pytest.fixture
def merge_checkout(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    tests = tmp_path / "tests"
    tests.mkdir()
    script = Path(shutil.copyfile(ROOT / "tools/merge_recorded_bits.py", tools / "merge_recorded_bits.py"))
    target = Path(shutil.copyfile(ROOT / "tests/recorded_bits.py", tests / "recorded_bits.py"))
    return script, target, tmp_path / "entry.json"


def run_merge(merge_checkout, artifact):
    script, _, path = merge_checkout
    path.write_text(artifact, encoding="utf-8")
    return subprocess.run([sys.executable, "-S", str(script), str(path)], capture_output=True, text=True, check=False)


def read_tables(target):
    scope = {}
    exec(compile(target.read_bytes(), str(target), "exec"), scope)
    return {name: scope[name] for name in ("FAMILIES", "FIXED_STEP_DEFAULT")}


@pytest.mark.parametrize("canary", ["1" * 64, "e0" * 32, "f" * 64])
def test_merge_round_trips_artifact_in_sorted_order(merge_checkout, entry, canary):
    entry["canary"] = canary
    _, target, _ = merge_checkout
    before = read_tables(target)
    artifact = json.dumps(entry, indent=2) + "\n"

    result = run_merge(merge_checkout, artifact)

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"entry.json SHA-256: {hashlib.sha256(artifact.encode()).hexdigest()}\n"
    tables = read_tables(target)
    for name, table in tables.items():
        assert table == {**before[name], canary: entry[name]}
        assert list(table) == sorted(table)

    merged = target.read_bytes()
    result = run_merge(merge_checkout, artifact)
    assert result.returncode == 0, result.stderr
    assert target.read_bytes() == merged


def test_merge_replaces_both_existing_entries(merge_checkout, entry):
    _, target, _ = merge_checkout
    before = read_tables(target)
    entry["FAMILIES"]["field"]["position_coeffs"] = "1" * 64
    entry["FIXED_STEP_DEFAULT"]["block"] = "2" * 64

    result = run_merge(merge_checkout, json.dumps(entry))

    assert result.returncode == 0, result.stderr
    for name, table in read_tables(target).items():
        assert table == {**before[name], EXISTING_CANARY: entry[name]}
        assert list(table) == list(before[name])


@pytest.mark.parametrize(
    ("field", "value", "refusal"),
    [
        ("jax", "0.0.0", "RECORDED_WITH"),
        ("jaxlib", "0.0.0", "RECORDED_WITH"),
        ("canary", "a" * 63, "canary"),
        ("cpu_model", "", "cpu_model"),
        ("FIXED_STEP_DEFAULT", {}, "FIXED_STEP_DEFAULT: missing keys"),
    ],
)
def test_merge_refuses_bad_entry_without_writing(merge_checkout, entry, field, value, refusal):
    _, target, _ = merge_checkout
    before = target.read_bytes()
    entry[field] = value

    result = run_merge(merge_checkout, json.dumps(entry))

    assert result.returncode == 2
    assert refusal in result.stderr
    assert target.read_bytes() == before


@pytest.mark.parametrize(
    ("artifact", "refusal"),
    [
        ("{", "entry.json"),
        ('{"canary": "first", "canary": "second"}', "duplicate JSON key 'canary'"),
        ("[]", "entry: expected an object"),
    ],
)
def test_merge_refuses_malformed_file(merge_checkout, artifact, refusal):
    _, target, _ = merge_checkout
    before = target.read_bytes()

    result = run_merge(merge_checkout, artifact)

    assert result.returncode == 2
    assert refusal in result.stderr
    assert target.read_bytes() == before


@pytest.mark.parametrize("fixed_step", [False, True])
def test_recorder_json_matches_printed_entry(monkeypatch, capsys, entry, fixed_step):
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(__version__=entry["jax"]))
    monkeypatch.setitem(sys.modules, "jaxlib", SimpleNamespace(__version__=entry["jaxlib"]))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(recorded_bits, "canary", lambda: entry["canary"])
    monkeypatch.setattr(
        recorded_bits, "fixed_step_default_hashes", lambda path, *, require_field_roundoff: entry["FIXED_STEP_DEFAULT"]
    )
    family = entry["FAMILIES"]
    monkeypatch.setitem(
        sys.modules, "tests.geometry.test_mixed_myelinated_plain_cell",
        SimpleNamespace(RECORDED_WALKS=tuple(family), recorded_hashes=family.__getitem__),
    )
    args = ["--fixed-step-default", entry["canary"]] if fixed_step else []
    monkeypatch.setattr(sys, "argv", ["record_recorded_bits.py", *args])
    assert record_recorded_bits.main() == 0
    human = capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["record_recorded_bits.py", "--json", *args])
    assert record_recorded_bits.main() == 0
    machine = capsys.readouterr()

    name = "FIXED_STEP_DEFAULT" if fixed_step else "FAMILIES"
    assert name in human.out + human.err
    assert json.loads(machine.out) == ast.literal_eval(human.out) == {entry["canary"]: entry[name]}
    assert machine.err == ""
