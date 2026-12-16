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
from tools import record_recorded_bits, record_salted_hash_1, record_weighted_field_baseline

ROOT = Path(__file__).resolve().parents[1]
EXISTING_CANARY = next(iter(recorded_bits.FIXED_STEP_DEFAULT))
WEIGHTED_BASELINE = Path("data/weighted_field_baseline.json")
SALTED_BASELINE = Path("data/salted_hash_1_walk_baseline.json")


@pytest.fixture
def entry():
    jax, jaxlib = recorded_bits.RECORDED_WITH
    return {
        "canary": EXISTING_CANARY,
        "jax": jax,
        "jaxlib": jaxlib,
        "cpu_model": "Test CPU",
        "run_id": "12345",
        "recorded_at": {"FAMILIES": "a" * 40, "FIXED_STEP_DEFAULT": "b" * 40},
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
    (tests / WEIGHTED_BASELINE).parent.mkdir()
    shutil.copyfile(ROOT / "tests" / WEIGHTED_BASELINE, tests / WEIGHTED_BASELINE)
    shutil.copyfile(ROOT / "tests" / SALTED_BASELINE, tests / SALTED_BASELINE)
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
    baseline_path = target.parent / WEIGHTED_BASELINE
    weighted_before = baseline_path.read_bytes()
    salted_before = (target.parent / SALTED_BASELINE).read_bytes()
    artifact = json.dumps(entry, indent=2) + "\n"

    result = run_merge(merge_checkout, artifact)

    assert result.returncode == 0, result.stderr
    assert result.stdout == f"entry.json SHA-256: {hashlib.sha256(artifact.encode()).hexdigest()}\n"
    assert baseline_path.read_bytes() == weighted_before
    assert (target.parent / SALTED_BASELINE).read_bytes() == salted_before
    tables = read_tables(target)
    for name, table in tables.items():
        assert table == {**before[name], canary: entry[name]}
        assert list(table) == sorted(table)

    merged = target.read_bytes()
    inode = target.stat().st_ino
    result = run_merge(merge_checkout, artifact)
    assert result.returncode == 0, result.stderr
    assert target.read_bytes() == merged
    assert target.stat().st_ino == inode


def test_merge_updates_provenance_without_digest_changes(merge_checkout, entry):
    _, target, _ = merge_checkout
    before = read_tables(target)
    canary = entry["canary"]
    other_canary = next(key for key in before["FAMILIES"] if key != canary)
    old_comment = "    # recorded at abc123 on Earlier CPU (Tests run 12)\n"
    legacy_comment = "    # From the default walk at abc123 with time.time fixed at 1000 s.\n"
    other_comment = "    # recorded at def456 on Other CPU (Tests run 34)\n"
    other_entry = f'    "{other_canary}": {{'
    key_line = f'    "{canary}": {{'
    source = target.read_text(encoding="utf-8").replace(key_line, old_comment + legacy_comment + key_line)
    target.write_text(source.replace(other_entry, other_comment + other_entry), encoding="utf-8")

    result = run_merge(merge_checkout, json.dumps(entry))

    assert result.returncode == 0, result.stderr
    assert read_tables(target) == before
    merged = target.read_text(encoding="utf-8")
    family, fixed_step = merged.split("FIXED_STEP_DEFAULT = {", maxsplit=1)
    for member, section in (("FAMILIES", family), ("FIXED_STEP_DEFAULT", fixed_step)):
        sha = entry["recorded_at"][member]
        assert f"    # recorded at {sha} on Test CPU (Tests run 12345)\n{key_line}" in section
        assert other_comment + other_entry in section
        assert old_comment not in section
        assert legacy_comment not in section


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


def test_merge_keeps_the_recorders_walk_and_array_order(merge_checkout, entry):
    from tests.geometry.test_mixed_myelinated_plain_cell import FIELD_ARRAYS, NO_FIELD_ARRAYS, RECORDED_WALKS

    _, target, _ = merge_checkout
    entry["canary"] = "1" * 64
    family = entry["FAMILIES"]
    # Seed the canary with the same digests in the old writer's order.
    result = run_merge(merge_checkout, json.dumps(entry, sort_keys=True))
    assert result.returncode == 0, result.stderr
    assert read_tables(target)["FAMILIES"][entry["canary"]] == family

    result = run_merge(merge_checkout, json.dumps(entry))

    assert result.returncode == 0, result.stderr
    written = read_tables(target)["FAMILIES"][entry["canary"]]
    assert tuple(written) == RECORDED_WALKS
    assert tuple(written["field"]) == FIELD_ARRAYS
    assert tuple(written["no_field"]) == NO_FIELD_ARRAYS


@pytest.fixture
def weighted_entry(entry):
    baseline = json.loads((ROOT / "tests" / WEIGHTED_BASELINE).read_bytes())
    baseline.pop("provenance", None)
    baseline["canary"] = entry["canary"]
    baseline["digests"]["walk.qv_field"] = "1" * 64
    entry["weighted_field_baseline"] = baseline
    entry["recorded_at"]["weighted_field_baseline"] = "c" * 40
    return entry


def test_merge_writes_weighted_field_baseline_idempotently(merge_checkout, weighted_entry):
    _, target, _ = merge_checkout
    baseline_path = target.parent / WEIGHTED_BASELINE
    before = baseline_path.read_text(encoding="utf-8")
    expected = {
        **weighted_entry["weighted_field_baseline"],
        "provenance": f"# recorded at {'c' * 40} on Test CPU (Tests run 12345)",
    }
    artifact = json.dumps(weighted_entry)

    result = run_merge(merge_checkout, artifact)

    assert result.returncode == 0, result.stderr
    merged = baseline_path.read_text(encoding="utf-8")
    assert merged != before
    assert json.loads(merged) == expected

    inode = baseline_path.stat().st_ino
    result = run_merge(merge_checkout, artifact)
    assert result.returncode == 0, result.stderr
    assert baseline_path.read_text(encoding="utf-8") == merged
    assert baseline_path.stat().st_ino == inode


@pytest.mark.parametrize(
    ("field", "value", "refusal"),
    [
        ("canary", "a" * 64, ".canary"),
        ("jax", ["0.0.0", "0.0.0"], ".jax"),
        ("half_threshold_rows", [True, 1], ".half_threshold_rows"),
        ("half_threshold_rows", [2, 1], ".half_threshold_rows"),
        ("digests", {}, ".digests: missing keys"),
        ("extra", None, ": missing keys [], unexpected keys"),
    ],
)
def test_merge_refuses_malformed_weighted_field_baseline(merge_checkout, weighted_entry, field, value, refusal):
    _, target, _ = merge_checkout
    baseline_path = target.parent / WEIGHTED_BASELINE
    before = target.read_bytes(), baseline_path.read_bytes()
    weighted_entry["FAMILIES"]["field"]["position_coeffs"] = "2" * 64
    weighted_entry["weighted_field_baseline"][field] = value
    result = run_merge(merge_checkout, json.dumps(weighted_entry))

    assert result.returncode == 2, result.stderr
    assert f"weighted_field_baseline{refusal}" in result.stderr
    assert (target.read_bytes(), baseline_path.read_bytes()) == before


@pytest.fixture
def salted_entry(entry):
    baseline = json.loads((ROOT / "tests" / SALTED_BASELINE).read_bytes())
    baseline.pop("provenance", None)
    baseline["canary"] = entry["canary"]
    baseline["digests"]["single.walk.qv_field"] = "1" * 64
    entry["salted_hash_1_walk_baseline"] = baseline
    entry["recorded_at"]["salted_hash_1_walk_baseline"] = "d" * 40
    return entry


def test_merge_writes_salted_hash_1_baseline_idempotently(merge_checkout, salted_entry):
    _, target, _ = merge_checkout
    baseline_path = target.parent / SALTED_BASELINE
    weighted_path = target.parent / WEIGHTED_BASELINE
    before, weighted_before = baseline_path.read_text(encoding="utf-8"), weighted_path.read_bytes()
    expected = {
        **salted_entry["salted_hash_1_walk_baseline"],
        "provenance": f"# recorded at {'d' * 40} on Test CPU (Tests run 12345)",
    }
    artifact = json.dumps(salted_entry)

    result = run_merge(merge_checkout, artifact)

    assert result.returncode == 0, result.stderr
    merged = baseline_path.read_text(encoding="utf-8")
    assert merged != before
    assert json.loads(merged) == expected
    assert merged == json.dumps(expected, indent=2, sort_keys=True) + "\n"
    assert weighted_path.read_bytes() == weighted_before

    inode = baseline_path.stat().st_ino
    result = run_merge(merge_checkout, artifact)
    assert result.returncode == 0, result.stderr
    assert baseline_path.read_text(encoding="utf-8") == merged
    assert baseline_path.stat().st_ino == inode


@pytest.mark.parametrize(
    ("field", "value", "refusal"),
    [
        ("canary", "a" * 64, ".canary"),
        ("jax", ["0.0.0", "0.0.0"], ".jax"),
        ("digests", {}, ".digests: missing keys"),
        ("digests", "not an object", ".digests: expected an object"),
        ("extra", None, ": missing keys [], unexpected keys"),
    ],
)
def test_merge_refuses_malformed_salted_hash_1_baseline(merge_checkout, salted_entry, field, value, refusal):
    _, target, _ = merge_checkout
    baseline_path = target.parent / SALTED_BASELINE
    before = target.read_bytes(), baseline_path.read_bytes()
    salted_entry["FAMILIES"]["field"]["position_coeffs"] = "2" * 64
    salted_entry["salted_hash_1_walk_baseline"][field] = value
    result = run_merge(merge_checkout, json.dumps(salted_entry))

    assert result.returncode == 2, result.stderr
    assert f"salted_hash_1_walk_baseline{refusal}" in result.stderr
    assert (target.read_bytes(), baseline_path.read_bytes()) == before


def test_merge_refuses_a_malformed_salted_digest(merge_checkout, salted_entry):
    _, target, _ = merge_checkout
    salted_entry["salted_hash_1_walk_baseline"]["digests"]["single.walk.qv_field"] = "XYZ"
    result = run_merge(merge_checkout, json.dumps(salted_entry))
    assert result.returncode == 2
    assert "salted_hash_1_walk_baseline.digests.single.walk.qv_field" in result.stderr


def test_salted_hash_1_maker_uses_the_tests_own_function(monkeypatch, capsys):
    source = (ROOT / "tests" / SALTED_BASELINE).read_text(encoding="utf-8")
    baseline = json.loads(source)
    jax, jaxlib = baseline["jax"]
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(__version__=jax))
    monkeypatch.setitem(sys.modules, "jaxlib", SimpleNamespace(__version__=jaxlib))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(recorded_bits, "canary", lambda: baseline["canary"])
    monkeypatch.setitem(
        sys.modules, "tests.fields.test_salted_field",
        SimpleNamespace(salted_hash_1_digests=lambda: baseline["digests"]),
    )
    monkeypatch.setattr(sys, "argv", ["record_salted_hash_1.py", "--json"])

    record_salted_hash_1.main()

    baseline.pop("provenance", None)
    assert capsys.readouterr().out == json.dumps(baseline, indent=2, sort_keys=True) + "\n"


@pytest.mark.parametrize("env", [{"JAX_PLATFORMS": "gpu"}])
def test_salted_hash_1_maker_refuses_a_non_cpu_platform(monkeypatch, env):
    monkeypatch.setenv("JAX_PLATFORMS", env["JAX_PLATFORMS"])
    monkeypatch.setattr(sys, "argv", ["record_salted_hash_1.py", "--json"])
    with pytest.raises(SystemExit) as refusal:
        record_salted_hash_1.main()
    assert refusal.value.code == 2


def test_salted_hash_1_maker_matches_the_tests_computation(monkeypatch, capsys):
    """On the recorded build and CPU family, the maker prints exactly what the walk test compares."""
    import jax
    import jaxlib

    baseline = json.loads((ROOT / "tests" / SALTED_BASELINE).read_text(encoding="utf-8"))
    if [jax.__version__, jaxlib.__version__] != baseline["jax"] or recorded_bits.canary() != baseline["canary"]:
        pytest.skip("salted-hash/1 baseline is recorded for one JAX build and CPU arithmetic family")
    from tests.fields.test_salted_field import salted_hash_1_digests

    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(sys, "argv", ["record_salted_hash_1.py", "--json"])
    record_salted_hash_1.main()
    baseline.pop("provenance", None)
    assert json.loads(capsys.readouterr().out) == {**baseline, "digests": salted_hash_1_digests()}


@pytest.mark.parametrize(
    ("field", "value", "refusal"),
    [
        ("jax", "0.0.0", "RECORDED_WITH"),
        ("jaxlib", "0.0.0", "RECORDED_WITH"),
        ("canary", "a" * 63, "canary"),
        ("cpu_model", "", "cpu_model"),
        ("cpu_model", "CPU\nmodel", "cpu_model"),
        ("run_id", "bogus", "run_id"),
        ("recorded_at", {"FAMILIES": "a" * 40}, "recorded_at: missing keys ['FIXED_STEP_DEFAULT']"),
        ("recorded_at", {"FAMILIES": "abc123", "FIXED_STEP_DEFAULT": "b" * 40}, "recorded_at.FAMILIES"),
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


def test_merge_refuses_missing_recorded_at_by_name(merge_checkout, entry):
    _, target, _ = merge_checkout
    before = target.read_bytes()
    del entry["recorded_at"]

    result = run_merge(merge_checkout, json.dumps(entry))

    assert result.returncode == 2, result.stderr
    assert "entry: missing keys ['recorded_at']" in result.stderr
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


def test_weighted_field_maker_uses_test_observations(monkeypatch, capsys):
    source = (ROOT / "tests" / WEIGHTED_BASELINE).read_text(encoding="utf-8")
    baseline = json.loads(source)
    jax, jaxlib = baseline["jax"]
    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(__version__=jax))
    monkeypatch.setitem(sys.modules, "jaxlib", SimpleNamespace(__version__=jaxlib))
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(recorded_bits, "canary", lambda: baseline["canary"])
    certificate_key = "pack.voxel_certificate"

    def rows(keys, voxels):
        assert (keys, voxels) == ("test keys", "test voxels")
        return baseline["half_threshold_rows"]

    def make_pack(walk, env):
        assert (walk, env) == ("test walk", "test envelope")
        return "test pack"

    def array_digests(walk, pack):
        assert (walk, pack) == ("test walk", "test pack")
        return {**baseline["digests"], certificate_key: "f" * 64}

    monkeypatch.setitem(
        sys.modules, "tests.replay.test_weighted_field",
        SimpleNamespace(
            VOXEL_CERTIFICATE_KEYS={certificate_key},
            ordinary=lambda: ("test walk", "test envelope"),
            make_pack=make_pack,
            array_digests=array_digests,
            half_threshold_rows=rows,
            threshold_inputs=lambda: ("test keys", "test voxels"),
        ),
    )
    monkeypatch.setattr(sys, "argv", ["record_weighted_field_baseline.py", "--json"])

    record_weighted_field_baseline.main()

    baseline.pop("provenance", None)
    output = capsys.readouterr().out
    assert json.loads(output) == baseline
    assert f'  "half_threshold_rows": {json.dumps(baseline["half_threshold_rows"])},' in output.splitlines()
