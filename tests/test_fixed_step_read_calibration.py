"""A fixed-step field calibration records evidence and is reusable on the measured scope."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from dmipy_sim import measure_field_read_calibration, walk
from dmipy_sim.coefficient_walk import join_walks
from dmipy_sim.engine import accumulate, core
from dmipy_sim.engine.accumulate import READ_CONSTANT, field_read_term
from dmipy_sim.engine.calibration import (
    DegeneratePilotError, FieldReadCalibration, canonical, fingerprint, fixed_step_constants,
)
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_sim.run import current, read_events
from tests.conftest import spec_without_source
from tests.test_spec_field_closed_form import _cell
from tests._envelope import walk_envelope


def _settings(spec):
    return dict(T_max=5e-4, block_h=1.25e-4, envelope=walk_envelope(of=spec), seed=3,
                require_gpu=False, K=4, K_c3=4, field_read_interval=1.25e-4)


def _walk_bytes(w, path):
    """Every saved array, including event columns, with dtype and shape."""
    w.save(path)
    return {k: (a.dtype.str, a.shape, a.tobytes()) for k, a in load_file(str(path)).items()}


def test_recorded_bits_fixed_step_default(tmp_path):
    from tests.recorded_bits import (
        FIXED_STEP_BASELINE_ENV, FIXED_STEP_DEFAULT, fixed_step_default_hashes, in_recorded_bits_job, recorded_canary,
    )

    canary = recorded_canary()
    if canary in FIXED_STEP_DEFAULT:
        expected = FIXED_STEP_DEFAULT[canary]
    else:
        reason = f"CPU family {canary} lacks fixed_step_default; tools/record_recorded_bits.py prints its entry"
        if not in_recorded_bits_job():
            pytest.skip(reason)
        baseline = os.environ.get(FIXED_STEP_BASELINE_ENV)
        assert baseline and Path(baseline).is_file(), f"{reason}; missing the same-runner base revision reference"
        entries = json.loads(Path(baseline).read_text())
        assert canary in entries, f"the base revision reference has no entry for CPU family {canary}"
        expected = entries[canary]
    actual = fixed_step_default_hashes(tmp_path / "default.walk", require_field_roundoff=True)
    assert actual.keys() == expected.keys(), f"fixed_step_default has different entries: {sorted(actual.keys() ^ expected.keys())}"
    for name, digest in expected.items():
        assert actual[name] == digest, f"fixed_step_default {name} differs for CPU family {canary}"


def test_fixed_step_baseline_accepts_pre_roundoff_walk(tmp_path, monkeypatch):
    from tests.recorded_bits import fixed_step_default_hashes

    arrays = {"position_coeffs": np.array([1.0], dtype=np.float32)}
    block = {"h": 1.25e-4}
    old_walk = SimpleNamespace(block=block, save=lambda path: save_file(arrays, path))
    monkeypatch.setattr("dmipy_sim.walk", lambda *args, **kwargs: old_walk)
    path = tmp_path / "default.walk"
    assert fixed_step_default_hashes(path, require_field_roundoff=False) == {
        "position_coeffs": hashlib.sha256(arrays["position_coeffs"].tobytes()).hexdigest(),
        "block": hashlib.sha256(canonical(block).encode()).hexdigest(),
    }


def test_fixed_step_versioned_walk_refuses_missing_roundoff(tmp_path, monkeypatch):
    from tests.recorded_bits import fixed_step_default_hashes

    def without_roundoff(path):
        arrays = load_file(path)
        del arrays["field_roundoff"]
        return arrays

    monkeypatch.setattr("safetensors.numpy.load_file", without_roundoff)
    with pytest.raises(ValueError, match=r"^field_roundoff_missing:"):
        fixed_step_default_hashes(tmp_path / "default.walk", require_field_roundoff=False)


def test_handwritten_read_calibration_names_a_missing_entry(tmp_path):
    record = dict(kind="field-read-calibration", scope={"channels": ["test"], "checks": [], "n_read": 1},
                  rung=None, constants=[READ_CONSTANT], evidence={"standard_error": [None], "pilot_walkers": 2})
    record["digest"] = fingerprint(record)
    path = tmp_path / "calibration.json"
    path.write_text(canonical(record))
    with pytest.raises(ValueError, match=r"field-read calibration missing required entry 'seed'$"):
        FieldReadCalibration.load(path)


def test_default_read_calibration_keeps_original_evidence_and_digest(monkeypatch):
    """This test checks the evidence keys and original constructor path within one checkout, while a cross-checkout
    comparison found that only the source hash in ``scope.code`` differed among the digested fields, so the test cannot
    establish digest equality across source changes.
    """
    monkeypatch.setattr(accumulate, "PILOT_WALKERS", 8)
    spec = _cell().spec
    kw = _settings(spec)
    calibration = measure_field_read_calibration(spec, **kw)
    data = calibration.record
    evidence = data["evidence"]
    assert evidence.keys() == {"standard_error", "pilot_walkers", "seed"}
    assert evidence["pilot_walkers"] == 8
    original = FieldReadCalibration.create(
        scope=data["scope"], rung=data["rung"], constants=data["constants"],
        standard_error=evidence["standard_error"], pilot_walkers=8, seed=kw["seed"],
    )
    assert calibration.document == original.document
    assert data["digest"] == fingerprint({key: value for key, value in data.items() if key != "digest"})


def test_unseeded_read_calibration_matches_base_digest(monkeypatch):
    from dmipy_sim.engine import calibration as records

    # Whole-source and backend-version identities vary by checkout and environment.
    base_code = "bd3220951d40405f2d8c619a3f5b18c0f244de079355275eb24a4a02a8899109"
    engine = records.fixed_step_engine

    def reference_engine(backend, precision):
        return engine(backend, precision) | {"version": "reference", "jaxlib": "reference"}

    def reference_pilot(request, checks, *, call, indices, keep_means):
        # Fixed pilot statistics make the digest independent of device arithmetic.
        np.testing.assert_array_equal(indices, np.arange(8))
        check = np.ones((8, 1, 2, len(checks), 12))
        check[:, :, 0] = 2 ** -13
        return {"chk": check}

    monkeypatch.setattr(accumulate, "PILOT_WALKERS", 8)
    monkeypatch.setattr(records, "code_fingerprint", lambda: base_code)
    monkeypatch.setattr(records, "fixed_step_engine", reference_engine)
    monkeypatch.setattr(core, "_jax_field_pilot_for_request", reference_pilot)
    spec = _cell().spec
    calibration = measure_field_read_calibration(spec, **_settings(spec))
    assert calibration.record["digest"] == "72c57de970128b807b8fc54b0aba9cae1cee7b8474b9b2063dfbbd1669634919"


@pytest.mark.parametrize("population", [{}, {"n_walkers": 8192}], ids=["default", "spread"])
def test_read_calibration_cost_counts_pilot_walkers(tmp_path, population):
    spec = _cell().spec
    pilot_walkers = 8
    calibration = measure_field_read_calibration(
        spec, pilot_walkers=pilot_walkers, run_dir=tmp_path, **population, **_settings(spec),
    )
    cost, = (row for row in read_events(tmp_path) if row["kind"] == "cost")
    scope = calibration.record["scope"]
    assert cost["walker_steps"] == pilot_walkers * scope["n_blocks"] * scope["sub_steps"]
    assert cost["n_walkers"] == pilot_walkers


def test_near_far_calibration_measures_the_walks_own_read(monkeypatch):
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from tests.test_hollow_cylinder_near_far import _walk_geometry_150

    geometry, _ = _walk_geometry_150(exchanging=True)
    spec = geometry.spec
    block = 1e-6
    settings = _settings(spec) | dict(T_max=4 * block, block_h=block, field_read_interval=block)
    stats = []
    pilot = core._jax_field_pilot_for_request

    def record(request, checks, **kwargs):
        got = pilot(request, checks, **kwargs)
        assert checks
        stats.append(got["chk"])
        return got

    monkeypatch.setattr(core, "_jax_field_pilot_for_request", record)
    near = measure_field_read_calibration(spec, pilot_walkers=4, field_source_read="near_far", **settings)
    exact = measure_field_read_calibration(spec, pilot_walkers=4, field_source_read="exact", **settings)
    near_stats, exact_stats = stats
    assert not np.array_equal(near_stats, exact_stats)
    scope = near.record["scope"]
    rung = near.record["rung"]
    assert rung is not None and rung > 1
    checks = near_stats[:, :, :, scope["checks"].index(rung), :]
    constants, _ = fixed_step_constants(checks, scope["dt_sim"], rung, scope["channels"])
    np.testing.assert_array_equal(near.record["constants"], constants)
    assert scope["field_basis"] != exact.record["scope"]["field_basis"]

    n = 4
    radii = HollowCylinderField.of(geometry).outer_radii
    weights = (2 * (radii - radii.min()) / np.ptp(radii) - 1)[:, None]
    with pytest.raises(ValueError, match="field_basis"):
        walk(spec, n, field_source_read="near_far", field_calibration=exact, **settings)
    production = walk(spec, n, field_source_read="near_far", field_calibration=near,
                      field_weights=weights, field_mask=np.ones(n, bool), **settings)
    assert production.field_basis.read == "near_far"
    read = production.block["field_read"]
    assert read["reused"] and read["calibration_digest"] == near.record["digest"]


@pytest.mark.parametrize("stationary_myelin", [True, False], ids=["stationary-myelin", "mobile-myelin"])
def test_spread_read_calibration_matches_walk_pilot(monkeypatch, tmp_path, stationary_myelin):
    from tests.test_permeability_factor import _mixed

    monkeypatch.setattr(accumulate, "PILOT_WALKERS", 8)
    spec = (_cell() if stationary_myelin else _mixed()).spec
    kw = _settings(spec)
    if stationary_myelin:
        # At this read spacing the mixed-channel ratios are below the charged floor.
        kw["field_read_interval"] = 5e-6
    pilots = []
    jax_field_pilot = core._jax_field_pilot

    def record_pilot(call, indices, checks, dt_sim, keep_means):
        result = jax_field_pilot(call, indices, checks, dt_sim, keep_means)
        pilots.append(result)
        return result

    monkeypatch.setattr(core, "_jax_field_pilot", record_pilot)
    calibration = measure_field_read_calibration(spec, n_walkers=np.int64(24), **kw)
    data = calibration.record
    read = walk(spec, 24, **kw).block["field_read"]
    assert read["pilot_walkers"] == data["evidence"]["pilot_walkers"] == 8
    constants = np.asarray(data["constants"])
    np.testing.assert_array_equal(np.maximum(constants, READ_CONSTANT), read["constants"])

    # The row test proves that both pilots take the same walkers, starts, keys and rows.
    # Their checks differ only by the measurement's constant-channel guard.
    guarded, ordinary = pilots
    np.testing.assert_array_equal(guarded["qv_d"], ordinary["qv_d"])
    fine_qv = ordinary["qv_d"]
    varying = (fine_qv > 0).all(axis=(0, 1))
    constant = (fine_qv == 0).all(axis=(0, 1))
    channels = np.asarray(read["channels"])
    varying_channels = channels[varying].tolist()
    assert bool(varying_channels) == (not stationary_myelin)
    rung = data["rung"]
    walk_ratios = np.array(read["measured_constants"][str(rung)], dtype=np.float64)
    np.testing.assert_array_equal(constants[varying], walk_ratios[varying], err_msg=str(varying_channels))

    rung_index = data["scope"]["checks"].index(rung)
    guarded_check, ordinary_check = (p["chk"][:, :, :, rung_index, :].astype(np.float64) for p in pilots)
    guarded_error, coarse_qv = guarded_check[:, :, 0], ordinary_check[:, :, 1]
    ordinary_error = ordinary_check[:, :, 0]
    np.testing.assert_array_equal(guarded_check[:, :, 1], coarse_qv)
    constant_windows = fine_qv == 0
    np.testing.assert_array_equal(coarse_qv[constant_windows], 0)
    np.testing.assert_array_equal(guarded_error, np.where(constant_windows, 0, ordinary_error))
    assert np.any(ordinary_error[..., constant] != 0)
    assert np.isnan(walk_ratios[constant]).all()
    np.testing.assert_array_equal(constants[constant], READ_CONSTANT)

    # For the remaining resolved channels, the guard removes only the constant windows'
    # float32 trapezoid residuals in these fixtures. The loss in mean squared error is
    # mean(residual**2), with zeros in the varying windows. Divide by the common
    # (rung * dt)^2 mean(coarse QV), then allow float64 rounding in both ratio reductions.
    mixed = ~(varying | constant)
    assert mixed.any() == stationary_myelin
    if stationary_myelin:
        residual = np.where(constant_windows[..., mixed], ordinary_error[..., mixed], 0)
        norm = (rung * read["step_s"]) ** 2 * coarse_qv[..., mixed].mean(axis=(0, 1))
        bound = (residual ** 2).mean(axis=(0, 1)) / norm
        n_samples = residual.shape[0] * residual.shape[1]
        bound += (n_samples + 4) * np.finfo(np.float64).eps * (constants[mixed] + walk_ratios[mixed])
        difference = np.abs(constants[mixed] - walk_ratios[mixed])
        assert difference.max() > 0
        assert np.all(difference <= bound), (
            f"{channels[mixed].tolist()}: maximum ratio difference {difference.max():.6g}, "
            f"maximum bound {bound.max():.6g}; per-channel differences {difference}, bounds {bound}"
        )
    assert data["evidence"] == dict(standard_error=data["evidence"]["standard_error"], pilot_walkers=8,
                                    seed=kw["seed"], walk_walkers=24, pilot_rule="pilot_walkers")
    assert {"walk_walkers", "pilot_walkers", "pilot_rule", "n_walkers"}.isdisjoint(data["scope"])
    assert data["digest"] == fingerprint({key: value for key, value in data.items() if key != "digest"})
    path = tmp_path / "spread.json"
    calibration.save(path)
    loaded = FieldReadCalibration.load(path)
    assert loaded.record == data
    assert loaded.document.rstrip("\n") == calibration.document


def test_spread_read_calibration_takes_walk_pilot_rows(monkeypatch):
    from dmipy_sim.engine.physics import ObjectNodes, object_node_keys
    from tests.test_permeability_factor import _mixed

    n_walkers, count = 24, 8
    monkeypatch.setattr(accumulate, "PILOT_WALKERS", count)
    spec = _mixed().spec
    factors = np.repeat(np.array([0.25, 0.5, 1.0], np.float32), count)
    nodes = ObjectNodes(np.array([0.25, 1.0], np.float32), np.array([0.5, 0.5]), 7, factors == 1.0)
    kw = dict(_settings(spec), permeability_factor=factors, object_nodes=nodes,
              walker_rule="three ranges with increasing permeability, object nodes on the last",
              events_capacity=16)
    pilot_calls, other_batches = [], []
    jax_field_pilot, cached_batch = core._jax_field_pilot, core.cached_batch
    active_pilot = []

    def record_pilot(call, indices, checks, dt_sim, keep_means):
        record = dict(indices=indices.copy(), params=current().params.copy())
        pilot_calls.append(record)
        active_pilot.append(record)
        try:
            return jax_field_pilot(call, indices, checks, dt_sim, keep_means)
        finally:
            active_pilot.pop()

    def record_batch(*args, **kwargs):
        batch = cached_batch(*args, **kwargs)

        def run_batch(starts, keys, side, pool, dwell, factor, node_keys, mask, field):
            rows = tuple(np.asarray(a) for a in (starts, keys, factor, node_keys, mask))
            if active_pilot:
                pilot = active_pilot[-1]
                pilot["rows"] = tuple(a[:len(pilot["indices"])] for a in rows)
            else:
                other_batches.append(rows)
            return batch(starts, keys, side, pool, dwell, factor, node_keys, mask, field)

        return run_batch

    monkeypatch.setattr(core, "_jax_field_pilot", record_pilot)
    monkeypatch.setattr(core, "cached_batch", record_batch)
    calibration = measure_field_read_calibration(spec, n_walkers=n_walkers, pilot_walkers=count, **kw)
    measured, = pilot_calls
    assert not other_batches
    assert measured["params"]["n_walkers"] == n_walkers
    assert measured["params"]["pilot_walkers"] == count
    w = walk(spec, n_walkers, **kw)
    _, walked = pilot_calls
    expected = accumulate.pilot_walkers(n_walkers, count)
    for pilot in (measured, walked):
        np.testing.assert_array_equal(pilot["indices"], expected)
    full_rows, = other_batches
    for actual, reference, full in zip(measured["rows"], walked["rows"], full_rows, strict=True):
        np.testing.assert_array_equal(actual, reference)
        np.testing.assert_array_equal(actual, full[expected])
        assert not np.array_equal(actual, full[:count])
    np.testing.assert_array_equal(measured["rows"][2], factors[expected])
    np.testing.assert_array_equal(measured["rows"][3], object_node_keys(nodes.seed, 0, n_walkers)[expected])
    np.testing.assert_array_equal(measured["rows"][4], nodes.walkers[expected])
    data = calibration.record
    read = w.block["field_read"]
    assert data["constants"] == [READ_CONSTANT if value is None else value
                                 for value in read["measured_constants"][str(data["rung"])]]


def _stratified_calibration_design(spec):
    from dmipy_replay.phantom import Grid
    from dmipy_sim.spec import StratifiedByVoxel

    size = np.subtract(spec.domain.box_max, spec.domain.box_min)
    grid = Grid(shape=(2, 1, 1), voxel_size_m=tuple(size / [2, 1, 1]))
    return StratifiedByVoxel(grid, {"extra": 8, "intra_exchanging": 4})


def _seeded_read_settings(spec, *, pre_drawn):
    from dmipy_sim.engine.physics import ObjectNodes
    from dmipy_sim.spec import WalkContext, draw_seeds

    context = WalkContext(spec)
    seeding = _stratified_calibration_design(spec)
    kw = _settings(spec)
    drawn = draw_seeds(spec, seeding, kw["seed"], context=context)
    per_object = drawn.start_voxel == 1
    nodes = ObjectNodes(np.array([0.25, 1.0], np.float32), np.array([0.5, 0.5]), 7, per_object)
    kw.update(seeding=drawn if pre_drawn else seeding, context=context, first_walker=11, events_capacity=24,
              object_nodes=nodes)
    return kw, drawn


def _voxel_permeability(drawn, beta):
    return dict(permeability_factor=np.asarray(beta, np.float32)[drawn.start_voxel],
                walker_rule={"object_node_voxel": 1, "beta_by_voxel": beta})


@pytest.mark.parametrize("pre_drawn", [False, True], ids=["stratified", "drawn"])
def test_seeded_read_calibration_matches_served_walk(monkeypatch, pre_drawn):
    from tests.replay.test_weighted_field import cell

    spec = cell().spec
    kw, drawn = _seeded_read_settings(spec, pre_drawn=pre_drawn)
    kw.update(_voxel_permeability(drawn, [0.5, 1.0]))
    n = drawn.n_walkers
    per_object = drawn.start_voxel == 1
    start_calls, pilot_calls = [], []
    seed_walkers, field_pilot = core.seed_walkers, core._jax_field_pilot

    def record_starts(*args, **kwargs):
        result = seed_walkers(*args, **kwargs)
        start_calls.append(tuple(np.asarray(a) for a in result[1:3]))
        return result

    def record_pilot(call, indices, checks, dt_sim, keep_means):
        pilot_calls.append(indices.copy())
        return field_pilot(call, indices, checks, dt_sim, keep_means)

    monkeypatch.setattr(core, "seed_walkers", record_starts)
    monkeypatch.setattr(core, "_jax_field_pilot", record_pilot)
    count = n + 1 if pre_drawn else 8
    # A caller can omit the count or state the draw's count.
    population = {"n_walkers": n} if pre_drawn else {}
    calibration = measure_field_read_calibration(spec, pilot_walkers=count, **population, **kw)
    served = walk(spec, field_calibration=calibration, field_weights=np.ones((3, 1)),
                  field_voxel_thresholds=[0, 2**64], **kw)
    assert served.block["field_read"]["calibration_digest"] == calibration.record["digest"]
    assert calibration.record["evidence"]["walk_walkers"] == n
    assert calibration.record["evidence"]["pilot_walkers"] == min(count, n)
    measured_indices, = pilot_calls
    expected = accumulate.pilot_walkers(n, count)
    np.testing.assert_array_equal(measured_indices, expected)
    assert per_object[expected].any() and not per_object[expected].all()
    measured, walked = start_calls
    starts = np.concatenate([drawn.positions[name] for name in sorted(drawn.positions)]).astype(np.float32)
    np.testing.assert_array_equal(measured[0], starts)
    np.testing.assert_array_equal(measured[0], walked[0])
    np.testing.assert_array_equal(measured[1], walked[1])
    np.testing.assert_array_equal(served.weighted_field_rows, np.flatnonzero(per_object))


def test_seeded_read_calibration_refuses_changed_voxel_beta():
    from tests.replay.test_weighted_field import cell

    spec = cell().spec
    kw, drawn = _seeded_read_settings(spec, pre_drawn=True)
    original = _voxel_permeability(drawn, [0.5, 1.0])
    changed = _voxel_permeability(drawn, [0.25, 1.0])
    calibration = measure_field_read_calibration(spec, pilot_walkers=8, **original, **kw)
    other = measure_field_read_calibration(spec, pilot_walkers=8, **changed, **kw)
    with pytest.raises(ValueError, match=r"incompatible field calibration scope: walker_rule$"):
        walk(spec, field_calibration=calibration, **changed, **kw)
    assert fingerprint(calibration.record["scope"]) != fingerprint(other.record["scope"])
    assert calibration.record["digest"] != other.record["digest"]


def test_seeded_read_calibration_refuses_conflicting_n_walkers():
    from tests.replay.test_weighted_field import cell

    spec = cell().spec
    with pytest.raises(ValueError, match=r"n_walkers=25 conflicts with seeding, which draws 24 walkers"):
        measure_field_read_calibration(spec, pilot_walkers=8, n_walkers=25,
                                       seeding=_stratified_calibration_design(spec), **_settings(spec))


@pytest.mark.parametrize("n_walkers", [7, 24.0, "24", True, np.timedelta64(24, "s")])
def test_spread_read_calibration_refuses_invalid_count(n_walkers):
    spec = _cell().spec
    with pytest.raises(ValueError, match=r"n_walkers must be an integer of at least pilot_walkers \(8\)"):
        measure_field_read_calibration(spec, pilot_walkers=8, n_walkers=n_walkers, **_settings(spec))


@pytest.mark.parametrize("input_name", ["permeability_factor", "object_nodes"])
def test_spread_read_calibration_requires_full_rows_and_walker_rule(input_name, monkeypatch):
    from dmipy_sim.engine.physics import ObjectNodes
    from tests.test_permeability_factor import _mixed

    def unexpected(*args, **kwargs):
        pytest.fail("invalid calibration inputs reached walker seeding")

    def rows(n):
        if input_name == "permeability_factor":
            return np.full(n, 0.25, np.float32)
        return ObjectNodes(np.array([0.25, 1.0], np.float32), np.array([0.5, 0.5]), 7, np.ones(n, bool))

    monkeypatch.setattr(core, "seed_walkers", unexpected)
    spec = _mixed().spec
    kw = dict(_settings(spec), n_walkers=24, pilot_walkers=8)
    row_name = "object_nodes_walkers" if input_name == "object_nodes" else input_name
    with pytest.raises(ValueError, match=rf"{row_name}.*one .*per walker"):
        measure_field_read_calibration(spec, walker_rule="constant assignment", **{input_name: rows(8)}, **kw)
    with pytest.raises(ValueError, match="field_calibration requires walker_rule"):
        measure_field_read_calibration(spec, **{input_name: rows(24)}, **kw)


def test_measure_reuse_join_and_charge(x64, monkeypatch, tmp_path):
    spec = _cell().spec
    kw = dict(_settings(spec), accumulation_dtype="float64")
    calibration = measure_field_read_calibration(spec, pilot_walkers=24, **kw)
    default = walk(spec, 24, **kw)
    assert calibration.record["evidence"]["pilot_walkers"] == 24
    assert calibration.record["evidence"]["seed"] == kw["seed"]
    assert default.block["field_read"]["pilot_walkers"] == 24
    assert np.maximum(calibration.record["constants"], READ_CONSTANT).tolist() == default.block["field_read"]["constants"]
    calibration.save(tmp_path / "calibration.json")
    loaded = FieldReadCalibration.load(tmp_path / "calibration.json")
    assert loaded.record == calibration.record

    def unexpected(*args, **kwargs):
        pytest.fail("a walk with a stated calibration entered its field pilot")

    monkeypatch.setattr(core, "_jax_field_pilot", unexpected)
    monkeypatch.setattr(core, "field_pilot_on_backend", unexpected)
    kw["field_calibration"] = loaded
    whole = walk(spec, 24, **kw)
    first = walk(spec, 12, **kw)
    rest = walk(spec, 12, first_walker=12, **kw)
    repeat = walk(spec, 24, **kw)
    assert "field pilot" not in whole.run.summary["phases_s"]
    read = whole.block["field_read"]
    assert read["constants"] == calibration.record["constants"]
    assert read["calibration_digest"] == calibration.record["digest"]
    assert read["reused"] is True
    assert read.keys() == {
        "rule", "dt_f_rule", "dt_f", "n_read", "reads_per_block", "at_step", "B0", "chi", "floor", "T_e",
        "step_s", "steps_per_block", "constant", "constants", "constants_measured", "channels",
        "reused", "calibration_digest",
    }
    joined = join_walks([first, rest])
    assert canonical(joined.block) == canonical(whole.block) == canonical(repeat.block)
    arrays = _walk_bytes(whole, tmp_path / "whole.walk")
    assert _walk_bytes(joined, tmp_path / "joined.walk") == arrays
    assert _walk_bytes(default, tmp_path / "default.walk") == arrays

    pack = build_replay_pack(whole, id="fixed-step-field-read", license="x", citation="x", K=4, device="numpy",
                             position_container=None, blt_container=None, field_container=None)
    assert pack.meta["compression"]["channels"]["susc_field_basis"]["read"] == read
    at = pack.meta["replay_envelope"]["field_read"]["term_at"]
    assert at["floor"] == read["floor"]
    qv = np.asarray(whole.qv_field_increments, np.float64)[:, 0].mean(axis=0)
    charged = np.maximum(calibration.record["constants"], READ_CONSTANT)
    assert np.any((charged > READ_CONSTANT) & (qv > 0))
    expect = field_read_term(whole.field_read_interval, qv, at["B0"], at["chi"], charged)
    assert expect > field_read_term(whole.field_read_interval, qv, at["B0"], at["chi"])
    assert pack.fidelity["terms"]["field_read"] == expect


@pytest.fixture(scope="module")
def measured():
    spec = _cell().spec
    kw = _settings(spec)
    return spec, kw, measure_field_read_calibration(spec, pilot_walkers=8, **kw)


_SCOPE_CHANGES = {
    "spec": "different spec",
    "diffusivity": 1e-9,
    "dt_sim": 1e-6,
    "sub_steps": 200,
    "block_h": 2e-4,
    "n_blocks": 5,
    "K": 3,
    "block_order": 2,
    "window_T": 1e-3,
    "n_windows": 2,
    "K_c3": 3,
    "channels": ["other"] * 12,
    "field_basis": "different basis",
    "field_read_interval": 1e-5,
    "n_read": 178,
    "dt_f": 1e-5,
    "checks": [179],
    "B0": 3.0,
    "chi": 2e-6,
    "floor": 1e-4,
    "start_rule": {"rule": "different placement"},
    "record": False,
    "bounce_budget": 10,
    "backend": {"name": "other"},
    "code": "different code",
}


@pytest.mark.parametrize("entry", _SCOPE_CHANGES)
def test_walk_refuses_each_scope_entry_before_seeding(measured, entry, monkeypatch):
    spec, kw, calibration = measured
    data = calibration.record
    assert data["scope"].keys() == _SCOPE_CHANGES.keys() | {"permeability_factor", "object_nodes", "walker_rule"}
    assert data["scope"][entry] != _SCOPE_CHANGES[entry]
    data["scope"][entry] = _SCOPE_CHANGES[entry]
    altered = FieldReadCalibration.create(scope=data["scope"], rung=data["rung"], constants=data["constants"],
                                         **data["evidence"])

    def unexpected(*args, **kwargs):
        pytest.fail("an incompatible calibration reached walker seeding")

    monkeypatch.setattr(core, "seed_walkers", unexpected)
    with pytest.raises(ValueError, match=rf"incompatible field calibration scope: {entry}$"):
        walk(spec, 8, field_calibration=altered, **kw)


def test_walk_refuses_another_precision(measured, x64):
    spec, kw, calibration = measured
    with pytest.raises(ValueError, match="incompatible field calibration scope: backend"):
        walk(spec, 8, field_calibration=calibration, accumulation_dtype="float64", **kw)


@pytest.mark.parametrize("input_name", ["permeability_factor", "object_nodes"])
def test_per_walker_calibration_requires_matching_rule(input_name, monkeypatch):
    from dmipy_sim.engine.physics import ObjectNodes
    from tests.test_permeability_factor import _mixed

    spec = _mixed().spec
    kw = _settings(spec)
    per_walker = {
        "permeability_factor": np.full(8, 0.25, np.float32),
        "object_nodes": ObjectNodes(np.array([0.25, 1.0], np.float32), np.array([0.5, 0.5]), 7, np.ones(8, bool)),
    }
    inputs = {input_name: per_walker[input_name]}
    rule = "assignment-v1"
    calibration = measure_field_read_calibration(spec, pilot_walkers=8, walker_rule=rule, **inputs, **kw)

    def unexpected(*args, **kwargs):
        pytest.fail("an incompatible calibration reached walker seeding")

    with monkeypatch.context() as guard:
        guard.setattr(core, "seed_walkers", unexpected)
        with pytest.raises(ValueError, match="field_calibration requires walker_rule"):
            measure_field_read_calibration(spec, pilot_walkers=8, **inputs, **kw)
        with pytest.raises(ValueError, match="field_calibration requires walker_rule"):
            walk(spec, 8, field_calibration=calibration, **inputs, **kw)
        with pytest.raises(ValueError, match="incompatible field calibration scope: walker_rule$"):
            walk(spec, 8, field_calibration=calibration, walker_rule="assignment-v2", **inputs, **kw)
        with pytest.raises(ValueError, match=rf"incompatible field calibration scope: {input_name}$"):
            walk(spec, 8, field_calibration=calibration, walker_rule=rule, **kw)

    if input_name == "object_nodes":
        nodes = inputs[input_name]._replace(seed=9, walkers=np.arange(8) % 2 == 0)
        other = walk(spec, 8, field_calibration=calibration, walker_rule=rule, object_nodes=nodes, **kw)
        assert other.block["field_read"]["calibration_digest"] == calibration.record["digest"]


def test_permeability_rule_reuses_calibration_across_distinct_walker_ranges():
    from tests.test_permeability_factor import _mixed

    spec = _mixed().spec
    kw = _settings(spec)
    rule = {"assignment": "alternating ranges of eight", "factors": [0.25, 1.0]}
    first = np.full(8, 0.25, np.float32)
    calibration = measure_field_read_calibration(spec, pilot_walkers=8, walker_rule=rule, permeability_factor=first, **kw)
    same_rule = {"factors": [0.25, 1.0], "assignment": "alternating ranges of eight"}
    for start, factors in [(0, first), (8, np.ones(8, np.float32))]:
        piece = walk(spec, 8, first_walker=start, field_calibration=calibration, walker_rule=same_rule,
                     permeability_factor=factors, **kw)
        assert piece.block["field_read"]["calibration_digest"] == calibration.record["digest"]
        np.testing.assert_array_equal(piece.permeability_factor, factors)


@pytest.mark.parametrize("absent", ["K_c3", "field_read_interval", "field"])
def test_read_calibration_requires_a_field_band_and_interval(measured, absent):
    spec, settings, calibration = measured
    kw = settings.copy()
    if absent == "field":
        spec = spec_without_source(spec)
    else:
        kw.pop(absent)
    with pytest.raises(ValueError, match=f"field_calibration requires .*{absent}"):
        walk(spec, 8, field_calibration=calibration, **kw)
    with pytest.raises(ValueError, match=f"field_calibration requires .*{absent}"):
        measure_field_read_calibration(spec, pilot_walkers=8, **kw)


def test_standard_error_of_ratio_uses_the_walker_spread():
    # Two windows per walker, dt_f = 2 * 0.5 = 1 s. Walker means of squared error are 1, 9
    # and of QV are 2, 6. The ratio is 5/4. Residuals are -1.5, +1.5, so its SE is 1.5/4.
    # Channel 1 has zero variation and uses the trapezoid bound with no estimate.
    check = np.array([[[[1, 0], [1, 0]], [[1, 0], [3, 0]]],
                      [[[3, 0], [4, 0]], [[3, 0], [8, 0]]]])
    constants, se = fixed_step_constants(check, 0.5, 2, ["varying", "constant"])
    assert constants == [1.25, READ_CONSTANT]
    assert se[0] == pytest.approx(0.375, rel=2 * np.finfo(float).eps)
    assert se[1] is None
    check[0, 0, 1, 0] = -1
    with pytest.raises(ValueError, match="nonnegative quadratic variation"):
        fixed_step_constants(check, 0.5, 2, ["varying", "constant"])


@pytest.mark.parametrize("n_walkers", [None, 6], ids=["default", "spread"])
def test_measurement_refuses_an_excursion_hidden_between_coarse_reads(monkeypatch, n_walkers):
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField

    cell = _cell()
    spec = cell.spec
    channels = HollowCylinderField.of(cell).channel_names
    # The fine trapezoid of (0, 1, 0) at unit spacing is 1. The coarse trapezoid and QV are 0.
    samples = np.array([0.0, 1.0, 0.0])
    fine_integral = (samples[:-1] + samples[1:]).sum() / 2
    coarse_integral = samples[0] + samples[-1]
    coarse_qv = (samples[-1] - samples[0]) ** 2
    with pytest.raises(ValueError, match="channel 'excursion' at rung 2 .*zero coarse quadratic variation"):
        check = np.tile([coarse_integral - fine_integral, coarse_qv], (2, 1)).reshape(2, 1, 2, 1)
        fixed_step_constants(check, 1.0, 2, ["excursion"])

    def pilot(call, indices, checks, dt_sim, keep_means):
        check = np.zeros((len(indices), 1, 2, len(checks), len(channels)))
        check[:, :, 0, :, 0] = (coarse_integral - fine_integral) * dt_sim
        fine_qv = np.zeros((len(indices), 1, len(channels)))
        fine_qv[:, :, 0] = np.sum(np.diff(samples) ** 2)
        return dict(chk=check, qv_d=fine_qv)

    monkeypatch.setattr(core, "_jax_field_pilot", pilot)
    with pytest.raises(ValueError, match=rf"channel {channels[0]!r} at rung \d+ .*zero coarse quadratic variation"):
        measure_field_read_calibration(spec, pilot_walkers=2, n_walkers=n_walkers, **_settings(spec))


def test_degenerate_pilot_is_refused_by_name():
    # The smallest pilot that triggers it: two walkers, one window, one channel whose coarse
    # quadratic variation is zero while its fine-read error is positive, so no valid standard
    # error exists. The refusal must be named, not a bare ValueError.
    check = np.array([[[[1.0], [0.0]]], [[[3.0], [0.0]]]])
    with pytest.raises(DegeneratePilotError, match="degenerate_pilot") as e:
        fixed_step_constants(check, 0.5, 2, ["iso_local"])
    assert e.value.code == "degenerate_pilot"
    assert isinstance(e.value, ValueError)
    message = str(e.value)
    assert "channel 'iso_local' at rung 2" in message
    assert "zero coarse quadratic variation" in message
    assert "too small for the quadratic-variation statistic" in message
    assert "grow the pilot" in message


def test_backend_declares_precision_and_pilot_override_names_the_actual_engine(measured, monkeypatch):
    """Backend measurement uses its declared precision and one native pilot; reuse and the JAX override skip it."""
    from dmipy_sim.engine.backends import FIELD_PILOT
    from tests.backends.test_backend_capabilities import _CellField

    spec, kw, jax_calibration = measured
    backend = _CellField(precision="float32")
    with pytest.raises(ValueError, match="backend 'cellfield' must declare its precision"):
        measure_field_read_calibration(spec, pilot_walkers=8, backend=backend, **kw)
    with pytest.raises(ValueError, match="backend 'cellfield' must declare its precision"):
        walk(spec, 8, backend=backend, field_calibration=jax_calibration, **kw)
    assert not backend.requests

    backend.precision = "float32"
    native = measure_field_read_calibration(spec, pilot_walkers=8, backend=backend, **kw)
    assert native.record["scope"]["backend"] == {"name": "cellfield", "precision": "float32", "build": None}
    assert not backend.requests
    pilot, = backend.pilot_requests
    assert pilot.sub_steps == native.record["scope"]["sub_steps"] > 1
    assert pilot.n_blocks == native.record["scope"]["n_blocks"] and pilot.raw_subset == 0
    assert pilot.field is not None and pilot.K_c3 == kw["K_c3"]

    with pytest.raises(ValueError, match="incompatible field calibration scope: backend"):
        walk(spec, 8, field_calibration=native, **kw)

    backend.capabilities -= {FIELD_PILOT}
    got = walk(spec, 8, backend=backend, field_calibration=native, **kw)
    assert got.block["field_read"]["constants"] == native.record["constants"]
    production, = backend.requests
    assert (production.n_blocks, production.sub_steps, production.K_c3) == (pilot.n_blocks, pilot.sub_steps, pilot.K_c3)
    assert backend.pilot_requests == [pilot]

    def jax_pilot(call, indices, checks, dt_sim, keep_means):
        return dict(chk=np.zeros((len(indices), 1, 2, len(checks), 12)))

    monkeypatch.setattr(core, "_jax_field_pilot", jax_pilot)
    override = measure_field_read_calibration(spec, pilot_walkers=8, backend=backend, field_pilot="jax", **kw)
    assert backend.requests == [production] and backend.pilot_requests == [pilot]
    assert override.record["scope"]["backend"] == jax_calibration.record["scope"]["backend"]
