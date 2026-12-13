"""``walk_cost``: a trajectory walk states its sub-steps, walker-steps, binding rule and measured wall time before it
runs (dmrai-lab/dmipy-sim#733). It is the resolution ``_walk_geometry`` walks, not a copy of it."""
import json
import logging
import time

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim import run as R
from dmipy_sim.engine import backends as B

D = 2e-9
T, DT, N = 4e-3, 1e-3, 64


def cost(g, T_max=T, dt=DT, n=N, **kw):
    """``walk_cost`` of the walk ``_walk_geometry(n, D, g, T_max, dt, **kw)``."""
    return d.walk_cost(n, D, g, T_max, dt, **kw)


def _pack():
    r = np.array([1.0e-6, 0.8e-6, 0.9e-6, 1.1e-6])
    L = float(np.sqrt(np.pi * np.sum(r ** 2) / 0.5))
    c, _, _ = d.pack_cylinders(r + 0.05e-6, L=L, seed=3, max_attempts=20_000)
    return d.PackedCylinders(r, c, L, orientation=(0, 0, 1))


def _mesh():
    from dmipy_sim.geometry import mesh_shapes
    V, F = mesh_shapes.icosphere(2e-6, subdivisions=2)
    return d.Mesh(V, F, feature_radius=0.4e-6)


@pytest.mark.parametrize("build", [lambda: d.Sphere(radius=2e-6), _pack, _mesh], ids=["sphere", "pack", "mesh"])
def test_cost_is_what_the_walk_reports(build):
    g = build()
    p = cost(g)
    w = _walk_geometry(N, D, g, T, DT)
    assert p.sub_steps == w.sub_steps
    assert p.walker_steps == w.work["walker_steps"] == N * p.n_blocks * w.sub_steps
    assert p.n_blocks == w.n_blocks and p.K == w.K and p.block_s == pytest.approx(w.h)
    assert p.sub_step_rules == w.work["step_rule"]["rules"]
    assert p.sub_steps == max(p.sub_step_rules.values())
    assert p.sub_step_rules[p.binding_rule] == p.sub_steps
    assert p.backend == "jax" == w.work["backend"]


def test_cost_follows_the_walks_keywords():
    g = d.Sphere(radius=2e-6)
    pinned = cost(g, sub_steps=7)
    assert pinned.sub_steps == 7 and pinned.binding_rule == "override"
    free = cost(g, tiers=())
    assert "surface local time" not in free.sub_step_rules
    assert "surface local time" in cost(g).sub_step_rules
    assert cost(g, f_band=100.0).sub_steps <= cost(g).sub_steps
    assert cost(g, walker_batch_size=20).walker_batches == 4
    assert cost(g, walker_batch_size=None).walker_batches == 1
    with pytest.raises(TypeError, match="does not take"):
        cost(g, sub_step=3)


def test_cost_refuses_what_the_walk_refuses():
    _, _, c = d.pack_myelinated_cylinders([1e-6] * 4, 0.7, 0.5, seed=0)
    L = float(np.sqrt(np.pi * 4 * (1e-6 / 0.7) ** 2 / 0.5))
    g = d.PackedMyelinatedCylinders([1e-6] * 4, 0.7, c, L, N_max=8, rho_inner=1e-6, compartments=d.Compartments(intra=d.Pool(D=2e-9), myelin=d.Pool(D=0.0), extra=d.Pool(D=2e-9)))
    with pytest.raises(NotImplementedError, match="requires the recorded channels"):
        cost(g, tiers=())
    with pytest.raises(NotImplementedError, match="requires the recorded channels"):
        _walk_geometry(N, D, g, T, DT, tiers=())
    with pytest.raises(ValueError, match="no backend 'nowhere' is installed"):
        cost(d.Sphere(radius=2e-6), backend="nowhere")


class _Fake:
    """An installed backend: accepts every request unless ``reason`` is set."""
    def __init__(self, name, reason=None):
        self.name, self.reason = name, reason

    def refuses(self, request):
        return self.reason

    def walk_batch(self, request, r0, keys, *, out=None):
        raise AssertionError("never walked")


class _EP:
    def __init__(self, obj):
        self.obj = obj

    def load(self):
        return self.obj


def _install(monkeypatch, **backends):
    monkeypatch.setattr(B, "installed", lambda: {k: _EP(v) for k, v in backends.items()})


def test_an_installed_backend_that_accepts_the_walk_is_named_and_the_walk_warns(monkeypatch, caplog):
    """An installed backend that does not refuse the request is named among the accepting (the coefficient walk is a
    backend's to walk, dmipy-sim#747); one that refuses is named with its reason; and a walk on the jax kernels that
    an installed backend accepts warns, naming it."""
    _install(monkeypatch, fast=_Fake("fast"), picky=_Fake("picky", "no spheres"))
    p = cost(d.Sphere(radius=2e-6))
    assert p.backends_accepting == ["fast"]
    assert set(p.backends_refusing) == {"picky"} and "no spheres" in p.backends_refusing["picky"]
    with caplog.at_level(logging.WARNING, logger="dmipy_sim"):
        w = _walk_geometry(N, D, d.Sphere(radius=2e-6), T, DT)
    warned = [r for r in w.run._events if r["kind"] == "warning"]
    assert len(warned) == 1 and warned[0]["backends"] == ["fast"]
    assert any("backend='fast'" in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)


def test_the_walk_is_silent_when_no_other_backend_accepts_it(monkeypatch, caplog):
    for installed in ({}, {"picky": _Fake("picky", "no")}):
        _install(monkeypatch, **installed)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="dmipy_sim"):
            w = _walk_geometry(N, D, d.Sphere(radius=2e-6), T, DT)
        assert not [r for r in w.run._events if r["kind"] == "warning"]
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "walker-steps" in r.getMessage()]


def test_the_cost_is_in_the_runs_events(tmp_path):
    g = d.Sphere(radius=2e-6)
    rd = tmp_path / "rec"
    # a persisted record: the walk joins the outer run, whose events.jsonl is on disk
    with R.Run("outer", run_dir=str(rd)):
        w = _walk_geometry(N, D, g, T, DT)
    rows = [json.loads(l) for l in open(rd / "events.jsonl")]
    c = [r for r in rows if r["kind"] == "cost"]
    assert len(c) == 1
    p = cost(g)
    for k in ("sub_steps", "walker_steps", "binding_rule", "n_blocks", "K", "backend", "sub_step_rules"):
        assert c[0][k] == getattr(p, k)


def _first_ratio_within(attempt, factor=2.0, attempts=3):
    """The first ratio ``attempt()`` returns that lies strictly between ``1 / factor`` and ``factor``, from at most
    ``attempts`` calls; raises ``AssertionError`` listing every ratio when none does. A shared runner can stall one
    timing, so one measurement can be off by a large factor; a projection that is wrong by its formula is wrong on
    every attempt."""
    ratios = []
    for _ in range(attempts):
        ratios.append(attempt())
        if 1.0 / factor < ratios[-1] < factor:
            return ratios[-1]
    raise AssertionError(f"no attempt's projected / real wall time was within a factor {factor}: ratios {ratios}")


def test_first_ratio_within_takes_the_first_good_attempt_and_fails_when_none_is():
    calls = []

    def scripted(values):
        it = iter(values)

        def attempt():
            calls.append(1)
            return next(it)
        return attempt

    assert _first_ratio_within(scripted([2.75, 1.0])) == 1.0 and len(calls) == 2
    for bad in ([4.0, 4.0, 4.0], [0.4, 0.4, 0.4]):
        with pytest.raises(AssertionError) as e:
            _first_ratio_within(scripted(bad))
        assert str(bad) in str(e.value)


def test_measure_projects_the_walk():
    g = d.Sphere(radius=2e-6)
    n, t = 2000, 8e-3
    assert cost(g, t, 1e-3, n).measured is None and cost(g, t, 1e-3, n).profile is None
    _walk_geometry(n, D, g, t, 1e-3, walker_batch_size=1000)                       # the compile, untimed

    def attempt():
        """A fresh measured cost, and the ratio of its projection to the faster of two timed walks (compile excluded)."""
        p = cost(g, t, 1e-3, n, walker_batch_size=1000, measure=True)
        m = p.measured
        assert m.seconds_per_walker_step > 0 and m.projected_s > 0
        assert m.batch == 1000 and m.pilot_blocks[0] == 1 and 1 < m.pilot_blocks[1] <= p.n_blocks
        assert m.projected_s == pytest.approx(p.walker_batches * (m.fixed_seconds_per_call + m.seconds_per_block * p.n_blocks))
        reals = []
        for _ in range(2):
            t0 = time.perf_counter()
            _walk_geometry(n, D, g, t, 1e-3, walker_batch_size=1000)
            reals.append(time.perf_counter() - t0)
        return m.projected_s / min(reals)

    # within 2x of a measured walk of the same shape; each attempt is its own pilot and its own timed walks
    _first_ratio_within(attempt)


def test_profile_times_the_pilot_at_several_batches(monkeypatch):
    from dmipy_sim.engine import core
    g = d.Sphere(radius=2e-6)
    monkeypatch.setattr(core, "_free_device_bytes", lambda: None)
    p = cost(g, 8e-3, 1e-3, 400, walker_batch_size=200, measure="profile")
    s = p.profile
    assert sorted(s.walker_steps_per_s) == [100, 200, 400, 800]
    assert s.plateau_walker_steps_per_s == max(s.walker_steps_per_s.values())
    assert s.batch_fraction_of_plateau == pytest.approx(s.walker_steps_per_s[200] / s.plateau_walker_steps_per_s)
    assert s.max_batch_memory is None and "unavailable" in s.memory_cap
    want = "under-filled" if s.seconds_per_block[400] < core.UNDERFILLED_DOUBLING * s.seconds_per_block[200] else "saturated"
    assert s.verdict == want
    # a device that holds 1.5 batches: 2B does not fit
    per = core._device_bytes_per_walker(core._resolve_walk(g, D, 8e-3, 1e-3), itemsize=4)
    monkeypatch.setattr(core, "_free_device_bytes", lambda: int(1.5 * 200 * per))
    q = cost(g, 8e-3, 1e-3, 400, walker_batch_size=200, measure="profile").profile
    assert sorted(q.walker_steps_per_s) == [100, 200] and q.verdict == "memory-bound"
    assert q.max_batch_memory == 300


@pytest.mark.parametrize("selection", ["field_mask", "start_voxel"])
def test_weighted_profile_walks_the_selected_prefix(monkeypatch, selection):
    from dmipy_sim.engine import core
    from dmipy_sim.engine.accumulate import accumulator_bytes
    from dmipy_sim.engine.physics import ObjectNodes, seed_walkers
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from tests.replay.test_weighted_field import H, cell

    n, batch, blocks = 3, 2, 1
    geometry = cell(static=selection == "field_mask")
    seed, first = 3, 17
    field = HollowCylinderField.of(geometry, read="exact")
    weights = np.zeros((len(field.outer_radii), 2))
    weights[:, 0] = 1
    settings = dict(seed=seed, first_walker=first, require_gpu=False, field_basis=field,
                    K=3, K_c3=1, f_band=8000., field_read_interval=H, raw_subset=n,
                    field_weights=weights, field_partition=[0],
                    field_sketch=dict(rule="salted-hash/1", G=1, columns=[1]))
    selected = np.array([True, False, True])
    if selection == "field_mask":
        _, settings["r0"], _, _ = seed_walkers(geometry, n, seed, first_walker=first)
        settings[selection] = selected
    else:
        settings[selection] = selected.astype(np.int32)
        settings["field_selections"] = [
            dict(columns=[0, 1], selector={"g-subset/1": [0, 2**64, 0]})
        ]
        settings["events_capacity"] = 24
        settings["permeability_factor"] = np.array([0.5, 1., 0.75], np.float32)
        settings["object_nodes"] = ObjectNodes(np.array([0.5, 1.], np.float32), np.array([0.5, 0.5]), 5, ~selected)

    pilots = {}

    def time_walk(call):
        walk = call()
        pilots[walk.n_walkers, walk.n_blocks] = walk
        return walk.n_blocks * 0.001

    monkeypatch.setattr(core, "_free_device_bytes", lambda: None)
    monkeypatch.setattr(core, "_pilot_seconds", time_walk)
    result = cost(geometry, blocks * H, H, n, walker_batch_size=batch, measure="profile", **settings)
    ordinary = cost(geometry, blocks * H, H, n, field_basis=field, K=result.K, K_c3=result.K_c3,
                    block_order=result.block_order, f_band=settings["f_band"], field_read_interval=H,
                    events_capacity=result.events_capacity)
    # Each column adds two compact, twelve map-sample and two absolute-term lanes.
    field_lanes = (2 + 12 + 2) * weights.shape[1]
    with_lanes = accumulator_bytes(result.K, result.block_order, False, K_c3=result.K_c3, n_ch=field_lanes,
                                   itemsize=np.dtype(np.float32).itemsize)
    without_lanes = accumulator_bytes(result.K, result.block_order, False, itemsize=np.dtype(np.float32).itemsize)
    assert result.accumulator_bytes_per_walker - ordinary.accumulator_bytes_per_walker == with_lanes - without_lanes
    assert result.measured.batch == batch
    assert set(result.profile.seconds_per_block) == {1, batch}
    assert set(pilots) == {(1, blocks), (batch, blocks)}
    for (b, length), walk in pilots.items():
        assert walk.work["walker_steps"] == b * length * result.sub_steps
        assert walk.raw_positions.shape == (b, length + 1, 3)
        np.testing.assert_array_equal(walk.weighted_field_rows, np.flatnonzero(selected[:b]))

    direct_settings = settings | {selection: settings[selection][:batch]}
    if "r0" in settings:
        direct_settings["r0"] = settings["r0"][:batch]
    else:
        nodes = settings["object_nodes"]
        direct_settings["object_nodes"] = ObjectNodes(nodes.factors, nodes.fractions, nodes.seed, nodes.walkers[:batch])
        direct_settings["permeability_factor"] = settings["permeability_factor"][:batch]
    direct = _walk_geometry(batch, D, geometry, blocks * H, H, walker_batch_size=batch, **direct_settings)
    pilot = pilots[batch, blocks]
    for name in ("raw_positions", "position_coeffs", "field_coeffs", "weighted_field_coeffs",
                 "weighted_field_keys", "weighted_field_indices", "permeability_factor", "object_node_index"):
        np.testing.assert_array_equal(getattr(pilot, name), getattr(direct, name), err_msg=name)
    if "object_nodes" in settings:
        np.testing.assert_array_equal(pilot.object_nodes.walkers, direct.object_nodes.walkers)


def test_spec_weighted_profile_matches_the_public_walk(monkeypatch):
    from dmipy_replay.phantom import Grid
    from dmipy_sim.engine import core
    from dmipy_sim.spec.seeding import StratifiedByVoxel
    from dmipy_sim.spec.walk import walk_cost
    from tests._envelope import walk_envelope
    from tests.replay.test_weighted_field import H

    side = 32e-6
    centers = 1e-6 * np.array([[-8., -8.], [1., 7.], [9., -2.]])
    pools = d.Compartments(intra=d.Pool(D=D), myelin=d.Pool(D=0.), extra=d.Pool(D=D))
    spec = d.PackedMyelinatedCylinders(np.full(3, 1.4e-6), .7, centers, side, N_max=3,
                                      compartments=pools, seed_pools=("extra",)).spec
    grid = Grid(shape=(2, 1, 1), voxel_size_m=(side / 2, side, side))
    seeding = StratifiedByVoxel(grid, {"extra": np.array([1, 2]).reshape(grid.shape)})
    mask = np.array([True, False, True])
    weights = np.array([[1., 0.], [1., 1.], [1., 0.]])
    settings = dict(T_max=2 * H, block_h=H, window_T=2 * H, K=1, block_order=0, K_c3=2,
                    field_read_interval=H, envelope=walk_envelope(of=spec), battery={"theta_deg": [30., 90.]},
                    seeding=seeding, field_source_read="near_far", field_weights=weights, field_partition=[0],
                    field_mask=mask, seed=3, first_walker=17, require_gpu=False, walker_batch_size=2, raw_subset=3)
    assert walk_cost(spec, **(settings | {"field_source_read": None})).field_source_read == "exact"
    settings["sub_steps"] = walk_cost(spec, **settings).sub_steps
    pilots = {}
    time_walk = core._pilot_seconds

    def time_and_capture(call):
        def capture():
            result = call()
            pilots[result.n_walkers, result.n_blocks] = result
            return result

        return time_walk(capture)

    monkeypatch.setattr(core, "_free_device_bytes", lambda: None)
    monkeypatch.setattr(core, "_pilot_seconds", time_and_capture)
    cost = walk_cost(spec, measure="profile", **settings)
    direct = d.walk(spec, **settings)

    assert isinstance(cost.profile, core.WalkProfile)
    assert set(pilots) == {(1, direct.n_blocks), (2, direct.n_blocks)}
    assert cost.profile.recommended_batch in (1, 2)
    assert cost.measured.projected_s > 0
    assert cost.profile.bytes_per_walker == cost.bytes_per_walker
    for (batch, _), pilot in pilots.items():
        np.testing.assert_array_equal(pilot.weighted_field_rows, np.flatnonzero(mask[:batch]))
        for name in ("raw_positions", "position_coeffs", "field_coeffs", "start_voxel"):
            np.testing.assert_array_equal(getattr(pilot, name), getattr(direct, name)[:batch], err_msg=name)
        for name in ("weighted_field_coeffs", "weighted_field_keys", "weighted_field_indices"):
            np.testing.assert_array_equal(getattr(pilot, name), getattr(direct, name)[:mask[:batch].sum()], err_msg=name)
    assert cost.field_source_read == "near_far"
    assert cost.seeding == direct.work["seeding"]


def test_spec_walk_cost_names_unknown_keyword():
    from dmipy_sim.spec.walk import walk_cost
    from tests._envelope import walk_envelope

    with pytest.raises(TypeError, match="field_source_reed"):
        walk_cost(d.FreeDiffusion().spec, 2, T, envelope=walk_envelope(), field_source_reed="near_far")


def test_spec_walk_cost_validates_the_battery():
    from dmipy_sim.spec.walk import walk_cost
    from tests._envelope import walk_envelope

    with pytest.raises(ValueError, match="the battery states .*B0_max"):
        walk_cost(d.FreeDiffusion().spec, 2, T, envelope=walk_envelope(), battery={"B0_max": 3.})


@pytest.mark.parametrize("name", ["r0", "permeability_factor", "field_mask", "start_voxel", "object_nodes.walkers"])
def test_walk_cost_refuses_misaligned_walker_rows(name):
    from dmipy_sim.engine.physics import ObjectNodes

    wrong_rows = np.zeros(N + 1 if name == "r0" else N - 1, dtype=bool)
    kwargs = {name: wrong_rows}
    if name == "object_nodes.walkers":
        kwargs = dict(object_nodes=ObjectNodes(np.array([1.], np.float32), np.array([1.]), 3, wrong_rows))
    with pytest.raises(ValueError, match=rf"^walk_cost_per_walker_length: {name} requires {N} walker rows"):
        cost(d.Sphere(radius=2e-6), walker_batch_size=N - 1, measure=True, **kwargs)


def test_a_cost_is_frozen_and_its_row_is_its_fields():
    import dataclasses
    p = cost(d.Sphere(radius=2e-6))
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.sub_steps = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.profile = None


def test_the_cost_takes_the_walks_arguments():
    import inspect
    sig, walk = inspect.signature(d.walk_cost).parameters, inspect.signature(_walk_geometry).parameters
    assert list(sig)[:5] == list(walk)[:5] == ["n_walkers", "diffusivity", "geometry", "T_max", "block_h"]
    assert sig["walker_batch_size"].default == walk["walker_batch_size"].default
    kw = dict(n_walkers=N, diffusivity=D, geometry=d.Sphere(radius=2e-6), T_max=T, block_h=DT, tiers=())
    assert d.walk_cost(**kw).sub_steps == _walk_geometry(**kw).sub_steps


def test_the_band_is_the_walks():
    from dmipy_sim.engine.physics import sub_step_rules
    g = d.Sphere(radius=20e-6)                  # a pore so wide that the band, not the pore, sizes the step
    c0 = cost(g)
    assert c0.f_band_hz == pytest.approx(c0.K / (2 * T))   # the walk's own band, K / (2 T)
    c = cost(g, f_band=1280.0)
    assert c.f_band_hz == 1280.0 and c.sub_step_rules == sub_step_rules(g, D, DT, surface=True, f_band=1280.0)
    assert c.sub_steps == _walk_geometry(N, D, g, T, DT, f_band=1280.0).sub_steps


def test_the_sweep_stops_after_the_rate_falls_and_recommends_the_fastest():
    from dmipy_sim.engine import core
    # walkers per second: 4096 -> 4096, 8192 -> 7447, 16384 -> 11916, 32768 -> 7282 (falls: the sweep stops there)
    t = {4096: 1.0, 8192: 1.1, 16384: 1.375, 32768: 4.5, 65536: 9.0}
    times, why = core._sweep(lambda b: t[b], 10 ** 6, "memory")
    assert sorted(times) == [4096, 8192, 16384, 32768] and why == "rate fell"
    assert core._recommended(times) == 16384
    # the rate rises to the cap, which is timed itself: the sweep ends at the limit, recommending the cap
    times, why = core._sweep(lambda b: b ** 0.5, 20000, "n_walkers")
    assert sorted(times) == [4096, 8192, 16384, 20000] and why == "n_walkers" and core._recommended(times) == 20000
    # under one rung of walkers: the cap alone
    times, why = core._sweep(lambda b: 1.0, 100, "n_walkers")
    assert list(times) == [100] and why == "n_walkers"


def test_the_verdict_is_the_doubling_at_the_recommended_batch(monkeypatch):
    from dmipy_sim.engine import core
    g = d.Sphere(radius=2e-6)
    res = core._resolve_walk(g, D, 2e-3, 1e-3)
    # nearly free doubling -> under-filled; a proportional one -> saturated; 2B beyond the device -> memory-bound
    assert core._profile({100: 1.0, 200: 1.1}, 100, res, None, "given", itemsize=4).verdict == "under-filled"
    assert core._profile({100: 1.0, 200: 1.2}, 100, res, None, "given", itemsize=4).verdict == "saturated"
    assert core._profile({100: 1.0}, 100, res, 150, "given", itemsize=4).verdict == "memory-bound"
    assert core._profile({100: 1.0}, 100, res, None, "given", itemsize=4).verdict == "unresolved"


def test_no_batch_given_is_n_walkers_capped_by_memory(monkeypatch):
    from dmipy_sim.engine import core
    g = d.Sphere(radius=2e-6)
    monkeypatch.setattr(core, "_free_device_bytes", lambda: None)
    assert cost(g).walker_batch_rule == "given"                      # the walk's own default batch
    c = cost(g, walker_batch_size=None)
    assert c.walker_batch_size == N and c.walker_batches == 1 and c.walker_batch_rule == "n_walkers capped by memory"
    per = c.bytes_per_walker
    monkeypatch.setattr(core, "_free_device_bytes", lambda: 20 * per)
    c = cost(g, walker_batch_size=None)
    assert c.walker_batch_size == 20 and c.walker_batches == 4 and c.walker_batch_rule == "n_walkers capped by memory"
    assert cost(g, walker_batch_size=30).walker_batch_rule == "given"


def test_profile_finds_the_batch_within_the_memory_cap(monkeypatch):
    from dmipy_sim.engine import core
    g = d.Sphere(radius=2e-6)
    per = core._device_bytes_per_walker(core._resolve_walk(g, D, 2e-3, 1e-3), itemsize=4)
    monkeypatch.setattr(core, "_free_device_bytes", lambda: int(9000.5 * per))
    c = cost(g, 2e-3, 1e-3, 20000, walker_batch_size=None, measure="profile")
    s = c.profile
    assert s.max_batch_memory == 9000
    assert set(s.seconds_per_block) <= {4096, 8192, 9000, 18000}          # the sweep stays within the cap; 2B is timed only if it fits
    assert 18000 not in s.seconds_per_block
    assert c.walker_batch_size == s.recommended_batch and c.walker_batch_size <= 9000
    assert s.recommended_batch == max(s.walker_steps_per_s, key=s.walker_steps_per_s.get)
    assert c.walker_batch_rule == "recommended by the sweep"
    assert c.measured.batch == c.walker_batch_size
    assert c.walker_batches == -(-20000 // c.walker_batch_size)


def test_the_fixed_part_of_a_call_is_not_multiplied_by_the_blocks():
    from dmipy_sim.engine import core
    # a call costs 5 s whatever its blocks, plus b * blocks / 1e4 s, but b = 32768 is slower per walker (the true optimum is 16384)
    per_walker = {4096: 1.0, 8192: 0.6, 16384: 0.4, 32768: 0.5}
    calls = []

    def seconds(b, saves):
        calls.append((b, saves))
        return 5.0 + b * per_walker[b] * saves / 1e4

    ps, fixed, (n1, n2) = core._fit_blocks(seconds, 16384, 1111)
    assert ps == pytest.approx(16384 * 0.4 / 1e4) and fixed == pytest.approx(5.0) and n1 == 1
    assert n2 > 2 and n2 < 1111                       # doubled until the blocks outweighed the fixed part
    t_n2, t_1 = 5.0 + ps * n2, 5.0 + ps
    assert t_n2 >= 2 * t_1 and (n2 == 2 or 5.0 + ps * (n2 // 2) < 2 * t_1)
    # the projection is fixed + blocks * per_block, not 1111 * t(1)
    assert fixed + ps * 1111 < 0.5 * 1111 * (5.0 + ps)
    # the sweep rates by seconds per block: the fastest batch is 16384 and the sweep stops after the slower 32768
    per, why = core._sweep(lambda b: core._fit_blocks(seconds, b, 1111)[0], 32768, "n_walkers")
    assert sorted(per) == [4096, 8192, 16384, 32768] and core._recommended(per) == 16384 and why == "rate fell"
    # a walk of one block has no fixed part to separate
    assert core._fit_blocks(seconds, 4096, 1) == (seconds(4096, 1), 0.0, (1, 1))


@pytest.mark.parametrize("stalled", [None] + list(range(12)))
def test_one_stalled_pilot_call_does_not_move_the_fit(monkeypatch, stalled):
    """One stalled call of the walk, untimed or timed, leaves the fit and the projection at the undisturbed values;
    each shape is one untimed call and three timed calls with the collector held off, one collection before the pilot."""
    import functools
    import gc
    from dmipy_sim.engine import core

    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    clock, events = Clock(), []
    real = core._pilot_seconds

    @functools.wraps(core._walk_geometry)
    def fake(n, diffusivity, geometry, T_max, block_h, *args, **kw):
        blocks = round(T_max / block_h)
        index = sum(1 for e in events if e[0] == "walk")
        clock.now += 0.03 + 0.07 * blocks + (0.2 if index == stalled else 0.0)
        events.append(("walk", n, blocks, gc.isenabled()))

    monkeypatch.setattr(core, "_walk_geometry", fake)
    monkeypatch.setattr(core, "_pilot_seconds", lambda call: real(call, clock=clock))
    monkeypatch.setattr(core.gc, "collect", lambda *a: events.append(("collect",)))
    c = d.walk_cost(2000, D, d.Sphere(radius=2e-6), 8e-3, 1e-3, walker_batch_size=1000, measure=True)
    m = c.measured
    assert events[0] == ("collect",) and sum(e == ("collect",) for e in events) == 1
    walks = [e for e in events if e[0] == "walk"]
    assert [(e[1], e[2]) for e in walks] == [(1000, b) for b in (1, 2, 4) for _ in range(4)]
    assert [e[3] for e in walks] == [True, False, False, False] * 3
    assert m.pilot_blocks == (1, 4)
    assert m.seconds_per_block == pytest.approx(0.07, rel=1e-9)
    assert m.fixed_seconds_per_call == pytest.approx(0.03, rel=1e-9)
    assert m.projected_s == pytest.approx(2 * (0.03 + 8 * 0.07), rel=1e-9)
    assert gc.isenabled()


@pytest.mark.parametrize("enabled", [True, False])
def test_the_pilot_leaves_the_collector_as_it_found_it(enabled):
    """The collector is disabled around the timed calls and is in the state it was found in afterwards, also when a
    timed call raises."""
    import gc
    from dmipy_sim.engine import core

    saved = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        record = []
        core._pilot_seconds(lambda: record.append(gc.isenabled()))
        assert record == [enabled, False, False, False] and gc.isenabled() is enabled
        count = []

        def raising():
            count.append(1)
            if len(count) == 3:
                raise RuntimeError("stall")

        with pytest.raises(RuntimeError):
            core._pilot_seconds(raising)
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if saved else gc.disable)()
