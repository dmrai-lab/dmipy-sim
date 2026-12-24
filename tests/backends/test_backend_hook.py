"""The backend hook (dmrai-lab/dmipy-sim#635, #747): another execution of the same physics, resolved by name, refused
when absent, invisible otherwise. The JAX kernels are the default and the only backend this package ships; a stub
returning the coefficient form stands in for another here, and the parity harness runs on whatever is installed."""
import inspect
import re

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.engine import backends
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.fields.susceptibility_field import FieldGrid
from dmipy_sim import Compartments, Pool
from tests._envelope import walk_envelope

D = 2e-9
R = 2e-6


def coefficient_batch(request, r0, *, precision="fake64", bands=None, blt_bands=None, comp=None, events=None,
                      qv=None, k0_residual=None, field_increments=True, field_modes=True, projection_precision=None):
    """A :class:`~dmipy_sim.engine.backends.CoefficientBatch` of walkers that never move, in the request's storage
    windows (every window's start the walker's start, every band 0 unless ``bands`` / ``blt_bands`` give them, each
    ``(n, n_windows, ...)``), with the block ends of the request's ``raw_subset`` as saves."""
    r0 = np.asarray(r0, np.float32)
    n, K, W = r0.shape[0], int(request.K), int(request.n_windows)
    C = np.zeros((n, W, K + 2, 3))
    C[:, :, 0] = r0[:, None]
    if bands is not None:
        C[:, :, 2:] = bands
    zero = np.zeros((n,), np.int32)
    work = (zero.copy(), zero.copy(), zero.copy()) if request.count_walls else (None, None, zero.copy())
    rec = bool(request.record)
    comp = np.ones((n,), np.int8) if comp is None else np.asarray(comp, np.int8)
    saves = None
    if request.raw_subset:
        n_t = int(request.n_blocks) + 1
        pos = np.repeat(r0[:, None, :], n_t, axis=1)
        saves = backends.WalkBatch(pos, np.zeros((n, n_t), np.float32) if rec else None,
                                   np.repeat(comp[:, None].astype(np.float32), n_t, axis=1) if rec else None, zero.copy(), work)
    if rec and events is None and request.kappa_over_D > 0.0:
        events = (np.zeros((n + 1,), np.int64), np.zeros((0,), np.float64), np.zeros((0,), np.int8))
    if events is False:                                               # a backend that keeps no event list
        events = None
    field_bands = field_qv = field_qv_increments = None
    if request.field is not None:                                     # the field: every mode 0, the start's bare channels at every block end
        grid = request.field.basis if isinstance(request.field, backends.FieldSampling) else request.field
        n_ch = len(grid.channel_names)
        field_qv = np.zeros((n, W, n_ch))
        field_qv_increments = np.zeros((n, W, n_ch)) if field_increments else None
        if request.K_c3 and field_modes:
            field_bands = np.zeros((n, W, n_ch, int(request.K_c3)))
        if saves is not None:
            fs = np.repeat(np.asarray(grid.channels(r0), np.float32)[:, None, :], int(request.n_blocks) + 1, axis=1)
            saves = saves._replace(field_samples=fs)
    geometry = request.geometry
    loop = geometry.bounce_loop
    if rec and (geometry._is_packed_myelinated or geometry._is_myelinated):
        from dmipy_sim.engine.physics import make_myelin_substep
        loop = make_myelin_substep(geometry, request.dt_sim).bounce_loop
    return backends.CoefficientBatch(
        C, np.zeros((n, W)) if rec else None, np.zeros((n, W)) if rec else None,
        (np.zeros((n, W, K)) if blt_bands is None else np.asarray(blt_bands, np.float64)) if rec else None,
        comp if rec else None, zero.copy(), work, K, int(request.m), int(request.sub_steps), precision, saves=saves,
        qv_positions=(np.zeros((n, W, 3)) if qv is None else qv), qv_boundary=(np.zeros((n, W)) if rec else None),
        events=(events if rec else None), k0_residual=k0_residual, field_bands=field_bands, field_qv=field_qv,
        field_qv_increments=field_qv_increments, projection_precision=projection_precision,
        dt_f=(float(request.field_read_interval) if request.field is not None else None), n_windows=W,
        bounce_budget=0 if loop is None else int(loop.budget))


class _Still(backends.Backend):
    """A backend whose walkers never move, in the coefficient form: enough to see that the producer took the dispatch,
    the bands, the events, the raw subset and the record."""
    name = "still"

    def __init__(self, refuse=None, **kw):
        self._refuse = refuse
        self.kw = kw
        self.requests = []

    def refuses(self, request):
        return self._refuse

    def walk_batch(self, request, r0, keys, *, out=None):
        self.requests.append(request)
        kw = {k: (v(request, r0) if callable(v) else v) for k, v in self.kw.items()}
        return coefficient_batch(request, r0, **kw)


class _Windows(_Still):
    """A still backend that declares :data:`~dmipy_sim.engine.backends.STORAGE_WINDOWS`."""
    name = "windows"
    capabilities = frozenset({backends.STORAGE_WINDOWS})


class _Saves(backends.Backend):
    """A backend that still returns a walk of saves."""
    name = "saves"

    def refuses(self, request):
        return None

    def walk_batch(self, request, r0, keys, *, out=None):
        n = r0.shape[0]; n_t = request.n_blocks + 1
        zero = np.zeros((n,), np.int32)
        return backends.WalkBatch(np.repeat(np.asarray(r0, np.float32)[:, None, :], n_t, axis=1), None, None, zero, (None, None, zero))


def _walk(g, **kw):
    kw.setdefault("walker_batch_size", 64)
    return _walk_geometry(64, D, g, 2e-3, 0.5e-3, seed=11, tiers="all", require_gpu=False, **kw)


def test_jax_is_the_default_and_the_same_walk_by_name():
    a, b = _walk(d.Sphere(R)), _walk(d.Sphere(R), backend="jax")
    np.testing.assert_array_equal(a.position_coeffs, b.position_coeffs)
    assert a.work["backend"] == b.work["backend"] == "jax"


class _BudgetBackend(_Still):
    capabilities = frozenset({backends.PACKED_MYELINATED})

    def __init__(self, budget, exhausted=0):
        super().__init__()
        self.budget = budget
        self.exhausted = exhausted

    def walk_batch(self, request, r0, keys, **kw):
        batch = super().walk_batch(request, r0, keys, **kw)
        hits, crossings, exhausted = batch.work
        exhausted[0] = self.exhausted
        return batch._replace(bounce_budget=self.budget, work=(hits, crossings, exhausted))


def test_walk_refuses_a_mismatched_device_bounce_budget():
    geometry = d.Sphere(R)
    budget = geometry.bounce_loop.budget
    with pytest.raises(ValueError, match=rf"bounce_budget_mismatch: facade {budget}, device {budget + 1}"):
        _walk(geometry, backend=_BudgetBackend(budget + 1), K=8)


def test_walk_refuses_a_missing_device_bounce_budget():
    with pytest.raises(ValueError, match="bounce_budget_missing: backend 'still'"):
        _walk(d.Sphere(R), backend=_BudgetBackend(None), K=8)


def test_routed_myelinated_walk_records_device_budget_without_a_facade_loop(monkeypatch):
    from types import SimpleNamespace
    from dmipy_sim.engine import core

    # The routed launch can report its budget even when there is no JAX trajectory loop to consult.
    monkeypatch.setattr(core, "make_packed_myelin_traj_step_fn", lambda *a, **kw: SimpleNamespace(bounce_loop=None))
    geometry = d.PackedMyelinatedCylinders(
        [0.7e-6, 1e-6], [0.7, 1.0], [[-1.5e-6, 0], [1.5e-6, 0]], 8e-6, N_max=2,
        compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D)),
        seed_pools=("extra", "intra"),
    )
    assert geometry.bounce_loop is None
    walk = _walk(geometry, backend=_BudgetBackend(11), K=8)
    assert walk.work["bounce_budget"] == 11


def test_pack_builder_refuses_a_device_walk_that_exhausted_its_budget():
    from dmipy_sim.replay.bank import build_replay_pack

    geometry = d.Sphere(R)
    budget = geometry.bounce_loop.budget
    with pytest.warns(RuntimeWarning, match=rf"1 walker-steps exhausted the bounce budget of {budget}"):
        walk = _walk(geometry, backend=_BudgetBackend(budget, exhausted=1), K=8)
    assert walk.work["exhausted_steps"] == 1
    with pytest.raises(ValueError, match=rf"1 walker-steps of this walk exhausted its bounce budget of {budget}"):
        build_replay_pack(walk, id="test/exhausted", license="CC0-1.0", citation="test")


def test_an_unknown_backend_is_refused_naming_what_is_installed():
    with pytest.raises(ValueError, match=r"no backend 'nope' is installed; installed: \['jax'"):
        _walk(d.Sphere(R), backend="nope")
    with pytest.raises(TypeError, match="walk_batch"):
        _walk(d.Sphere(R), backend=object())


def test_the_request_names_the_walk_and_nothing_of_a_save_grid():
    """A saved grid or pilot-only initial dwell on a production request would violate the request contract."""
    assert backends.WalkRequest._fields == ("geometry", "block_h", "n_blocks", "sub_steps", "dt_sim", "diffusivity", "record",
                                            "kappa_over_D", "count_walls", "bounce_budget", "seed", "K", "m", "K_c3",
                                            "field_read_interval", "events", "raw_subset", "stepping", "field",
                                            "drop_pool_changes", "n_windows", "kappa_MT_over_D", "dwell_time",
                                            "trial_record", "trial_steps", "trial_radii", "trial_u_max", "trial_slots",
                                            "permeability_factor", "object_nodes", "object_node_index", "dwell0",
                                            # the carried-compartment map a backend reads the field's source labels with;
                                            # None unless the geometry carries compartments over a cylinder field
                                            "field_source_labels", "coin_bits")
    still = _Still()
    w = _walk(d.Sphere(R), backend=still, K=8, block_order=2, raw_subset=10, walker_batch_size=32)
    reqs = still.requests
    assert [r.raw_subset for r in reqs] == [10, 0, 0]                   # the raw piece, then the rest, batch by batch
    r = reqs[0]
    assert r.K == 8 and r.m == 2 and r.n_blocks == 4 and r.block_h == pytest.approx(0.5e-3) and r.T == pytest.approx(2e-3)
    assert r.sub_steps == w.sub_steps and r.dt_sim == pytest.approx(w.dt_sim) and r.record and r.kappa_over_D == 0.0
    assert r.events == 0 and r.K_c3 == 0 and r.field_read_interval == 0.0 and r.stepping is None and r.field is None
    assert r.n_windows == 1 and r.blocks_per_window == 4 and r.T_window == pytest.approx(2e-3)
    assert r.dwell0 is None and r.kappa_MT_over_D == 0.0 and r.dwell_time == 0.0                # a walk that binds nothing
    assert r.field_source_labels is None                                                        # a sphere walk carries no compartment labels
    perm = _Still()
    _walk(d.Sphere(R, permeability=1e-5), backend=perm)
    r = perm.requests[0]
    assert r.kappa_over_D == pytest.approx(1e-5 / D)
    # the capacity is the binomial bound at the largest probability a hit of the walk's step crosses: its mean plus
    # six sigma, at least 16 and at most the step count
    from dmipy_sim.engine.physics import crossing_p_max
    p = crossing_p_max(d.Sphere(R, permeability=1e-5), D, r.dt_sim)
    assert r.events == backends.event_capacity(r.n_blocks * r.sub_steps, p) > 0
    mu = 3e-3 * 10000
    assert backends.event_capacity(10000, 3e-3) == int(np.ceil(mu + 6 * np.sqrt(mu * (1 - 3e-3)))) == 63
    assert backends.event_capacity(1, 3e-3) == 16 and backends.event_capacity(40, 1.0) == 40
    with pytest.raises(ValueError, match="probability"):
        backends.event_capacity(10, 1.5)


def test_the_walk_is_the_backends_coefficient_form_as_it_came():
    """The producer takes the batch's bands, contact, quadratic variation and record as they are, to float32, converting
    nothing; the block record states the backend's own precision and no residual it did not report."""
    rng = np.random.default_rng(0)
    made = []                                                          # (bands, contact bands) per batch, in order

    def make(request, r0):
        n, K = r0.shape[0], request.K
        made.append((rng.standard_normal((n, 1, K, 3)) * 1e-6, rng.standard_normal((n, 1, K)) * 1e-7))
        return made[-1][0]

    still = _Still(bands=make, blt_bands=lambda req, r0: made[-1][1],
                   qv=lambda req, r0: np.full((r0.shape[0], 1, 3), 2 * D * req.T))
    w = _walk(d.Sphere(R), backend=still, K=6, walker_batch_size=32)
    assert w.work["backend"] == "still" and w.K == 6 and w.m == 3 and w.n_windows == 1 and w.n_blocks == 4
    assert len(made) == 2
    assert w.position_coeffs.shape == (64, 1, 8, 3) and w.position_coeffs.dtype == np.float32
    np.testing.assert_array_equal(w.position_coeffs[:, 0, 2:], np.concatenate([b for b, _ in made])[:, 0].astype(np.float32))
    np.testing.assert_array_equal(w.boundary_bands[:, 0], np.concatenate([c for _, c in made])[:, 0].astype(np.float32))
    np.testing.assert_array_equal(w.position_coeffs[:, 0, 1], 0.0)
    np.testing.assert_allclose(w.qv_positions[:, 0], 2 * D * 2e-3, rtol=1e-6)
    np.testing.assert_array_equal(w.boundary_endpoint, 0.0)
    assert w.compartment.shape == (64,) and w.compartment.dtype == np.int8 and w.comp_events is None
    blk = w.block
    assert blk["precision"] == "fake64" and blk["k0_residual_m"] is None and blk["k0_residual_relative"] is None
    assert blk["projection_precision"] is None                       # a backend that states none
    assert blk["ring"] is None and "still" in blk["accumulation"] and blk["n_blocks"] == 4 and blk["m"] == 3
    assert w.work["n_hits"] is None and w.work["exhausted_steps"] == 0 and w.illegal_crossings == 0
    w3 = _walk(d.Sphere(R), backend=_Still(projection_precision="float64"), K=6)
    assert w3.block["projection_precision"] == "float64"
    # a reported residual is recorded
    w2 = _walk(d.Sphere(R), backend=_Still(k0_residual=lambda req, r0: np.full((r0.shape[0], 1, 3), 1e-9)), K=6)
    assert w2.block["k0_residual_m"] == pytest.approx(1e-9)


def test_the_raw_subset_is_the_backends_block_ends_and_the_events_are_joined():
    """``raw_subset=n``: the first n walkers' block ends come back as the backend's saves and are the walk's raw
    positions; a walk whose walkers can change pool keeps C1 as the batches' event lists joined in walker order."""
    def events(request, r0):
        n = r0.shape[0]
        off = np.zeros(n + 1, np.int64); off[1:] = 1                 # walker 0 of every batch changes pool once
        return off, np.array([request.block_h * 0.5]), np.array([0], np.int8)

    still = _Still(events=events)
    w = _walk(d.Sphere(R, permeability=1e-5), backend=still, raw_subset=10, walker_batch_size=32)
    assert w.raw_positions.shape == (10, 5, 3) and w.raw_boundary.shape == (10, 5) and w.raw_compartment.shape == (10, 5)
    np.testing.assert_array_equal(w.raw_positions[:, 0], w.position_coeffs[:10, 0, 0])
    assert (w.raw_positions == w.raw_positions[:, :1]).all()
    sv = w
    assert sv.raw_positions.shape == (10, 5, 3)
    off, t, lab = w.comp_events
    assert off.shape == (65,) and off[-1] == 3 and t.shape == (3,) and lab.shape == (3,)
    assert [int(x) for x in np.flatnonzero(np.diff(off))] == [0, 10, 32]
    assert w.compartment.shape == (64,)
    # take() carries the events of the walkers it keeps
    sub = w.take(np.array([32, 0, 5]))
    o2, t2, l2 = sub.comp_events
    assert o2.tolist() == [0, 1, 2, 2] and t2.tolist() == [t[1], t[0]]
    # a backend that returns no events for such a walk is refused by name
    with pytest.raises(ValueError, match="no C1 event list"):
        _walk(d.Sphere(R, permeability=1e-5), backend=_Still(events=False))


def test_a_backend_returning_a_walk_of_saves_is_refused_and_nothing_is_converted():
    with pytest.raises(ValueError, match="returned a WalkBatch for the coefficient walk.*converts nothing.*refused"):
        _walk(d.Sphere(R), backend=_Saves())


def test_a_batch_of_another_resolution_or_shape_is_refused():
    class _Wrong(_Still):
        def walk_batch(self, request, r0, keys, *, out=None):
            b = coefficient_batch(request, r0)
            return b._replace(K=request.K + 1)
    with pytest.raises(ValueError, match=r"accumulated \(K, m, sub_steps\)"):
        _walk(d.Sphere(R), backend=_Wrong())

    class _Short(_Still):
        def walk_batch(self, request, r0, keys, *, out=None):
            b = coefficient_batch(request, r0)
            return b._replace(position_coeffs=b.position_coeffs[:, :, :-1])
    with pytest.raises(ValueError, match="position coefficients of shape"):
        _walk(d.Sphere(R), backend=_Short())


def test_several_storage_windows_go_to_a_backend_that_declares_them():
    """A walk of several storage windows is refused by the capability's name on a backend that does not declare
    :data:`~dmipy_sim.engine.backends.STORAGE_WINDOWS`; on one that does, each window's form is the batch's own, on its
    second axis, as it came (the producer converts nothing), and a batch of another window count is refused."""
    args = (16, D, d.Sphere(R), 0.2, 2e-3)
    kw = dict(seed=1, require_gpu=False, K=4, sub_steps=2, walker_batch_size=8, tiers="all")
    with pytest.raises(ValueError, match="2 storage windows, which the backend does not declare it walks .capability 'storage_windows'"):
        _walk_geometry(*args, backend=_Still(), **kw)
    rng = np.random.default_rng(3)
    made = []

    def per_window(request, r0):
        made.append(rng.standard_normal((r0.shape[0], int(request.n_windows), int(request.K), 3)) * 1e-6)
        return made[-1]

    win = _Windows(bands=per_window, blt_bands=lambda req, r0: np.arange(2.0)[None, :, None] * np.ones((r0.shape[0], 1, req.K)),
                   qv=lambda req, r0: np.arange(1.0, 3.0)[None, :, None] * np.ones((r0.shape[0], 1, 3)))
    w = _walk_geometry(*args, backend=win, **kw)
    assert w.n_windows == 2 and w.position_coeffs.shape == (16, 2, 6, 3)
    r = win.requests[0]
    assert r.n_windows == 2 and r.n_blocks == 100 and r.blocks_per_window == 50 and r.T_window == pytest.approx(0.1)
    np.testing.assert_array_equal(w.position_coeffs[:, :, 2:], np.concatenate(made).astype(np.float32))
    np.testing.assert_array_equal(w.boundary_bands[:, 1], 1.0)
    np.testing.assert_array_equal(w.boundary_bands[:, 0], 0.0)
    np.testing.assert_array_equal(w.qv_positions[:, 1], 2.0)

    class _OneWindow(_Windows):
        def walk_batch(self, request, r0, keys, *, out=None):
            return coefficient_batch(request._replace(n_windows=1), r0)
    with pytest.raises(ValueError, match="accumulated 1 storage windows for a walk of 2"):
        _walk_geometry(*args, backend=_OneWindow(), **kw)


def test_the_jax_only_paths_are_refused_for_another_backend():
    from dmipy_sim.geometry.myelin import MyelinatedCylinder
    g = MyelinatedCylinder(
        inner_radius=R,
        outer_radius=1.4 * R,
        orientation=[0, 0, 1],
        compartments=Compartments(intra=Pool(D=D, water_fraction=1.0), myelin=Pool(D=0.1e-9, water_fraction=0.0), extra=Pool(D=D, water_fraction=0.0)),
    )
    with pytest.raises(ValueError, match="the myelinated substrates.*which only the jax kernels implement"):
        _walk(g, backend=_Still())
    with pytest.raises(ValueError, match="the compartment guard"):
        _walk(d.Sphere(R), backend=_Still(), enforce_compartment=True)
    still = _Still(refuse="no spheres here")
    with pytest.raises(ValueError, match="backend 'still' refuses this walk of Sphere: no spheres here"):
        _walk(d.Sphere(R), backend=still)
    assert not still.requests


def _layer_grid():
    """A 1-D layer (iso_local 1 for x > 0) on a 40-node raster across the sphere: the slab's kind of field."""
    nx = 40; vs = np.array([2 * R / nx, 1.0, 1.0]); x = -R + (np.arange(nx) + 0.5) * vs[0]
    return FieldGrid(dict(iso_local=(x > 0).astype(np.float32).reshape(nx, 1, 1), iso_P=np.zeros((6, nx, 1, 1), np.float32),
                          shape=(nx, 1, 1), voxel_size=vs), np.array([-R, -0.5, -0.5]))


def test_a_raster_field_is_the_backends_request_and_its_modes_are_checked():
    """A FieldGrid read along the fixed-step walk is handed to the backend as the request's own field, every batch at
    the walk's read interval and band (the field's pilot walked by the JAX kernels, ``field_pilot="jax"``: the read rule's
    checks and the band's block means are theirs); a backend that returns no modes for it, or modes at another read, is
    refused by name, as is a pilot on a backend that has not declared the field pilot capability."""
    fg = _layer_grid()
    still = _Still()
    kw = dict(field_basis=fg, K_c3=3, field_read_interval=4e-5, field_pilot="jax")
    w = _walk(d.Sphere(R), backend=still, **kw)
    assert w.block["field_read"]["pilot_backend"] == "jax"
    with pytest.raises(ValueError, match="backend 'still'.*requires capability 'field_pilot'"):
        _walk(d.Sphere(R), backend=_Still(), **dict(kw, field_pilot=None))
    with pytest.raises(ValueError, match="field_pilot is the engine"):
        _walk(d.Sphere(R), backend=_Still(), **dict(kw, field_pilot="cuda"))
    assert w.field_coeffs.shape[-2:] == (3, 6)
    reqs = [r for r in still.requests if r.K_c3]
    assert reqs and all(r.field is fg and r.K_c3 == 3 for r in reqs)
    assert all(r.field_read_interval == pytest.approx(w.field_read_interval, rel=1e-12) for r in reqs)
    with pytest.raises(ValueError, match="returned field modes of shape None"):
        _walk(d.Sphere(R), backend=_Still(field_modes=False), **kw)


def test_walk_spec_passes_the_backend_through_with_and_without_adaptive_steps():
    from dmipy_replay.spec.substrate import SpecError
    from dmipy_sim import walk
    g = d.Sphere(R)
    still = _Still()
    w = walk(g.spec, 64, 2e-3, 0.5e-3, seed=11, diffusivity=D, walker_batch_size=64, backend=still, envelope=walk_envelope(of=g.spec))
    assert w.work["backend"] == "still" and still.requests
    # the adaptive producer takes the backend too (#651): the sphere is refused for not being a bundle, by the spec,
    # not for the backend
    with pytest.raises(SpecError, match="adaptive stepping is for a bundle"):
        walk(g.spec, 64, 2e-3, 0.5e-3, seed=11, diffusivity=D, walker_batch_size=64, backend=_Still(),
                  adaptive_steps=True, envelope=walk_envelope(of=g.spec))


def test_the_adaptive_producer_hands_a_backend_the_plan_and_signs_the_record():
    """The adaptive producer walks a backend in the coefficient form too (#742): the request carries the plan, the
    block, the band and the raw subset; the walk takes the batch's bands and signs the record with the backend's
    name and no stepping counts (a backend's batch carries none); a backend handing back saves is refused by name."""
    from dmipy_sim.engine.adaptive import simulate_trajectories_adaptive, AdaptivePlan, adaptive_plan
    g = backends.parity_cases()["strands_intra"]()
    still = _Still()
    w = simulate_trajectories_adaptive(64, D, g, 1e-3, 2.5e-4, seed=3, require_gpu=False, walker_batch_size=64, backend=still, K=6)
    assert w.position_coeffs.shape == (64, 1, 8, 3) and (w.position_coeffs[:, 0, 1:] == 0).all()
    assert w.work["backend"] == "still" and w.stepping["backend"] == "still"
    assert w.stepping["kernel_steps"] is None and w.work["walker_steps"] is None      # the batch counted nothing
    assert w.raw_positions is None and w.comp_events is None and w.compartment.shape == (64,)
    assert w.block["projection_precision"] is None                    # the backend stated none: the walk states none
    w64 = simulate_trajectories_adaptive(64, D, g, 1e-3, 2.5e-4, seed=3, require_gpu=False, walker_batch_size=64,
                                         backend=_Still(projection_precision="float64"), K=6)
    assert w64.block["projection_precision"] == "float64"             # the backend's declaration, not the local kernels'
    req = still.requests[0]
    assert isinstance(req, backends.WalkRequest) and isinstance(req.stepping, AdaptivePlan)
    assert req.K == 6 and req.m == 3 and req.n_blocks == 4 and req.block_h == pytest.approx(2.5e-4) and req.raw_subset == 0
    assert req.K_c3 == 0 and req.field_read_interval == 0.0 and req.events == 0 and req.field is None
    assert req.sub_steps == req.stepping.n_min == w.sub_steps and req.kappa_over_D == 0.0 and req.record
    assert req.stepping == adaptive_plan(g, D, 2.5e-4)._replace(candidate_k=req.stepping.candidate_k)
    assert req.stepping.n_rounds * req.stepping.steps_per_round == req.stepping.n_min
    assert len(req.stepping.steps_c) == req.stepping.n_classes and req.stepping.steps_c[0] == req.stepping.steps_per_round
    with pytest.raises(ValueError, match="refuses this walk of PackedCurvedCylinders: no strands"):
        simulate_trajectories_adaptive(64, D, g, 1e-3, 2.5e-4, seed=3, require_gpu=False, walker_batch_size=64,
                                       backend=_Still(refuse="no strands"))
    with pytest.raises(ValueError, match="a walk of saves is refused"):
        simulate_trajectories_adaptive(64, D, g, 1e-3, 2.5e-4, seed=3, require_gpu=False, walker_batch_size=64, backend=_Saves())
    with pytest.raises(ValueError, match="2 storage windows, which the backend does not declare it walks .capability 'storage_windows'"):
        simulate_trajectories_adaptive(64, D, g, 2e-3, 2.5e-4, seed=3, require_gpu=False, walker_batch_size=64, backend=_Still(),
                                       window_T=1e-3)
    win = _Windows()                                                   # declared: each window's form on the batch's second axis
    w = simulate_trajectories_adaptive(64, D, g, 2e-3, 2.5e-4, seed=3, require_gpu=False, walker_batch_size=64, backend=win,
                                       window_T=1e-3)
    assert w.n_windows == 2 and w.position_coeffs.shape == (64, 2, w.K + 2, 3)
    assert all(r.n_windows == 2 and r.n_blocks == w.n_blocks == 8 and r.T_window == pytest.approx(1e-3) for r in win.requests)


def test_the_adaptive_producer_takes_the_start_pool_from_the_batch():
    """The walk's start pool is the batch's ``compartment`` (no second classification of the starts through JAX)."""
    from dmipy_sim.engine.adaptive import simulate_trajectories_adaptive
    g = backends.parity_cases()["strands_intra"]()                     # every walker is seeded inside a tube:
    n = 32                                                              # classify_positions_exact would give pool 1 for all
    comp0 = np.zeros(n, np.int8); comp0[::2] = 1                        # a pattern no real classification of these starts gives
    voxels = np.arange(n, dtype=np.int64) % 3
    w = simulate_trajectories_adaptive(n, D, g, 1e-3, 2.5e-4, seed=3, require_gpu=False, walker_batch_size=n,
                                       backend=_Still(comp=comp0), start_voxel=voxels)
    np.testing.assert_array_equal(np.asarray(w.compartment), comp0)
    np.testing.assert_array_equal(w.start_voxel, voxels)
    assert w.illegal_crossings == 0


def test_the_adaptive_producer_hands_a_backend_the_field_sampling_and_the_pilots_read():
    """With a strand field the request carries the sampling (the basis, the list's reuse and width) and the read
    (``K_c3``, ``field_read_interval``): the pilot is walked by the backend itself, one output block per round (the
    read series' quadratic variation, the trapezoid's constants and the band are the producer's measurement of
    those reads), then the backend's batches at the read the pilot derives; the walk takes the batch's field modes, its quadratic variation and its
    read series' quadratic variation. The raw subset of a field walk is walked by the JAX kernels too (its reads at
    the read instants). A backend that returns no read series' quadratic variation is refused by name."""
    from dmipy_sim.engine.adaptive import simulate_trajectories_adaptive
    from dmipy_sim.fields.strand_field import StrandFieldBasis
    # the claims are what the request carries and what the walk takes from the batch: 16 walkers over two rounds, raw subset 4
    g = backends.parity_cases()["strands_intra"]()
    basis = StrandFieldBasis(g.centerlines, 0.7 * g.radii, g.radii, cutoff_m=8e-6, domain=(g.box[0], g.box[1]))
    kw = dict(seed=3, require_gpu=False, walker_batch_size=16, field_basis=basis, field_reuse_intervals=3, K_c3=2, K=6)
    still = _Still()
    w = simulate_trajectories_adaptive(16, D, g, 5e-4, 2.5e-4, backend=still, **kw)
    walk = still.requests[-1]
    f = walk.field
    assert isinstance(f, backends.FieldSampling) and f.basis is basis and f.sample_every == 1 and f.reuse_intervals == 3
    assert f.radius_m >= basis.gather_radius_m and f.list_k == 256            # no JAX probe with a backend: the given width
    fr = w.block["field_read"]
    assert fr["rule"] == "pilot" and fr["constants_measured"] and w.stepping["field_pilot_backend"] == "still"
    walked = [r for r in still.requests if r.K_c3 == 2]                      # the walk's batches; the pilot's probe has K_c3 = 0
    assert walked and all(r.field_read_interval == pytest.approx(w.field_read_interval) for r in walked)
    assert walk.K_c3 == 2 and w.field_coeffs.shape == (16, 1, 2, 12) and w.K_c3 == 2 and w.field_basis is basis
    assert w.qv_field.shape == (16, 1, 12) and w.qv_field_increments.shape == (16, 1, 12)
    with pytest.raises(ValueError, match="the backend does not return the field increments"):
        simulate_trajectories_adaptive(16, D, g, 5e-4, 2.5e-4, backend=_Still(field_increments=False), **kw)
    raw = _Still()
    wr = simulate_trajectories_adaptive(16, D, g, 5e-4, 2.5e-4, backend=raw, raw_subset=4, **kw)
    assert wr.raw_field.shape == (4, wr.n_blocks * wr.reads_per_block + 1, 12) and wr.stepping["raw_subset_backend"] == "jax"
    assert all(int(r.raw_subset) == 0 for r in raw.requests if r.K_c3 == 2)      # the backend walks no raw subset in the walk
    # a walker the JAX kernels walked was projected in their float32, whatever the backend declares for its own
    wa = simulate_trajectories_adaptive(16, D, g, 5e-4, 2.5e-4, backend=_Still(projection_precision="float64"), raw_subset=16, **kw)
    assert wa.block["projection_precision"] == "float32"
    wm = simulate_trajectories_adaptive(16, D, g, 5e-4, 2.5e-4, backend=_Still(projection_precision="float64"), raw_subset=4, **kw)
    assert wm.block["projection_precision"] == "mixed"                  # four walkers the JAX kernels walked, twelve the backend


def test_the_producer_reads_nothing_from_a_backend_but_the_interface():
    """Direct backend access by the producer uses declared protocol members."""
    src = inspect.getsource(_walk_geometry)
    used = set(re.findall(r"_backend\.([A-Za-z_]+)", src))
    assert used <= {"name", "refuses", "walk_batch", "walk_weighted"}, used


def test_the_parity_harness_compares_the_coefficient_form():
    """``parity_report`` on the JAX kernels against themselves: the "backend" walks the case's stream 0 from the
    reference's starts, so it is the reference walk to the bit and the band-level checks (the bands, the quadratic
    variation, the replayed signal) have z = 0 by construction. The count checks score that walk against the sweep's
    spread, which excludes stream 0, so their t is an ordinary draw and not 0 by construction: the test is
    deterministic at the stated seeds (the report's default ``seed=11``, 200 walkers), where every check passes."""
    report = backends.parity_report(None, cases={"sphere": backends.parity_cases()["sphere"]}, n_walkers=200)
    assert len(report) == 1 and report[0]["ok"] is True
    ch = report[0]["checks"]
    assert set(ch) == {"n_hits", "n_crossings", "exhausted_steps", "illegal", "qv_positions", "qv_boundary", "bands", "confinement", "pgse"}
    assert ch["n_hits"]["jax"] == ch["n_hits"]["backend"] > 0 and ch["bands"]["z_max"] == 0.0
    assert ch["pgse"]["jax"] == ch["pgse"]["backend"] and max(ch["qv_positions"]["z"]) == 0.0
    # a backend whose bands are not the walk's is caught at the band level
    bad = _Still(qv=lambda req, r0: np.full((r0.shape[0], 1, 3), 2 * D * req.T))
    report = backends.parity_report(bad, cases={"sphere": backends.parity_cases()["sphere"]}, n_walkers=200)
    assert report[0]["ok"] is False and report[0]["checks"]["bands"]["ok"] is False and report[0]["checks"]["pgse"]["ok"] is False
    assert report[0]["checks"]["confinement"]["ok"] is True


def test_the_parity_harness_admits_what_is_installed():
    names = sorted(backends.installed())
    if not names:
        pytest.skip("no backend beside jax is installed: nothing to compare")
    for name in names:
        report = backends.parity_report(name)
        bad = [r for r in report if r["ok"] is False]
        assert not bad, f"{name}: {bad}"


def test_the_parity_statistics_read_the_references_own_spread():
    """The counts are judged against the reference's measured spread (Student t on the sweep's dof) and rare events
    against its rate (binomial); a percent's deficit every case shares passes each case and fails the pooled bias."""
    from dmipy_sim.engine.backends import _spread_p, _rate_p, pooled_bias
    sweep = [95000, 94000, 96500, 93800, 95600, 94200, 96100, 95100, 94700]          # sd ~ 0.9 %
    assert _spread_p(94400, sweep)[1] > 0.5 and _spread_p(80000, sweep)[1] < 1e-6
    assert _spread_p(0, [0, 0, 0]) == (0.0, 1.0, 0.0) and _spread_p(3, [0, 0, 0])[1] == 0.0  # no spread: its value alone
    assert _rate_p(0, 10, 0, 90) == 1.0 and _rate_p(1, 10, 9, 90) > 0.5 and _rate_p(30, 10, 3, 90) < 1e-10
    shared = [(f"c{i}", -1.5, 8, -0.012, 1000 + i, "Sphere") for i in range(15)]                          # each p = 0.17: passes alone
    got = pooled_bias(shared, 1e-2)
    assert got["ok"] is False and got["Z"] < -got["z_crit"] and got["sign_test"]["below"] == 15
    mixed = [(f"c{i}", (-1.0) ** i * 1.2, 8, 0.0, 2000 + i, "Sphere") for i in range(15)]
    assert pooled_bias(mixed, 1e-2)["ok"] is True


def test_backend_field_roundoff_reduces_ordinary_rows_into_shard_voxels(monkeypatch):
    from types import SimpleNamespace

    from dmipy_sim.engine import accumulate
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.compression import certificate_settings
    from tests.data.field_roundoff.make_fixture import cell, H

    class RoundoffBatch(backends.CoefficientBatch):
        pass

    class RoundoffBackend(_Still):
        capabilities = frozenset({backends.PACKED_MYELINATED, backends.FIELD_IN_WALK})
        name = "roundoff"

        def walk_batch(self, request, r0, keys, *, roundoff_voxel=None):
            assert roundoff_voxel is not None
            self.labels.append(roundoff_voxel.copy())
            indices = np.arange(self.n_seen + 1, self.n_seen + len(r0) + 1, dtype=np.float64)
            self.n_seen += len(r0)
            ordinary = np.column_stack((indices, 3 * indices)) * 1e-14
            walker = np.stack((ordinary, 100 * ordinary, 7 * ordinary), axis=1)
            active = np.ones(walker.shape[:2], dtype=bool)
            active[:, 2] = indices % 2 == 0                 # the second weighted column is read by every other walker
            walker[~active] = 0
            voxels, counts = np.unique(roundoff_voxel, return_counts=True)
            selected = [walker[roundoff_voxel == voxel] for voxel in voxels]
            batch = RoundoffBatch(*coefficient_batch(request, r0))
            batch.roundoff = SimpleNamespace(
                walker=walker, active=active, voxel=voxels, voxel_sum=np.stack([a.sum(axis=0) for a in selected]),
                voxel_max=np.stack([a.max(axis=0) for a in selected]), voxel_mean=np.stack([a.mean(axis=0) for a in selected]),
                voxel_count=np.repeat(counts[:, None], 3, axis=1),
            )
            return batch

    monkeypatch.setattr(accumulate, "PILOT_WALKERS", 4)
    geometry = cell()
    envelope = walk_envelope(of=geometry, rho2_max=0.0)
    labels = np.array([4, 9, 4, 9, 4, 9, 4, 9], np.int64)
    backend = RoundoffBackend()
    backend.labels, backend.n_seen = [], 0
    walked = _walk_geometry(len(labels), D, geometry, 4 * H, H, K=4, K_c3=4, field_read_interval=H,
                            field_basis=HollowCylinderField.of(geometry), field_pilot="jax", backend=backend,
                            start_voxel=labels, walker_batch_size=4, require_gpu=False, envelope=certificate_settings(envelope))
    np.testing.assert_array_equal(np.concatenate(backend.labels), labels)
    pack = build_replay_pack(walked, envelope=envelope, id="backend-field", license="CC0-1.0", citation="Field test",
                             K=4, susc_path_K=4, position_container=None, field_container=None, device="numpy")
    # The pack is a whole-cell one: its certificate has ONE voxel, so the term has one voxel (0) holding all
    # eight walkers, whatever labels the launch was partitioned by.
    term = pack.fidelity["terms"]["field_roundoff"]
    assert term["n_walkers"] == 8 and term["weights"] == "uniform"
    assert list(term["per_voxel"]) == ["0"]
    row = term["per_voxel"]["0"]
    assert row["n_walkers"] == 8 and row["weight_sum"] == 8.0
    for family, scale in (("iso", 1e-14), ("aniso", 3e-14)):
        assert row[f"{family}_mean"] == pytest.approx(4.5 * scale, rel=1e-12, abs=0)
        assert row[f"{family}_max"] == pytest.approx(8 * scale, rel=1e-12, abs=0)
    # The backend's weighted columns are serialised with their own bounds over the walkers that read them.
    first, second = row["columns"]["0"], row["columns"]["1"]
    assert first["n_walkers"] == 8 and second["n_walkers"] == 4
    assert first["iso_max"] == pytest.approx(100 * 8e-14, rel=1e-12, abs=0)
    assert second["iso_mean"] == pytest.approx(7 * 5 * 1e-14, rel=1e-12, abs=0)     # walkers 2, 4, 6, 8
    assert second["iso_max"] == pytest.approx(7 * 8e-14, rel=1e-12, abs=0)
