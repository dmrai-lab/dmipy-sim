"""The capabilities a backend declares beyond the common path: the packed myelinated class
(:data:`~dmipy_sim.engine.backends.PACKED_MYELINATED`), a closed-form field read in the walk
(:data:`~dmipy_sim.engine.backends.FIELD_IN_WALK`) and the record of the membrane trials
(:data:`~dmipy_sim.engine.backends.TRIAL_RECORD`).

A stand-in backend whose walkers never move (``tests/backends/test_backend_hook.py``'s ``_Still``) declares each; the walk
that needs the capability is handed to it with the request's fields and is the stand-in's batch as it came; a stand-in
that does not declare it is refused by the text of the JAX-only list (the trial record by its own), asserted in full; each
refusal has a neighbour that walks with the one thing changed, and a declaring stand-in that returns the capability's
arrays missing or of another shape is refused by name."""
import numpy as np
import pytest

import dmipy_sim as d
import dmipy_sim.engine.core as core
from dmipy_sim.compartments import Compartments, Pool
from dmipy_sim.engine import backends
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
from dmipy_sim.geometry import PackedCylinders, PackedMyelinatedCylinders
from dmipy_sim.geometry.myelin import MyelinatedCell, MyelinatedCylinder
from dmipy_sim.trial_record import TrialRecordSpec, edge_steps, u_max_of

from tests.backends.test_backend_hook import _Still

D = 2e-9
R = 2e-6
G = np.array([0.7, 1.0, 0.7, 1.0])                                       # cylinders 1 and 3 plain
OUTER = np.array([R, 0.8 * R, R, 0.9 * R])
CENTRES = np.array([[0.0, 0.0], [2.2, 0.0], [0.0, 2.2], [2.2, 2.2]]) * R
L_CELL = 4.4 * R
COMPS = Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D))
FIELD = dict(K_c3=3, field_read_interval=4e-5)
SPEC = TrialRecordSpec(modes=3, band_edges=(0.0, 1e-3, 2e-3), slots=8)       # 4 objects x 2 bands: every pair
REFUSED = "which only the jax kernels implement; it does not fall back"


def _cell(**kw):
    return PackedMyelinatedCylinders(OUTER * G, G, CENTRES, L_CELL, N_max=8, compartments=COMPS, **kw)


def _packing():
    return PackedCylinders(list(OUTER), CENTRES, L_CELL)


def _walk(g, n=64, **kw):
    kw.setdefault("walker_batch_size", 32)
    return _walk_geometry(n, D, g, 2e-3, 0.5e-3, seed=11, tiers="all", require_gpu=False, **kw)


class _Cell(_Still):
    name = "cell"
    capabilities = frozenset({backends.PACKED_MYELINATED})


class _Field(_Still):
    name = "field"
    capabilities = frozenset({backends.FIELD_IN_WALK})


class _CellField(_Still):
    """A backend with still production walkers and a field pilot run by the JAX kernels."""
    name = "cellfield"
    capabilities = frozenset({backends.PACKED_MYELINATED, backends.FIELD_IN_WALK, backends.FIELD_PILOT})

    def __init__(self, **kw):
        super().__init__(**kw)
        self.pilot_requests = []

    def field_pilot(self, request, r0, keys, checks):
        self.pilot_requests.append(request)
        return core._jax_field_pilot_for_request(request, checks, r0, keys)


class _Record(_Still):
    name = "record"
    capabilities = frozenset({backends.TRIAL_RECORD})
    trial_sum_dtype = "float32"


class _Record64(_Record):
    """The float64 neighbour: the record's sums in the dtype it declares."""
    name = "record64"
    trial_sum_dtype = "float64"


def _random_bands(seed):
    rng = np.random.default_rng(seed)
    made = []

    def bands(request, r0):
        made.append(rng.standard_normal((r0.shape[0], int(request.n_windows), int(request.K), 3)) * 1e-6)
        return made[-1]
    return bands, made


# ── the names ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_backend_capabilities_are_names_the_jax_kernels_declare():
    """A misspelled or undeclared capability would prevent routing to the matching kernel."""
    assert backends.FIELD_PILOT == "field_pilot" and backends.FIELD_PILOT in backends.JAX_CAPABILITIES
    assert (backends.PACKED_MYELINATED, backends.FIELD_IN_WALK, backends.TRIAL_RECORD) == (
        "packed_myelinated", "field_in_walk", "trial_record")
    assert {backends.PACKED_MYELINATED, backends.FIELD_IN_WALK, backends.TRIAL_RECORD} <= backends.JAX_CAPABILITIES
    assert backends.CoefficientBatch._fields[-2:] == ("trial_record", "bounce_budget")
    assert backends.CoefficientBatch._field_defaults["trial_record"] is None
    assert backends.CoefficientBatch._field_defaults["bounce_budget"] is None
    assert all(backends.WalkRequest._field_defaults[f] is None
               for f in ("trial_record", "trial_steps", "trial_radii", "trial_u_max", "trial_slots"))


# ── the public descriptions a backend reads ───────────────────────────────────────────────────────────────────────

def test_the_cell_arrays_are_every_input_of_the_cell_kernel(monkeypatch, x64):
    """Every argument the coefficient walk's step factory passes to the wall kernel is a field of the cell's
    description or a stated property of the walk, compared with the argument itself; the list is the kernel's
    signature, complete."""
    import inspect
    import dmipy_sim.geometry.myelin as myelin
    from dmipy_sim.engine.physics import make_packed_myelin_traj_step_fn
    real = myelin.concentric_wall_kernel
    seen = {}

    def kernel(*a, **kw):
        seen.update(inspect.signature(real).bind(*a, **kw).arguments)
        return real(*a, **kw)
    monkeypatch.setattr(myelin, "concentric_wall_kernel", kernel)
    g = _cell(kappa_outer=[0.0, 4e-5, 0.0, 4e-5], kappa_inner=1e-5, rho_inner=1e-6, rho_outer=2e-6)
    g.bounce_budget = 9
    dt = 1e-6
    make_packed_myelin_traj_step_fn(g, dt)
    c = g.cell_arrays()
    assert isinstance(c, MyelinatedCell)
    fields = dict(centers="centers", inner="inner_radii", outer="outer_radii", D_intra="D_intra", D_myelin="D_myelin",
                  D_extra="D_extra", kappa_inner="kappa_inner", kappa_outer="kappa_outer")
    scalars = dict(eps="eps", nudge="nudge", min_gap="min_gap")
    of_the_walk = ("L", "step_max", "rho_weights", "count", "budget", "trials", "search", "nodes")
    of_the_coin = ("coin_geometry",)                       # stated by the geometry for the 64-bit coin (trial_coin_geometry)
    assert set(inspect.signature(real).parameters) == set(fields) | set(scalars) | set(of_the_walk) | set(of_the_coin)
    for arg, name in fields.items():
        a, k = getattr(c, name), np.asarray(seen[arg])
        assert a.dtype == k.dtype and a.shape == (8,) + k.shape[1:], name
        np.testing.assert_array_equal(a, k, err_msg=name)
        assert not a.flags.writeable, name
    for arg, name in scalars.items():
        assert np.float32(getattr(c, name)) == np.float32(seen[arg]), name
    assert np.float32(c.cell_size) == np.asarray(seen["L"])
    assert c.step_max(dt) == seen["step_max"]
    assert c.bounce_budget == seen["budget"] == 9
    np.testing.assert_array_equal(np.asarray(seen["rho_weights"]), np.zeros((8, 4), np.float32))
    assert not seen["count"] and not seen["trials"]
    assert seen["coin_geometry"] is None                   # the 32-bit coin reads the float32 fields above
    seen.clear()
    make_packed_myelin_traj_step_fn(g, dt, coin_bits=64)
    a, k = g.trial_coin_geometry(), np.asarray(seen["coin_geometry"])
    assert a.dtype == k.dtype == np.float64 and a.shape == k.shape == (5, 8)
    np.testing.assert_array_equal(a, k)
    np.testing.assert_array_equal(c.plain_mask, g.plain_mask)
    assert (c.N_actual, c.N_max) == (4, 8)
    with pytest.raises(AttributeError):
        c.cell_size = 1.0
    with pytest.raises(ValueError):
        c.centers[0, 0] = 1.0
    plainless = PackedMyelinatedCylinders(OUTER * 0.7, 0.7, CENTRES, L_CELL, N_max=8, compartments=COMPS)
    seen.clear()
    make_packed_myelin_traj_step_fn(plainless, dt)
    assert plainless.cell_arrays().step_max(dt) == seen["step_max"]           # no plain cylinder: the Gaussian step


def test_the_device_arrays_are_the_arrays_device_read_passes():
    f = HollowCylinderField.of(_cell())
    arrays, _, _ = f.device_read()
    got = f.device_arrays()
    assert [a.shape for a in got] == [(2, 2), (2,), (2,), (2,), (2,), ()]
    for a, ref in zip(got, arrays):
        assert a.dtype == np.float32 and not a.flags.writeable
        np.testing.assert_array_equal(a, np.asarray(ref))


# ── PACKED_MYELINATED ─────────────────────────────────────────────────────────────────────────────────────────────

def test_a_backend_that_declares_the_packed_myelinated_class_walks_the_cell_as_its_batch_came():
    """The cell's own branch of the walk reaches the backend: the request's geometry is the cell, whose public
    description is its kernel's, its budget the request's; the walk's bands are the stand-in's, batch for batch."""
    bands, made = _random_bands(5)
    be = _Cell(bands=bands)
    g = _cell()
    w = _walk(g, backend=be)
    assert w.work["backend"] == "cell" and len(be.requests) == 2
    assert all(r.geometry is g for r in be.requests)
    assert be.requests[0].bounce_budget is None
    np.testing.assert_array_equal(w.position_coeffs[:, :, 2:], np.concatenate(made).astype(np.float32))
    g7 = _cell()
    g7.bounce_budget = 7
    be7 = _Cell()
    _walk(g7, backend=be7)
    assert be7.requests[0].bounce_budget == 7


def test_a_backend_that_does_not_declare_the_packed_myelinated_class_is_refused_by_the_jax_only_list():
    with pytest.raises(ValueError) as e:
        _walk(_cell(), backend=_Still())
    assert str(e.value) == f"backend 'still': this walk uses the myelinated substrates, {REFUSED}"
    w = _walk(d.Sphere(R), backend=_Still())                              # the neighbour: no myelinated cell
    assert w.work["backend"] == "still"


def test_declaring_the_packed_class_does_not_lift_the_isolated_myelinated_cylinder():
    g = MyelinatedCylinder(inner_radius=R, outer_radius=1.4 * R, orientation=[0, 0, 1],
                           compartments=Compartments(intra=Pool(D=D, water_fraction=1.0), myelin=Pool(D=0.1e-9, water_fraction=0.0),
                                                     extra=Pool(D=D, water_fraction=0.0)))
    be = _Cell()
    with pytest.raises(ValueError) as e:
        _walk(g, backend=be)
    assert str(e.value) == f"backend 'cell': this walk uses the myelinated substrates, {REFUSED}"
    assert not be.requests


# ── FIELD_IN_WALK ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_cell_with_a_closed_form_field_is_refused_for_what_the_backend_does_not_declare():
    """Missing geometry or field support must name the missing capabilities even when a pilot is needed."""
    g = _cell()
    kw = dict(FIELD, field_basis=HollowCylinderField.of(g))
    expected = {
        _Still: "the myelinated substrates, in-walk field sampling of a HollowCylinderField",
        _Cell: "in-walk field sampling of a HollowCylinderField",
        _Field: "the myelinated substrates",
    }
    for cls, items in expected.items():
        be = cls()
        with pytest.raises(ValueError) as e:
            _walk(g, backend=be, **kw)
        assert str(e.value) == f"backend {be.name!r}: this walk uses {items}, {REFUSED}"
        assert not be.requests
    _walk(g, backend=_CellField(), **kw)                                  # the neighbour: both declared


def test_a_backend_that_declares_the_field_is_handed_the_basis_and_its_modes_are_the_walks():
    """A pilot with a stated band and interval must still leave the backend's production field modes intact."""
    g = _cell()
    f = HollowCylinderField.of(g)
    rng = np.random.default_rng(9)
    made = []

    def modes(request, r0):
        made.append(rng.standard_normal((r0.shape[0], int(request.n_windows), 12, int(request.K_c3))))
        return made[-1]

    class _Modes(_CellField):
        def walk_batch(self, request, r0, keys, *, out=None):
            b = super().walk_batch(request, r0, keys, out=out)
            return b._replace(field_bands=modes(request, r0)) if request.K_c3 else b

    be = _Modes()
    w = _walk(g, backend=be, field_basis=f, **FIELD)
    reqs = [r for r in be.requests if r.K_c3]
    assert len(reqs) == 2 and all(r.field is f and r.K_c3 == 3 for r in reqs)
    assert all(r.field_read_interval == pytest.approx(w.field_read_interval, rel=1e-12) for r in reqs)
    assert w.field_basis is f
    np.testing.assert_array_equal(w.field_coeffs, np.transpose(np.concatenate(made), (0, 1, 3, 2)).astype(np.float32))


def test_a_backend_that_declares_the_field_and_returns_modes_of_another_shape_is_refused():
    """A valid pilot must leave production checks able to reject missing or malformed field modes."""
    g = _cell()
    kw = dict(FIELD, field_basis=HollowCylinderField.of(g))
    with pytest.raises(ValueError, match="returned field modes of shape None for a walk that reads the 12 channels of its "
                                         "HollowCylinderField at K_c3 = 3"):
        _walk(g, backend=_CellField(field_modes=False), **kw)

    class _Short(_CellField):
        def walk_batch(self, request, r0, keys, *, out=None):
            b = super().walk_batch(request, r0, keys, out=out)
            return b._replace(field_bands=b.field_bands[..., :-1]) if request.K_c3 else b
    with pytest.raises(ValueError, match=r"returned field modes of shape \(32, 1, 12, 2\)"):
        _walk(g, backend=_Short(), **kw)


# ── TRIAL_RECORD ──────────────────────────────────────────────────────────────────────────────────────────────────

def _record(seed, n_pairs=8, modes=3):
    """A batch's slotted record at the request's slots: each walker met ``count`` pairs (at most the slots), its keys a
    draw of distinct pairs, then -1."""
    rng = np.random.default_rng(seed)
    made = []

    def record(request, r0):
        n, k = r0.shape[0], int(request.trial_slots)
        count = rng.integers(0, min(k, n_pairs) + 1, n).astype(np.int32)
        held = np.arange(k)[None, :] < count[:, None]
        key = np.where(held, np.stack([rng.permutation(n_pairs)[:k] if k <= n_pairs else
                                       np.pad(rng.permutation(n_pairs), (0, k - n_pairs)) for _ in range(n)]), -1)
        made.append((key.astype(np.int32), np.where(held, rng.integers(1, 50, (n, k)), 0).astype(np.int32),
                     np.where(held, rng.integers(0, 5, (n, k)), 0).astype(np.int32),
                     np.where(held[:, :, None], rng.standard_normal((n, k, modes)), 0.0).astype(np.float32),
                     count, np.zeros((n,), np.int32)))
        return made[-1]
    return record, made


class _Recording(_Record):
    def __init__(self, record, **kw):
        super().__init__(**kw)
        self.record = record

    def walk_batch(self, request, r0, keys, *, out=None):
        return super().walk_batch(request, r0, keys, out=out)._replace(trial_record=self.record(request, r0))


class _Recording64(_Recording, _Record64):
    """A recording stand-in whose sums are float64, as it declares."""


def test_a_backend_that_does_not_declare_the_trial_record_is_refused_by_name_before_the_run(monkeypatch):
    started = []
    real = core.Run

    def run(*a, **kw):
        started.append(a)
        return real(*a, **kw)
    monkeypatch.setattr(core, "Run", run)
    be = _Still()
    with pytest.raises(ValueError) as e:
        _walk(_packing(), backend=be, record_trials=SPEC)
    assert str(e.value) == ("trial_record: the membrane trials are recorded by the JAX kernels; the backend 'still' "
                            "walks without the record")
    assert not started and not be.requests
    w = _walk(_packing(), backend=be)                                     # the neighbour: no record
    assert started and w.trial_record is None


def test_a_backend_that_declares_the_trial_record_is_handed_its_resolution_and_the_record_is_its_batches():
    record, made = _record(4)
    be = _Recording(record)
    g = _packing()
    w = _walk(g, backend=be, record_trials=SPEC)
    assert len(be.requests) == 2
    r = be.requests[0]
    radii, D_obj = g.trial_objects(D)
    assert r.trial_record == SPEC and r.count_walls
    np.testing.assert_array_equal(r.trial_radii, radii)
    np.testing.assert_array_equal(r.trial_u_max, u_max_of(radii, D_obj, r.dt_sim))
    n_steps = r.n_blocks * r.sub_steps
    np.testing.assert_array_equal(r.trial_steps, edge_steps(SPEC, 2e-3, r.dt_sim, n_steps, n_steps))
    assert r.trial_slots == 8
    tr = w.trial_record
    key = np.concatenate([m[0] for m in made])
    width = int(tr.rows.max())
    np.testing.assert_array_equal(tr.rows, np.concatenate([m[4] for m in made]))
    np.testing.assert_array_equal(tr.obj, np.where(key >= 0, key // 2, -1)[:, :width])
    np.testing.assert_array_equal(tr.band, np.where(key >= 0, key % 2, -1)[:, :width])
    for i, name in ((1, "n"), (2, "N"), (3, "S")):
        np.testing.assert_array_equal(getattr(tr, name), np.concatenate([m[i] for m in made])[:, :width], err_msg=name)
    assert tr.band_edges == SPEC.band_edges and tr.modes == SPEC.modes
    np.testing.assert_array_equal(tr.object_radii, radii)
    assert w.work["trial_slots"]["rule"] == "given"


def test_a_backend_that_declares_the_trial_record_walks_the_pilot_of_its_slots():
    """Without stated slots the pilot walks on the backend at the pilot's slots (every pair here, 8), and the batches
    at the capacity it states."""
    record, made = _record(5)
    be = _Recording(record)
    w = _walk(_packing(), backend=be, record_trials=TrialRecordSpec(modes=3, band_edges=SPEC.band_edges))
    rec = w.work["trial_slots"]
    assert len(be.requests) == 3 and be.requests[0].trial_slots == 8 and rec["rule"] == "pilot"
    assert rec["capacity"] == min(8, int(np.ceil(1.5 * rec["pilot_max_pairs"])) + 8) == 8
    assert [r.trial_slots for r in be.requests[1:]] == [8, 8]


def test_a_backend_that_declares_the_trial_record_and_returns_none_or_another_shape_is_refused():
    with pytest.raises(ValueError, match=r"backend 'record' returned a trial record of shapes None for a walk that records "
                                         r"its membrane trials in 8 slots: \(key, n, N, S, count, exceed\) of shapes "
                                         r"\(\(32, 8\), \(32, 8\), \(32, 8\), \(32, 8, 3\), \(32,\), \(32,\)\)"):
        _walk(_packing(), backend=_Record(), record_trials=SPEC)
    record, _ = _record(4, modes=2)
    with pytest.raises(ValueError, match=r"returned a trial record of shapes \(\(32, 8\), \(32, 8\), \(32, 8\), \(32, 8, 2\), "
                                         r"\(32,\), \(32,\)\)"):
        _walk(_packing(), backend=_Recording(record), record_trials=SPEC)

    def exceeding(request, r0):
        n = r0.shape[0]
        z = np.zeros((n, 8), np.int32)
        return z - 1, z, z, np.zeros((n, 8, 3), np.float32), np.zeros((n,), np.int32), np.ones((n,), np.int32)
    with pytest.raises(ValueError, match=r"trial_record: 64 trials exceed u_max = "):
        _walk(_packing(), backend=_Recording(exceeding), record_trials=SPEC)


def test_a_trial_record_of_non_integer_or_out_of_range_counts_is_refused_and_integer_counts_join():
    def record(n_dtype, n_value, S_dtype=np.float32):
        def make(request, r0):
            n = r0.shape[0]
            c = np.full((n, 8), n_value, dtype=n_dtype)
            key = np.tile(np.arange(8, dtype=np.int64), (n, 1))
            return (key, c, np.zeros((n, 8), np.int64), np.ones((n, 8, 3), S_dtype), np.full((n,), 8, np.int64),
                    np.zeros((n,), np.int64))
        return make
    with pytest.raises(ValueError, match=r"backend 'record' returned the trial record's n as float64 in \[2.7, 2.7\]: "
                                         r"a count is an integer in \[0, 2\^31\)"):
        _walk(_packing(), backend=_Recording(record(np.float64, 2.7)), record_trials=SPEC)
    with pytest.raises(ValueError, match=r"returned the trial record's n as int64 in \[-1, -1\]"):
        _walk(_packing(), backend=_Recording(record(np.int64, -1)), record_trials=SPEC)
    with pytest.raises(ValueError, match=r"returned the trial record's n as int64 in \[4294967296, 4294967296\]"):
        _walk(_packing(), backend=_Recording(record(np.int64, 2 ** 32)), record_trials=SPEC)
    with pytest.raises(ValueError, match=r"returned the trial record's S as int32: the sums are floating point"):
        _walk(_packing(), backend=_Recording(record(np.int64, 3, S_dtype=np.int32)), record_trials=SPEC)
    w = _walk(_packing(), backend=_Recording64(record(np.int64, 3, S_dtype=np.float64)), record_trials=SPEC)   # the neighbour
    assert w.trial_record.n.dtype == np.int32 and np.all(w.trial_record.n == 3)
    assert w.trial_record.S.dtype == np.float64                                # the backend's precision, as returned


def test_a_trial_record_of_keys_outside_the_pairs_or_a_count_beyond_the_slots_is_refused():
    def record(key_value=None, count_value=8):
        def make(request, r0):
            n = r0.shape[0]
            key = np.tile(np.arange(8, dtype=np.int32), (n, 1))
            if key_value is not None:
                key[:, 0] = key_value
            z = np.zeros((n, 8), np.int32)
            return key, z, z, np.zeros((n, 8, 3), np.float32), np.full((n,), count_value, np.int32), np.zeros((n,), np.int32)
        return make
    with pytest.raises(ValueError, match=r"returned the trial record's key as int32 in \[1, 8\]: a key is an integer in "
                                         r"\[-1, n_objects \* n_bands\)"):
        _walk(_packing(), backend=_Recording(record(key_value=8)), record_trials=SPEC)
    with pytest.raises(ValueError, match=r"^trial_record: a walker met at least 9 \(object, band\) pairs where the record "
                                         r"holds 8 slots"):
        _walk(_packing(), backend=_Recording(record(count_value=9)), record_trials=SPEC)


def _record_in(seed, dtype, n_pairs=8, modes=3):
    """``_record``'s batch record with the sums ``S`` in ``dtype``."""
    base, made = _record(seed, n_pairs=n_pairs, modes=modes)

    def record(request, r0):
        tr = base(request, r0)
        return tr[:3] + (np.asarray(tr[3], dtype),) + tr[4:]
    return record, made


def test_a_backend_that_declares_float64_states_the_record_in_its_own_bytes():
    """The stated bytes per walker are those of the record returned: the float64 stand-in states 296 for SPEC's 8
    slots of 3 modes, where the float32 neighbour states 200 -- also with slots=None, where the pilot sets them."""
    from dmipy_sim.trial_record import bytes_per_walker
    w = _walk(_packing(), backend=_Recording64(_record_in(4, np.float64)[0]), record_trials=SPEC)
    rec = w.work["trial_slots"]
    assert w.trial_record.S.dtype == np.float64
    assert rec["bytes_per_walker"] == bytes_per_walker(rec["capacity"], 3, w.trial_record.S.dtype.itemsize) == 296
    w32 = _walk(_packing(), backend=_Recording(_record(4)[0]), record_trials=SPEC)
    assert w32.work["trial_slots"]["bytes_per_walker"] == bytes_per_walker(8, 3, 4) == 200
    wp = _walk(_packing(), backend=_Recording64(_record_in(5, np.float64)[0]),
               record_trials=TrialRecordSpec(modes=3, band_edges=SPEC.band_edges))
    recp = wp.work["trial_slots"]
    assert recp["rule"] == "pilot" and recp["capacity"] == 8
    assert recp["bytes_per_walker"] == bytes_per_walker(recp["capacity"], 3, wp.trial_record.S.dtype.itemsize) == 296


_COST_SPEC = TrialRecordSpec(modes=5, band_edges=(0.0, 1e-3, 2e-3), slots=12)


def _cost(backend, **kw):
    kw.setdefault("walker_batch_size", 32)
    return core.walk_cost(64, D, _packing(), 2e-3, 0.5e-3, tiers="all", backend=backend, **kw)


def test_the_cost_counts_the_trial_record_in_the_dtype_the_walk_holds_it():
    """The record's bytes are ``bytes_per_walker`` of the stated slots, modes and item size: 4 bytes on the JAX
    kernels and on a float32 backend, 8 on a float64 backend; no record costs and states nothing."""
    from dmipy_sim.trial_record import bytes_per_walker
    for be in (None, _Record(), _Record64()):
        base = _cost(be)
        assert base.trial_record_bytes_per_walker == 0 and base.bytes_per_walker == 1364
    for be, item, total in ((None, 4, 1756), (_Record(), 4, 1756), (_Record64(), 8, 1996)):
        c = _cost(be, record_trials=_COST_SPEC)
        assert c.trial_record_bytes_per_walker == bytes_per_walker(12, 5, item)
        assert c.bytes_per_walker - 1364 == bytes_per_walker(12, 5, item)
        assert c.bytes_per_walker == total
        assert c.accumulator_bytes_per_walker == _cost(be).accumulator_bytes_per_walker


def test_the_cost_of_a_record_whose_slots_a_pilot_sizes_is_stated_as_none():
    c = _cost(_Record64(), record_trials=TrialRecordSpec(modes=5, band_edges=_COST_SPEC.band_edges))
    assert c.trial_record_bytes_per_walker is None and c.bytes_per_walker == 1364


def test_the_cost_of_a_float64_accumulation_on_the_jax_kernels_counts_the_record_in_float64(x64):
    c = _cost(None, record_trials=_COST_SPEC, accumulation_dtype="float64")
    assert c.trial_record_bytes_per_walker == 632


def test_the_cost_is_the_walks_own_statement_of_the_record():
    for be, stated in ((None, 200), (_Recording64(_record_in(4, np.float64)[0]), 296)):
        w = _walk(_packing(), record_trials=SPEC, **({} if be is None else dict(backend=be)))
        rows = [r for r in w.run._events if r["kind"] == "cost"]
        assert len(rows) == 1
        assert rows[0]["trial_record_bytes_per_walker"] == w.work["trial_slots"]["bytes_per_walker"] == stated


def test_the_cost_refuses_what_the_walk_refuses_about_the_record():
    with pytest.raises(ValueError, match="the membrane trials are recorded by the JAX kernels"):
        _cost(_Still(), record_trials=_COST_SPEC)
    with pytest.raises(TypeError, match="record_trials is a TrialRecordSpec"):
        _cost(None, record_trials="x")

    class _NoDtype(_Record):
        name = "nodtype"
        trial_sum_dtype = None

    with pytest.raises(ValueError, match="does not state: declare Backend.trial_sum_dtype"):
        _cost(_NoDtype(), record_trials=_COST_SPEC)


def test_the_memory_limited_batch_counts_the_record(monkeypatch):
    monkeypatch.setattr(core, "_free_device_bytes", lambda: 20 * 1996)
    c = _cost(_Record64(), record_trials=_COST_SPEC, walker_batch_size=None)
    assert c.walker_batch_size == 20


def test_a_backend_that_declares_the_trial_record_but_states_no_sum_dtype_is_refused_by_name_before_the_run(monkeypatch):
    """A declaring backend that states no ``trial_sum_dtype``, or one other than 'float32'/'float64', is refused by
    name before the run starts and receives no request."""
    started = []
    real = core.Run

    def run(*a, **kw):
        started.append(a)
        return real(*a, **kw)
    monkeypatch.setattr(core, "Run", run)

    class _NoDtype(_Record):
        name = "nodtype"
        trial_sum_dtype = None

    class _Half(_Record):
        name = "half"
        trial_sum_dtype = "float16"

    for be in (_NoDtype(), _Half()):
        with pytest.raises(ValueError) as e:
            _walk(_packing(), backend=be, record_trials=SPEC)
        assert be.name in str(e.value) and "trial_sum_dtype" in str(e.value)
        assert not started and not be.requests


def test_a_batch_whose_sums_are_of_another_dtype_than_declared_is_refused_by_name():
    """Every batch's ``S`` is checked against the declared dtype: float64 declared with float32 returned, float32
    declared with float64 returned, and a second batch alone that differs are each refused by name."""
    base32, _ = _record(4)
    base64, _ = _record(4)

    def as64(request, r0):
        tr = base64(request, r0)
        return tr[:3] + (np.asarray(tr[3], np.float64),) + tr[4:]

    with pytest.raises(ValueError, match=r"backend 'record64' returned the trial record's S as float32 where it declared "
                                         r"trial_sum_dtype 'float64'"):
        _walk(_packing(), backend=_Recording64(base32), record_trials=SPEC)
    with pytest.raises(ValueError, match=r"backend 'record' returned the trial record's S as float64 where it declared "
                                         r"trial_sum_dtype 'float32'"):
        _walk(_packing(), backend=_Recording(as64), record_trials=SPEC)

    seen = []

    def flip(request, r0):
        tr = base32(request, r0)
        dtype = np.float32 if not seen else np.float64
        seen.append(dtype)
        return tr[:3] + (np.asarray(tr[3], dtype),) + tr[4:]

    with pytest.raises(ValueError, match=r"backend 'record' returned the trial record's S as float64 where it declared "
                                         r"trial_sum_dtype 'float32'"):
        _walk(_packing(), backend=_Recording(flip), record_trials=SPEC)
    assert len(seen) == 2                                       # the second batch alone differed


def test_the_cap_limits_the_true_size_of_the_record_before_any_batch():
    """50 modes at 200 slots: 4 bytes per sum is 42408 bytes per walker, below the cap, and the float32 stand-in walks
    it; 8 bytes is 82408, above the cap, and the float64 stand-in is refused before any batch, with the record's own
    size in the message."""
    from dmipy_sim.trial_record import MAX_BYTES_PER_WALKER, bytes_per_walker
    big = TrialRecordSpec(modes=50, band_edges=SPEC.band_edges, slots=200)
    assert bytes_per_walker(200, 50, 4) == 200 * (12 + 50 * 4) + 8 == 42408 <= MAX_BYTES_PER_WALKER
    assert bytes_per_walker(200, 50, 8) == 200 * (12 + 50 * 8) + 8 == 82408 > MAX_BYTES_PER_WALKER
    be64 = _Recording64(_record_in(4, np.float64, modes=50)[0])
    with pytest.raises(ValueError, match=r"^trial_record: 200 slots of 50 modes are 82408 bytes per walker, above 65536$"):
        _walk(_packing(), backend=be64, record_trials=big)
    assert be64.requests == []
    w = _walk(_packing(), backend=_Recording(_record(4, modes=50)[0]), record_trials=big)
    assert w.work["trial_slots"]["bytes_per_walker"] == 42408
