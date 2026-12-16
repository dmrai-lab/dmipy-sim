"""The in-process walk's roundoff bound of each weighted field column, and its absent record where none is computed."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from dmipy_sim.engine.field_roundoff import float32_cast_error, weighted_column_roundoff
from dmipy_sim.replay.field_roundoff import field_roundoff_term, weighted_column_term, validate_field_roundoff

U32 = 2.0 ** -24


# ------------------------------------------------------------------------------------- the walk against its reference
def _weighted_x64_walk(weights, *, read="exact", n=4):
    """A small x64 walk of the weighted cell (one read per block), every walker in the one selection."""
    from tests.replay.test_weighted_field import D, H, K, K_POSITION, cell
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.compression import certificate_settings
    from tests._envelope import walk_envelope

    geometry = cell(static=True)
    env = walk_envelope(of=geometry.spec)
    return _walk_geometry(n, D, geometry, 8 * H, H, field_basis=HollowCylinderField.of(geometry, read=read), K_c3=K,
                          field_read_interval=H, K=K_POSITION, envelope=certificate_settings(env), f_band=float(env.band_hz),
                          window_T=4 * H, seed=3, require_gpu=False, block_order=0, events_capacity=24,
                          accumulation_dtype="float64", field_weights=weights, field_mask=np.ones(n, bool))


def _integrals(walk):
    """Each column's integral over the walk, ``(walkers, columns, 2)``, from the walk's own mode 0 (Re, Im)."""
    modes = np.asarray(walk.weighted_field_coeffs, np.float64)[..., 0]               # (n, windows, columns, 2)
    return modes.sum(axis=1) * np.sqrt(walk.T / walk.n_windows)


def test_x64_weighted_columns_stay_under_their_bound_against_exact_rationals(x64):
    """Columns of random float64 weights against the exact sum of their products with the walk's own per-source reads.

    The first three columns are the sources' own (unit) columns: the per-source reads the walk accumulated, in
    float64. The reference of every other column is ``sum_i w_i I_i`` in exact rationals (``fractions``, the
    platform's float128 being no wider than the arithmetic's rounding here) from them. Those reads each carry the one
    rounding of their lattice-tail addition, which the column's own arithmetic does not have, so the reference is
    allowed ``u_32`` of the column's absolute terms beyond the bound.
    """
    rng = np.random.default_rng(7)
    random_w = rng.normal(size=(3, 5)) * rng.choice([1.0, 30.0, 0.04], size=(3, 5))
    weights = np.concatenate([np.eye(3), random_w], axis=1)
    walk = _weighted_x64_walk(weights)
    bound, active = walk.field_roundoff_columns, walk.field_roundoff_active
    assert bound.shape == (4, 8, 2) and active.all() and walk.field_roundoff_absent is None
    integral = _integrals(walk)
    absolute = np.stack([bound[:, c] for c in range(8)], axis=1)
    worst = 0.0
    for walker in range(integral.shape[0]):
        for c in range(3, 8):
            for comp in range(2):
                exact = sum(Fraction(float(weights[i, c])) * Fraction(float(integral[walker, i, comp])) for i in range(3))
                realised = abs(Fraction(float(integral[walker, c, comp])) - exact)
                allowance = bound[walker, c, comp] + U32 * _absolute_integral(walk, weights, walker, c, comp)
                assert float(realised) <= allowance, (walker, c, comp, float(realised), allowance)
                worst = max(worst, float(realised) / bound[walker, c, comp])
    # the margin the check leaves: the realised error is a few percent of the bound at most, never zero
    print(f"worst realised / bound = {worst:.4g}")
    assert 0 < worst < 0.5, worst
    assert (absolute > 0).all()


def _absolute_integral(walk, weights, walker, column, comp):
    """The integral of the column's absolute terms, recovered from the stored bound by dividing its derivation's factor."""
    from dmipy_sim.engine.field_roundoff import _gamma
    n_reads = walk.n_blocks // walk.n_windows
    su = (n_reads + 4) * 2.0 ** -53
    cast = float32_cast_error(weights[:, [column]])[0]
    factor = su / (1 - su) + _gamma(weights.shape[0], U32) + U32 + cast / (1 - cast)       # periodic cell: one add per source
    return walk.field_roundoff_columns[walker, column, comp] / factor


# ------------------------------------------------------------------------------------------ the two extra terms
def _emulated_read_error(w, f, n):
    """|float32 read of the one-source column - exact| and the column's integral of absolute terms, constant series."""
    w32 = np.float32(w)
    read = np.float32(w32 * np.float32(f))
    exact = Fraction(float(w)) * Fraction(float(np.float32(f)))
    return abs(Fraction(float(read)) - exact) * n, abs(exact) * n


def _adversarial_column():
    """A weight whose float32 cast loses nearly ``u_32`` and a field value whose product then rounds the same way."""
    w = 1.0 + 2.0 ** -23 + 0.97 * 2.0 ** -24            # float32 holds 1 + 2^-23: the cast drops 0.97 u
    assert float32_cast_error(np.array([[w]]))[0] > 0.9 * U32
    best = None
    for f in np.float32(1.0) + np.random.default_rng(0).integers(1, 2 ** 23, 3000).astype(np.float32) * np.float32(2.0 ** -23):
        err, a = _emulated_read_error(w, f, 1)
        if best is None or err / a > best[0]:
            best = (float(err / a), float(f))
    return w, best[1]


def test_cast_and_product_terms_are_needed():
    """One source, no lattice tail, a constant series: the read's whole error is the weight's cast plus the product's rounding.

    The bound with them holds; the ordinary arithmetic alone (accumulation, and the sum's additions, of which there
    are none) would be a hundred million times too small. PLANT: remove ``u32 + cast / (1 - cast)`` from
    ``weighted_column_roundoff`` and this test fails.
    """
    w, f = _adversarial_column()
    n_reads, T = 8, 0.5
    realised, absolute = _emulated_read_error(w, f, n_reads)
    assert float(realised / absolute) > 1.3 * U32                   # both roundings contribute, the same way
    kwargs = dict(T=T, n_reads=n_reads, n_sources=1, periodic=False, cast_error=float32_cast_error(np.array([[w]])),
                  acc_dtype=np.float64)
    a = (float(absolute) / np.sqrt(T)) * np.ones((1, 1, 2))          # mode 0 of the absolute block, both components
    bound = weighted_column_roundoff(a, **kwargs)
    assert (bound >= float(realised)).all()
    ordinary_only = weighted_column_roundoff(a, include_extra_terms=False, **kwargs)
    assert (ordinary_only < float(realised)).all()


@pytest.mark.parametrize("periodic", [False, True])
def test_weighted_column_source_sum_depth_is_guarded_by_sequential_loss(periodic, record_property):
    """One unit term then every other term u / 2 (u = 2^-24): a sequential float32 sum loses each of the small terms.

    The weights are one and the field values exactly representable, so the cast and the products are exact and the
    whole error of the read is the sum's. The sequential loop loses ``(terms - 1) u / 2``, far above the charge of a
    balanced tree's ``ceil(log2 terms)`` additions, and XLA may re-tree the float32 sum, so the column's bound must
    charge the portable depth, as the ordinary read's reductions do. A periodic cell sums the lattice tail beside its
    ``n_sources`` terms. PLANT: give ``weighted_column_roundoff`` the ``ceil(log2)`` depth and this test fails.
    """
    import jax
    import jax.numpy as jnp
    import math

    n_sources = 7_000
    terms = np.full(n_sources + int(periodic), U32 / 2, np.float32)
    terms[0] = 1.0
    reference = math.fsum(terms.astype(np.float64))
    absolute = reference                                              # every term is positive
    loop = np.float32(0)
    for t in terms:
        loop = np.float32(loop + t)
    loop_error = abs(float(loop) - reference)
    jnp_error = abs(float(jax.jit(lambda x: jnp.sum(x))(jnp.asarray(terms))) - reference)
    assert loop_error == pytest.approx((len(terms) - 1) * U32 / 2, rel=1e-3)   # the construction loses every small term
    T = 0.5
    a = (absolute / np.sqrt(T)) * np.ones((1, 1, 2))                  # mode 0 of the absolute block, both components
    kwargs = dict(T=T, n_reads=1, n_sources=n_sources, periodic=periodic, cast_error=0.0, acc_dtype=np.float64)
    bound = float(weighted_column_roundoff(a, **kwargs).max())
    tree = absolute * (_tree_gamma(n_sources + int(periodic)) + U32)  # the log-depth charge with the product's u_32
    for name, value in (("sequential_loop_error", loop_error), ("jnp_sum_error", jnp_error), ("charged_bound", bound),
                        ("log2_depth_bound", tree)):
        record_property(name, value)
    assert tree < loop_error                                          # the construction separates the two charges
    assert loop_error <= bound
    assert jnp_error <= bound


def _tree_gamma(n_terms):
    """``gamma_32`` at the depth ``ceil(log2 n_terms)`` of a balanced tree."""
    import math
    k = math.ceil(math.log2(n_terms))
    return k * U32 / (1 - k * U32)


# --------------------------------------------------------------------------------------------- the record
def test_pack_records_every_active_weighted_column_and_a_dropped_term_is_seen(x64):
    """The pack of a weighted x64 walk states every column its walkers read, with the bound the walk computed."""
    from tests.replay.test_weighted_field import N, caller_weights, make_pack, ordinary, run_walk
    W = caller_weights(ordinary()[0].field_basis.outer_radii)
    mask = np.arange(N) % 4 == 1
    walk, env = run_walk(field_weights=W, field_mask=mask, field_partition=tuple(range(12)), accumulation_dtype="float64")
    pack = make_pack(walk, env)
    term = pack.fidelity["terms"]["field_roundoff"]
    columns = term["per_voxel"]["0"]["columns"]
    assert sorted(columns, key=int) == [str(c) for c in range(W.shape[1])]
    assert term["per_voxel"]["0"]["n_walkers"] == N
    for c, record in columns.items():
        # a column all of whose weights on this cell's sources are zero reads exactly zero: its bound is zero
        assert record["n_walkers"] == mask.sum() and 0 <= record["iso_mean"] <= record["iso_max"], c
        assert weighted_column_term(term, 0, int(c)) == record
    assert sum(record["iso_max"] > 0 for record in columns.values()) >= 3
    # a producer that dropped the column term (neither bound nor reason) leaves the certifying read refusing it
    dropped = pack.meta["fidelity"]["terms"]["field_roundoff"]["per_voxel"]["0"]
    stripped = {"per_voxel": {"0": {k: v for k, v in dropped.items() if k != "columns"}}}
    with pytest.raises(ValueError, match="field_roundoff_column_missing"):
        weighted_column_term(stripped, 0, 1)


def test_absent_column_is_recorded_with_its_reason_and_refused_by_the_reader(x64):
    weights = np.random.default_rng(3).normal(size=(3, 2))
    walk = _weighted_x64_walk(weights)
    reason = "a path that computes no column bound"
    bare = replace(walk, field_roundoff_columns=None, field_roundoff_absent=reason)
    term = field_roundoff_term(bare.field_roundoff[:, 0], np.zeros(bare.n_walkers, np.int64),
                               columns=bare.field_roundoff_columns, active=bare.field_roundoff_active,
                               absent=bare.field_roundoff_absent)
    assert term["per_voxel"]["0"]["columns"] == {"0": {"absent": reason}, "1": {"absent": reason}}
    with pytest.raises(ValueError, match=f"field_roundoff_column_missing.*absent: {reason}"):
        weighted_column_term(term, 0, 1)
    with pytest.raises(ValueError, match="field_roundoff_column_missing"):
        weighted_column_term(term, 0, 7)
    # an absent record without its reason is not a record
    meta = dict(walk_params=dict(block=dict(field_roundoff_version=1)),
                compression=dict(channels=dict(susc_field_basis={})),
                fidelity=dict(terms=dict(field_roundoff={"per_voxel": {"0": {"columns": {"0": {"absent": ""}}}}})))
    with pytest.raises(ValueError, match="field_roundoff_column_missing"):
        validate_field_roundoff(meta)


def test_absent_survives_the_walk_file_and_a_window(x64, tmp_path):
    from dmipy_sim.coefficient_walk import CoefficientWalk
    weights = np.random.default_rng(4).normal(size=(3, 2))
    walk = replace(_weighted_x64_walk(weights), field_roundoff_columns=None, field_roundoff_absent="stated")
    walk.save(tmp_path / "w.walk")
    assert CoefficientWalk.load(tmp_path / "w.walk").field_roundoff_absent == "stated"
    assert walk.window(0).field_roundoff_absent == "stated"
