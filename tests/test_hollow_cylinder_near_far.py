"""The near / far read of a periodic cell of parallel hollow cylinders (:class:`HollowCylinderField` with
``read="near_far"``): the near cylinders' closed form plus a per-cell Taylor series of the rest, against today's exact
read (``read="exact"``) and against its own derived remainder bound.

The cells are the repository's own packings: ``densify_packing`` at volume fraction 0.6 with a gap floor of 0.03 of
the mean radius, outer radii Gamma-distributed (mean 1 um, coefficient of variation 0.25, ``default_rng(0)``),
placement seed 0, 70 % of the cylinders sheathed at g-ratio 0.7, the rest plain (g-ratio 1) and carrying no field.
150, 1 000 and 10 000 cylinders are 105, 700 and 7 000 field sources.

1. Outside its outer wall one cylinder's twelve channels are, in float64 and against the closed form,
   ``(0, tP Re f, -tP Re f, -tP Im f, 0, 0, tA Re f, -tA Re f, 0, -tA Im f, 0, 0)`` with ``f = 1 / z^2``, ``z = x +
   i y`` from the axis, ``tP = -(b^2 - a^2) / 2`` and ``tA = (b^2 - a^2) / 12``: six channels zero, six the real or
   imaginary part of one analytic function times a weight (the structure of the lattice term).
2. The remainder bound holds as a bound and is not vacuous: at uniform points and on every cell corner (where the
   series is worst), in float64, ``|near_far - exact|`` is at most :meth:`HollowCylinderField.remainder_bound` per
   point and channel, and the largest bound is at most 100 times the largest observed error. The error is systematic
   (the truncated series' ``|zeta|^(order + 1)``): the corners' largest error exceeds the uniform points' and its
   log-log slope against ``|zeta|`` is reported.
3. At the working tolerance the largest bound is at most 1e-6 of the exact field's rms in its largest channel over the
   test points, and the float32 near / far read's largest deviation from the float64 exact read is at most twice the
   float32 exact read's.
4. Planted faults: the order lowered by 4 violates 3; the near set narrowed by one cell at the order chosen for two
   exceeds the tolerance.
5. Points in the lumen and the sheath of near cylinders and within one gap of a wall (either side) agree with the
   exact read within the bound.
The 10^5-point checks and the 10 000-cylinder cell (an exact read of 7 000 sources at every point) are tier 2
(``gpu``), the 150- and 1 000-cylinder cells at 10^4 points the CPU tier.

6. The rule and the record: below 512 cylinders and without a cell the exact read; a forced ``near_far`` without a
   cell refused by name; ``summation`` and the new keys recorded, a record rebuilt as it was written, the other read
   refused by name, a record whose stated bound the rebuild does not reproduce refused; the exact read's
   ``device_arrays`` refused for a near / far field. A walk reads the near / far field and records it.
"""
import functools
import logging
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dmipy_sim.fields.hollow_cylinder as hollow_cylinder
from dmipy_sim.fields.hollow_cylinder import (HollowCylinderField, NEAR_FAR_MIN_CYLINDERS, NEAR_FAR_TOLERANCE,
                                              NEAR_FAR_WIDTH, clear_near_far_cache)
from dmipy_sim.geometry.densify import densify_packing
from tests.test_seed_keys import _with_x64

R_MEAN = 1e-6
CHUNK = 128
logger = logging.getLogger("dmipy_sim.fields.hollow_cylinder")


@functools.lru_cache(maxsize=None)
def _packing(n):
    """``(outer, g, centres, L)`` of the ``n``-cylinder cell (module docstring)."""
    rng = np.random.default_rng(0)
    outer = rng.gamma(16.0, R_MEAN / 16.0, n)
    (centres, L), = densify_packing(outer, (0.6,), 2, seed=0, min_gap=0.03 * R_MEAN)
    g = np.full(n, 0.7)
    g[rng.permutation(n)[:int(round(0.3 * n))]] = 1.0
    return outer, g, centres, L


def _sources(n):
    outer, g, centres, L = _packing(n)
    sh = g < 1.0
    return centres[sh], (outer * g)[sh], outer[sh], L


@functools.lru_cache(maxsize=None)
def _field(n, read, order=None, near_cells=None):
    c, a, b, L = _sources(n)
    return HollowCylinderField(c, a, b, L=L, read=read, order=order, near_cells=near_cells)


def _read(field, P, dtype):
    """The field's read at ``P`` ``(n, 3)`` in ``dtype``, in chunks of :data:`CHUNK` points (the exact read at 7 000
    sources holds ``CHUNK x N`` closed forms at once)."""
    arrays, read, _ = field.device_read(dtype)
    f = jax.jit(jax.vmap(lambda r: read(arrays, r)))
    P = np.asarray(P, dtype)
    return np.concatenate([np.asarray(f(jnp.asarray(P[i:i + CHUNK])), np.float64) for i in range(0, len(P), CHUNK)])


def _corners(field):
    nf = field.near_far()
    G, cs, L = nf["cells_per_side"], nf["cell_size"], field.L
    x = -0.5 * L + np.arange(G) * cs
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)


def _uniform(L, n, seed=1):
    P = np.random.default_rng(seed).uniform(-0.5 * L, 0.5 * L, (n, 2))
    return np.concatenate([P, np.zeros((n, 1))], 1)


def _zeta(field, P):
    nf = field.near_far()
    G, cs, L = nf["cells_per_side"], nf["cell_size"], field.L
    p = np.mod(P[:, :2] + 0.5 * L, L)
    ij = np.clip(np.floor(p / cs).astype(np.int64), 0, G - 1)
    return np.hypot(*(p - (ij + 0.5) * cs).T)


# ---------------------------------------------------------------------------------------------------------- 1

def test_each_channel_outside_the_wall_is_the_stated_function_of_z(x64):
    """Claim 1, in float64, against the closed form (``dmipy_analytic.jax.fields.hollow_cylinder_basis``) at 20 000
    points from just outside the outer wall to 50 outer radii, every direction."""
    from dmipy_analytic.jax.fields import hollow_cylinder_basis
    rng = np.random.default_rng(0)
    a, b, n = 0.7e-6, 1e-6, 20_000
    rho = b * np.exp(rng.uniform(0.0, np.log(50.0), n))
    th = rng.uniform(0.0, 2.0 * np.pi, n)
    x, y = rho * np.cos(th), rho * np.sin(th)
    P = np.stack([x, y, np.zeros(n)], 1)
    F = np.asarray(hollow_cylinder_basis(jnp.asarray(P), jnp.asarray(np.tile([0.0, 0.0, 1.0], (n, 1))), a, b))
    f = 1.0 / (x + 1j * y) ** 2
    tP, tA, z = -(b * b - a * a) / 2.0, (b * b - a * a) / 12.0, np.zeros(n)
    E = np.stack([z, tP * f.real, -tP * f.real, -tP * f.imag, z, z, tA * f.real, -tA * f.real, z, -tA * f.imag, z, z], 1)
    zero = [0, 4, 5, 8, 10, 11]
    assert np.all(F[:, zero] == 0.0)
    scale = np.abs(E).max(0)
    rel = np.abs(F - E).max(0)[[1, 2, 3, 6, 7, 9]] / scale[[1, 2, 3, 6, 7, 9]]
    assert np.all(rel < 64 * 2.0 ** -53), rel


# ---------------------------------------------------------------------------------------------------------- 2, 3

def _bound_check(n, n_points):
    f, e = _field(n, "near_far"), _field(n, "exact")
    nf = f.near_far()
    U, C = _uniform(f.L, n_points), _corners(f)
    P = np.concatenate([U, C])
    err = np.abs(_read(f, P, jnp.float64) - _read(e, P, jnp.float64))
    bound = f.remainder_bound(P)
    over = err > bound
    assert not over.any(), f"{int(over.sum())} (point, channel) pairs above the bound; worst {(err / np.where(bound > 0, bound, 1))[over].max():.3g}"
    ratio = bound.max() / err.max()
    assert ratio <= 100.0, ratio
    # systematic: the corners hold the largest error, and it grows as a power of |zeta|
    eu, ec = err[:len(U)].max(), err[len(U):].max()
    z = _zeta(f, U)
    eU = err[:len(U)].max(1)
    sel = eU > 0
    slope = np.polyfit(np.log(z[sel]), np.log(eU[sel]), 1)[0]
    print(f"\n{n} cylinders ({f.centers.shape[0]} sources), {n_points} uniform + {len(C)} corners: order {nf['order']}, "
          f"near width {nf['near_cells']} cells, {nf['cells_per_side']} cells per side, list {nf['list_length']}; "
          f"largest error uniform {eu:.3e} corners {ec:.3e}; largest bound {bound.max():.3e} = {ratio:.2f} x the largest "
          f"error; log-log slope of the error against |zeta| {slope:.2f}")
    assert ec >= eu
    return f, e, P, err


@pytest.mark.parametrize("n", [150, 1000])
def test_the_bound_holds_and_is_not_vacuous(n, x64):
    _bound_check(n, 10_000)


@pytest.mark.gpu
@pytest.mark.parametrize("n", [150, 1000, 10_000])
def test_the_bound_holds_at_1e5_points(n, x64):
    _bound_check(n, 100_000)


def _tolerance_check(n, n_points):
    f, e = _field(n, "near_far"), _field(n, "exact")
    P = np.concatenate([_uniform(f.L, n_points, seed=2), _corners(f)])
    ex64 = _read(e, P, jnp.float64)
    rms = np.sqrt(np.mean(ex64 ** 2, axis=0)).max()
    bmax = f.remainder_bound(P).max()
    d_new = np.abs(_read(f, P, jnp.float32) - ex64).max()
    d_old = np.abs(_read(e, P, jnp.float32) - ex64).max()
    print(f"\n{n} cylinders: largest bound {bmax:.3e} = {bmax / rms:.3e} of the rms {rms:.4e}; float32 against the "
          f"float64 exact read: near / far {d_new:.3e}, exact {d_old:.3e} (ratio {d_new / d_old:.3f})")
    assert bmax <= NEAR_FAR_TOLERANCE * rms
    assert d_new <= 2.0 * d_old
    return f, rms


@pytest.mark.parametrize("n", [150, 1000])
def test_the_working_tolerance_and_float32(n, x64):
    _tolerance_check(n, 10_000)


@pytest.mark.gpu
def test_the_working_tolerance_and_float32_at_10000(x64):
    _tolerance_check(10_000, 100_000)


# ---------------------------------------------------------------------------------------------------------- 4

@pytest.mark.parametrize("n", [150, 1000])
def test_planted_faults_fail(n, x64):
    """The order lowered by 4 and the near set narrowed by one cell (order held): both the largest bound and the
    largest observed error exceed the working tolerance."""
    good = _field(n, "near_far")
    nf = good.near_far()
    assert nf["near_cells"] == NEAR_FAR_WIDTH and nf["order"] >= 4
    e = _field(n, "exact")
    P = np.concatenate([_uniform(good.L, 10_000, seed=3), _corners(good)])
    ex64 = _read(e, P, jnp.float64)
    tol = NEAR_FAR_TOLERANCE * np.sqrt(np.mean(ex64 ** 2, axis=0)).max()
    for fault in (dict(order=nf["order"] - 4, near_cells=NEAR_FAR_WIDTH),
                  dict(order=nf["order"], near_cells=NEAR_FAR_WIDTH - 1)):
        bad = _field(n, "near_far", **fault)
        observed = np.abs(_read(bad, P, jnp.float64) - ex64).max()
        print(f"\n{n} cylinders, {fault}: largest bound {bad.near_far()['bound_max']:.3e}, observed {observed:.3e}, "
              f"tolerance {tol:.3e}")
        assert bad.near_far()["bound_max"] > tol
        assert observed > tol
        assert np.all(np.abs(_read(bad, P, jnp.float64) - ex64) <= bad.remainder_bound(P))


# ---------------------------------------------------------------------------------------------------------- 5

@pytest.mark.parametrize("n", [150, 1000])
def test_interior_and_wall_points_agree_within_the_bound(n, x64):
    """In the lumen, in the sheath and within one gap (0.03 of the mean radius) of either wall, both sides, of 50
    cylinders: the near cylinder's closed form carries the interior terms, so the six local channels agree to
    rounding and the rest within the bound."""
    f, e = _field(n, "near_far"), _field(n, "exact")
    rng = np.random.default_rng(4)
    k = rng.choice(f.centers.shape[0], 50, replace=False)
    c, a, b = f.centers[k], f.inner_radii[k], f.outer_radii[k]
    gap = 0.03 * R_MEAN
    radii = [rng.uniform(0, 1, (50, 20)) * a[:, None],                               # lumen
             a[:, None] + rng.uniform(0, 1, (50, 20)) * (b - a)[:, None],          # sheath
             a[:, None] + rng.uniform(-1, 1, (50, 20)) * gap,                      # within a gap of the inner wall
             b[:, None] + rng.uniform(-1, 1, (50, 20)) * gap]                      # within a gap of the outer wall
    th = rng.uniform(0, 2 * np.pi, (50, 20))
    P = np.concatenate([np.stack([c[:, 0:1] + r * np.cos(th), c[:, 1:2] + r * np.sin(th)], -1).reshape(-1, 2)
                        for r in radii])
    P = np.concatenate([P, np.zeros((len(P), 1))], 1)
    A, B = _read(f, P, jnp.float64), _read(e, P, jnp.float64)
    local = [0, 4, 5, 8, 10, 11]
    assert np.abs(A - B)[:, local].max() <= 1e-12 * np.abs(B).max()
    assert np.all(np.abs(A - B) <= f.remainder_bound(P))


# ---------------------------------------------------------------------------------------------------------- 6

def test_the_rule_and_the_refusals():
    c, a, b, L = _sources(150)
    assert HollowCylinderField(c, a, b, L=L).read == "exact"                       # 105 sources, below the rule
    assert HollowCylinderField(c, a, b).read == "exact"
    big = _sources(1000)
    assert big[0].shape[0] >= NEAR_FAR_MIN_CYLINDERS
    assert HollowCylinderField(*big[:3], L=big[3]).read == "near_far"
    assert HollowCylinderField(*big[:3], L=big[3]).summation == "lattice_near_far"
    with pytest.raises(ValueError, match="no cell"):
        HollowCylinderField(c, a, b, read="near_far")
    with pytest.raises(ValueError, match="read is None"):
        HollowCylinderField(c, a, b, L=L, read="fast")
    with pytest.raises(ValueError, match="exact read takes"):
        HollowCylinderField(c, a, b, L=L, read="exact", order=3)
    with pytest.raises(ValueError, match="device_arrays is the exact read"):
        _field(150, "near_far").device_arrays()


def test_the_record_round_trips_and_refuses_the_other_read():
    f = _field(150, "near_far")
    m = f.meta
    nf = f.near_far()
    assert m["summation"] == "lattice_near_far"
    assert (m["series_order"], m["near_cells"], m["series_cells_per_side"], m["series_list_length"]) == (
        nf["order"], nf["near_cells"], nf["cells_per_side"], nf["list_length"])
    assert m["series_tolerance"] == NEAR_FAR_TOLERANCE and m["series_bound_max"] == nf["bound_max"]
    assert m["series_table_bytes"] == nf["near"].size * 4 + nf["coefficients"].size * 8
    back = HollowCylinderField.from_meta(m)
    assert back.read == "near_far" and back.meta == m
    with pytest.raises(ValueError, match="written with the 'near_far' read"):
        HollowCylinderField.from_meta(m, read="exact")
    me = _field(150, "exact").meta
    assert me["summation"] == "lattice" and "series_order" not in me
    with pytest.raises(ValueError, match="written with the 'exact' read"):
        HollowCylinderField.from_meta(me, read="near_far")
    assert HollowCylinderField.from_meta(me).read == "exact"
    with pytest.raises(ValueError, match="this revision builds"):
        HollowCylinderField.from_meta(dict(m, series_bound_max=0.5 * m["series_bound_max"]))
    with pytest.raises(ValueError, match="states summation"):
        HollowCylinderField.from_meta(dict(m, summation="lattice_window"))


def _walk_geometry_150(*, exchanging=False):
    from dmipy_sim.compartments import Compartments, Pool
    from dmipy_sim.geometry import PackedMyelinatedCylinders
    outer, g, centres, L = _packing(150)
    D = 2e-9
    compartments = Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D))
    transport = (dict(kappa_outer=np.where(g == 1, 4e-5, 0), split_lumens=True,
                      seed_pools=("extra", "intra_exchanging")) if exchanging else {})
    return PackedMyelinatedCylinders(outer * g, g, centres, L, N_max=150,
                                     compartments=compartments, **transport), D


def _short_field_walk(geo, D):
    from dmipy_sim.engine.core import _walk_geometry
    f = HollowCylinderField.of(geo, read="near_far")
    assert f.read == "near_far"
    return _walk_geometry(16, D, geo, 0.001, seed=0, K=4, window_T=0.001, field_basis=f, K_c3=2,
                          field_read_interval=5e-4, raw_subset=16, require_gpu=False)


def test_a_walk_reads_the_near_far_field_and_records_it(x64):
    """A short walk of the 150-cylinder cell with the near / far field forced: the walk runs, its field record states
    the read, and its float32 reads of the walk's own positions agree with the exact read within the bound plus the
    float32 deviation the exact read itself has there."""
    geo, D = _walk_geometry_150()
    w = _short_field_walk(geo, D)
    f = w.field_basis
    assert w.field_basis.meta["summation"] == "lattice_near_far"
    P = np.asarray(w.raw_positions, np.float64).reshape(-1, 3)
    e = HollowCylinderField.of(geo, read="exact")
    ex = _read(e, P, jnp.float64)
    d_new = np.abs(_read(f, P, jnp.float32) - ex)
    d_old = np.abs(_read(e, P, jnp.float32) - ex)
    assert np.all(d_new <= f.remainder_bound(P) + 2.0 * d_old.max())


@pytest.fixture(scope="module")
def fixed_near_far_reference():
    """Verify the frozen source and load its fixed-column table builder."""
    path = Path(__file__).with_name("reference") / "fixed_near_far_main.py"
    expected_sha, filename = path.with_suffix(".sha256").read_text(encoding="ascii").split()
    assert filename == path.name
    assert sha256(path.read_bytes()).hexdigest() == expected_sha

    from tests.reference.fixed_near_far_main import HollowCylinderField as MainHollowCylinderField

    return MainHollowCylinderField


@pytest.mark.parametrize("n", [150, 1000])
def test_fixed_near_far_tables_match_main(n, x64, fixed_near_far_reference):
    """Keep the original uploads and check that the outward bounds cover the historical estimates."""
    from dmipy_sim.fields.salted import g_channel_layout

    centers, inner, outer, L = _sources(n)
    field = HollowCylinderField(centers, inner, outer, L=L, read="near_far")
    main_field = fixed_near_far_reference(centers, inner, outer, L=L, read="near_far")
    weights, _, sketch = g_channel_layout(outer, [2**63], groups="quartile")
    tables = field.weighted_near_far(weights, sketch=sketch["columns"])
    main_tables = main_field.weighted_near_far(weights, sketch=sketch["columns"])

    actual = tables["coefficients"].astype(np.complex64)
    expected = main_tables["coefficients"].astype(np.complex64)
    matches = {
        "coefficients": np.array_equal(actual.view(np.uint32), expected.view(np.uint32)),
        "bound": (tables["bound"].shape == main_tables["bound"].shape
                  and tables["bound"].dtype == main_tables["bound"].dtype
                  and np.all(tables["bound"] >= main_tables["bound"])),
    }
    assert matches == {"coefficients": True, "bound": True}


@pytest.mark.parametrize("n", [150, 1000])
def test_hybrid_fixed_columns_meet_the_cell_bounds(n, x64):
    from dmipy_sim.fields.salted import g_channel_layout
    from dmipy_sim.fields.weighted import hybrid_device_read, weighted_device_read

    f, exact = _field(n, "near_far"), _field(n, "exact")
    nf = f.near_far()
    b = f.outer_radii
    weights, _, sketch = g_channel_layout(b, [2**63], groups="quartile")
    tables = f.weighted_near_far(weights, sketch=sketch["columns"])
    columns = tables["columns"]
    assert columns == tuple(c for c in range(weights.shape[1]) if c not in sketch["columns"])
    assert len(columns) == 5 and columns[0] == 0
    x = 2 * (b - b.min()) / (b.max() - b.min()) - 1
    np.testing.assert_array_equal(weights[:, 0], x)
    maximum = np.abs(weights[:, columns]).max(axis=0)
    assert np.all(maximum <= 1)

    corners = _corners(f)
    cs, rho, order = nf["cell_size"], nf["half_diagonal"], nf["order"]
    centers = corners[:, :2] + cs / 2
    delta = (centers[:, None, :] - f.centers + f.L / 2) % f.L - f.L / 2
    d = np.linalg.norm(delta, axis=-1)
    rows, slots = np.nonzero(nf["near"] >= 0)
    d[rows, nf["near"][rows, slots]] = np.inf
    image = hollow_cylinder.image_tail_bound(rho, f.L, order)
    source_bounds = (hollow_cylinder.series_tail(rho / d, order) / d**2 + image) * (b**2 - f.inner_radii**2)
    wanted = source_bounds @ np.abs(weights[:, columns])
    stated = tables["bound"]
    # The independent expression adds the image term source by source, with an alternate distance formula.
    rtol = 64 * (order + 3) * np.finfo(np.float64).eps
    np.testing.assert_allclose(stated, wanted, rtol=rtol, atol=0)
    assert np.all(stated <= nf["bound"][:, None] * maximum)
    assert np.all(stated <= nf["bound"][:, None])
    coefficients = tables["coefficients"]
    assert coefficients.shape == (len(corners), len(columns), order + 1)
    assert coefficients.dtype == np.complex128 and coefficients.flags.c_contiguous
    assert stated.shape == (len(corners), len(columns)) and stated.dtype == np.float64

    # Approach the lower corner from within each cell so one point exercises each cell's own series.
    eps = np.finfo(np.float64).eps
    corners[:, :2] += 8 * eps * f.L
    np.testing.assert_allclose(_zeta(f, corners), rho, rtol=32 * eps * nf["cells_per_side"], atol=0)
    outer, g, centers, _ = _packing(n)
    gap = 0.03 * R_MEAN  # the packing's gap floor
    step = gap / 4       # probe step, shorter than the gap so the wall probes are extra-axonal
    plain = centers[g == 1] + np.stack((outer[g == 1] / 2, np.zeros(np.count_nonzero(g == 1))), axis=1)
    walls = centers[g < 1] + np.stack((outer[g < 1] + step / 2, np.zeros(np.count_nonzero(g < 1))), axis=1)
    groups = {
        "uniform": _uniform(f.L, 2048), "cell corners": corners,
        "plain lumens": np.column_stack((plain, np.zeros(len(plain)))),
        "outside sheaths": np.column_stack((walls, np.zeros(len(walls)))),
    }

    hybrid_arrays, hybrid, _ = hybrid_device_read(f, weights, tables, columns, False, dtype=np.float64)
    exact_arrays, exact_read, _ = weighted_device_read(exact, weights[:, columns], None, dtype=np.float64)
    evaluate = jax.jit(jax.vmap(lambda r: (
        hybrid(hybrid_arrays, r, True, None), exact_read(exact_arrays, r, True, None))))
    bounds = np.column_stack((nf["bound"], stated))
    for label, points in groups.items():
        parts = [evaluate(points[i:i + CHUNK]) for i in range(0, len(points), CHUNK)]
        ordinary = np.concatenate([np.asarray(h[0]) for h, _ in parts])
        weighted = np.concatenate([np.asarray(h[1]) for h, _ in parts])[:, 2 * weights.shape[1]:]
        weighted = weighted.reshape(-1, weights.shape[1], 12)[:, columns, :]
        expected = np.concatenate([np.asarray(e) for _, e in parts])[:, 2 * len(columns):].reshape(-1, len(columns), 12)
        expected = np.concatenate((_read(exact, points, jnp.float64)[:, None], expected), axis=1)
        observed = np.concatenate((ordinary[:, None], weighted), axis=1)
        np.testing.assert_array_equal(ordinary, _read(f, points, jnp.float64))
        ij = np.floor(((points[:, :2] + f.L / 2) % f.L) / cs).astype(int)
        bound = bounds[ij[:, 0] * nf["cells_per_side"] + ij[:, 1]]
        error = np.abs(observed - expected)
        isotropic, anisotropic = [1, 2, 3], [6, 7, 9]
        iso_ratio = (error[..., isotropic].max(axis=-1) / (bound / 2)).max(axis=0)
        aniso_ratio = (error[..., anisotropic].max(axis=-1) / (bound / 12)).max(axis=0)
        logger.info("%d cylinders, %s (%d points), max error/bound in ordinary, P1..P5 order: iso %s aniso %s",
                    n, label, len(points), iso_ratio, aniso_ratio)
        assert np.all(iso_ratio <= 1) and np.all(aniso_ratio <= 1)
        local = [0, 4, 5, 8, 10, 11]
        np.testing.assert_allclose(observed[..., local], expected[..., local], atol=64 * np.finfo(float).eps, rtol=0)


def test_hybrid_sketch_is_bitwise_exact_in_walk():
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.salted import g_channel_layout
    from dmipy_sim.replay.compression import certificate_settings
    from tests._envelope import walk_envelope
    from tests.replay.test_weighted_field import assert_same_bits

    geometry, D = _walk_geometry_150(exchanging=True)
    near = HollowCylinderField.of(geometry, read="near_far")
    exact = HollowCylinderField.of(geometry, read="exact")
    weights, selections, sketch = g_channel_layout(near.outer_radii, [2**63], groups="quartile")
    n = 16
    block = 1e-6
    envelope = walk_envelope(of=geometry.spec)
    settings = dict(K=3, K_c3=4, field_read_interval=block, window_T=4 * block, seed=3,
                    events_capacity=24, raw_subset=n, require_gpu=False, envelope=certificate_settings(envelope))
    weighted = dict(field_weights=weights, field_selections=selections, field_sketch=sketch,
                    start_voxel=np.zeros(n, np.int32))

    def run(field, **options):
        return _walk_geometry(n, D, geometry, 8 * block, block, field_basis=field, **settings, **options)

    hybrid_walk = run(near, **weighted)
    exact_walk = run(exact, **weighted)
    ordinary_walk = run(near)
    hs, es = hybrid_walk.weighted_groups[1], exact_walk.weighted_groups[1]
    assert 0 < len(hs["rows"]) < n
    for name in ("rows", "indices", "keys"):
        assert_same_bits(hs[name], es[name], name)
    slots = [hs["columns"].index(c) for c in sketch["columns"]]
    assert_same_bits(hs["coeffs"][:, :, slots], es["coeffs"][:, :, slots], "salted sketch")
    assert_same_bits(hs["reference"][:, :, slots], es["reference"][:, :, slots], "salted sketch reference")
    assert_same_bits(hybrid_walk.field_coeffs, ordinary_walk.field_coeffs, "ordinary near/far")
    assert_same_bits(hybrid_walk.raw_positions, exact_walk.raw_positions, "walker paths")


@pytest.mark.parametrize(("read", "offset_unit_series"), [
    pytest.param("near_far", False, id="near_far"),
    pytest.param("exact", False, id="exact"),
    pytest.param("near_far", True, id="near_far-offset-unit-series"),
])
def test_only_unit_fixed_column_uses_ordinary_projection(read, offset_unit_series, monkeypatch):
    """The stored fixed-column modes preserve the ordinary bits for unit weights and retain radius weighting for P1."""
    from dmipy_sim.compartments import Compartments, Pool
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.weighted import FLOAT_RTOL
    from dmipy_sim.geometry import PackedMyelinatedCylinders
    from tests.replay.test_weighted_field import assert_same_bits

    D = 2e-9
    outer = 1e-6 * np.array([0.8, 1.0, 1.2])
    centers = 1e-6 * np.array([[-6.0, 0.0], [0.0, 0.0], [6.0, 0.0]])
    compartments = Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D))
    geometry = PackedMyelinatedCylinders(0.7 * outer, 0.7, centers, 24e-6, N_max=len(outer),
                                         compartments=compartments, seed_pools=("extra",))
    field = HollowCylinderField.of(geometry, read=read)
    radii = field.outer_radii
    # P1 is the outer radius mapped to [-1, 1] in field-source order.
    p1 = 2 * (radii - radii.min()) / np.ptp(radii) - 1
    weights = np.column_stack((np.ones_like(p1), p1))

    if offset_unit_series:
        build_tables = field.weighted_near_far

        def offset_tables(weights, *, sketch=()):
            tables = build_tables(weights, sketch=sketch)
            coefficients = tables["coefficients"].copy()
            # Offset the unit column's constant term so its own projection has different bits.
            coefficients[:, tables["columns"].index(0), 0] += 0.125
            return dict(tables, coefficients=coefficients)

        monkeypatch.setattr(field, "weighted_near_far", offset_tables)

    # Start just outside the smallest sheath, whose contribution is weighted by -1 in P1.
    smallest = radii.argmin()
    xy = field.centers[smallest] + (1.15 * radii[smallest] / np.sqrt(2.0))
    block = 1e-6
    walk = _walk_geometry(1, D, geometry, 4 * block, block, r0=[[xy[0], xy[1], 0.0]], seed=3,
                          K=3, K_c3=4, field_read_interval=block, window_T=4 * block,
                          field_basis=field, field_weights=weights,
                          field_selections=[dict(columns=[0, 1], selector="all")], require_gpu=False)

    total = walk.field_coeffs
    ordinary = np.stack((-2 * total[..., 1], 2 * total[..., 3]), axis=-2)
    unit, weighted_p1 = np.moveaxis(walk.weighted_field_coeffs, 2, 0)
    assert_same_bits(unit, ordinary, "all-ones fixed column")

    # Use the field-mode comparison's peak-relative tolerance for this walker and window.
    peak = max(np.abs(weighted_p1).max(), np.abs(ordinary).max())
    gap = np.abs(weighted_p1 - ordinary).max()
    assert gap > FLOAT_RTOL * peak, f"P1 fixed column matches the ordinary projection ({gap=}, {peak=})"


# ---------------------------------------------------------------------------------------------------------- Cache

@pytest.fixture
def empty_near_far_cache():
    clear_near_far_cache()
    yield
    clear_near_far_cache()


@pytest.fixture
def build_counts(empty_near_far_cache, monkeypatch):
    counts = dict(build=0, rms=0)

    def count(name, function):
        @functools.wraps(function)
        def counted(*args, **kwargs):
            counts[name] += 1
            return function(*args, **kwargs)

        return counted

    monkeypatch.setattr(hollow_cylinder, "_build_near_far", count("build", hollow_cylinder._build_near_far))
    monkeypatch.setattr(hollow_cylinder, "_exact_rms", count("rms", hollow_cylinder._exact_rms))
    return counts


def _new_near_far_field(n=150, **options):
    c, a, b, L = _sources(n)
    return HollowCylinderField(c, a, b, **(dict(L=L, read="near_far") | options))


def _assert_same_bits(reference_tables, *comparisons):
    hashes = []
    for tables in (reference_tables, *comparisons):
        assert tables.keys() == reference_tables.keys()
        digest = sha256()
        for name, value in sorted(tables.items()):
            reference = reference_tables[name]
            if isinstance(reference, np.ndarray):
                assert isinstance(value, np.ndarray), name
                assert (value.dtype, value.shape) == (reference.dtype, reference.shape), name
                payload = value.tobytes()
                assert payload == reference.tobytes(), name
                digest.update(repr((name, value.dtype.str, value.shape, len(payload))).encode("ascii"))
                digest.update(payload)
            else:
                assert type(value) is type(reference) and value == reference, name
                digest.update(repr((name, value)).encode("ascii"))
        hashes.append(digest.hexdigest())
    assert all(digest == hashes[0] for digest in hashes)
    logger.info("Matching SHA-256: %s", hashes[0])


def _write_independent_tables(path):
    path = Path(path)
    centers, inner, outer, L = pickle.loads(path.read_bytes())
    with jax.default_device(jax.devices("cpu")[1]):
        field = HollowCylinderField(centers, inner, outer, L=L, read="near_far")
        tables = field._near_far_uncached()
    path.write_bytes(pickle.dumps(tables))


def _assert_cached_table_bits(cold, warm, bypassed):
    for name, value in bypassed.items():
        if isinstance(value, np.ndarray):
            assert np.shares_memory(cold[name], warm[name]), name
            assert not np.shares_memory(cold[name], value), name
    _assert_same_bits(cold, warm, bypassed)


def test_cached_tables_match_across_precision_and_default_device(empty_near_far_cache, tmp_path, monkeypatch):
    assert not jax.config.x64_enabled  # The suite's regular mode.
    cold = _new_near_far_field(1000).near_far()
    warm = _new_near_far_field(1000).near_far()
    exchange = tmp_path / "geometry-and-tables.pkl"
    exchange.write_bytes(pickle.dumps(_sources(1000)))
    flags = os.environ.get("XLA_FLAGS", "")
    monkeypatch.setenv("XLA_FLAGS", f"{flags} --xla_force_host_platform_device_count=2")
    _with_x64(
        "import tests.conftest; "
        "from tests.test_hollow_cylinder_near_far import _write_independent_tables; "
        f"_write_independent_tables({str(exchange)!r})"
    )
    _assert_cached_table_bits(cold, warm, pickle.loads(exchange.read_bytes()))


def test_cached_tables_preserve_walk_bits(x64, build_counts, monkeypatch):
    geo, D = _walk_geometry_150()
    HollowCylinderField.of(geo, read="near_far").near_far()
    warm = _short_field_walk(geo, D)
    assert build_counts == dict(build=1, rms=1)
    monkeypatch.setattr(HollowCylinderField, "near_far", HollowCylinderField._near_far_uncached)
    bypassed = _short_field_walk(geo, D)
    # the bypassed walk consults the tables twice -- the walk's device read (cpu_walk_read) and the field-roundoff
    # model's read bound (_cylinder_read_roundoff) -- so it builds twice; with the real cache the warm walk above
    # built nothing (build stayed 1), so the second consultation is a cache hit, not a rebuild
    assert build_counts == dict(build=3, rms=3)
    names = ("field_coeffs", "position_coeffs", "qv_field", "qv_field_increments", "raw_field", "raw_positions")
    rows = []
    for walk in (warm, bypassed):
        record = {}
        for name in names:
            value = getattr(walk, name)
            assert value is not None, name
            record[name] = np.asarray(value)
        rows.append(record)
    _assert_same_bits(*rows)


def test_matching_keys_reuse_tables_and_a_changed_key_rebuilds(build_counts):
    cold = _new_near_far_field().near_far()
    assert build_counts == dict(build=1, rms=1)
    new = _new_near_far_field()
    warm = new.near_far()
    start = perf_counter()
    arrays, _, _ = new.device_read()
    jax.block_until_ready(arrays)
    seconds = perf_counter() - start
    logger.info("Warm device_read: %.6f s, cumulative counts %s", seconds, build_counts)
    assert build_counts == dict(build=1, rms=1)
    assert seconds < 0.5
    changed_tolerance = float(np.nextafter(NEAR_FAR_TOLERANCE, np.inf))
    _new_near_far_field(tolerance=changed_tolerance).near_far()
    assert build_counts == dict(build=2, rms=2)
    _new_near_far_field(tolerance=changed_tolerance).near_far()
    assert build_counts == dict(build=2, rms=2)
    bypassed = _new_near_far_field()._near_far_uncached()
    assert build_counts == dict(build=3, rms=3)
    _assert_cached_table_bits(cold, warm, bypassed)


def test_fingerprint_includes_normalized_array_dtypes(monkeypatch):
    inputs = (np.zeros((1, 2), np.float32), np.array([1e-6], np.float32), np.array([2e-6], np.float32))
    field = HollowCylinderField(*inputs, L=10e-6)
    reference = HollowCylinderField(*(a.astype(np.float64) for a in inputs), L=10e-6)
    key = hollow_cylinder._near_far_key(reference)
    assert hollow_cylinder._near_far_key(field) == key

    for name in ("centers", "inner_radii", "outer_radii"):
        array = getattr(field, name)
        assert array.dtype == np.float64
        retyped = array.view(np.uint64)
        assert retyped.shape == array.shape and retyped.tobytes() == array.tobytes()
        with monkeypatch.context() as patch:
            patch.setattr(field, name, retyped)
            assert hollow_cylinder._near_far_key(field) != key, name


@pytest.mark.parametrize("component", [
    "centers", "inner_radii", "outer_radii", "L", "tolerance", "order", "near_cells",
    "NEAR_FAR_MAX_ORDER", "NEAR_FAR_WIDTH", "NEAR_FAR_MAX_WIDTH", "NEAR_FAR_EXPLICIT_RADIUS",
    "NEAR_FAR_SAMPLE_RADIUS", "NEAR_FAR_SAMPLES", "NEAR_FAR_BOUND_RINGS", "NEAR_FAR_RMS_POINTS",
    "LATTICE_ROWS", "SERIES", "SERIES_SWITCH",
])
def test_each_table_input_changes_the_key(component, monkeypatch):
    original = _new_near_far_field()
    changed = _new_near_far_field()
    key = hollow_cylinder._near_far_key(original)
    assert hollow_cylinder._near_far_key(changed) == key
    if component in ("centers", "inner_radii", "outer_radii"):
        value = getattr(changed, component).reshape(-1)
        value[0] = np.nextafter(value[0], np.inf)
    elif component in ("L", "tolerance"):
        value = float(np.nextafter(getattr(changed, component), np.inf))
        changed = _new_near_far_field(**{component: value})
    elif component in ("order", "near_cells"):
        changed = _new_near_far_field(**{component: 10 if component == "order" else 2})
    else:
        value = getattr(hollow_cylinder, component)
        # Constants bound as function defaults still belong to the lookup fingerprint.
        if component == "SERIES":
            value = (value[0] * 1.001, *value[1:])
        elif component == "SERIES_SWITCH":
            monkeypatch.setitem(value, "float64", value["float64"] * 0.999)
        elif component == "NEAR_FAR_WIDTH":
            value -= 1
        elif isinstance(value, float):
            value = float(np.nextafter(value, -np.inf))
        else:
            value += 1
        monkeypatch.setattr(hollow_cylinder, component, value)
    assert hollow_cylinder._near_far_key(changed) != key


def test_returned_tables_protect_the_cached_entry(empty_near_far_cache):
    field = _new_near_far_field()
    tables = field.near_far()
    widths = deepcopy(tables["widths"])
    keys = set(tables)
    coefficient_shape = tables["coefficients"].shape
    for value in tables.values():
        if isinstance(value, np.ndarray):
            with pytest.raises(ValueError, match="read-only"):
                value.flat[0] = 0
            with pytest.raises(ValueError, match="WRITEABLE"):
                value.setflags(write=True)
    tables["coefficients"].shape = (-1,)
    tables["widths"][0]["bound_max"][0] = -1
    tables["widths"].clear()
    tables.clear()
    warm = field.near_far()
    assert warm["widths"] == widths
    assert warm.keys() == keys
    assert warm["coefficients"].shape == coefficient_shape


def test_the_fifth_key_evicts_the_least_recently_used(empty_near_far_cache, monkeypatch):
    builds = []

    def build(field):
        builds.append(field.tolerance)
        return {"tolerance": field.tolerance}

    monkeypatch.setattr(hollow_cylinder, "_build_near_far", build)
    fields = [_new_near_far_field(tolerance=NEAR_FAR_TOLERANCE * (1 + i / 10)) for i in range(5)]
    for field in fields[:4]:
        assert field.near_far()["tolerance"] == field.tolerance
    assert builds == [field.tolerance for field in fields[:4]]
    fields[0].near_far()
    fields[4].near_far()
    for i in (0, 2, 3, 4):
        fields[i].near_far()
    assert builds == [field.tolerance for field in fields]
    fields[1].near_far()
    assert builds == [field.tolerance for field in fields] + [fields[1].tolerance]


def test_concurrent_fields_share_one_cold_build(build_counts):
    ready = Barrier(8)

    def lookup(_):
        field = _new_near_far_field()
        ready.wait()
        return field.near_far()

    _packing(150)
    with ThreadPoolExecutor(max_workers=8) as pool:
        tables = list(pool.map(lookup, range(8)))
    assert build_counts == dict(build=1, rms=1)
    assert all(np.shares_memory(table["coefficients"], tables[0]["coefficients"]) for table in tables)
    logger.info("Eight concurrent lookups: cumulative counts %s", build_counts)
