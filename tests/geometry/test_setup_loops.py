"""The setup-time loops are vectorised and give the same answer as the loops they replace.

Packings, minimum gaps and grid tables are constructed once per geometry but used to cost
seconds to a minute in Python loops. Each vectorised routine is checked here against the plain
loop written out, on small inputs where the loop is cheap: same centres for a seed (the draw
order is unchanged, so old seeds still reproduce), the same gap, the same cell table.
"""
import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.geometry._grid import bucket_by_bbox, bucket_occupied_by_bbox, bucket_periodic_plane
from dmipy_sim.geometry.packing import periodic_min_gap


def _rsa_reference(radii, L, dim, seed, max_attempts=100_000):
    """The packer as it was: one candidate per trial, a Python loop over the placed objects."""
    rng = np.random.default_rng(int(seed))
    order = np.argsort(radii)[::-1]
    radii_s = radii[order]
    centers_s = np.zeros((len(radii), dim))
    for i, r_new in enumerate(radii_s):
        for _ in range(max_attempts):
            c_new = rng.uniform(-L / 2.0, L / 2.0, dim)
            ok = True
            for j in range(i):
                dq = c_new - centers_s[j]
                dq -= L * np.round(dq / L)
                if np.linalg.norm(dq) < r_new + radii_s[j]:
                    ok = False
                    break
            if ok:
                centers_s[i] = c_new
                break
        else:
            raise RuntimeError("reference RSA failed")
    out = np.empty_like(centers_s)
    out[order] = centers_s
    return out


def _gap_reference(centers, radii, L):
    N = len(radii)
    g = float("inf")
    for i in range(N):
        for j in range(i + 1, N):
            dq = centers[i] - centers[j]
            dq -= L * np.round(dq / L)
            g = min(g, np.linalg.norm(dq) - radii[i] - radii[j])
        g = min(g, L - 2.0 * radii[i])
    return float(g)


def _bucket_reference(lo, hi, dims, cap):
    from collections import defaultdict
    buckets = defaultdict(list)
    for t in range(len(lo)):
        for ix in range(lo[t, 0], hi[t, 0] + 1):
            for iy in range(lo[t, 1], hi[t, 1] + 1):
                for iz in range(lo[t, 2], hi[t, 2] + 1):
                    buckets[(ix * dims[1] + iy) * dims[2] + iz].append(t)
    occ = np.array([len(v) for v in buckets.values()]) if buckets else np.array([0])
    C = int(occ.max()) if cap is None else int(cap)
    cell = np.full((int(np.prod(dims)), C), -1, np.int32)
    overflow = 0
    for cid, lst in buckets.items():
        if len(lst) > C:
            overflow += len(lst) - C
            lst = lst[:C]
        cell[cid, :len(lst)] = lst
    return cell, C, int(occ.max()), overflow


@pytest.mark.parametrize("seed", [0, 3])
def test_packers_reproduce_the_loop_for_a_seed(seed):
    radii = np.array([1.0, 0.7, 1.3, 0.9, 1.1, 0.8, 1.2, 1.0]) * 1e-6
    c, L, _ = d.pack_cylinders(radii, target_vf=0.35, seed=seed)
    np.testing.assert_array_equal(c, _rsa_reference(radii, L, 2, seed))
    cs, Ls, _ = d.pack_spheres(radii, target_vf=0.15, seed=seed)
    np.testing.assert_array_equal(cs, _rsa_reference(radii, Ls, 3, seed))
    g = 0.7
    Lm = float(np.sqrt(np.pi * np.sum((radii / g) ** 2) / 0.5))
    _, _, cm = d.pack_myelinated_cylinders(radii, g, None, cell_size=Lm, seed=seed)
    np.testing.assert_array_equal(cm, _rsa_reference(radii / g, Lm, 2, seed))


def test_packers_still_refuse_an_impossible_packing():
    with pytest.raises(RuntimeError, match="RSA failed"):
        d.pack_cylinders([1e-6] * 40, target_vf=0.85, seed=0, max_attempts=200)


def test_min_gap_equals_the_pairwise_loop():
    rng = np.random.default_rng(1)
    radii = rng.uniform(0.5e-6, 1.5e-6, 12)
    c, L, _ = d.pack_cylinders(radii, target_vf=0.3, seed=1)
    assert periodic_min_gap(c, radii, L) == pytest.approx(_gap_reference(c, radii, L), rel=1e-12)
    assert d.PackedCylinders(radii, c, L).min_gap == pytest.approx(_gap_reference(c, radii, L), rel=1e-12)
    cs, Ls, _ = d.pack_spheres(radii, target_vf=0.12, seed=1)
    assert d.PackedSpheres(radii, cs, Ls).min_gap == pytest.approx(_gap_reference(cs, radii, Ls), rel=1e-12)
    assert periodic_min_gap(np.zeros((1, 2)), [1e-6], 5e-6) == pytest.approx(3e-6)   # one object: its image
    Lm = float(np.sqrt(np.pi * 12 * (1e-6 / 0.7) ** 2 / 0.5))
    _, _, cm = d.pack_myelinated_cylinders([1e-6] * 12, 0.7, None, cell_size=Lm, seed=2)
    pm = d.PackedMyelinatedCylinders([1e-6] * 12, 0.7, cm, Lm, N_max=16, compartments=d.Compartments(intra=d.Pool(D=2e-9), myelin=d.Pool(D=0.0), extra=d.Pool(D=2e-9)))
    assert pm.min_gap == pytest.approx(_gap_reference(cm, np.full(12, 1e-6 / 0.7), Lm), rel=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_min_gap_cell_grid_equals_the_pairwise_loop_at_scale(dim):
    """The O(n) cKDTree route (dmrai-lab/dmipy-sim#697: the full O(n^2) matrix is a ~60 GB array
    at 50,000 objects) gives the SAME minimum as the O(n^2) pairwise loop above, bit for bit, on
    300 objects -- large enough that a grid or cutoff bug (an uncaptured close pair) would show,
    small enough that the reference loop is still cheap."""
    rng = np.random.default_rng(7)
    n = 300
    radii = rng.uniform(0.3e-6, 1.0e-6, n)
    pack = d.pack_cylinders if dim == 2 else d.pack_spheres
    c, L, _ = pack(radii, target_vf=0.3 if dim == 2 else 0.2, seed=7)
    assert periodic_min_gap(c, radii, L) == pytest.approx(_gap_reference(c, radii, L), rel=1e-12)


def test_min_gap_of_equal_radii_searches_the_neighbours_not_the_box(monkeypatch):
    """Equal radii that do not overlap have no centre pair within ``2 r``: the first pass finds nothing, and the
    search doubles to the neighbours instead of growing to half the box, which holds every pair of the packing. The
    minimum is the lattice's gap."""
    import scipy.spatial
    radii_asked = []

    class Spy(scipy.spatial.cKDTree):              # the tree periodic_min_gap imports, recording each search radius
        def query_pairs(self, r, *args, **kwargs):
            radii_asked.append(r)
            return super().query_pairs(r, *args, **kwargs)

    monkeypatch.setattr(scipy.spatial, "cKDTree", Spy)
    n, r, g = 100, 1e-6, 1e-9
    L = n * (2 * r + g)
    xs = (np.arange(n) + 0.5) * (2 * r + g) - L / 2
    c = np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)
    assert periodic_min_gap(c, np.full(n * n, r), L) == pytest.approx(g, rel=1e-6)
    assert max(radii_asked) <= 4 * r


@pytest.mark.parametrize("cap", [None, 3])
def test_grid_bucketing_equals_the_triple_loop(cap):
    rng = np.random.default_rng(4)
    dims = np.array([5, 4, 6])
    lo = rng.integers(0, 4, (60, 3))
    hi = np.minimum(lo + rng.integers(0, 3, (60, 3)), dims - 1)
    table, ROW, C, occ, over = bucket_occupied_by_bbox(lo, hi, dims, cap)
    ref_cell, ref_C, ref_occ, ref_over = _bucket_reference(lo, hi, dims, cap)
    dense, dense_C, dense_occ, dense_over = bucket_by_bbox(lo, hi, dims, cap)
    assert (C, occ, over) == (ref_C, ref_occ, ref_over)
    assert (dense_C, dense_occ, dense_over) == (ref_C, ref_occ, ref_over)
    np.testing.assert_array_equal(dense, ref_cell)
    # the occupied rows densified through the index are the loop's dense table, cell for cell
    np.testing.assert_array_equal(table[ROW], ref_cell)
    # row 0 is the empty row every empty cell reads, and each occupied cell reads its own row
    assert (table[0] == -1).all()
    n_cells = int(np.prod(dims))
    assert ROW.shape == (n_cells,) and ROW.dtype == np.int32
    occupied = np.flatnonzero((ref_cell >= 0).any(1))
    np.testing.assert_array_equal(ROW[occupied], np.arange(1, len(occupied) + 1, dtype=np.int32))
    assert (ROW[np.setdiff1d(np.arange(n_cells), occupied)] == 0).all()
    empty, ROW0, C0, occ0, over0 = bucket_occupied_by_bbox(np.zeros((0, 3), int), np.zeros((0, 3), int), dims, None)
    assert empty.shape == (1, 1) and (empty == -1).all() and (occ0, over0) == (0, 0)
    assert ROW0.shape == (n_cells,) and (ROW0 == 0).all()
    empty_dense, width, max_occ, overflow = bucket_by_bbox(np.empty((0, 3), int), np.empty((0, 3), int), dims)
    assert (width, max_occ, overflow) == (1, 0, 0)
    np.testing.assert_array_equal(empty_dense, empty[ROW0])


def test_periodic_plane_keeps_dense_rows_across_the_seam():
    centers = np.array([[-1.9, -0.5], [1.9, -0.5]])
    table = bucket_periodic_plane(centers, np.full(2, 0.25), L=4.0, G=4)
    expected = np.full((16, 2), -1, dtype=np.int32)
    expected[[1, 13]] = [0, 1]
    np.testing.assert_array_equal(table, expected, strict=True)


def test_mesh_and_curved_pack_tables_are_unchanged():
    from dmipy_sim.geometry import mesh_shapes
    V, F = mesh_shapes.icosphere(2e-6, subdivisions=2)
    V = np.asarray(V, np.float32).astype(np.float64)     # exactly representable both ways, so the
    m = d.Mesh(V, F, feature_radius=1e-6)                  # float32 device copy IS the float64 input
    tri = np.asarray(m._TRIS, np.float64)
    cs = m.cell_size
    lo = np.clip(np.floor((tri.min(1) - m.grid_min) / cs).astype(int), 0, m.dims - 1)
    hi = np.clip(np.floor((tri.max(1) - m.grid_min) / cs).astype(int), 0, m.dims - 1)
    ref_cell, ref_C, ref_occ, ref_over = _bucket_reference(lo, hi, m.dims, None)
    # the occupied rows densified through the cell-to-row index are the reference's dense table
    np.testing.assert_array_equal(np.asarray(m._OCCUPIED_ROWS)[np.asarray(m._ROW)], ref_cell)
    assert (m.C, m.max_occ, m.overflow) == (ref_C, ref_occ, ref_over)
    cl = np.stack([np.zeros(6), np.linspace(0, 8e-6, 6) ** 2 / 8e-6, np.linspace(0, 8e-6, 6)], axis=1)
    pk = d.PackedCurvedCylinders([cl, cl + np.array([4e-6, 0, 0])], [1e-6, 1.5e-6])
    assert np.asarray(pk._OCCUPIED_ROWS).shape[1] == pk.C and (np.asarray(pk._OCCUPIED_ROWS) >= -1).all()
    assert np.asarray(pk._ROW).shape == (int(np.prod(pk.dims)),)
