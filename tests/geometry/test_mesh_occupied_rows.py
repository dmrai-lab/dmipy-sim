"""The mesh grid keeps only the rows that hold a wall: the same walk over a fraction of the table.

The grid stores one row per cell that holds a triangle plus one empty row, with an int32 index from grid
cell to row, and the gather reads ``ROWS[ROW[cids]]``. Row ``ROW[c]`` is cell ``c``'s old dense row and an
empty cell reads the empty row, so the candidates and their order are the dense table's and a walk is the
same bytes over either form. These tests pin that equivalence and the sizes the form buys:

- the candidates of 10,000 random points, dense against indexed, equal as lists;
- a whole walk -- every step endpoint -- over the indexed form against the dense form;
- a long thin closed tube along the diagonal of a 700 um box builds under the default limit (CPU), and
  its signal along the axis equals the exact one between two plates at the tube's length (gpu tier);
- the refusal still comes, with the true sizes, when even the index does not fit.
"""
import re

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.geometry._grid import bucket_by_bbox, gather, gather_dense
from tests.geometry._meshes import capped_tube, icosphere

D = 2e-9


@pytest.mark.parametrize("kind", ["mesh", "curved_pack", "strand_field"])
def test_occupied_rows_match_dense_table_and_hide_old_attribute(kind):
    """A dense reader fails by attribute name, and the indexed rows recover the dense table."""
    if kind == "mesh":
        vertices, faces = icosphere(1, r=2e-6)
        obj = d.Mesh(vertices, faces, feature_radius=1e-6, cap=3)
        triangles = vertices[faces]
        lo, hi = triangles.min(axis=1), triangles.max(axis=1)
        origin, size, dims, cap = obj.grid_min, obj.cell_size, obj.dims, 3
    else:
        from dmipy_sim.fields.strand_field import StrandFieldBasis

        line = np.array([[0, 0, 0], [1, 0, 2], [1, 1, 4]]) * 1e-6
        lines = [line, line + [4e-6, 0, 0]]
        start = np.concatenate([cl[:-1] for cl in lines])
        end = np.concatenate([cl[1:] for cl in lines])
        lo, hi = np.minimum(start, end), np.maximum(start, end)
        cap = None
        if kind == "curved_pack":
            radii = [1e-6, 1.5e-6]
            obj = d.PackedCurvedCylinders(lines, radii)
            lo, hi = lo - max(radii), hi + max(radii)
            origin, size, dims = obj.gmin, obj.cell_size, obj.dims
        else:
            obj = StrandFieldBasis(lines, [0.8e-6, 1e-6], [1e-6, 1.5e-6], cutoff_m=2e-6)
            origin, size, dims = obj._gmin, 1.01 * obj.gather_radius_m, np.asarray(obj._dims)

    assert not hasattr(obj, "_CELL")
    loc = np.clip(np.floor((lo - origin) / size).astype(int), 0, dims - 1)
    hic = np.clip(np.floor((hi - origin) / size).astype(int), 0, dims - 1)
    dense, _, _, _ = bucket_by_bbox(loc, hic, dims, cap)
    rows, index = np.asarray(obj._OCCUPIED_ROWS), np.asarray(obj._ROW)
    assert rows.dtype == index.dtype == np.int32
    np.testing.assert_array_equal(rows[index], dense, strict=True)


def _points(rng, lo, hi, n):
    return rng.uniform(np.asarray(lo, float), np.asarray(hi, float), (n, 3)).astype(np.float32)


def _candidates(mesh, pts):
    """The gather's ``(cand, valid)`` at every point, through the mesh's own indexed tables."""
    import jax
    import jax.numpy as jnp

    f = jax.jit(jax.vmap(lambda r: gather(mesh._OCCUPIED_ROWS, mesh._ROW, mesh._OFF, mesh._GMIN, mesh._CS,
                                         mesh._dims_arr, r)))
    cand, valid = f(jnp.asarray(pts))
    return np.asarray(cand), np.asarray(valid)


def _candidates_dense(mesh, pts):
    """The same gather over the dense form: the occupied rows densified through the index."""
    import jax
    import jax.numpy as jnp

    dense = jnp.asarray(np.asarray(mesh._OCCUPIED_ROWS)[np.asarray(mesh._ROW)])
    f = jax.jit(jax.vmap(lambda r: gather_dense(dense, mesh._OFF, mesh._GMIN, mesh._CS,
                                                 mesh._dims_arr, r)))
    cand, valid = f(jnp.asarray(pts))
    return np.asarray(cand), np.asarray(valid)


def test_candidates_of_random_points_dense_against_indexed_equal_as_lists():
    """10,000 random points: the indexed gather and the dense gather return the same lists.

    The box is wider than the mesh, so most points sit in cells that hold no triangle and read the
    empty row -- the case a shifted index or an empty row pointing at a real one would corrupt.
    """
    V, F = icosphere(2, r=1e-6)
    m = d.Mesh(V, F, feature_radius=0.5e-6, voxel_min=[-3e-6] * 3, voxel_max=[3e-6] * 3)
    rng = np.random.default_rng(7)
    pts = _points(rng, m.vmin, m.vmax, 10_000)
    cand_i, valid_i = _candidates(m, pts)
    cand_d, valid_d = _candidates_dense(m, pts)
    assert list(map(list, cand_i)) == list(map(list, cand_d))
    assert list(map(list, valid_i)) == list(map(list, valid_d))
    # the empty-row case is really exercised: some points gather no triangle at all
    assert (~valid_i.any(1)).any()


def _dense_twin(V, F, kwargs):
    """A second mesh over the DENSE form: the occupied rows densified, with the identity index.

    The indexed gather over ``(dense, arange)`` reads ``dense[cids]`` -- exactly the old dense read -- so a
    walk over the twin is the walk the dense form gave, byte for byte, through the same code path.
    """
    import jax.numpy as jnp

    mesh = d.Mesh(V, F, **kwargs)
    twin = d.Mesh(V, F, **kwargs)
    dense = np.asarray(mesh._OCCUPIED_ROWS)[np.asarray(mesh._ROW)]
    twin._OCCUPIED_ROWS = jnp.asarray(dense, jnp.int32)
    twin._ROW = jnp.arange(dense.shape[0], dtype=jnp.int32)
    twin._A = twin._A._replace(ROWS=twin._OCCUPIED_ROWS, ROW=twin._ROW)
    return mesh, twin


def test_a_walk_is_the_same_bytes_over_both_forms():
    """Whole walk arrays -- every step endpoint -- over the indexed form and the dense form.

    A walk is a sequence of wall interactions, and :meth:`Mesh.interact` is the whole of what the grid
    touches, so comparing every endpoint of many random steps compares the walks, not summaries. Same
    seed, same steps: the endpoints must be identical, not merely close. (The before/after comparison of
    full signals over a closed, a periodic and a multi-pool mesh is the change's verification, run
    against the base revision; here the dense twin stands in for the before.)
    """
    import jax
    import jax.numpy as jnp

    V, F = icosphere(2, r=2e-6)
    mesh, twin = _dense_twin(V, F, dict(feature_radius=1e-6))

    rng = np.random.default_rng(11)
    starts = _points(rng, mesh.vmin, mesh.vmax, 256)
    steps = (rng.normal(size=(256, 3)) * 0.2e-6).astype(np.float32)

    def endpoints(m):
        f = jax.jit(jax.vmap(lambda p, q: m.interact(p, q).r))
        return np.asarray(f(jnp.asarray(starts), jnp.asarray(steps)))

    np.testing.assert_array_equal(endpoints(mesh), endpoints(twin))


def _tube_mesh(nt=6, nz=12):
    """The issue's substrate: a closed tube of 0.5 um radius and 20 um length along the diagonal of a
    700 um box, at a 2 um cell -- ~4.4e7 cells of which a few dozen hold the wall. The tube is built
    along the mesh's native +z and placed along the diagonal by ``orientation`` (the acquisition
    rotation), which also declares the substrate frame the pack check verifies the walk against."""
    r_tube, L_tube = 0.5e-6, 20e-6
    box = 700e-6
    axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    V, F = capped_tube(r_tube, L_tube, nt=nt, nz=nz, z0=-L_tube / 2)
    mesh = d.Mesh(V, F, feature_radius=r_tube, cell_size=2e-6, orientation=axis,
                  voxel_min=[-box / 2] * 3, voxel_max=[box / 2] * 3, pool="intra")
    return mesh, axis, r_tube, L_tube


def test_long_thin_tube_in_a_big_box_builds_under_the_default_limit():
    """A closed tube of 0.5 um radius along the diagonal of a 700 um box builds under the default limit.

    The box holds ~4.4e7 cells at a 2 um cell and the tube's wall touches a few dozen of them: the dense
    table would be ~6 GB, over the default 2 GiB, while the occupied rows and the int32 index are a
    fraction of a GB. (The walk over this substrate -- its signal against the exact plates solution --
    is the gpu-tier test below; the build is the CPU claim here.)
    """
    mesh, axis, r_tube, L_tube = _tube_mesh()
    cells = int(np.prod(mesh.dims))
    assert cells * mesh.C * 4 > 2 * 1024 ** 3, "the dense table would not fit the default limit"
    assert mesh.grid_bytes < 2 * 1024 ** 3, "the occupied rows and index fit the default limit"
    assert mesh.grid_index_bytes == cells * 4
    assert mesh._OCCUPIED_ROWS.shape[0] < cells // 1000, "almost every cell of the box holds no wall"


@pytest.mark.gpu
def test_tube_signal_along_the_axis_matches_two_plates():
    """The tube's PGSE signal along its axis equals the exact signal between two plates at its length.

    A walker inside the closed tube is confined between the two end caps along the axis -- diffusion
    between two reflecting plates at the tube's length -- so the signal along the axis equals Callaghan's
    series for the planar pore (dmipy_analytic.restricted.plane.sgp) at the same q and diffusion time.
    A large statistical check over a mesh walk: the gpu tier's, per the repo's convention for mesh
    signal comparisons (tests/geometry/test_mesh_mc.py); run on CPU here with require_gpu=False.
    """
    from dmipy_analytic.restricted.plane import sgp
    from dmipy_replay import set_b
    from dmipy_replay.sequences import pgse

    mesh, axis, r_tube, L_tube = _tube_mesh()
    rng = np.random.default_rng(3)
    n = 2000
    t = rng.uniform(0, L_tube, n)
    rho = 0.95 * np.cos(np.pi / 6) * r_tube * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    # The walk plays in the mesh's own frame, where the tube lies along z: ``orientation`` turns the waveform.
    # The radius is the inscribed circle's of the six-sided tube, so every walker starts inside the wall.
    r0 = np.column_stack([rho * np.cos(th), rho * np.sin(th), t - L_tube / 2]).astype(np.float32)

    # delta << d^2/D = 0.2 s (short-gradient-pulse regime) and the lobes well sampled (n_t=500 gives
    # dt=50 us against the 5 ms lobe), so the walked signal answers to sgp at tau = Delta - delta/3.
    delta, Delta = 5e-3, 20e-3
    tau = Delta - delta / 3
    b = np.array([0.0, 2e8, 5e8, 1e9, 2e9])
    wf = set_b(pgse(np.tile(axis, (len(b), 1)), delta, Delta, gradient_strengths=1.0, n_t=500,
                    slew_rate=np.inf), b)
    signal = np.asarray(d.simulate(n, diffusivity=D, waveform=wf, geometry=mesh, seed=17, r0=r0,
                                   require_gpu=False))

    q = np.sqrt(b) / (2 * np.pi * np.sqrt(tau))
    exact = sgp(q, tau, L_tube, D)
    atol = max(0.02, 4.0 / np.sqrt(n))
    np.testing.assert_allclose(signal, exact, atol=atol,
                               err_msg=f"tube signal {signal} vs plates {exact}")


def test_refusal_states_the_true_sizes_when_even_the_index_does_not_fit():
    """A grid whose int32 index alone exceeds the limit is refused, with the true sizes stated.

    One small triangle in a 1 um box at a 2 nm cell: ~1.3e8 cells, a handful of pairs. The index alone
    is ~0.5 GB, over the 300 MB limit, and the refusal states the exact cell, pair and occupied counts
    and the bytes of the rows, the index and the workspace.
    """
    V = np.array([[0.0, 0.0, 0.0], [2e-9, 0.0, 0.0], [0.0, 2e-9, 0.0]])
    F = np.array([[0, 1, 2]])
    with pytest.raises(ValueError) as exc:
        d.Mesh(V, F, cell_size=2e-9, voxel_min=[-5e-7] * 3, voxel_max=[5e-7] * 3,
               max_grid_bytes=300_000_000)
    msg = str(exc.value)
    m = re.fullmatch(
        r"mesh_grid_budget_exceeded: ([\d,]+) cells, ([\d,]+) triangle-cell pairs; ([\d,]+) cells hold a "
        r"triangle and the fullest holds (\d+); occupied rows ([\d,]+) bytes, cell index ([\d,]+) bytes and "
        r"bucketing workspace estimate ([\d,]+) bytes \(([\d,]+) bytes total\)\. max_grid_bytes=300,000,000\..*",
        msg, re.DOTALL)
    assert m, msg
    cells, pairs, occupied, fullest, rows_b, index_b, ws_b, total = (
        int(g.replace(",", "")) for g in m.groups())
    assert cells <= np.iinfo(np.int32).max
    assert index_b == cells * 4 > 300_000_000, "even the index alone does not fit"
    assert rows_b == (occupied + 1) * max(1, fullest) * 4
    assert ws_b == 20 * pairs * 8
    assert total == rows_b + index_b + ws_b > 300_000_000
