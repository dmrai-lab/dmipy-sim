"""The mesh grid is sized by the triangles, the sub-step follows, and the memory is knowable.

The collision rule bounds a sub-step at 0.9 cell, so the cell trades candidates per gather
(`(cell/edge)^2`) against sub-steps per waveform step (`(step/cell)^2`) at constant cost; only
the device memory of the gather changes. The default therefore holds a few triangles per cell and
the walk is unchanged in physics (`test_mesh_acceleration_invariance` pins the signal against the
grid); this file pins the sizing and the footprint it used to run into.
"""
import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.geometry import mesh_shapes
from tests.geometry._meshes import branched_body

D = 2e-9


def test_default_cell_holds_a_few_triangles_not_hundreds():
    V, F = mesh_shapes.icosphere(1e-6, subdivisions=4)              # 5120 triangles
    m = d.Mesh(V, F, feature_radius=1e-6)
    step = 1e-6 / 6
    assert step <= m.cell_size <= 4 * step
    assert m.cell_size == pytest.approx(float(np.clip(3 * m.edge_p90, step, 4 * step)))
    assert m.C < 120, f"{m.C} candidates per cell"
    rep = m.quality_report(verbose=False)
    assert rep["candidates_per_cell"] == m.C
    assert rep["gather_bytes_per_walker"] == 27 * m.C * 21 * 4
    assert rep["grid_row_bytes"] + rep["grid_index_bytes"] == m.grid_bytes
    assert m.memory_estimate(4000) < 2e9


def test_an_explicit_cell_size_is_honoured():
    V, F = mesh_shapes.icosphere(1e-6, subdivisions=2)
    m = d.Mesh(V, F, feature_radius=1e-6, cell_size=0.5e-6)
    assert m.cell_size == 0.5e-6


def test_mesh_grid_budget_refuses_before_bucketing(monkeypatch):
    from dmipy_sim.geometry import mesh

    def unexpected_bucketing(*args, **kwargs):
        pytest.fail("the grid was bucketed before its budget was checked")

    monkeypatch.setattr(mesh, "bucket_occupied_by_bbox", unexpected_bucketing)
    vertices = 1e-6 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    # 3^3 cells including the margin. The sloped face spans eight cells and
    # the three coordinate-plane faces span four each: 20 pairs over 8 occupied cells,
    # the fullest holding 4. A cap of four fixes the row width.
    with pytest.raises(ValueError, match=r"mesh_grid_budget_exceeded: 27 cells, 20 triangle-cell pairs;"
                                         r" 8 cells hold a triangle and the fullest holds 4;"
                                         r" occupied rows 144 bytes, cell index 108 bytes and bucketing"
                                         r" workspace estimate 3,200 bytes \(3,452 bytes total\)\."
                                         r" max_grid_bytes=3,451\."):
        d.Mesh(vertices, faces, cell_size=1e-6, cap=4, max_grid_bytes=3451)
    # The workspace is priced before the pairs are enumerated: a grid whose workspace alone exceeds
    # the limit is refused without allocating them.
    with pytest.raises(ValueError, match=r"mesh_grid_budget_exceeded: 27 cells, 20 triangle-cell pairs;"
                                         r" the bucketing workspace estimate alone is 3,200 bytes,"
                                         r" over max_grid_bytes=3,000\."):
        d.Mesh(vertices, faces, cell_size=1e-6, cap=4, max_grid_bytes=3000)
    # This grid has more cells than fit in an int32 (or an int64). The refusal precedes the pair
    # enumeration -- their cell ids are int64 and would overflow -- and keeps the counts exact.
    with pytest.raises(ValueError, match=r"mesh_grid_budget_exceeded: [1-9][\d,]+ cells, "
                                         r"[1-9][\d,]+ triangle-cell pairs; the grid's cell index is int32"
                                         r".*max_grid_bytes=2,147,483,648\."):
        d.Mesh(vertices, faces, cell_size=1e-13)


def test_the_budget_counts_what_is_stored_not_an_axis_bound():
    """A round body with long thin branches builds under the default limit, at any cell size.

    Most grid cells of such a substrate are empty and the occupied ones hold a few triangles, but the
    row-width bound the budget used to price -- the most triangles whose coordinate intervals overlap
    one point on any axis -- counts every branch crossing a plane at once and priced this cell's table
    at several GB where it stores a fraction of one. The check now enumerates the triangle-cell pairs
    and prices the occupied rows and the cell index, so the cell builds; the bound is recomputed here
    and shown to exceed the default limit, which is the refusal this test removes.
    """
    V, F = branched_body()                       # r 4 um body, 20 branches of 0.5 um radius, 50 um long
    default_limit = 2 * 1024 ** 3
    for cell_size in (1e-6, None):               # explicit 1 um, and the default (0.33 um here)
        kw = dict(feature_radius=0.5e-6) if cell_size is None else dict(feature_radius=0.5e-6, cell_size=cell_size)
        m = d.Mesh(V, F, **kw)                   # builds under the default 2 GiB limit
        tri = np.asarray(m._TRIS, np.float64)
        cs = m.cell_size
        lo = np.clip(np.floor((tri.min(1) - m.grid_min) / cs).astype(int), 0, m.dims - 1)
        hi = np.clip(np.floor((tri.max(1) - m.grid_min) / cs).astype(int), 0, m.dims - 1)
        # the row-width bound the check used to price: the most intervals overlapping one point of an axis
        bound = min(
            int((np.arange(1, len(lo) + 1) - np.searchsorted(
                np.sort(hi[:, axis]), np.sort(lo[:, axis]), side="left")).max())
            for axis in range(3)
        )
        cells = int(np.prod(m.dims))
        assert bound > m.C, "the axis bound must overestimate the fullest cell for this substrate"
        assert cells * bound * 4 > default_limit, "the old bound priced this table over the default limit"
        assert m.grid_bytes < default_limit, "the occupied rows and index fit under the default limit"
        assert m.max_occ == m.C and m.overflow == 0
        # the index is one int32 per cell and the rows are one per occupied cell plus the empty row
        assert m.grid_index_bytes == cells * 4
        assert m.grid_row_bytes == (m._OCCUPIED_ROWS.shape[0]) * m.C * 4
