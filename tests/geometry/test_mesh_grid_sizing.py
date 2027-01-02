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

D = 2e-9


def test_default_cell_holds_a_few_triangles_not_hundreds():
    V, F = mesh_shapes.icosphere(1e-6, subdivisions=4)              # 5120 triangles
    m = d.Mesh(V, F, feature_radius=1e-6)
    step = 1e-6 / 6
    assert step <= m.cell_size <= 4 * step
    assert m.cell_size.hex() == float(np.clip(3 * m.edge_p90, step, 4 * step)).hex()
    assert m.C < 120, f"{m.C} candidates per cell"
    rep = m.quality_report(verbose=False)
    assert rep["cell_size"] == m.cell_size
    assert rep["grid_cell_sizes_tried"] == (m.cell_size,)
    assert rep["grid_cell_size_reason"] == "initial default fits the grid budget"
    assert rep["candidates_per_cell"] == m.C
    assert rep["gather_bytes_per_walker"] == 27 * m.C * 21 * 4
    assert m.memory_estimate(4000) < 2e9


def test_an_explicit_cell_size_is_honoured():
    V, F = mesh_shapes.icosphere(1e-6, subdivisions=2)
    m = d.Mesh(V, F, feature_radius=1e-6, cell_size=0.5e-6)
    assert m.cell_size == 0.5e-6


def test_default_cell_grows_only_until_its_grid_fits():
    vertices = 1e-6 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    # In a long thin box the number of grid rows dominates the byte budget.
    box = {"voxel_min": 1e-6 * np.array([-12, -12, -1]),
           "voxel_max": 1e-6 * np.array([12, 12, 999])}
    mesh = d.Mesh(vertices, faces, **box, max_grid_bytes=500_000)
    initial = 3 * mesh.edge_p90
    report = mesh.quality_report(verbose=False)
    assert report["grid_cell_sizes_tried"] == (initial, 1.25 * initial)
    assert report["cell_size"] == mesh.cell_size == 1.25 * initial
    assert report["grid_cell_size_reason"] == "default enlarged to fit the grid budget"
    with pytest.raises(ValueError, match="mesh_grid_budget_exceeded") as explicit:
        d.Mesh(vertices, faces, **box, cell_size=initial, max_grid_bytes=500_000)
    assert f"Tried cell sizes (m): {[initial]}" in str(explicit.value)
    with pytest.raises(ValueError, match="mesh_grid_budget_exceeded") as exhausted:
        d.Mesh(vertices, faces, **box, max_grid_bytes=1)
    limit = 4 * (mesh.radius / 6)
    attempts = [initial, 1.25 * initial, 1.25 ** 2 * initial, limit]
    assert f"Tried cell sizes (m): {attempts}" in str(exhausted.value)


def test_mesh_grid_budget_refuses_before_bucketing(monkeypatch):
    from dmipy_sim.geometry import mesh

    def unexpected_bucketing(*args, **kwargs):
        pytest.fail("the grid was bucketed before its budget was checked")

    monkeypatch.setattr(mesh, "bucket_by_bbox", unexpected_bucketing)
    vertices = 1e-6 * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    # 3^3 cells including the margin. The sloped face spans eight cells and
    # the three coordinate-plane faces span four each. A cap of four fixes the table width.
    with pytest.raises(ValueError, match=r"mesh_grid_budget_exceeded: 27 cells, 20 triangle-cell pairs;"
                                         r" dense table 432 bytes.*4,280 bytes total.*max_grid_bytes=4,279"
                                         r".*shorter triangles.*feature_radius"):
        d.Mesh(vertices, faces, cell_size=1e-6, cap=4, max_grid_bytes=4279)
    # This grid has more cells than fit in an int64. Reporting must precede bucketing
    # and keep the counts positive even when they exceed the device index range.
    with pytest.raises(ValueError, match=r"mesh_grid_budget_exceeded: [1-9][\d,]+ cells, "
                                         r"[1-9][\d,]+ triangle-cell pairs; dense table upper bound"
                                         r".*max_grid_bytes=2,147,483,648"):
        d.Mesh(vertices, faces, cell_size=1e-13)


def test_a_grid_whose_bound_is_too_wide_is_counted_before_it_is_refused():
    """The bound takes every triangle beside the same plane for one cell's; the fullest cell holds far fewer."""
    V, F = mesh_shapes.icosphere(1e-6, subdivisions=4)
    free = d.Mesh(V, F, feature_radius=1e-6)
    table, cells = np.asarray(free._CELL), int(np.prod(free.dims))
    need = 4 * cells * free.C + 8 * (20 * int((table >= 0).sum()) + 3 * cells)
    tight = d.Mesh(V, F, feature_radius=1e-6, max_grid_bytes=need)
    assert tight.overflow == 0 and (np.asarray(tight._CELL) == table).all()
    with pytest.raises(ValueError, match=rf"dense table {4 * cells * free.C:,} bytes .*max_grid_bytes={need - 1:,}"):
        d.Mesh(V, F, feature_radius=1e-6, cell_size=free.cell_size, max_grid_bytes=need - 1)


def test_starting_points_are_labelled_in_portions_with_the_same_labels(monkeypatch):
    from dmipy_sim.geometry import mesh

    V, F = mesh_shapes.icosphere(1e-6, subdivisions=3)
    body = d.Mesh(V, F, feature_radius=1e-6)
    rng = np.random.default_rng(1)
    points = rng.normal(size=(2_000, 3))
    points *= rng.uniform(0.95e-6, 1.05e-6, (2_000, 1)) / np.linalg.norm(points, axis=1, keepdims=True)       # all within reach of a wall
    whole = np.asarray(body.classify_positions_exact(points))
    assert 0 < whole.sum() < len(points)
    asked, batch = [], mesh._label_batch
    monkeypatch.setattr(mesh, "_label_batch", lambda arrays, pts: asked.append(len(pts)) or batch(arrays, pts))
    monkeypatch.setattr(mesh, "_LABEL_BYTES", 2 * 300 * body.gather_bytes_per_walker)
    assert (np.asarray(body.classify_positions_exact(points)) == whole).all()
    assert asked == [300] * 6 + [200]
