"""One inside test for a surface open only at the faces of a periodic axis (`periodic_open_contains`).

Ray parity ACROSS the open axis, summed over the periodic images on the other axes. Checked against independent
references (the regular polygon's apothem under the minimum image; the circle of a sheared helical tube), for a
straight tube, a tube of 128 sides, a tube straddling a transverse face and a helix, through the three callers:
the labels, the start check and the seeding by volume.
"""
import warnings

import jax
import numpy as np
import pytest
from scipy import stats

trimesh = pytest.importorskip("trimesh")

from dmipy_sim import Mesh
from dmipy_sim.geometry.mesh import periodic_open_contains
from tests.geometry.test_periodic_prism_seeding import _in_regular_polygon, _prism, _prism_bundle


def _helix(a, r, L, nt=48, nz=96):
    """``(V, F)`` of a tube of radius ``r`` whose cross-section in every plane z is the circle about
    ``(a cos 2 pi z / L, a sin 2 pi z / L)``: one turn over the box, periodic along z, open at its two faces."""
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    zs = np.linspace(-L / 2, L / 2, nz)
    ph = 2 * np.pi * zs / L
    V = np.array([[a * np.cos(p) + r * np.cos(t), a * np.sin(p) + r * np.sin(t), z]
                  for z, p in zip(zs, ph) for t in th])
    F = []
    for iz in range(nz - 1):
        for j in range(nt):
            i0 = iz * nt + j; i1 = iz * nt + (j + 1) % nt
            i2 = (iz + 1) * nt + j; i3 = (iz + 1) * nt + (j + 1) % nt
            F += [(i0, i1, i3), (i0, i3, i2)]
    return V, np.asarray(F, np.int64)


def _helix_mesh(a, r, L, cx=0.0, pool="intra"):
    V, F = _helix(a, r, L)
    V = V + np.array([cx, 0.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Mesh(V, F, periodic=True, voxel_min=[-L / 2] * 3, voxel_max=[L / 2] * 3,
                    feature_radius=r, pool=pool)


def _rho_helix(p, a, r, L, cx=0.0):
    """Distance from the axis of the helix in the plane of each point, under the minimum image in x and y."""
    ph = 2 * np.pi * p[:, 2] / L
    d = p[:, :2] - np.stack([a * np.cos(ph) + cx, a * np.sin(ph)], 1)
    d -= L * np.round(d / L)
    return np.hypot(d[:, 0], d[:, 1])


def test_tube_of_128_sides_matches_the_polygon_reference_by_every_caller():
    """The labels, the start check and the seeding all give the polygon's own answer, on a tube that straddles
    the transverse faces (so its images are what decide the points near the wrapped side)."""
    n, L, r = 128, 12e-6, 2e-6
    c = np.array([[L / 2 - 0.7e-6, 0.0]])
    m = _prism_bundle(n, np.array([r]), c, L, pool="intra")
    assert m._open_axis() == 2
    rng = np.random.default_rng(0)
    p = rng.uniform(-L / 2, L / 2, (6_000, 3))
    want = _in_regular_polygon(p[:, :2], c, np.array([r]), n, L)
    assert 0.02 < want.mean() < 0.2
    # the surface is a polygon prism, so the reference is exact up to points within rounding of an edge
    np.testing.assert_array_equal(periodic_open_contains(m.vertices, m.faces, 2, m.periodic, m.vmin, m.vmax, p), want)
    np.testing.assert_array_equal(m.start_pool_ids(p) == 1, want)
    lab = np.asarray(m.classify_positions_exact(p[:1000].astype(np.float32)))
    q = p[:1000, :2]
    deep = _in_regular_polygon(q, c, np.array([r * 0.97]), n, L) | ~_in_regular_polygon(q, c, np.array([r * 1.03]), n, L)
    np.testing.assert_array_equal((lab == 1)[deep], want[:1000][deep])
    seeds = np.asarray(m.init_positions(2000, jax.random.PRNGKey(0)))
    assert _in_regular_polygon(seeds[:, :2].astype(float), c, np.array([r * 1.0001]), n, L).all()
    assert (seeds[:, 0] < -L / 2 + 1e-6).any(), "some seeds are on the wrapped image"


def test_vertex_and_edge_hits_are_counted_once():
    """Points whose ray runs through a ring of vertices (z on a ring, y on the vertices' line) are inside or
    outside as the polygon says: a vertex shared by up to six triangles must not be counted once per triangle."""
    n, L, r = 128, 12e-6, 2e-6
    V, F = _prism(n, r, (0.0, 0.0), L, n_ax=4)
    zs = np.linspace(-L / 2, L / 2, 5)[1:-1]              # interior rings
    x = np.concatenate([np.linspace(-1.9e-6, 1.9e-6, 9), [-2.5e-6, 2.5e-6]])
    p = np.array([[xi, 0.0, z] for z in zs for xi in x])  # y = 0: the ray along x meets the vertices at angles 0 and pi
    want = np.abs(p[:, 0]) < r
    got = periodic_open_contains(V, F, 2, (False, False, True), [-L / 2] * 3, [L / 2] * 3, p)
    np.testing.assert_array_equal(got, want)


def test_the_ray_runs_across_the_axis_not_along_it():
    """A ray along the open axis leaves through the open ends: every point of a straight tube would be outside."""
    n, L = 12, 12e-6
    V, F = _prism(n, 3e-6, (0.0, 0.0), L)
    p = np.array([[0.0, 0.0, 0.0], [1e-6, 0.5e-6, 2e-6], [5e-6, 0.0, 1e-6]])
    got = periodic_open_contains(V, F, 2, (False, False, True), [-L / 2] * 3, [L / 2] * 3, p)
    np.testing.assert_array_equal(got, [True, True, False])


def test_points_exactly_on_the_periodic_face_are_read_as_inside_or_outside():
    """The plane of a rim: the ray grazes the rim's own edges there."""
    n, L, r = 48, 12e-6, 2e-6
    V, F = _prism(n, r, (0.0, 0.0), L)
    xy = np.random.default_rng(0).uniform(-3e-6, 3e-6, (4000, 2))
    want = _in_regular_polygon(xy, np.zeros((1, 2)), np.array([r]), n, L)
    for z in (-L / 2, L / 2):
        p = np.c_[xy, np.full(len(xy), z)]
        np.testing.assert_array_equal(
            periodic_open_contains(V, F, 2, (True, True, True), [-L / 2] * 3, [L / 2] * 3, p), want)


def test_images_on_the_other_periodic_axes_are_met():
    """A tube poking through the +x face is inside, near -x, by its image alone; a ray that met only the
    stored copy would call the point outside."""
    n, L, r = 128, 12e-6, 2e-6
    c = np.array([[L / 2 - 0.5e-6, 0.0]])
    m = _prism_bundle(n, np.array([r]), c, L, pool="intra")
    p = np.array([[-L / 2 + 0.5e-6, 0.0, 0.0], [-L / 2 + 0.5e-6, 0.0, 1e-6], [-L / 2 + 2.0e-6, 0.0, 0.0]])
    got = periodic_open_contains(m.vertices, m.faces, 2, m.periodic, m.vmin, m.vmax, p)
    np.testing.assert_array_equal(got, [True, True, False])


def test_helix_membership_and_uniform_seeding():
    """A helical tube has no polygon route. Membership agrees with the circle of the plane away from the wall,
    seeding by volume is uniform (the count in eight sectors of the tube's length is multinomial, chi-square
    at alpha = 1e-3) and the filled fraction is the tube's volume over the box's to within 3 standard errors."""
    L, a, r = 12e-6, 2.5e-6, 1.5e-6
    cx = L / 2 - 2.0e-6                       # the helix passes through the +x face: images matter
    m = _helix_mesh(a, r, L, cx)
    assert m._open_axis() == 2
    rng = np.random.default_rng(1)
    p = rng.uniform(-L / 2, L / 2, (20_000, 3))
    rho = _rho_helix(p, a, r, L, cx)
    far = np.abs(rho - r) > 0.06 * r          # the polyline's sag and the shear of a quad are inside this band
    got = m.start_pool_ids(p) == 1
    assert far.mean() > 0.8 and (got[far] == (rho < r)[far]).all()
    assert (got == periodic_open_contains(m.vertices, m.faces, 2, m.periodic, m.vmin, m.vmax, p)).all()

    n = 24_000
    seeds = np.asarray(m.init_positions(n, jax.random.PRNGKey(5)), float)
    assert (_rho_helix(seeds, a, r, L, cx) < r * 1.02).all()
    sector = np.minimum(((seeds[:, 2] + L / 2) / L * 8).astype(int), 7)
    counts = np.bincount(sector, minlength=8)
    assert stats.chisquare(counts).pvalue > 1e-3
    # the same uniformity of a plain, unselected draw's inside fraction: tube volume / box volume
    frac = got.mean()
    se = np.sqrt(frac * (1 - frac) / len(p))
    assert abs(frac - np.pi * r**2 / L**2) < 3 * se + 0.01 * frac


def _rings(counts, radius, shift, L):
    """``(V, F)`` of a tube along z built ring by ring: ``counts`` vertices, ``radius(z)`` and the centre's ``shift(z)``."""
    V, F, start = [], [], []
    for z, n in zip(np.linspace(-L / 2, L / 2, len(counts)), counts):
        start.append(sum(len(ring) for ring in V))
        a = np.arange(n) * 2 * np.pi / n
        V.append(np.stack([shift(z) + radius(z) * np.cos(a), radius(z) * np.sin(a), np.full(n, z)], 1))
    for i, (n, m) in enumerate(zip(counts, counts[1:])):
        j = k = 0
        while j < n or k < m:                      # advance on the ring that lags behind in angle
            low, high = start[i] + j % n, start[i + 1] + k % m
            if k == m or (j < n and (j + 1) * m <= (k + 1) * n):
                F.append((low, start[i] + (j + 1) % n, high)); j += 1
            else:
                F.append((low, start[i + 1] + (k + 1) % m, high)); k += 1
    return np.concatenate(V), np.asarray(F, np.int64)


@pytest.mark.parametrize("radius, shift", [(lambda z: 2e-6 + z / 6, lambda z: 0.0), (lambda z: 2e-6, lambda z: z / 4)],
                         ids=["cone", "slanted"])
def test_a_tube_whose_ends_do_not_meet_across_the_face_is_refused_by_name(radius, shift):
    """1 um wide at one face and 3 um at the other, or leaving 3 um beside where it enters: repeated, the surface has a
    hole at the face, through which water would leave without crossing the wall."""
    L = 12e-6
    V, F = _rings([48] * 12, radius, shift, L)
    m = Mesh(V, F, periodic=True, voxel_min=[-L / 2] * 3, voxel_max=[L / 2] * 3, feature_radius=1e-6, pool="intra")
    with pytest.raises(ValueError, match="the ends of the tube do not meet across the face"):
        m.init_positions(100, jax.random.PRNGKey(0))
    assert m._open_axis() is None


@pytest.mark.parametrize("counts, shift", [
    ([48, 56, 64], lambda z: 0.0),                 # other vertices on the same circle at the two faces
    ([48] * 12, lambda z: z),                      # leaves one whole period beside where it enters
], ids=["other_vertices", "one_period_beside"])
def test_a_tube_whose_ends_meet_as_curves_is_seeded(counts, shift):
    L, r = 12e-6, 2e-6
    V, F = _rings(counts, lambda z: r, shift, L)
    m = Mesh(V, F, periodic=True, voxel_min=[-L / 2] * 3, voxel_max=[L / 2] * 3, feature_radius=r, pool="intra")
    p = np.asarray(m.init_positions(2000, jax.random.PRNGKey(0)), float)
    d = p[:, :2] - np.stack([shift(p[:, 2]) * np.ones(len(p)), np.zeros(len(p))], 1)
    d -= L * np.round(d / L)
    assert (np.hypot(*d.T) < r * 1.001).all()


def test_a_bundle_with_one_tube_that_does_not_meet_is_refused():
    L = 12e-6
    a, b = _rings([48] * 6, lambda z: 1.5e-6, lambda z: -3e-6, L), _rings([48] * 6, lambda z: 1.5e-6, lambda z: 3e-6 + z / 30, L)
    m = Mesh(np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1] + len(a[0])]), periodic=True,
             voxel_min=[-L / 2] * 3, voxel_max=[L / 2] * 3, feature_radius=1.5e-6, pool="intra")
    with pytest.raises(ValueError, match="largest distance between the two rims is 4e-07 m"):
        m.init_positions(100, jax.random.PRNGKey(0))
