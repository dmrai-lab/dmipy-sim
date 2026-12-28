"""On which side of a closed surface does a point lie? A tie at an inward (reflex) edge.

The side was read off the ONE closest facet. At an inward edge the facet a point sees face-on and the edge of its
neighbour are the same distance to float32 when the point is within ~1e-4 um of the neighbour's plane; the tie went to
whichever came first in the gather, the edge point gives the side of the neighbour's plane, and a point 0.68 um inside
read as outside -- as a start label, and during a walk as a step "put back" or a walker that "changed pool" though
none passed a wall. One rule (`mesh._surface_side`) now serves every place that takes a side: every facet within a
float32 tie of the closest counts, a facet whose closest point is its own interior decides, with none those that meet
there must agree, else the label is undecided.

The surface is `tests/data/closed-surfaces/branches.ply` (78 unit squares of a branching cell body: closed, oriented,
cutting itself nowhere; 12 inward edges of 90 degrees), its sha256 checked before it is read.
"""
from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from dmipy_sim.coefficient_walk import CoefficientWalk
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.fields.susceptibility_field import mesh_contains_fast
from dmipy_sim.geometry.mesh import (Mesh, _closest_on_triangles, _gather_arr, _label_batch, _wrap_arr)

UM = 1e-6
DATA = Path(__file__).resolve().parents[1] / "data" / "closed-surfaces"
D = 2e-9


def _branches_vf():
    path = DATA / "branches.ply"
    want = dict(line.split()[::-1] for line in (DATA / "SHA256SUMS").read_text().splitlines())[path.name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == want, "branches.ply is not the file the sums name"
    t = trimesh.load(path, process=False)
    return np.asarray(t.vertices, float), np.asarray(t.faces, np.int64)


@pytest.fixture(scope="module")
def branches():
    V, F = _branches_vf()
    return V, F, Mesh(V * UM, F, feature_radius=0.9 * UM, pool="intra")


def _solid_angle_inside(V, F, P):
    """The side by the winding number (Van Oosterom & Strakhov): 1 inside, 0 outside, float64, no ray, no tie."""
    A, B, C = (V[F[:, k]][None] - P[:, None] for k in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=2) for x in (A, B, C))
    num = (A * np.cross(B, C)).sum(2)
    den = la * lb * lc + (A * B).sum(2) * lc + (B * C).sum(2) * la + (C * A).sum(2) * lb
    return np.abs(2.0 * np.arctan2(num, den).sum(1) / (4.0 * np.pi)) > 0.5


def _reflex_edge_points(V, F, offsets=(1e-5, 2e-5, 3e-5), depths=(0.2, 0.3, 0.4, 0.5)):
    """Points 0.2 .. 0.5 um inside, 1e-5 .. 3e-5 um from the plane of the facet BEYOND each inward edge (so within a
    float32 tie of that facet's edge), seen face-on by the other facet: both facets of an edge in turn."""
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    edges = {}
    for f, tri in enumerate(F):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges.setdefault(frozenset((int(tri[a]), int(tri[b]))), []).append(f)
    pts, n_edges = [], 0
    for key, fs in edges.items():
        if len(fs) != 2:
            continue
        f, g = fs
        if abs(nrm[f] @ nrm[g]) > 1e-9:                                   # 90 degrees only (the flat ones are coplanar)
            continue
        i, j = sorted(key)
        e0, e1 = V[i], V[j]
        e = (e1 - e0) / np.linalg.norm(e1 - e0)
        concave = False
        for a, b in ((f, g), (g, f)):
            other = [v for v in F[b] if v not in key][0]
            if (V[other] - e0) @ nrm[a] > 1e-9:                           # b rises on the outside of a: inward edge
                concave = True
                # in-plane direction of a away from the edge, which is b's normal (+-)
                t_a = nrm[b] if (V[[v for v in F[a] if v not in key][0]] - e0) @ nrm[b] > 0 else -nrm[b]
                for frac in (0.25, 0.5, 0.75):
                    m = e0 + frac * (e1 - e0)
                    for depth in depths:
                        for s in offsets:
                            pts.append(m + s * t_a - depth * nrm[a])
        n_edges += concave
    return np.asarray(pts), n_edges


def _labels(mesh, P_um):
    lab, decides = (np.asarray(x) for x in _label_batch(mesh._A, jnp.asarray(P_um * UM, jnp.float32)))
    return lab.astype(bool), decides


def _old_rule_labels(mesh, P_um):
    """The label as it was: the side of the ONE closest facet of the gather."""
    out = []
    for q in jnp.asarray(P_um * UM, jnp.float32):
        ci, valid = _gather_arr(mesh._A, _wrap_arr(mesh._A, q))
        d2, c = _closest_on_triangles(mesh._A.TRIS[ci], q)
        k = int(jnp.argmin(jnp.where(valid, d2, jnp.inf)))
        out.append(float(((q - c[k]) * mesh._A.NRM[ci][k]).sum()) < 0 and bool(valid.any()))
    return np.asarray(out)


def _interior_starts(V, F, n, seed=39081):
    rng = np.random.default_rng(seed)
    lo, hi = V.min(0), V.max(0)
    got = []
    while sum(len(g) for g in got) < n:
        P = rng.uniform(lo, hi, (4 * n, 3))
        got.append(P[mesh_contains_fast(V, F, P)])
    return np.concatenate(got)[:n]


def test_the_label_at_an_inward_edge_is_the_side_of_the_surface_by_solid_angle(branches):
    V, F, mesh = branches
    P, n_edges = _reflex_edge_points(V, F)
    assert n_edges == 12 and len(P) == 12 * 2 * 3 * 4 * 3
    P32 = np.asarray(jnp.asarray(P * UM, jnp.float32), float) / UM         # the points the kernel is given
    truth = _solid_angle_inside(V, F, P32)
    assert truth.all(), "the points are meant to lie inside"
    lab, decides = _labels(mesh, P)
    assert decides.all()
    assert (lab == truth).all(), f"{int((lab != truth).sum())} of {len(P)} points near an inward edge on the wrong side"


@pytest.mark.parametrize("seed", [1, 2])
def test_a_tie_is_a_tie_when_the_distances_carry_rounding(branches, seed):
    """The band is what makes it a rule and not luck. The lattice surface is axis-aligned, so its two distances are
    often EXACTLY equal; turned by an arbitrary rotation each carries its own float32 rounding and the nearer one by
    one ulp is the wrong one for ~40 % of these points when the band is closed."""
    V0, F, _ = branches
    q, _r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    V = V0 @ (q * np.sign(np.linalg.det(q))).T
    mesh = Mesh(V * UM, F, feature_radius=0.9 * UM, pool="intra")
    P, _n = _reflex_edge_points(V, F)
    lab, decides = _labels(mesh, P)
    truth = _solid_angle_inside(np.asarray(jnp.asarray(V * UM, jnp.float32), float) / UM, F,
                                np.asarray(jnp.asarray(P * UM, jnp.float32), float) / UM)
    assert truth.all() and decides.all() and (lab == truth).all()


def test_the_start_labels_of_16384_interior_points_are_the_side_by_ray_parity(branches):
    """15,520 uniform interior points and the 864 beside the inward edges, against ray parity."""
    V, F, mesh = branches
    edge, _ = _reflex_edge_points(V, F)
    P = np.concatenate([_interior_starts(V, F, 16_384 - len(edge)), edge])
    assert len(P) == 16_384 and mesh_contains_fast(V, F, P).all()
    lab = np.asarray(mesh.classify_positions_exact(P * UM))
    assert lab.shape == (16_384,) and (lab == 1).all(), f"{int((lab != 1).sum())} interior starts labelled outside"
    Q = np.random.default_rng(5).uniform(V.min(0) - 1.0, V.max(0) + 1.0, (4096, 3))
    inside = mesh_contains_fast(V, F, Q)
    assert (np.asarray(mesh.classify_positions_exact(Q * UM)) == inside).all()


def test_a_short_walk_of_4096_walkers_puts_none_back_and_changes_none(branches):
    V, F, mesh = branches
    starts = _interior_starts(V, F, 4096) * UM
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)                       # "put back" and "changed pool" both warn
        w = _walk_geometry(4096, D, mesh, 0.01, seed=7, r0=starts, raw_subset=4096)
    assert w.illegal_crossings == 0 and w.label_deviations == 0
    comp = np.asarray(w.raw_compartment)
    assert (comp == comp[:, :1]).all(), "a walker changed pool on a surface no walker leaves its pool in"
    end = np.asarray(w.raw_positions)[:, -1].astype(float) / UM
    assert _solid_angle_inside(V, F, end).all(), "a walker ended outside the surface"


def test_the_deviations_are_a_field_of_the_result_and_survive_the_file(branches, tmp_path):
    """A step three times too long for the lookup lets walkers through: the count is the result's own field, equal
    to the work record's, and the walk file keeps it."""
    V, F, mesh = branches
    starts = _interior_starts(V, F, 512) * UM
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w = _walk_geometry(512, D, mesh, 0.01, seed=7, r0=starts, sub_steps=3, raw_subset=8)
    assert w.label_deviations > 0 and w.label_deviations == w.work["label_deviations"]
    assert any(f"{w.label_deviations} walker-blocks" in str(c.message) for c in caught)
    path = tmp_path / "w.safetensors"
    w.save(path)
    assert CoefficientWalk.load(path).label_deviations == w.label_deviations


@pytest.mark.parametrize("shape", ["prism", "sphere", "tube"])
def test_a_surface_without_such_ties_is_labelled_as_before(shape):
    """Prism, sphere and tube: the one rule gives the old closest-facet label at every point (random, and a
    shell of points near the surface)."""
    t = {"prism": lambda: trimesh.creation.box(extents=[4, 4, 4]),
         "sphere": lambda: trimesh.creation.icosphere(subdivisions=3, radius=2.0),
         "tube": lambda: trimesh.creation.cylinder(radius=1.5, height=6.0, sections=48)}[shape]()
    V, F = np.asarray(t.vertices, float), np.asarray(t.faces, np.int64)
    mesh = Mesh(V * UM, F, feature_radius=0.5 * UM, pool="intra")
    rng = np.random.default_rng(11)
    P = rng.uniform(V.min(0) - 0.6, V.max(0) + 0.6, (1500, 3))
    lab, decides = _labels(mesh, P)
    assert (lab == _old_rule_labels(mesh, P)).all()
    assert decides.any() and (lab[decides] == mesh_contains_fast(V, F, P)[decides]).all()


def test_the_old_rule_is_wrong_at_those_points(branches):
    """The self-guard: the closest-facet rule of before misreads some of the inward-edge points."""
    V, F, mesh = branches
    P, _ = _reflex_edge_points(V, F)
    assert (~_old_rule_labels(mesh, P)).sum() > 0
