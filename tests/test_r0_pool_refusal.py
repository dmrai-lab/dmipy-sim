"""Starting positions that contradict the pool a geometry declares are refused by name, before the walk.

A driver given ``r0`` reads the starts in the GEOMETRY'S OWN FRAME and holds them to the pool the geometry
declares at construction (``Mesh(pool="intra")``, ``PackedSpheres(pool="extra")``,
``CurvedMyelinatedCylinder(pool="myelin")``). On a confining wall a start in the wrong water never samples
the declared pool -- the signal is silently that of the wrong water -- so the start is refused by name,
with its number, the first one's index and position, and the frame it is read in. A start on the wall
within the tolerance the walk itself uses is not a contradiction, so a walk continued from its own end is
not refused by rounding. A geometry that declares no single pool (the analytic closed shapes, a packed
cell at ``pool=None``) checks nothing.
"""
from __future__ import annotations

import jax
import numpy as np
import pytest

from dmipy_sim import Mesh, simulate
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.geometry.base import acquisition_rotation, initial_positions
from dmipy_sim.geometry.curved_cylinder import CurvedMyelinatedCylinder
from dmipy_sim.geometry.packed import PackedCylinders, PackedSpheres
from dmipy_sim.geometry.sphere_union import SphereUnion
from dmipy_replay import Envelope, pgse

D = 2e-9
R_TUBE = 0.5e-6
L_TUBE = 20e-6
B = 1e9                      # 1 ms/um^2
U = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
DELTA, BIG_DELTA = 1e-3, 5e-3


def _tube(radius=R_TUBE, length=L_TUBE, n_ring=16, n_along=20, **kw):
    """A closed tube along z, capped at both ends (pure NumPy; no mesh library needed).

    ``feature_radius`` sizes the walk's step (a meshing parameter, not a pore): 1 um keeps the axial
    restriction resolved at a step count this box can afford."""
    th = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    zs = np.linspace(0, length, n_along)
    V = np.array([[radius * np.cos(t), radius * np.sin(t), z] for z in zs for t in th])
    F = []
    for i in range(n_along - 1):
        for j in range(n_ring):
            a = i * n_ring + j
            b = i * n_ring + (j + 1) % n_ring
            c = (i + 1) * n_ring + j
            d = (i + 1) * n_ring + (j + 1) % n_ring
            F.append([a, b, d])
            F.append([a, d, c])
    c0 = len(V)
    V = np.vstack([V, [[0, 0, 0]]])
    c1 = len(V)
    V = np.vstack([V, [[0, 0, length]]])
    for j in range(n_ring):
        F.append([c0, (j + 1) % n_ring, j])
        base = (n_along - 1) * n_ring
        F.append([c1, base + j, base + (j + 1) % n_ring])
    kw.setdefault("feature_radius", 1e-6)
    return Mesh(np.array(V), np.array(F, np.int64), **kw)


def _waveform():
    """PGSE along the lab direction U, b = 1 ms/um^2."""
    return pgse([U], DELTA, BIG_DELTA, bvalues=[B], TE=BIG_DELTA + 2 * DELTA, n_t=100, slew_rate=np.inf)


def _axis_starts(n, seed=5):
    """Starts inside the tube in the MESH frame: near the axis, z uniform between the caps."""
    rng = np.random.default_rng(seed)
    rr = 0.4 * R_TUBE * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(0.5e-6, L_TUBE - 0.5e-6, n)
    return np.column_stack([rr * np.cos(th), rr * np.sin(th), z]).astype(np.float32)


def test_tilted_tube_starts_laid_in_the_lab_frame_are_refused():
    """The ticket's tube: orientation=(1,1,1)/sqrt(3), starts laid along that lab direction. r0 is read in
    the mesh's own frame, where the tube lies along z, so the starts lie on a diagonal and outside the
    tube -- refused by name, with the count, the first index and position, and the frame."""
    mesh = _tube(orientation=U)
    R = np.asarray(acquisition_rotation(U), np.float64)      # mesh -> lab; R @ z = U
    n = 64
    t = np.linspace(2e-6, 18e-6, n)                          # along the tube axis in the mesh frame
    r0_mesh = np.column_stack([np.zeros(n), np.zeros(n), t]).astype(np.float32)
    r0_lab = (r0_mesh.astype(np.float64) @ R.T).astype(np.float32)   # the same starts, laid in the lab frame
    # every one of them lies outside the tube when read in the mesh frame: radial distance t*sqrt(2/3) > R
    assert (t * np.sqrt(2.0 / 3.0) > R_TUBE).all()

    with pytest.raises(ValueError) as exc:
        simulate(n, D, _waveform(), mesh, seed=3, r0=r0_lab, require_gpu=False)
    msg = str(exc.value)
    assert f"r0: {n} of {n} starting positions contradict the pool 'intra'" in msg
    assert "Mesh declares" in msg and "own frame" in msg
    assert "index 0" in msg


def test_the_same_starts_turned_into_the_mesh_frame_are_walked_as_given():
    """The remedy the message names: the refused lab-frame starts, turned into the mesh's own frame, are the
    tube's own water again, accepted and handed to the walk unchanged."""
    mesh = _tube(orientation=U)
    R = np.asarray(acquisition_rotation(U), np.float64)
    n = 64
    lab = _axis_starts(n).astype(np.float64) @ R.T
    key = jax.random.PRNGKey(0)
    with pytest.raises(ValueError, match="own frame"):
        initial_positions(mesh, n, key, lab.astype(np.float32))
    turned = (lab @ R).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(initial_positions(mesh, n, key, turned)), turned)


def test_extra_pool_with_starts_inside_is_the_same_fault():
    """Both directions: a mesh built for the outside water given starts inside it is refused too."""
    mesh = _tube(pool="extra")
    n = 32
    r0_in = _axis_starts(n)
    with pytest.raises(ValueError, match=r"r0: \d+ of \d+ starting positions contradict the pool 'extra'"):
        initial_positions(mesh, n, jax.random.PRNGKey(0), r0_in)
    # and the outside starts the geometry declares are accepted
    rng = np.random.default_rng(2)
    r0_out = np.column_stack([rng.uniform(2e-6, 4e-6, n), rng.uniform(-1e-6, 1e-6, n),
                              rng.uniform(2e-6, 18e-6, n)]).astype(np.float32)
    out = initial_positions(mesh, n, jax.random.PRNGKey(0), r0_out)
    assert out.shape == (n, 3)


def test_a_start_on_the_wall_within_the_walk_tie_band_is_not_a_contradiction():
    """The mesh walk's tie band is _TIE = 4*_EPS (4e-7 of the box's smallest side): a start within it is
    ON the facet plane as far as the walk is concerned, so it is not refused -- while a start clearly
    outside is. Measured in float32 ulps at the wall so the band is crossed exactly."""
    mesh = _tube()
    tie = float(mesh._TIE)
    x_wall = np.float32(R_TUBE)                     # a wall vertex sits at (R, 0, z)
    ulp = np.spacing(x_wall)
    assert tie > 4 * float(ulp)                     # the band is several ulps wide

    def at_ulps(k):
        x = x_wall
        for _ in range(k):
            x = np.nextafter(x, np.float32(np.inf))
        return np.array([[x, 0.0, 10e-6]], np.float32)

    n = 4
    inside_band = np.repeat(at_ulps(3), n, axis=0)          # ~3 ulps out: inside the tie band
    outside_band = np.repeat(at_ulps(64), n, axis=0)         # ~64 ulps out: clearly outside
    key = jax.random.PRNGKey(0)
    initial_positions(mesh, n, key, inside_band)             # not refused
    with pytest.raises(ValueError, match="contradict the pool 'intra'"):
        initial_positions(mesh, n, key, outside_band)


def test_a_walk_continued_from_its_own_end_is_not_refused():
    """A restart passes the previous walk's final positions back in as r0; rounding must not refuse them."""
    mesh = _tube()
    n = 64
    w = _walk_geometry(n, D, mesh, 1e-3, 1e-4, seed=3, require_gpu=False, raw_subset=n)
    r_end = np.asarray(w.raw_positions[:, -1, :], np.float32)
    w2 = _walk_geometry(n, D, mesh, 1e-3, 1e-4, seed=4, r0=r_end, require_gpu=False, raw_subset=n)
    assert w2.raw_positions.shape == w.raw_positions.shape

    pc = PackedCylinders(np.array([1.5e-6]), np.array([[0.0, 0.0]]), 10e-6, pool="intra")
    r0 = np.asarray(pc.init_positions(n, jax.random.PRNGKey(1)), np.float32)
    w = _walk_geometry(n, D, pc, 1e-3, 1e-4, seed=3, r0=r0, require_gpu=False, raw_subset=n)
    r_end = np.asarray(w.raw_positions[:, -1, :], np.float32)
    _walk_geometry(n, D, pc, 1e-3, 1e-4, seed=4, r0=r_end, require_gpu=False, raw_subset=n)


@pytest.mark.parametrize("name", ["mesh", "packed"])
def test_a_wall_that_lets_water_through_declares_nothing(name):
    """Behind a permeable wall a walker of the named pool may end in the other water. A walk continued from there, and
    a start in the other water, are both right; behind the same wall made impermeable the start is refused."""
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.continuation import continue_walk, end_state

    def cell(permeability):
        if name == "mesh":
            trimesh = pytest.importorskip("trimesh")
            ball = trimesh.creation.icosphere(subdivisions=2, radius=2e-6)
            return Mesh(np.asarray(ball.vertices), np.asarray(ball.faces, np.int64), pool="intra", feature_radius=2e-6,
                        permeability=permeability)
        return PackedCylinders(np.array([1.5e-6]), np.array([[0.0, 0.0]]), 10e-6, pool="intra", permeability=permeability)

    n = 200
    first = _walk_geometry(n, D, cell(2e-4), 1e-3, 1e-4, seed=3, require_gpu=False, K=4, window_T=1e-3,
                           bounce_budget=64)
    pack = build_replay_pack(first, id=name, license="CC0-1.0", citation="test",
                             envelope=Envelope(name="test", band_hz=2000.0, G_max=0.3, B0_list=(), chi_max=None,
                                               rho2_max=None, max_refocusing_pulses=None))
    end = end_state(pack)[0].astype(np.float32)
    outside = np.asarray(cell(None).start_pool_ids(end)) == 0
    assert 0 < outside.sum() < n                                   # some have crossed, so the question is a real one
    assert continue_walk(pack, 1e-3, seed=4, require_gpu=False).n_walkers == n
    with pytest.raises(ValueError, match="contradict the pool 'intra'"):
        _walk_geometry(n, D, cell(None), 1e-3, 1e-4, seed=4, r0=end, require_gpu=False)


def test_each_declaring_geometry_refuses_its_wrong_water():
    """One rule, every geometry that declares a pool: packed cells, sphere unions, curved strands."""
    key = jax.random.PRNGKey(0)
    rng = np.random.default_rng(7)
    n = 16

    pc = PackedCylinders(np.array([1.5e-6]), np.array([[0.0, 0.0]]), 10e-6, pool="intra")
    out_xy = np.column_stack([rng.uniform(3e-6, 4.5e-6, n), rng.uniform(-4e-6, 4e-6, n),
                              np.zeros(n)]).astype(np.float32)
    with pytest.raises(ValueError, match="PackedCylinders declares"):
        initial_positions(pc, n, key, out_xy)

    ps = PackedSpheres(np.array([1.5e-6]), np.array([[0.0, 0.0, 0.0]]), 10e-6, pool="extra")
    in_xyz = rng.uniform(-1e-6, 1e-6, (n, 3)).astype(np.float32)
    with pytest.raises(ValueError, match="PackedSpheres declares"):
        initial_positions(ps, n, key, in_xyz)

    su = SphereUnion(np.zeros((1, 3)), np.array([2e-6]), pool="intra")
    out_s = rng.uniform(3e-6, 5e-6, (n, 3)).astype(np.float32)
    with pytest.raises(ValueError, match="SphereUnion declares"):
        initial_positions(su, n, key, out_s)

    cl = np.array([[0.0, 0.0, z] for z in np.linspace(0, 20e-6, 21)])
    cm = CurvedMyelinatedCylinder(cl, 0.5e-6, 1.0e-6, pool="myelin")
    in_lumen = np.column_stack([rng.uniform(-0.3e-6, 0.3e-6, n), rng.uniform(-0.3e-6, 0.3e-6, n),
                                rng.uniform(2e-6, 18e-6, n)]).astype(np.float32)
    with pytest.raises(ValueError, match="CurvedMyelinatedCylinder declares"):
        initial_positions(cm, n, key, in_lumen)


def test_geometries_that_declare_no_pool_check_nothing():
    """The analytic closed shapes and a packed cell at pool=None declare no single pool: starts anywhere
    are accepted, as before (the Kärger mixed initial condition lives there)."""
    from dmipy_sim import Sphere

    key = jax.random.PRNGKey(0)
    rng = np.random.default_rng(11)
    n = 8
    far = rng.uniform(3e-6, 5e-6, (n, 3)).astype(np.float32)
    initial_positions(Sphere(2e-6), n, key, far)                 # analytic sphere: no declaration

    pc = PackedCylinders(np.array([1.5e-6]), np.array([[0.0, 0.0]]), 10e-6)   # pool=None
    mixed = np.concatenate([rng.uniform(-1e-6, 1e-6, (n // 2, 3)), far[n // 2:]]).astype(np.float32)
    initial_positions(pc, n, key, mixed)
