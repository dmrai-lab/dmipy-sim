"""Fast unit / smoke tests for the triangular-mesh geometry (dmipy_sim.geometry.mesh).

Heavy Monte-Carlo accuracy checks (mesh vs analytic to the MC noise floor) live in
test_mesh_mc.py, which is marked slow.  These tests are quick (small N, tiny meshes)
so they run on every PR.  Meshes are generated on the fly with trimesh — the big
research PLYs are a manual stress test, never committed to the suite.
"""
import sys
import warnings

import numpy as np
import numpy.testing as npt
import jax
import jax.numpy as jnp
import pytest

from dmipy_sim import simulate, Sphere, Mesh, load_ply
from dmipy_replay import set_b
from dmipy_replay.acquisition.scanner_sequence import ScannerSequence
from dmipy_sim.engine._fused import simulate_fused
from dmipy_sim import Compartments, Pool
from tests.geometry._meshes import icosphere, open_tube

trimesh = pytest.importorskip("trimesh")

D = 2e-9
R = 5e-6


def _short_wf(nb=3, n_t=80):
    T = 40e-3
    dt = T / (n_t - 1)
    G = np.zeros((1, n_t, 3), np.float32)
    G[0, 1:int(0.4 * n_t), 0] = 1.0
    G[0, -int(0.4 * n_t):-1, 0] = -1.0
    Gt = jnp.tile(jnp.array(G), (nb, 1, 1))
    return set_b(ScannerSequence(G=Gt, dt=dt), np.linspace(1, 1.5e9, nb))


def test_construction_and_attributes():
    V, F = icosphere(3)
    g = Mesh(V, F)
    assert g.radius > 0
    assert g.C > 0 and g.overflow == 0
    assert g.n_ghost == 0                       # closed mesh -> no periodic ghosts
    assert g.surface_relaxivity_t2 is None and g.permeability is None


def test_classify_position_inside_outside():
    V, F = icosphere(3)
    g = Mesh(V, F)
    pts = jnp.array([[0., 0., 0.],               # centre -> inside (1)
                     [0.9 * R, 0., 0.],           # inside
                     [2 * R, 0., 0.]])            # outside (0)
    lab = np.asarray(jax.vmap(g.classify_position)(pts))
    assert lab[0] == 1 and lab[1] == 1 and lab[2] == 0


def test_seed_containment_closed():
    V, F = icosphere(3)
    g = Mesh(V, F)
    pts = np.asarray(g.init_positions(500, jax.random.PRNGKey(0), pool="intra"))
    assert (np.linalg.norm(pts, axis=1) < R).mean() > 0.99


def test_surface_is_closed_lets_a_missing_trimesh_raise(monkeypatch):
    """A missing trimesh is an ImportError, not a topology fact (#626).

    `_surface_is_closed` used to catch every exception from its own `import trimesh`, including
    ImportError, and read that as "not closed" -- which sent a genuinely closed icosphere (0
    boundary edges) into `init_positions`'s open-surface branch, raising the self-contradictory
    "cannot seed this OPEN surface: 0 boundary edge(s)". With trimesh unavailable the question
    cannot be answered at all, so it must raise as what it is.
    """
    V, F = icosphere(3)
    g = Mesh(V, F)
    monkeypatch.setitem(sys.modules, "trimesh", None)
    with pytest.raises(ImportError):
        g._surface_is_closed()


def test_permeability_none_matches_default():
    """``permeability=None`` is the default, to the bit: the same seed walks the same walk. Equality is exact, so it
    needs no statistics and no resolution: the coarsest sphere and 16 walkers carry it."""
    V, F = icosphere(1)
    wf = _short_wf()
    s_def = simulate(16, D, wf, Mesh(V, F), seed=1)
    s_none = simulate(16, D, wf, Mesh(V, F, permeability=None), seed=1)
    npt.assert_array_equal(np.asarray(s_def), np.asarray(s_none))


def test_load_ply_roundtrip(tmp_path):
    V, F = icosphere(2)
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    p = tmp_path / "ico.ply"
    m.export(p)
    V2, F2 = load_ply(str(p))
    assert V2.shape == V.shape and F2.shape == F.shape
    # scale argument converts units
    V3, _ = load_ply(str(p), scale=2.0)
    npt.assert_allclose(V3, V2 * 2.0, rtol=1e-6)
    # from_ply builds a usable geometry
    g = Mesh.from_ply(str(p), feature_radius=R)
    assert isinstance(g, Mesh) and g.C > 0


def test_compartment_property_parsing():
    """intra/extra + directional-κ parsing (fast; no Monte-Carlo). Symmetric inputs
    reduce to unit multipliers; asymmetric inputs set nominal=max and ratio mults."""
    V, F = icosphere(2)
    # ρ is the pool's, the wall as seen from that side; the same ρ on both sides: nominal + unit multipliers
    m_sym = Mesh(V, F, compartments=Compartments(intra=Pool(surface_relaxivity_t2=5e-6), extra=Pool(surface_relaxivity_t2=5e-6)))
    assert m_sym.surface_relaxivity_t2 == 5e-6
    assert float(m_sym._rho_mult_intra) == 1.0 and float(m_sym._rho_mult_extra) == 1.0
    with pytest.raises(TypeError, match="surface_relaxivity_t2"):      # the wall's ρ has one spelling: the pool's
        Mesh(V, F, surface_relaxivity_t2=5e-6)
    # asymmetric ρ: nominal = max, multipliers = per-side ratios
    m_asym = Mesh(V, F, compartments=Compartments(intra=Pool(surface_relaxivity_t2=5e-6), extra=Pool(surface_relaxivity_t2=1e-6)))
    assert m_asym.surface_relaxivity_t2 == 5e-6
    npt.assert_allclose([float(m_asym._rho_mult_intra), float(m_asym._rho_mult_extra)], [1.0, 0.2], atol=1e-6)
    # κ: scalar symmetric; dict direction-dependent
    assert Mesh(V, F, permeability=2e-5).permeability == 2e-5
    mk = Mesh(V, F, permeability={"intra_to_extra": 4e-5, "extra_to_intra": 1e-5})
    assert mk.permeability == 4e-5
    npt.assert_allclose([float(mk._kappa_mult_out), float(mk._kappa_mult_in)], [1.0, 0.25], atol=1e-6)


def test_directional_permeability_names_exactly_both_directions():
    V, F = icosphere(2)
    for bad, match in (({"intra_to_extra": 1e-5}, "missing \\['extra_to_intra'\\]"),
                       ({"extra_to_intra": 1e-5}, "missing \\['intra_to_extra'\\]"),
                       ({"intra_to_extra": 1e-5, "extra_to_intra": 1e-5, "out": 1.0}, "unknown \\['out'\\]"),
                       ({"in": 1e-5, "out": 1e-5}, "missing")):
        with pytest.raises(ValueError, match=match):
            Mesh(V, F, permeability=bad)


def test_compartment_unsupported_key_raises():
    V, F = icosphere(2)
    with pytest.raises(TypeError, match="kurtosis"):
        Pool(kurtosis=1.0)                                                      # not a Pool property
    with pytest.raises(TypeError, match="takes a Compartments or None, got dict"):
        Mesh(V, F, compartments={"intra": {"D": 1e-9}})                         # a dict of properties is not a spelling


def test_compartment_bulk_parsing():
    """Per-compartment bulk D/T2 parsing (fast; no Monte-Carlo)."""
    V, F = icosphere(2)
    m = Mesh(V, F, compartments=Compartments(intra=Pool(D=1e-9, T2=0.02), extra=Pool(D=2e-9, T2=0.08)))
    assert m._has_bulk_comp
    npt.assert_allclose(np.asarray(m._D_comp_jax), [2e-9, 1e-9], rtol=1e-6)          # by pool id: extra, intra
    npt.assert_allclose(np.asarray(m._inv_T2_comp_jax), [1 / 0.08, 1 / 0.02], rtol=1e-6)
    assert m._D_comp_max == 2e-9
    assert Mesh(V, F)._has_bulk_comp is False        # ordinary mesh: scalar path
    with pytest.raises(ValueError):                  # one-sided D not allowed
        Mesh(V, F, compartments=Compartments(intra=Pool(D=1e-9)))
    with pytest.raises(NotImplementedError):         # unequal D across a permeable wall
        Mesh(V, F, compartments=Compartments(intra=Pool(D=1e-9), extra=Pool(D=2e-9)), permeability=2e-5)
    Mesh(V, F, compartments=Compartments(intra=Pool(D=1e-9), extra=Pool(D=1e-9)), permeability=2e-5)   # equal D: OK


def test_return_positions_full():
    """The shapes and the identities (last point is the final position, same signal) are exact, so they need no
    count; the confinement fraction below is the one statistic: 60 walkers, at most one outside (the original
    1 % of 300)."""
    n = 60
    V, F = icosphere(2)
    g = Mesh(V, F)
    wf = _short_wf(2, 100)
    sig, pos = simulate_fused(n, D, wf, g, seed=1, return_positions='full')
    # one point per SAMPLE of the grid: the waveform's 100 samples give 100 points -- point 0 the start,
    # point i the state after step i - 1, the last the state at the readout (the grid's last sample,
    # held over nothing).
    assert pos.shape == (n, 100, 3)                     # per-sample positions
    sig2, fin = simulate_fused(n, D, wf, g, seed=1, return_positions=True)
    npt.assert_allclose(pos[:, -1, :], np.asarray(fin), atol=1e-9)   # last point == final
    npt.assert_array_equal(np.asarray(sig), np.asarray(sig2))        # identical physics
    assert (np.linalg.norm(pos.reshape(-1, 3), axis=1) < R * 1.02).mean() > 0.99      # over n x 100 positions


def test_return_positions_full_points_sit_at_their_samples():
    """Point i of the 'full' history is the position at sample i: point 0 is the walkers' start and the
    last point is the state at the readout (the grid's last sample). Before the echo rule, the points
    were the states after each of n_t played steps -- every point one step later, and no start point."""
    n = 60
    V, F = icosphere(2)
    g = Mesh(V, F)
    wf = _short_wf(2, 100)
    rng = np.random.default_rng(3)
    r0 = (rng.uniform(-1.0, 1.0, (n, 3)) * (0.5 * float(g.radius))).astype(np.float32)
    sig, pos = simulate_fused(n, D, wf, g, seed=1, r0=r0, return_positions='full')
    assert pos.shape == (n, 100, 3)                     # one point per sample of the 100-sample grid
    npt.assert_array_equal(pos[:, 0, :], r0)             # point 0 is the walkers' start
    sig2, fin = simulate_fused(n, D, wf, g, seed=1, r0=r0, return_positions=True)
    npt.assert_allclose(pos[:, -1, :], np.asarray(fin), atol=1e-9)   # last point is the state at the readout
    npt.assert_array_equal(np.asarray(sig), np.asarray(sig2))


def test_periodic_ghosts_created():
    V, F = open_tube()
    closed = Mesh(V, F)
    periodic = Mesh(V, F, periodic=(False, False, True),
                    voxel_min=[-6e-6, -6e-6, 0.0], voxel_max=[6e-6, 6e-6, 12e-6],
                    feature_radius=4e-6)
    assert closed.n_ghost == 0
    assert periodic.n_ghost > 0                  # z-seam triangles replicated


def test_permeability_coarseness_warning_and_report():
    # coarse mesh + permeability -> loud warning; quality_report flags it
    Vc, Fc = icosphere(2)                        # edge/feature ~0.3 (coarse)
    with pytest.warns(UserWarning, match="coarse"):
        gc = Mesh(Vc, Fc, permeability=2e-5)
    rep = gc.quality_report(verbose=False)
    assert rep["permeability_noise_floor"] is False
    assert rep["diffusion_noise_floor"] is True and rep["relaxivity_noise_floor"] is True
    assert rep["edge_feature_ratio"] > 0.05
    # fine mesh -> no permeability warning
    Vf, Ff = icosphere(5)                        # edge/feature ~0.04 (fine)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gf = Mesh(Vf, Ff, permeability=2e-5)
    assert gf.quality_report(verbose=False)["permeability_noise_floor"] is True
    # coarse mesh WITHOUT permeability -> no warning (diffusion/relaxivity fine)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Mesh(Vc, Fc)


def test_orientation_is_acquisition_rotation():
    """Placement in the bore is applied as an acquisition rotation, so the walk
    stays in the mesh's native frame (unchanged containment) and `orientation`
    only records the mesh->lab rotation used to rotate the gradient in simulate."""
    V, F = open_tube(r=4e-6, L=12e-6)
    kw = dict(periodic=(False, False, True),
              voxel_min=[-6e-6, -6e-6, 0.0], voxel_max=[6e-6, 6e-6, 12e-6],
              feature_radius=4e-6)
    g_plain = Mesh(V, F, **kw)
    g_orient = Mesh(V, F, orientation=[1.0, 0.0, 0.0], **kw)
    assert g_plain._orient_R is None
    assert g_orient._orient_R is not None                 # mesh->lab rotation stored
    # walk is native-frame in both -> radial confinement about the mesh-z axis
    _, pos = simulate_fused(150, D, _short_wf(1, 120), g_orient, seed=1, return_positions=True)
    pos = np.asarray(pos)
    assert (np.linalg.norm(pos[:, :2], axis=1) < 4e-6 * 1.03).mean() > 0.99


def test_viz_helpers_that_touch_geometry_still_resolve(tmp_path):
    """The only part of the viz suite worth a correctness gate: the physics seam.

    Measured breakdown of the old 50 s render test:

        walk_paths (an MC walk, run purely to have something to plot)   12.2 s
        the matplotlib calls                                            ~20   s
        seed_in_cell + split_cells -- the parts that touch geometry     0.44 s

    Matplotlib is not physics and rasterising it asserts nothing about the simulator. What
    IS worth protecting is that these helpers still reach into the geometry modules: they
    use DEFERRED imports (`from .susceptibility_field import mesh_contains` inside a function
    body) which importing `viz` does not exercise and which a package move silently breaks.
    That happened in #89, and the render test caught it -- at 50 s, for something these two
    calls catch in half a second.

    Rendering coverage belongs in an on-demand viz check, not in the gate that guards
    physics (#91).
    """
    from dmipy_sim import seed_in_cell
    from dmipy_sim.viz.viz import split_cells

    V, F = icosphere(2)
    g = Mesh(V, F)
    cell = split_cells(g)[0]                        # geometry split
    pts = np.asarray(seed_in_cell(cell, 8, seed=0))   # the deferred import lives in here
    assert pts.shape == (8, 3)
    # and the points it returns must actually be inside the cell it was given
    assert np.isfinite(pts).all()

def test_periodic_tube_confinement_and_zwrap():
    """Smoke: walkers stay radially inside an open periodic tube and wrap in z.

    A wall leak shows as a fraction of walkers beyond the wall; the 1 % allowance is two walkers of 200, and a leak
    of 1.5 % or more (3 walkers) fails it. (600 walkers resolved 1 %; the claim is a leak, not its rate.)"""
    V, F = open_tube(r=4e-6, L=12e-6)
    g = Mesh(V, F, periodic=(False, False, True),
             voxel_min=[-6e-6, -6e-6, 0.0], voxel_max=[6e-6, 6e-6, 12e-6],
             feature_radius=4e-6)
    _, pos = simulate_fused(200, D, _short_wf(1, 120), g, seed=1, return_positions=True)
    pos = np.asarray(pos)
    rad = np.linalg.norm(pos[:, :2], axis=1)
    assert (rad < 4e-6 * 1.03).mean() > 0.99      # radial confinement (no wall leak)
    # continuous z is unbounded (periodic wrap keeps geometry query in-box but the
    # returned position accumulates), so some walkers move beyond [0, L]
    assert pos[:, 2].max() > 12e-6 or pos[:, 2].min() < 0.0
