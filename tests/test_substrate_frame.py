"""A pack's intrinsic frame (RPK.md 4.2, ``walk_params.substrate_frame``) is honoured by every posed replay: a
walk stored with its bundle along x composes exactly like the same walk stored along z, once the pack says so
(dmipy-sim#193: the CACTUS packs' bundles run along x while nothing declared it)."""
from tests._envelope import stated
import dmipy_replay.replay.so3 as _r_so3
import copy

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.engine.core import _walk_geometry
from dmipy_replay import sequences
from dmipy_replay.phantom import Grid, ODF, PackSubstrate, Peaks, Phantom
from dmipy_replay import ReplayPack, read_rpk
from dmipy_replay.replay import so3
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_sim.replay.compression import pack_position_arrays
from dmipy_replay.replay.compression import read_position_coeffs
from dmipy_replay.replay.fod import FOD


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    """The same cylinder walk twice: as stored (axis z, no frame), and rotated so its axis is x with the frame
    declared -- plus the rotated walk WITHOUT a frame, the lie the test catches."""
    g = d.PackedCylinders([1e-6], [[0.0, 0.0]], 10e-6)
    walk = _walk_geometry(600, 2e-9, g, 10e-3, 5e-4, seed=0, require_gpu=False)
    p = tmp_path_factory.mktemp("pk") / "z.rpk"
    build_replay_pack(walk, id="t/z", license="x", citation="x", K=8, out_path=str(p), **stated(of=walk))
    z = read_rpk(str(p))
    Q = _r_so3.rotation_of((1.0, 0.0, 0.0))                                  # z -> x
    C = read_position_coeffs(z.arrays, dtype=np.float64) @ Q.T           # every coefficient vector rotated
    arrays = dict(z.arrays); arrays.update(pack_position_arrays(C, np.float32))
    meta = copy.deepcopy(z.meta)
    meta.setdefault("walk_params", {})["substrate_frame"] = Q.tolist()          # d_stored = Q d_canonical, exactly
    x_declared = ReplayPack(arrays, meta)
    x_silent = ReplayPack(arrays, copy.deepcopy(z.meta))
    return z, x_declared, x_silent


def test_the_frame_is_read_from_the_pack(packs):
    z, x, _ = packs
    np.testing.assert_allclose(z.substrate_frame, np.eye(3)); np.testing.assert_allclose(z.frame_axis, [0, 0, 1])
    np.testing.assert_allclose(x.frame_axis, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(x.substrate_frame @ x.substrate_frame.T, np.eye(3), atol=1e-12)


def test_a_declared_frame_makes_the_rotated_walk_replay_like_the_original(packs):
    z, x, x_silent = packs
    Q = np.asarray(x.meta["walk_params"]["substrate_frame"])
    seq = sequences.pgse(np.eye(3), 2e-3, 5e-3, gradient_strengths=[1.0] * 3, TE=10e-3, slew_rate=1000.0)   # b ~ 1200 s/mm^2 on a 2 ms lobe
    # a rotation of the canonical frame: exact, the roll included
    for o in (_r_so3.rotation_of((0.3, 0.5, 0.81)), np.eye(3)):
        np.testing.assert_allclose(x.replay(seq, orientation=o), z.replay(seq, orientation=o), rtol=1e-5)
    # (a lab DIRECTION for the axis leaves each pack its own roll about it, and a single cylinder in a square
    # periodic cell is only 4-fold symmetric about its axis, so that route is not an equality to test here)
    # stored coordinates, no pose: the rotated walk as stored IS the original posed by Q
    np.testing.assert_allclose(x.replay(seq), z.replay(seq, orientation=Q), rtol=1e-5)
    # the composition: peaks and an ODF through the pose expansion
    grid = Grid(shape=(1, 1, 1), voxel_size_m=(1e-3,) * 3)
    n = np.array([[[[0.3, 0.5, 0.81]]]]) / np.linalg.norm([0.3, 0.5, 0.81])
    c = np.zeros((1, 1, 1, 45)); c[0, 0, 0] = FOD.watson(20.0, mu=n[0, 0, 0], lmax=8).coeffs
    out = {}
    for name, pk in (("z", z), ("x", x), ("silent", x_silent)):
        wm = PackSubstrate(pk, m0=1.0, name=name)
        out[name] = (Phantom.compose(grid, fractions={wm: np.ones((1, 1, 1))}, orientation=Peaks(n)).replay(seq)[0, 0, 0],
                     Phantom.compose(grid, fractions={wm: np.ones((1, 1, 1))}, orientation=ODF(c, basis="mrtrix3")).replay(seq)[0, 0, 0])
    for k in range(2):
        declared = np.abs(out["x"][k] - out["z"][k]).max()
        silent = np.abs(out["silent"][k] - out["z"][k]).max()
        np.testing.assert_allclose(out["x"][k], out["z"][k], rtol=5e-3)         # the declared frame: the same physics
        assert silent > 1e6 * declared and silent > 3e-3                        # undeclared: a different (wrong) tissue
        # (the contrast of one 2000-walker cylinder pack posed wrongly is realisation-dependent: 1.4 % on aarch64,
        # 0.8 % on x86 for the same fixture; the declared frame is exact to rounding on both)


# ---------------------------------------------------------------------------- the frame declared by the substrate (#194)
def test_a_strand_list_declares_its_frame_from_its_own_strands(tmp_path):
    """Three strands along x and two along y: z of the frame is the larger bundle's axis, y the other's, and the
    realisation records both bundles -- never a PCA over positions (the bisector of a crossing)."""
    from dmipy_sim.io.strands import write_strands
    from dmipy_sim.spec import strands_spec
    from dmipy_sim.replay.bank import frame_of_spec
    r = 1e-6
    along_x = [np.array([[-5e-6, y, 0.0], [5e-6, y, 0.0]]) for y in (-3e-6, 0.0, 3e-6)]
    along_y = [np.array([[x, -5e-6, 0.0], [x, 5e-6, 0.0]]) for x in (-2e-6, 2e-6)]
    p = tmp_path / "cross.txt"
    write_strands(str(p), along_x + along_y, [r] * 5, 20e-6)
    spec = strands_spec(str(p), g_ratio=None)
    F = frame_of_spec(spec)
    assert abs(abs(F[:, 2] @ [1, 0, 0]) - 1) < 1e-9 and abs(abs(F[:, 1] @ [0, 1, 0]) - 1) < 1e-9
    assert np.linalg.det(F) > 0 and np.allclose(F @ F.T, np.eye(3))
    b = spec.realisation["bundles"]
    assert [x["n_strands"] for x in b] == [3, 2] and abs(abs(np.dot(b[1]["axis"], [0, 1, 0])) - 1) < 1e-9


def test_an_analytic_geometry_is_walked_in_its_own_frame_and_the_pack_says_so():
    """A cylinder posed along x is walked along z of its own frame: its spec's frame axis is z, the pose is in the
    provenance, and a pack built from its walk declares the identity frame -- the pose is a replay knob."""
    g = d.Cylinder(radius=2e-6, orientation=(1, 0, 0))
    assert np.allclose(g.spec.frame.axis, [0, 0, 1]) and any("pose" in t for t in g.spec.provenance["transformations"])
    walk = _walk_geometry(200, 2e-9, g, 4e-3, 5e-4, seed=1, require_gpu=False, raw_subset=200)
    P = np.asarray(walk.raw_positions)
    assert (np.hypot(P[..., 0], P[..., 1]) < 2e-6).all()                               # confined in x-y, free along z
    pk = build_replay_pack(walk, id="t/x", license="x", citation="x", K=4, **stated(of=walk))
    F = np.asarray(pk.meta["walk_params"]["substrate_frame"])
    assert np.allclose(F, np.eye(3)) and np.allclose(pk.frame_axis, [0, 0, 1])


@pytest.mark.parametrize("kind", ["random", "rotated", "rotated-degenerate"])
def test_frame_eigenpairs_match_eigh(kind):
    from dmipy_sim.replay.bank import _frame_eigenpairs

    rng = np.random.default_rng(42)
    for _ in range(128):
        a = rng.standard_normal((3, 3))
        if kind == "random":
            covariance = a @ a.T
        else:
            rotation, _ = np.linalg.qr(a)
            spectrum = rng.uniform(0.1, 1.0, 3)
            if kind == "rotated-degenerate":
                spectrum[1] = spectrum[0]
            covariance = (rotation * spectrum) @ rotation.T
        covariance = (covariance + covariance.T) / (2 * np.trace(covariance))

        values, vectors = _frame_eigenpairs(covariance)
        reference, _ = np.linalg.eigh(covariance)
        # Unit trace bounds the scale by one. Allow a few float64 epsilons for both eigensolvers.
        np.testing.assert_allclose(values, reference, rtol=0, atol=1e-15)
        np.testing.assert_allclose(covariance @ vectors, vectors * values, rtol=0, atol=1e-15)
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), rtol=0, atol=2e-15)


def test_a_declared_frame_the_walk_contradicts_is_refused_at_build():
    """The bundle runs along z; a frame that says x is refused with the angle, a frame that says z is written,
    and a sphere walk (no dominant axis) declares nothing to contradict."""
    from dmipy_replay.replay.field import frame_from_axis
    from dmipy_sim.replay.bank import check_frame_against_walk
    g = d.Cylinder(radius=1e-6, orientation=(0, 0, 1))                    # intra-axonal: free along z, restricted across
    walk = _walk_geometry(400, 2e-9, g, 6e-3, 5e-4, seed=2, require_gpu=False)
    with pytest.raises(ValueError, match="principal displacement axis"):
        build_replay_pack(walk, id="t/wrong", license="x", citation="x", K=4, substrate_frame=frame_from_axis((1, 0, 0)), **stated(of=walk))
    pk = build_replay_pack(walk, id="t/right", license="x", citation="x", K=4, substrate_frame=np.eye(3), **stated(of=walk))
    assert np.allclose(pk.frame_axis, [0, 0, 1])
    rng = np.random.default_rng(0)
    iso = np.cumsum(rng.normal(size=(300, 20, 3)), axis=1) * 1e-7
    assert check_frame_against_walk(iso, np.eye(3)) == 0.0


def test_a_walker_held_still_says_nothing_about_the_frame():
    """Walkers that did not move (held still over the window, as branches before their start) are not read: the check
    of the moving walkers with any number of held ones beside them is the check of the moving walkers alone. Read as
    samples, 50 held walkers per moving one shrink the principal axis's sampling allowance to the 5 deg floor, and
    this realisation's 50 moving walkers, 13.1 deg off their oblique bundle axis by their own noise, would be refused."""
    from dmipy_replay.replay.field import frame_from_axis
    from dmipy_sim.replay.bank import check_frame_against_walk
    rng = np.random.default_rng(4)
    moving = rng.normal(size=(50, 3)) * np.array([0.55, 0.55, 1.0]) * 1e-6
    ends = np.stack([np.zeros_like(moving), moving], axis=1)                 # (n, 2, 3): start and end
    held = np.repeat(rng.normal(size=(2500, 1, 3)) * 1e-6, 2, axis=1)     # start == end
    frame = frame_from_axis([1, 2, 3])
    alone = check_frame_against_walk(ends @ frame.T, frame)
    assert check_frame_against_walk(np.concatenate([ends, held]) @ frame.T, frame) == alone > 5.0


def test_a_user_declared_frame_10deg_off_is_still_refused_after_the_walk():
    """A hand-declared frame carries no ``frame.source`` (#538): it is checked by name, against the walk's own
    principal displacement axis, exactly as #194 requires -- 10 deg off a straight cylinder's axis is refused."""
    from dmipy_replay.replay.field import frame_from_axis
    g = d.Cylinder(radius=1e-6, orientation=(0, 0, 1))
    assert g.spec.frame.source is None
    walk = _walk_geometry(300, 2e-9, g, 6e-3, 5e-4, seed=2, require_gpu=False)
    theta = np.radians(10.0)
    tilted = frame_from_axis([np.sin(theta), 0.0, np.cos(theta)])
    with pytest.raises(ValueError, match="the walk's principal displacement axis"):
        build_replay_pack(walk, id="t/tilted10", license="x", citation="x", K=4, substrate_frame=tilted, **stated(of=walk))


# ---------------------------------------------------------------------------- the structural frame of a curved tube (#538)
def test_a_curved_tubes_structural_frame_builds_despite_the_walks_own_drifting_axis():
    """dmipy-sim#538: a CurvedCylinder's frame is derived by spec_of from its centerline, not declared by hand,
    so it is marked ``frame.source = "structural"`` and build_replay_pack checks it against that shape (the
    structural check, 0 deg here), never against the walk's own principal displacement axis -- which drifts
    away from the structural axis as the walk gets longer in a curved tube (a geometric fact, not a bug) and
    on this short, small walk is already more than the walk-check's 5 deg tolerance, proving the walk-check was
    not the one applied."""
    from dmipy_sim.replay.bank import check_frame_against_walk
    t = np.linspace(0.0, 1.0, 40)
    line = np.column_stack([5e-6 * np.sin(2 * np.pi * t), np.zeros_like(t), 40e-6 * t - 20e-6])
    g = d.CurvedCylinder(line, 2e-6)
    assert g.spec.frame.source == "structural" and np.allclose(g.spec.frame.axis, [0, 0, 1], atol=1e-6)
    walk = _walk_geometry(300, 2e-9, g, 5e-3, 5e-4, seed=2, require_gpu=False, raw_subset=300)
    walk_angle = check_frame_against_walk(np.asarray(walk.raw_positions), np.eye(3))
    assert walk_angle > 5.0                            # the walk-based check would have refused this walk
    pk = build_replay_pack(walk, id="t/curved-structural", license="x", citation="x", K=4, **stated(of=walk))
    assert np.allclose(pk.frame_axis, [0, 0, 1], atol=1e-5)


def test_a_hand_edited_structural_frame_is_refused_before_the_walk():
    """A structural frame disagreeing with the shape it was derived from is refused by the STRUCTURAL check
    (dmipy-sim#538): it reads only the spec's swept_polyline centerline, never the trajectory, so a walk far
    too short/small for the walk-based check to say anything (5 walkers, one step) is still refused."""
    import dataclasses
    from dmipy_replay.spec.substrate import Frame
    t = np.linspace(0.0, 1.0, 40)
    line = np.column_stack([5e-6 * np.sin(2 * np.pi * t), np.zeros_like(t), 40e-6 * t - 20e-6])
    g = d.CurvedCylinder(line, 2e-6)
    bad_spec = dataclasses.replace(g.spec, frame=Frame([1.0, 0.0, 0.0], source="structural"))
    walk = _walk_geometry(5, 2e-9, g, 1e-4, 1e-4, seed=0, require_gpu=False)
    walk = dataclasses.replace(walk, spec=bad_spec)
    with pytest.raises(ValueError, match="length-weighted tangent axis"):
        build_replay_pack(walk, id="t/bad-structural", license="x", citation="x", K=4, **stated(of=walk))


_CACTUS_BUNDLE = __import__("os").environ.get("DMIPY_SIM_TEST_CACTUS_BUNDLE", "")


@pytest.mark.skipif(not (_CACTUS_BUNDLE and __import__("os").path.isdir(_CACTUS_BUNDLE)),
                    reason="set DMIPY_SIM_TEST_CACTUS_BUNDLE to a CACTUS bundle directory")
def test_the_cactus_run_declares_its_bundle_along_x():
    from dmipy_sim.spec import cactus_spec
    from dmipy_sim.replay.bank import frame_of_spec
    spec = cactus_spec(_CACTUS_BUNDLE)
    F = frame_of_spec(spec)
    assert np.degrees(np.arccos(abs(F[:, 2] @ [1, 0, 0]))) < 2.0
    assert len(spec.realisation["bundles"]) == 1
