"""An interior walker of ``PackedCurvedCylinders`` keeps to the tube it started in, also where two tubes overlap.

The label is set once at the walker's start (the one tube holding it, else one DRAWN from the walker's own key by
``fold_in``, which does not advance its stream) and rides the engine's per-walker ``side`` slot through every step,
both bounces and the tie rule. Without overlaps it is the tube the walker was always deepest in, so nothing moves.
"""
import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.engine.adaptive import simulate_trajectories_adaptive
from dmipy_sim.engine.core import _walk_geometry
from dmipy_replay import pgse
from dmipy_sim.geometry.curved_cylinder import STEP_FRACTION
from dmipy_sim.math.step_law import LONGEST_STEP

D = 2e-9
R = 2e-6
L = 100e-6


def _crossing(overlap=0.1, theta_deg=8.0, interior=True, second=True):
    """Two straight tubes of radius R crossing at a shallow angle, their axes ``(2 - overlap) R`` apart where
    they pass: the first along z through the origin, the second tilted by ``theta`` in the x-z plane."""
    th = np.deg2rad(theta_deg)
    dy = (2.0 - overlap) * R
    a = np.array([[0.0, 0.0, -L], [0.0, 0.0, L]])
    u = np.array([np.sin(th), 0.0, np.cos(th)])
    b = np.array([0.0, dy, 0.0]) + np.array([-L * u, L * u])
    return d.PackedCurvedCylinders([a, b] if second else [a], [R] * (2 if second else 1), interior=interior)


def _starts(n, seed=0, z=(-12e-6, -6e-6)):
    """``n`` points inside the first tube, far from the crossing (the second tube is more than R away)."""
    rng = np.random.default_rng(seed)
    rad = 0.9 * R * np.sqrt(rng.uniform(size=n)); ph = rng.uniform(0, 2 * np.pi, n)
    # on the side of the first tube away from the second (which lies towards +y), so that no start is in the lens
    return np.column_stack([rad * np.cos(ph), -np.abs(rad * np.sin(ph)), rng.uniform(*z, n)]).astype(np.float32)


def _keys(n, seed=1):
    return np.random.default_rng(seed).integers(0, 2 ** 32, (n, 2), dtype=np.uint64).astype(np.uint32)


def test_the_start_is_drawn_among_the_tubes_that_hold_it_and_only_then():
    g = _crossing()
    n = 6000
    # the point between the axes, in the lens both tubes hold
    lens = np.tile(np.array([0.0, 0.95 * R, 0.0], np.float32), (n, 1))
    assert g.classify_positions_exact(lens[:1])[0] > 0
    t = np.asarray(g.start_tubes(lens, _keys(n)))
    assert set(np.unique(t)) == {0, 1}
    assert abs(t.mean() - 0.5) < 4 * 0.5 / np.sqrt(n)                  # each with the same chance
    # one holding tube: its own, whatever the keys (no random number matters)
    one = _starts(n)
    assert (np.asarray(g.start_tubes(one, _keys(n, 1))) == 0).all()
    assert (np.asarray(g.start_tubes(one, _keys(n, 2))) == 0).all()


def test_the_draw_does_not_advance_the_walkers_stream():
    # fold_in derives a key: the walker's own key is unchanged by the draw, so its steps are the steps they were
    import jax
    g = _crossing()
    k = _keys(1)[0]
    before = np.asarray(jax.random.split(k)[1])
    g.start_tubes(np.array([[0.0, 0.95 * R, 0.0]], np.float32), k[None, :])
    assert (np.asarray(jax.random.split(k)[1]) == before).all()


def _walk(g, n=300, T=0.004, adaptive=False, **kw):
    f = simulate_trajectories_adaptive if adaptive else _walk_geometry
    return f(n, D, g, T, 2.5e-4, seed=7, require_gpu=False, r0=_starts(n, z=(-5e-6, -2.5e-6)), raw_subset=n, **kw)


@pytest.mark.parametrize("adaptive", [False, True])
def test_no_walker_ends_in_the_other_tube(adaptive):
    g = _crossing()
    w = _walk(g, adaptive=adaptive)
    lone = _crossing(second=False)
    end = np.asarray(w.raw_positions)[:, -1]
    assert (np.asarray(lone.classify_positions_exact(end)) > 0).all()          # every walker ends in the tube it started in
    assert w.work["tube_exits"] == 0 and isinstance(w.work["tube_exits"], int)
    # the walk reaches the crossing (it could have leaked) -- without this the check has no teeth
    reached = (np.abs(np.asarray(w.raw_positions)[:, :, 2]) < 2 * R).any(1).sum()
    assert reached > 100


@pytest.mark.parametrize("kind", ["gaussian", "grazing"])
@pytest.mark.parametrize("own", [0, 1])
def test_every_step_from_the_lens_ends_in_the_own_tube(own, kind):
    """Single steps from points both tubes hold, in both bounces and the tie rule: the walker ends inside the tube it
    carries, whichever tube it is deepest in on the way. ``grazing``: points within a hundredth of a radius of the
    first tube's wall, in the lens, stepped nearly along the wall -- a path that leaves and is mirrored back in more than
    once, so that the second bounce starts at a wall point the second tube holds deeper than the first."""
    import jax, jax.numpy as jnp
    g = _crossing()
    n = 20000
    rng = np.random.default_rng(10 + own)
    z = rng.uniform(-8e-6, 8e-6, n)
    phi = np.deg2rad(rng.uniform(70.0, 110.0, n))              # about the first axis, towards the second tube (+y)
    rho = R * (1.0 - rng.uniform(1e-3, 0.03 if kind == "grazing" else 0.15, n))
    pts = np.column_stack([rho * np.cos(phi), rho * np.sin(phi), z]).astype(np.float32)
    h0 = np.asarray(jax.vmap(lambda p: g.holds_tube(p, 0))(jnp.asarray(pts)))
    h1 = np.asarray(jax.vmap(lambda p: g.holds_tube(p, 1))(jnp.asarray(pts)))
    keep = h0 & h1
    pts, phi = pts[keep], phi[keep]
    assert len(pts) > 1000
    longest = LONGEST_STEP * R / STEP_FRACTION       # the longest step of the family's rule, which the wall's gather covers
    if kind == "gaussian":
        raw = rng.normal(size=pts.shape) * R
    else:
        t_hat = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros(len(phi))]); r_hat = np.column_stack([np.cos(phi), np.sin(phi), np.zeros(len(phi))])
        raw = (rng.uniform(-1, 1, (len(phi), 1)) * t_hat + rng.uniform(-0.1, 0.25, (len(phi), 1)) * r_hat
               + np.array([0.0, 0.0, 1.0]) * rng.uniform(-0.5, 0.5, (len(phi), 1))) * longest
    nrm = np.linalg.norm(raw, axis=1, keepdims=True)
    steps = jnp.asarray((raw * np.minimum(1.0, longest / nrm)).astype(np.float32))
    k0 = jax.random.PRNGKey(0)
    hit = jax.vmap(lambda r, s_: g._wall(r, s_, 0.0, 0.0, k0, jnp.int32(own)))(jnp.asarray(pts), steps)
    held = np.asarray(jax.vmap(lambda p: g.holds_tube(p, own))(hit.r))
    assert held.all(), (~held).sum()
    # and exactly the step of that tube alone: where the walker carries its tube, the other tube is no part of its wall,
    # in the first bounce, the second and the closing rule (the guard's count is a stress this fixture puts on any tube)
    lone = d.PackedCurvedCylinders([g.centerlines[own]], [R], interior=True)
    ref = jax.vmap(lambda r, s_: lone._wall(r, s_, 0.0, 0.0, k0, jnp.int32(0)))(jnp.asarray(pts), steps)
    np.testing.assert_array_equal(np.asarray(hit.r), np.asarray(ref.r))
    np.testing.assert_array_equal(np.asarray(hit.illegal), np.asarray(ref.illegal))


def test_the_exterior_walker_is_unchanged_and_states_no_tube_count():
    g = _crossing(interior=False)
    assert not g.carries_tube
    w = _walk_geometry(50, D, g, 1e-3, 2.5e-4, seed=3, require_gpu=False,
                       r0=g.sample_outside(50, np.random.default_rng(0)).astype(np.float32))
    assert w.work["tube_exits"] is None


def test_the_signal_along_and_across_is_the_lone_tubes():
    n = 300
    wf = pgse([[0, 0, 1], [1, 0, 0]], 0.002, 0.004, bvalues=[1e8, 1e8], n_t=120)
    r0 = _starts(n, z=(-3e-6, 3e-6))
    s2 = d.simulate(n_walkers=n, diffusivity=D, waveform=wf, geometry=_crossing(), seed=4, r0=r0)
    s1 = d.simulate(n_walkers=n, diffusivity=D, waveform=wf, geometry=_crossing(second=False), seed=4, r0=r0)
    assert np.abs(np.asarray(s2) - np.asarray(s1)).max() < 3 * 0.5 / np.sqrt(n)


def test_a_chain_with_a_joint_passes_its_joint():
    # one tube of two segments with a 25 degree joint: water crosses it as in the straight tube of the same length
    n = 400
    th = np.deg2rad(25.0)
    bent = np.array([[0.0, 0.0, -L], [0.0, 0.0, 0.0], [L * np.sin(th), 0.0, L * np.cos(th)]])
    straight = np.array([[0.0, 0.0, -L], [0.0, 0.0, L]])
    r0 = _starts(n, z=(-3e-6, -0.5e-6))
    past = []
    for cl in (bent, straight):
        g = d.PackedCurvedCylinders([cl], [R], interior=True)
        w = _walk_geometry(n, D, g, 0.004, 2.5e-4, seed=2, require_gpu=False, r0=r0, raw_subset=n)
        past.append(float((np.asarray(w.raw_positions)[:, -1, 2] > 0).mean()))
        assert w.work["tube_exits"] == 0
    assert past[0] > 0.3 and abs(past[0] - past[1]) < 0.05


def test_without_overlaps_the_carried_tube_is_the_deepest_one():
    # tubes that do not touch: the label gives the step it always had, bit for bit
    import jax, jax.numpy as jnp
    from dmipy_sim.engine import backends
    g = backends.parity_cases()["strands_intra"]()
    assert not g.tubes_overlap()
    pts = g.sample_inside(300, np.random.default_rng(0)).astype(np.float32) * np.float32(0.5)
    pts = pts[np.asarray(g.classify_positions_exact(pts)) > 0]
    keys = jnp.asarray(_keys(len(pts)))
    tubes = g.start_tubes(pts, keys)
    steps = jnp.asarray(np.random.default_rng(1).normal(size=pts.shape).astype(np.float32) * 1.5e-6)
    k0 = jax.random.PRNGKey(0)
    free = jax.vmap(lambda r, s: g._wall(r, s, 0.0, 1.0, k0).r)(jnp.asarray(pts), steps)
    kept = jax.vmap(lambda r, s, t: g._wall(r, s, 0.0, 1.0, k0, t).r)(jnp.asarray(pts), steps, tubes)
    np.testing.assert_array_equal(np.asarray(free), np.asarray(kept))


def test_tubes_overlap_is_exact_for_small_packs():
    assert _crossing(overlap=0.1).tubes_overlap()
    assert not _crossing(overlap=-0.5).tubes_overlap()
    assert not _crossing(second=False).tubes_overlap()


def test_a_cut_into_batches_and_windows_keeps_the_label():
    """The walk cut in pieces -- batches of walkers, storage windows, and the adaptive producer with both --
    labels every walker as the whole walk does, and no walker ends in the tube it did not start in. The tubes overlap by
    half a radius and the walkers start at the crossing, so that many are in the lens at the cut."""
    g = _crossing(overlap=0.5)
    lone = _crossing(overlap=0.5, second=False)
    n = 120
    r0 = _starts(n, z=(-4e-6, 4e-6))

    def walk(adaptive=False, **kw):
        f = simulate_trajectories_adaptive if adaptive else _walk_geometry
        return f(n, D, g, 0.002, 2.5e-4, seed=7, require_gpu=False, r0=r0, raw_subset=n, **kw)

    whole = walk(walker_batch_size=n)
    pieces = walk(walker_batch_size=50)                       # cut between batches
    wins = walk(walker_batch_size=n, window_T=0.001)           # cut between storage windows (at 1 ms)
    adaptive = walk(adaptive=True, walker_batch_size=50, window_T=0.001)
    for w in (whole, pieces, wins, adaptive):
        end = np.asarray(w.raw_positions)[:, -1]
        assert w.work["tube_exits"] == 0
        assert (np.asarray(lone.classify_positions_exact(end)) > 0).all()
    np.testing.assert_array_equal(np.asarray(whole.raw_positions), np.asarray(pieces.raw_positions))
    np.testing.assert_array_equal(np.asarray(whole.raw_positions), np.asarray(wins.raw_positions))
