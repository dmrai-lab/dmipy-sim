"""The myelinated substrates walk the same wall physics as every other geometry.

`geometry.myelin.concentric_wall_kernel` is the one wall interaction behind `MyelinatedCylinder`
and `PackedMyelinatedCylinders`. The fast tests here are impact tables on that kernel -- the
adversarial hits (grazing, spanning, in a gap narrower than the step) for each of the three pools
-- and the worst-case derivation of its bounce budget. The slow tests are the consequences on
signals: exchange through the axon membrane matches `PermeableShell`, the extra-axonal walk of a
bare pack matches `PackedCylinders`, the boundary local time on the lumen wall is the
Brownstein-Tarr `S/V` of a `Cylinder`, and per-axon properties are per axon.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dmipy_sim as d

import dmipy_replay as dr
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.geometry.myelin import concentric_wall_kernel
from dmipy_sim.engine._fused import simulate_fused
from tests.conftest import SD_COS, se_tol, z_family

D = 2e-9
R = 1e-6                       # lumen radius of the impact-table axon
G = 1.4                        # its sheath boundary, in units of R
OFFSETS = [("1e-3R", 1e-3), ("1e-2R", 1e-2), ("0.1R", 0.1), ("0.3R", 0.3)]
DISTANCES = [("0.05R", 0.05), ("0.3R", 0.3), ("1R", 1.0), ("3R", 3.0)]
ANGLES = [("head-on", 0.0), ("30deg", 30.0), ("60deg", 60.0), ("85deg", 85.0), ("89.9deg", 89.9)]
N_LOCAL_TIME = 3_000        # lumen walkers: the ratio of two rates of relative spread 0.35 holds 3 % at z = 3.48
N_AXON = 1_000              # 24.5 % of them in a lumen: the 0.46-spread mixture of two T2 weights to 0.10 at z = 3.29


def _pack(inner_radii, g, packing, seed):
    """A non-overlapping pack of sheaths at outer packing fraction `packing`: (centers, L)."""
    inner_radii = np.asarray(inner_radii, float)
    L = float(np.sqrt(np.pi * np.sum((inner_radii / g) ** 2) / packing))
    _, _, c = d.pack_myelinated_cylinders(inner_radii, g, None, cell_size=L, seed=seed)
    return c, L


def _kernel(centers, inner, outer, L, kappa_inner=0.0, step_max=3 * R, min_gap=np.inf):
    n = len(inner)
    f = lambda v: jnp.asarray(np.broadcast_to(np.asarray(v, np.float64), (n,)), jnp.float32)
    return concentric_wall_kernel(
        jnp.asarray(np.asarray(centers, np.float64), jnp.float32), f(inner), f(outer), L,
        f(D), f(D), f(D), f(kappa_inner), f(0.0), jnp.zeros((n, 4), jnp.float32),
        jnp.float32(1e-7 * min(inner)), jnp.float32(1e-4 * min(inner)), step_max, min_gap)


def _impacts(r_wall, sign):
    """(label, start, step): a walker `off` from the wall at radius `r_wall`, on the side `sign`
    (+1 outside, -1 inside), aimed at the wall over `dist` at `angle` from the normal."""
    out = []
    for oname, off in OFFSETS:
        for dname, dist in DISTANCES:
            for aname, deg in ANGLES:
                th = np.deg2rad(deg)
                start = np.array([r_wall + sign * off * R, 0.0])
                dv = np.array([-sign * np.cos(th), np.sin(th)]) * dist * R
                out.append((f"{oname}/{dname}/{aname}", start, dv))
    return out


def _run(wall, cases, pool, u=1.0):
    starts = jnp.asarray(np.stack([c[1] for c in cases]), jnp.float32)
    steps = jnp.asarray(np.stack([c[2] for c in cases]), jnp.float32)
    lens = jnp.linalg.norm(steps, axis=1)
    dirs = steps / lens[:, None]

    def one(p, dh, l):
        h = wall(p, dh, l, jnp.int32(pool), jnp.int32(0), jnp.float32(u))
        xy, pool_new, k, chan, dlog, crossed = h.xy, h.pool, h.k, h.chan, h.dlog_rho, h.crossed
        return xy, pool_new, crossed
    xy, pool_new, crossed = jax.jit(jax.vmap(one))(starts, dirs, lens)
    return np.asarray(xy), np.asarray(pool_new), np.asarray(crossed), np.asarray(starts), np.asarray(lens)


def _report(cases, bad, xy, what):
    rows = "\n".join(f"      {cases[i][0]:26} -> |q| = {np.linalg.norm(xy[i]) / R:7.4f} R"
                     for i in np.flatnonzero(bad)[:12])
    return f"{bad.sum()}/{len(cases)} impacts {what}:\n{rows}"


# ── impact tables on the kernel ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("pool,r_wall,sign,lo,hi", [
    (1, R, -1, 0.0, 1.0),                 # lumen walker aimed at the membrane from inside
    (2, R, +1, 1.0, G),                   # sheath walker aimed at the membrane from outside
    (2, G * R, -1, 1.0, G),               # sheath walker aimed at the outer boundary
    (0, G * R, +1, G, np.inf),            # extra walker aimed at the sheath from outside
], ids=["lumen->membrane", "sheath->membrane", "sheath->outer", "extra->outer"])
def test_impermeable_walls_keep_every_pool_in_place(pool, r_wall, sign, lo, hi):
    wall = _kernel([[0.0, 0.0]], [R], [G * R], None)
    cases = _impacts(r_wall, sign)
    xy, pool_new, crossed, starts, lens = _run(wall, cases, pool)
    rad = np.linalg.norm(xy, axis=1) / R
    left = (rad <= lo * (1 - 1e-6)) | (rad >= hi * (1 - 1e-6) if np.isfinite(hi) else False)
    assert not left.any(), _report(cases, left, xy, f"left pool {pool}")
    assert (pool_new == pool).all() and not crossed.any()
    moved = np.linalg.norm(xy - starts, axis=1)
    assert not (moved > lens * (1 + 1e-4) + 1e-12).any(), "a reflection added path length"


def test_a_granted_crossing_moves_the_walker_exactly_one_pool_over():
    """kappa -> infinity with u = 0 grants the first hit: a lumen walker ends in the sheath, never
    beyond it (the decision is made once; the outer boundary then reflects)."""
    wall = _kernel([[0.0, 0.0]], [R], [G * R], None, kappa_inner=1e9)
    cases = _impacts(R, -1)
    xy, pool_new, crossed, starts, lens = _run(wall, cases, 1, u=0.0)
    # which impacts reach the membrane at all: the exit root of the straight ray within the step
    dirs = np.stack([c[2] for c in cases]) / lens[:, None]
    dp = np.sum(dirs * starts, axis=1)
    t_exit = -dp + np.sqrt(dp ** 2 - (np.sum(starts ** 2, axis=1) - R ** 2))
    reaches = t_exit < lens
    assert reaches.sum() > len(cases) // 2
    rad = np.linalg.norm(xy, axis=1) / R
    assert (crossed == reaches).all(), "every hit must be granted at kappa -> infinity, and only hits"
    assert (pool_new[reaches] == 2).all() and (pool_new[~reaches] == 1).all()
    inside_sheath = (rad > 1.0) & (rad < G)
    assert inside_sheath[reaches].all(), _report(cases, ~inside_sheath & reaches, xy, "did not end in the sheath")
    assert (rad[~reaches] < 1.0).all()


def test_a_step_spanning_the_gap_between_two_axons_stays_in_the_gap():
    """The adversarial packed case: two sheaths 0.05 R apart, a walker in the gap, steps up to
    ten times the gap width at every angle. Zig-zag reflection keeps it in the gap; a single-hit
    rule would end it inside the neighbour."""
    Ro = G * R
    gap = 0.05 * R
    centers = [[0.0, 0.0], [2 * Ro + gap, 0.0]]
    wall = _kernel(centers, [R, R], [Ro, Ro], None, step_max=10 * gap, min_gap=gap)
    assert wall.bounce_loop.budget >= 11, "the budget must cover a step of ten gap widths"
    mid = np.array([Ro + gap / 2, 0.0])
    cases = []
    for f in (0.5, 1.0, 3.0, 10.0):
        for deg in (0.0, 20.0, 45.0, 70.0, 89.0, 90.0, 135.0, 180.0):
            th = np.deg2rad(deg)
            cases.append((f"{f}gap/{deg}deg", mid + np.array([0.0, 1e-3 * R]),
                          np.array([np.cos(th), np.sin(th)]) * f * gap))
    xy, pool_new, crossed, starts, lens = _run(wall, cases, 0)
    d0 = np.linalg.norm(xy - np.array(centers[0]), axis=1)
    d1 = np.linalg.norm(xy - np.array(centers[1]), axis=1)
    entered = (d0 <= Ro * (1 - 1e-6)) | (d1 <= Ro * (1 - 1e-6))
    assert not entered.any(), _report(cases, entered, xy, "ended inside a sheath")
    assert (pool_new == 0).all()
    moved = np.linalg.norm(xy - starts, axis=1)
    assert not (moved > lens * (1 + 1e-4) + 1e-12).any()


def test_bounce_budget_and_candidates_follow_the_worst_case():
    """The budget is `step / narrowest passage + 1`, the passage being the smallest of the gap, the
    sheath thickness and the nudged grazing chord; the candidate count covers the disjoint disks
    that can have a wall within one step."""
    Ro = G * R
    w_small = _kernel([[0.0, 0.0]], [R], [Ro], None, step_max=R / 6)
    w_big = _kernel([[0.0, 0.0]], [R], [Ro], None, step_max=2 * R)
    assert 2 <= w_small.bounce_loop.budget < w_big.bounce_loop.budget
    chord = 2 * np.sqrt(2 * 1e-4)                       # in units of R
    assert w_small.bounce_loop.budget == int(np.ceil((1 / 6) / min(G - 1, chord)) + 1)
    # The budget has no upper cap (#706): a bigger step over the same passage needs a
    # proportionally bigger budget, here past what an earlier fixed clamp of 32 allowed.
    assert w_big.bounce_loop.budget == int(np.ceil(2 / min(G - 1, chord)) + 1) > 32
    w_gap = _kernel([[0.0, 0.0], [3 * Ro, 0.0]], [R, R], [Ro, Ro], None, step_max=R / 6,
                    min_gap=0.01 * R)
    assert w_gap.bounce_loop.budget == int(np.ceil((1 / 6) / 0.01) + 1)
    assert w_gap.n_cand == 2 and w_small.n_cand == 1
    c, L = _pack([R] * 30, 0.7, 0.5, seed=0)
    pm = d.PackedMyelinatedCylinders([R] * 30, 0.7, c, L, N_max=64, compartments=d.Compartments(intra=d.Pool(D=2e-9), myelin=d.Pool(D=0.0), extra=d.Pool(D=2e-9)))
    from dmipy_sim.engine.physics import make_myelin_substep
    sub = make_myelin_substep(pm, 1e-6)
    assert 8 <= sub.n_cand <= 64


# ── the consequences on signals ───────────────────────────────────────────────────────────
@pytest.mark.gpu
def test_membrane_exchange_matches_permeable_shell():
    """`MyelinatedCylinder(kappa_inner=k, kappa_outer=None)` with one diffusivity is the closed
    two-compartment cylinder `PermeableShell(kind='cylinder')`: the lumen fraction after a
    diffusion time agrees to the MC floor.

    Claim: the lumen fraction after TE is the shell's to 0.035, i.e. a 0.07 difference (30 % of the 0.225 that
    exchanged: the closed form's 0.775 left in the lumen) fails the test with the margin the noise passes it.
    Statistic: the difference of two binomial fractions, ``z sqrt(f (1 - f) (1 / n_myelin + 1 / n_shell))`` at
    z = 3.29, where the walkers of the myelin kernel that are seeded in the lumen are 1/16 of those it seeds (the
    lumen, the sheath and an annulus of extra-axonal space by volume: 9 : 27 : 108). 1,940 lumen walkers of 31,000 and
    7,800 of the shell, which seeds only its lumen, give the margin; the shell's step is the expensive one (146
    sub-steps per 0.1 ms at this kappa against the kernel's 17), so it takes the fewer walkers."""
    R_in, R_out, kappa = 3e-6, 6e-6, 2e-5
    n_myelin, n_shell = 31_000, 7_800
    wf = dr.set_b(dr.pgse([[0, 0, 1]], 2e-3, 18e-3, gradient_strengths=0.01, n_t=200, slew_rate=np.inf), 1e6)
    mc = d.MyelinatedCylinder(
        R_in,
        R_out,
        (0, 0, 1),
        kappa_inner=kappa,
        kappa_outer=None,
        compartments=d.Compartments(intra=d.Pool(D=D, water_fraction=1.0), myelin=d.Pool(D=D, water_fraction=1.0), extra=d.Pool(D=D, water_fraction=0.0)),
    )
    _, o_m, f_m = simulate_fused(n_myelin, None, wf, mc, seed=3, return_compartments="final", require_gpu=False)
    keep = o_m == 1                                     # the shell seeds its lumen; compare that population
    sh = d.geometry.PermeableShell(R_in, R_out, kappa, kind="cylinder", orientation=(0, 0, 1))
    _, o_s, f_s = simulate_fused(n_shell, D, wf, sh, seed=3, return_compartments="final", require_gpu=False)
    assert (o_s == 1).all()
    fT_m, fT_s = (f_m[keep] == 1).mean(), (f_s == 1).mean()
    assert fT_s < 0.95, "no exchange happened"
    tol = z_family() * np.sqrt(fT_s * (1 - fT_s) * (1.0 / keep.sum() + 1.0 / n_shell))
    assert abs(fT_m - fT_s) < tol, f"lumen fraction after TE: myelin kernel {fT_m:.4f} vs shell {fT_s:.4f} (tolerance {tol:.4f})"


def _pool_signals(pm, wf, N, seed):
    """The b = 0 signal of each pool's own walkers: the means of the walkers' signals over those seeded in the lumens and in
    the extra-axonal space, and their counts: ``(intra, extra, n_intra, n_extra)``."""
    _, origin, _, log_w, phi = simulate_fused(N, None, wf, pm, seed=seed, return_compartments="final",
                                              return_walker_signals=True, require_gpu=False)
    w = np.exp(np.asarray(log_w)) * np.cos(np.asarray(phi)[:, 0])
    return float(w[origin == 1].mean()), float(w[origin == 0].mean()), int((origin == 1).sum()), int((origin == 0).sum())


def _sem(v):
    """The standard error of the mean of ``v``, one row per independent walker."""
    return float(np.std(v.mean(axis=1), ddof=1) / np.sqrt(len(v)))


def test_lumen_boundary_local_time_is_brownstein_tarr():
    """The unit boundary local time recorded on the lumen wall (`rho/D = 1`) accrues at
    `2 D / R` per unit time -- Brownstein-Tarr `rho S/V` for a cylinder -- and at the same rate the
    `Cylinder` producer records, since they now share one estimator.

    Claim: the two rates agree to 3 %, and the Cylinder's is 2 D / R up to the estimator's own step bias (3.8 % at this
    step, on both: they share it) within 5 %. Statistic: the mean over walkers of the boundary local time per unit
    time, whose per-walker spread is 0.35 of the mean (20 blocks of 1.4 each, 15 of them independent). Every walker is
    seeded in the lumen, so the ratio of the two rates has the standard error ``0.35 sqrt(2 / N)``; its tolerance is the
    3 % that N = 3,000 holds at z = 3.48 (two comparisons)."""
    R_l, T_max, block_h = 2e-6, 4e-3, 2e-4
    c, L = _pack([R_l] * 4, 0.7, 0.5, seed=0)
    pm = d.PackedMyelinatedCylinders([R_l] * 4, 0.7, c, L, N_max=4, compartments=d.Compartments(intra=d.Pool(D=2e-9), myelin=d.Pool(D=0.0), extra=d.Pool(D=2e-9)))
    n = N_LOCAL_TIME
    rng = np.random.default_rng(0)
    rho, th = R_l * np.sqrt(rng.uniform(size=n)), rng.uniform(0.0, 2.0 * np.pi, n)
    r0 = np.stack([c[0][0] + rho * np.cos(th), c[0][1] + rho * np.sin(th), np.zeros(n)], axis=1).astype(np.float32)
    out = _walk_geometry(n, D, pm, T_max, block_h, seed=5, r0=r0, require_gpu=False, raw_subset=n)
    assert (np.asarray(out.raw_compartment) == 1).all(), "a lumen walker left its lumen"
    s_pm = -np.asarray(out.raw_boundary) / block_h
    cyl = d.Cylinder(R_l, (0, 0, 1))
    out_c = _walk_geometry(n, D, cyl, T_max, block_h, seed=5, require_gpu=False, raw_subset=n)
    s_c = -np.asarray(out_c.raw_boundary) / block_h
    theory = 2 * D / R_l
    z = z_family(2)
    for name, v in (("packed myelin lumen", s_pm), ("Cylinder", s_c)):
        rate = v.mean()
        assert abs(rate / theory - 1) < 0.05 + z * _sem(v) / rate, f"{name}: rho S/V = {rate:.4g} vs 2D/R = {theory:.4g}"
    rate_pm, rate_c = s_pm.mean(), s_c.mean()
    se = np.hypot(_sem(s_pm) / rate_pm, _sem(s_c) / rate_c)
    assert abs(rate_pm / rate_c - 1) < z * se, f"estimators differ: {rate_pm:.4g} vs {rate_c:.4g} (se {se:.4f})"


@pytest.mark.gpu
def test_per_axon_properties_are_per_axon():
    """Two distinct intra T2 values decay the b = 0 signal by their mixture, not by the first
    axon's value; a relaxivity on the inner wall only leaves the extra-axonal signal untouched.

    Claim: the lumen signal is the mixture of the two weights to ``se_tol`` of the lumen walkers, which are 24.5 % of
    the cell. A lumen walker's weight is one of the two (0.050 and 0.970 at TE = 3 ms) by which axon it is in, a
    spread of 0.46; the mixture is held to 0.10 (z = 3.29, 245 lumen walkers) while the first axon's value alone is 0.46
    away. A relaxivity on the inner wall of the same pack leaves the extra-axonal walkers' signal to ``se_tol`` of their
    count and attenuates the lumen's by more than 5 % (it is by 11 %).

    The weights depend on the walk's duration only through TE / T2 and rho TE, so the walk is a tenth of the 30 ms one
    (T2 of 1 and 100 ms, rho of 2e-5 m/s) and its sub-steps, the cost, a tenth of them."""
    radii = [1e-6] * 6
    c, L = _pack(radii, 0.7, 0.5, seed=2)
    wf = dr.set_b(dr.pgse([[1, 0, 0]], 2e-4, 2.8e-3, gradient_strengths=0.01, n_t=300, slew_rate=np.inf), 1e6)
    N = N_AXON
    TE = wf.echo_idx * wf.dt
    w_fast, w_slow = np.exp(-TE / 1e-3), np.exp(-TE / 0.1)
    pools = d.Compartments(intra=d.Pool(D=2e-9), myelin=d.Pool(T2=1e-6, D=0.0), extra=d.Pool(D=2e-9))
    mixed = d.PackedMyelinatedCylinders(radii, 0.7, c, L, N_max=8, T2_intra=[1e-3] * 3 + [0.1] * 3, compartments=pools)
    relaxing = d.PackedMyelinatedCylinders(radii, 0.7, c, L, N_max=8, T2_intra=[1e-3] * 3 + [0.1] * 3, rho_inner=2e-5, compartments=pools)
    intra, extra, n_lumen, n_extra = _pool_signals(mixed, wf, N, seed=6)
    intra_rho, extra_rho, _, _ = _pool_signals(relaxing, wf, N, seed=6)       # the same walkers, the same noise
    assert abs(intra - 0.5 * (w_fast + w_slow)) < se_tol(n_lumen, abs(w_slow - w_fast) / 2.0), \
        f"intra b0 signal {intra:.4f} does not decay by the per-axon T2 mixture"
    assert abs(extra_rho - extra) < se_tol(n_extra, SD_COS, runs=2), \
        f"an inner-wall relaxivity changed the extra-axonal signal: {extra_rho:.4f} vs {extra:.4f}"
    assert intra_rho < 0.95 * intra, "the inner-wall relaxivity did not act on the lumen water"


def _two_water_wall(ds, inner, outer, kappa, step_max, *, cell=None, **options):
    f = lambda x: jnp.asarray([x], jnp.float32)
    return concentric_wall_kernel(
        jnp.zeros((1, 2), jnp.float32), f(inner), f(outer), cell, *map(f, ds),
        f(kappa if inner < outer else 0), f(kappa),
        jnp.asarray([[11, 17, 23, 31]], jnp.float32), inner * 1e-7, inner * 1e-4,
        step_max, np.inf, count=True, **options)


def _water_impact(wall, start, direction, length, pool, u):
    words = jnp.full((wall.bounce_loop.budget,), jnp.uint32(u * float(1 << 32)))
    return wall(jnp.asarray(start, jnp.float32), jnp.asarray(direction, jnp.float32),
                jnp.float32(length), jnp.int32(pool), jnp.int32(0), jnp.float32(u), words)


@pytest.mark.parametrize("sheathed", [False, True])
def test_equal_diffusivities_keep_wall_hit_bits(sheathed):
    wall = _two_water_wall((D, D, D), R, (1.5 if sheathed else 1) * R, 4e-4, R)
    hit = jax.jit(lambda u: _water_impact(wall, [0.875 * R, 0], [1, 0], 0.375 * R, 1, u))
    reference = [
        (2 if sheathed else 0, 0, True, 1, False, 900187564, 0, 3037083582, 0, 0, 0, 3065547941),
        (1, 0, False, 1, False, 893997978, 0, 3037083582, 0, 0, 0, 3065547941),
    ]
    observed = []
    for u in (0.0, 0.75):
        h = hit(u)
        observed.append((int(h.pool), int(h.k), bool(h.crossed), int(h.n_hits), bool(h.exhausted),
                         *np.r_[h.xy, h.chan, h.dlog_rho].view(np.uint32).tolist()))
    assert observed == reference, observed


@pytest.mark.parametrize("sheathed", [False, True], ids=["plain", "sheath"])
@pytest.mark.parametrize("intra", [0.7e-9, 2.5e-9], ids=["slow-lumen", "fast-lumen"])
def test_two_water_shares_are_stationary(sheathed, intra):
    n = 24_000
    dt, kappa = 20e-6, 8e-4
    outer, cell = 2e-6, 6e-6
    inner = 1.2e-6 if sheathed else outer
    other = 2.5e-9 if intra == 0.7e-9 else 0.7e-9
    ds = (intra, other, intra if sheathed else other)
    step = jnp.sqrt(jnp.float32(6 * dt) * jnp.asarray([ds[2], ds[0], ds[1]], jnp.float32))
    wall = _two_water_wall(ds, inner, outer, kappa, float(step.max()), cell=jnp.float32(cell))

    def wrap(xy):
        return xy - cell * jnp.floor(xy / cell + 0.5)

    def classify(xy):
        r2 = jnp.sum(xy ** 2, axis=1)
        return jnp.where(r2 < inner**2, 1, jnp.where(r2 < outer**2, 2, 0))

    def one(xy, direction, length, pool, u, words):
        hit = wall(xy, direction, length, pool, jnp.int32(0), u, words)
        return hit.xy, hit.pool

    @jax.jit
    def advance(start, n_steps):
        def substep(_, carry):
            xy, pool, key = carry
            key, direction_key, coin_key = jax.random.split(key, 3)
            angle, axial = jax.random.uniform(direction_key, (2, n), dtype=jnp.float32)
            angle = angle * (2 * jnp.pi)
            direction = jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=1)
            length = step[pool] * jnp.sqrt(1 - (2 * axial - 1) ** 2)
            if sheathed:
                u = jax.random.uniform(coin_key, (n,), dtype=jnp.float32)
                words = jnp.empty((n, 0), jnp.uint32)
            else:
                words = jax.random.bits(coin_key, (n, wall.bounce_loop.budget), dtype=jnp.uint32)
                u = jnp.zeros(n, jnp.float32)
            xy, pool = jax.vmap(one)(xy, direction, length, pool, u, words)
            return wrap(xy), pool, key

        return jax.lax.fori_loop(0, n_steps, substep, start)

    xy = jax.random.uniform(jax.random.key(10), (n, 2), minval=-cell / 2, maxval=cell / 2, dtype=jnp.float32)
    initial = np.asarray(classify(xy))
    state = (xy, jnp.asarray(initial), jax.random.key(12))
    pools = (0, 1, 2) if sheathed else (0, 1)
    # Each difference is paired by walker. Bonferroni covers all pools, times and test cases.
    z = z_family(4 * 3 * 3)
    elapsed = 0
    measurements = []
    for stop in (100, 200, 400):
        state = advance(state, stop - elapsed)
        elapsed = stop
        final = np.asarray(state[1])
        np.testing.assert_array_equal(final, classify(state[0]))
        for label in pools:
            change = (final == label).astype(float) - (initial == label)
            assert np.count_nonzero(change) > n // 50, "both sides must exchange"
            se = change.std(ddof=1) / np.sqrt(n)
            measurements.append((stop * dt, label, change.mean(), se, change.mean() / se))
    assert max(abs(row[-1]) for row in measurements) < z, measurements


@pytest.mark.parametrize("sheathed,wall_radius,source,target,sign,channel", [
    (False, R, 1, 0, 1, 0), (False, R, 0, 1, -1, 3),
    (True, R, 1, 2, 1, 0), (True, R, 2, 1, -1, 1),
    (True, 1.5 * R, 2, 0, 1, 2), (True, 1.5 * R, 0, 2, -1, 3),
])
def test_two_water_landing_sets_position_and_contact(sheathed, wall_radius, source, target, sign, channel):
    ds = (0.7e-9, 1.4e-9, 2.5e-9)
    by_label = (ds[2], ds[0], ds[1])
    wall = _two_water_wall(ds, R, (1.5 if sheathed else 1) * R, 8e-4, R)
    h = _water_impact(wall, [wall_radius - sign * R / 8, 0], [sign, 0], 3 * R / 8, source, 0.0)
    depth = R / 4 * np.sqrt(by_label[target] / by_label[source])
    assert h.crossed and h.pool == target and h.n_hits == 1 and not h.exhausted
    # Float32 impact arithmetic from metre-scale coordinates incurs a few ulps of the radius.
    tol = 8 * np.finfo(np.float32).eps * wall_radius
    np.testing.assert_allclose(h.xy, [wall_radius + sign * depth, 0], atol=tol, rtol=0)
    expected_contact = np.zeros(4)
    expected_contact[channel] = -2 * depth
    np.testing.assert_allclose(h.chan, expected_contact, atol=2 * tol, rtol=0)
    np.testing.assert_allclose(h.dlog_rho, -2 * depth * (11, 17, 23, 31)[channel], atol=62 * tol, rtol=0)


@pytest.mark.parametrize("sheathed,wall_radius,source,sign", [
    (False, R, 1, 1), (False, R, 0, -1), (True, R, 1, 1), (True, R, 2, -1),
    (True, 1.5 * R, 2, 1), (True, 1.5 * R, 0, -1),
])
@pytest.mark.parametrize("frozen", ["source", "destination"])
def test_a_frozen_water_blocks_transmission(sheathed, wall_radius, source, sign, frozen):
    target = (2 if source != 2 else (1 if wall_radius == R else 0)) if sheathed else 1 - source
    ds = [D, D, D]
    ds[(2, 0, 1)[source if frozen == "source" else target]] = 0
    wall = _two_water_wall(ds, R, (1.5 if sheathed else 1) * R, 8e-4, R)
    start = wall_radius - sign * R / 8
    h = _water_impact(wall, [start, 0], [sign, 0], 3 * R / 8, source, 0.0)
    assert not h.crossed and h.pool == source and h.n_hits == 1 and not h.exhausted
    assert np.isfinite(np.r_[h.xy, h.chan, h.dlog_rho]).all()
    np.testing.assert_allclose(h.xy[0], wall_radius - sign * R / 4,
                               atol=8 * np.finfo(np.float32).eps * wall_radius, rtol=0)


@pytest.mark.parametrize("mode", ["record_trials", "coin_bits", "permeability_factor", "object_nodes"])
def test_two_water_wall_refuses_the_equal_d_likelihood(mode, x64):
    from dmipy_sim.engine.physics import ObjectNodes
    from dmipy_sim.trial_record import TrialRecordSpec

    geometry = d.PackedMyelinatedCylinders(
        [R], [1.0], [[0, 0]], 6 * R, N_max=1, kappa_outer=8e-4,
        compartments=d.Compartments(intra=d.Pool(D=0.7e-9), extra=d.Pool(D=2.5e-9), myelin=d.Pool(D=0.0)))
    args = dict(record_trials=TrialRecordSpec(modes=1, band_edges=(0.0, 1e-3)), coin_bits=64,
                permeability_factor=np.ones(8, np.float32),
                object_nodes=ObjectNodes(np.ones(1, np.float32), np.ones(1), 0, np.ones(8, bool)))
    with pytest.raises(ValueError, match=r"two-speed-wall: .*7e-10 and 2.5e-09 m\^2/s"):
        _walk_geometry(8, 2.5e-9, geometry, 1e-3, 1e-3, K=4, require_gpu=False, **{mode: args[mode]})


def test_two_water_planar_flux_matches_the_finite_step_integral():
    from scipy.integrate import quad

    slow, fast, kappa, dt = 0.7e-9, 2.5e-9, 4e-4, 20e-6
    radius = 128e-6
    length_max = np.sqrt(6 * fast * dt)
    wall = _two_water_wall((slow, slow, fast), radius / 2, radius, kappa, length_max)
    # At a prescribed wall point, the start lies s * length back along the incoming ray.
    # This samples the planar incidence measure even though the kernel meets a cylindrical wall.
    abscissa, weights = np.polynomial.legendre.leggauss(20)
    s, cosine = np.meshgrid((1 + abscissa) / 2, (1 + abscissa) / 2, indexing="ij")
    s, cosine = s.ravel(), cosine.ravel()
    weight = np.outer(weights, weights).ravel() / 4

    def threshold(start, direction, length, pool):
        def bisect(_, limits):
            low, high = limits
            u = (low + high) / 2
            h = wall(start, direction, length, pool, jnp.int32(0), u)
            return jnp.where(h.crossed, u, low), jnp.where(h.crossed, high, u)

        low, high = jax.lax.fori_loop(0, 19, bisect, (jnp.float32(0), jnp.float32(1)))
        return (low + high) / 2

    thresholds = jax.jit(jax.vmap(threshold, in_axes=(0, 0, None, None)))
    ratios = []
    for diffusivity, sign, pool in ((slow, 1, 2), (fast, -1, 0)):
        length = np.sqrt(6 * diffusivity * dt)
        direction = np.stack([sign * cosine, np.sqrt(1 - cosine**2)], axis=1)
        start = np.array([radius, 0]) - (s * length)[:, None] * direction
        p = thresholds(start.astype(np.float32), direction.astype(np.float32), np.float32(length), np.int32(pool))
        ratios.append(np.dot(weight, length * cosine * np.asarray(p)) / (2 * dt * kappa))

    # Integrate the remaining fraction analytically. The remaining cosine integral gives flux/kappa.
    a = kappa * np.sqrt(6 * dt) * (1 / np.sqrt(slow) + 1 / np.sqrt(fast))
    exact, integration_error = quad(lambda c: 6 * (a * c - np.log1p(a * c)) / a**2, 0, 1, epsabs=1e-12)
    # Ray roots and threshold bisection have finite precision. Weighting root errors by the
    # incidence cosine cancels the 1/c sensitivity to radial rounding at grazing impact.
    eps = np.finfo(np.float32).eps
    rounding = 12 * eps * radius / np.sqrt(6 * slow * dt)
    bisection = length_max / (4 * dt * kappa * 2**19)
    np.testing.assert_allclose(ratios, exact, atol=rounding + bisection + integration_error, rtol=0)
