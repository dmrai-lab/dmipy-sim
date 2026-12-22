"""Phase-2 replay: vector-Bloch, susceptibility, and magnetization-transfer replay.

Validates the replay operators AGAINST the public forward engine
(``bloch._simulate_bloch``) and the analytic two-pool oracle (``relaxation.mt_z_spectrum``):

* (a) vector-Bloch replay vs the fused ``_simulate_bloch`` forward on a spin echo with a
      gradient — emergent refocusing, noise-floor parity;
* (b) susceptibility replay vs ``_simulate_bloch(susceptibility=<provider>)`` on a GRE
      (dephasing) and an SE (refocused) — same provider both paths;
* (c) MT replay Z-spectrum vs the analytic ``relaxation.mt_z_spectrum`` oracle.

Kept CPU-feasible (small N, coarse grids, short walks).  The whole module is auto-marked
``gpu`` (tier 2) in ``conftest.py`` (heavy MC); the pure-function unit checks at the end are cheap.
"""
from dataclasses import replace
from dmipy_sim.engine.bloch import _simulate_bloch
import numpy as np

from dmipy_analytic import relaxation
from dmipy_replay import ScannerSequence
from dmipy_replay import RFEvent

import pytest

import dmipy_sim as d
from dmipy_sim import simulate_mt_trajectories, SusceptibilitySources, mt
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.replay.trajectories import replay, replay_bloch
from dmipy_replay.replay.bloch_jax import replay_bloch_jax
from dmipy_replay.replay.bloch import _bloch_timeline, finite_180_longitudinal_dwell
from dmipy_replay.replay.compression import occupancy_pieces
from dmipy_sim.replay.compression import encode_events_occupancy


# ── (a) vector-Bloch replay vs the forward engine: emergent SE refocusing ────────
def test_bloch_replay_matches_forward_spin_echo():
    """replay_bloch replays a spin echo (with a gradient) off one walk and
    matches the fused _simulate_bloch forward to the noise floor.  Refocusing is
    emergent (the 180 conjugates the accumulated gradient phase)."""
    D, N, seed = 1.5e-9, 4000, 7
    TE, dt = 15e-3, 0.15e-3                     # dt chosen so the walk has sub_steps=1
    n_t = int(round(TE / dt)) + 1
    G = np.zeros((1, n_t, 3)); G[0, :, 0] = 0.02          # constant gradient (T/m)
    wf = ScannerSequence(G=G, dt=dt)
    rf = [RFEvent(0.0, 90.0, axis_deg=90.0, duration_s=0.0),
          RFEvent(TE / 2, 180.0, axis_deg=0.0, duration_s=0.0)]
    geom, T2 = d.Sphere(radius=8e-6), 120e-3

    fwd = _simulate_bloch(N, D, replace(wf, rf=rf), geom, T2=T2, seed=seed, require_gpu=False)
    walk = _walk_geometry(N, D, geom, TE, dt, seed=seed, require_gpu=False, tiers=(), raw_subset=N, sub_steps=1)
    traj, dt_tr, subs = walk.raw_positions, walk.h, walk.sub_steps
    assert subs == 1                                       # bit-identical walk to forward
    rep = replay_bloch(traj, dt_tr, G, dt, rf, T2=T2)
    assert abs(np.real(fwd[0]) - np.real(rep[0])) < 5e-3


# ── (b) susceptibility replay vs the forward engine (GRE dephases, SE refocuses) ──
def test_susceptibility_replay_gre_and_se():
    """Same susceptibility provider through the forward Bloch walk and the replay: the
    GRE dephases, the SE refocuses it, and replay reproduces both."""
    D, N, seed = 1.5e-9, 4000, 7
    TE, dt = 15e-3, 0.15e-3
    n_t = int(round(TE / dt)) + 1
    geom, T2 = d.Sphere(radius=8e-6), 120e-3
    walk = _walk_geometry(N, D, geom, TE, dt, seed=seed, require_gpu=False, tiers=(), raw_subset=N, sub_steps=1)
    traj, dt_tr, subs = walk.raw_positions, walk.h, walk.sub_steps
    assert subs == 1
    prov = SusceptibilitySources(centers=[[0, 0, 0]], radii=[3e-6],
                                 delta_chi=8e-6, B0=3.0)
    Z = np.zeros((1, n_t, 3)); wf0 = ScannerSequence(G=Z, dt=dt)
    rf_gre = [RFEvent(0.0, 90.0, axis_deg=90.0, duration_s=0.0)]
    rf_se = rf_gre + [RFEvent(TE / 2, 180.0, axis_deg=0.0, duration_s=0.0)]

    # the oracle steps at the walk's one sub-step per dt, so the two walk the same paths (to float32 rounding): left to
    # its own step law it takes 6, and the comparison is of two unpaired walks, whose difference has an se of 0.015 here
    f_gre = _simulate_bloch(N, D, replace(wf0, rf=rf_gre), geom, T2=T2, seed=seed, susceptibility=prov, require_gpu=False, sub_steps=subs)
    r_gre = replay_bloch(traj, dt_tr, Z, dt, rf_gre, T2=T2, susceptibility=prov)
    f_se = _simulate_bloch(N, D, replace(wf0, rf=rf_se), geom, T2=T2, seed=seed, susceptibility=prov, require_gpu=False, sub_steps=subs)
    r_se = replay_bloch(traj, dt_tr, Z, dt, rf_se, T2=T2, susceptibility=prov)

    # forward vs replay parity (same provider, the same paths)
    assert abs(abs(f_gre[0]) - abs(r_gre[0])) < 8e-3
    assert abs(abs(f_se[0]) - abs(r_se[0])) < 8e-3
    # the static susceptibility field dephases the GRE; the SE 180 refocuses it
    assert abs(r_se[0]) > abs(r_gre[0]) + 0.02
    assert abs(f_se[0]) > abs(f_gre[0]) + 0.02


# ── (b') scalar-path susceptibility replay: eps_P refocuses the static field ─────
def test_scalar_susceptibility_replay_eps_p_refocus():
    """replay replays a susceptibility provider: with eps_P=None
    (FID / GRE) the static field dephases the signal, and the SE pathway sign eps_P
    (flip at TE/2) refocuses it."""
    D, N, seed = 1.5e-9, 4000, 7
    TE, dt = 15e-3, 0.15e-3
    n_t = int(round(TE / dt)) + 1
    geom = d.Sphere(radius=8e-6)
    walk = _walk_geometry(N, D, geom, TE, dt, seed=seed, require_gpu=False, tiers=(), raw_subset=N, sub_steps=1)
    traj, dt_tr = walk.raw_positions, walk.h
    prov = SusceptibilitySources(centers=[[0, 0, 0]], radii=[3e-6],
                                 delta_chi=8e-6, B0=3.0)
    Z = np.zeros((1, n_t, 3)); chi = np.ones((1, n_t))
    gre = replay(traj, dt_tr, Z, dt, chi_perp=chi,
                        susceptibility=prov, eps_P=None)
    eps = np.where(np.arange(n_t) * dt < 0.5 * TE, 1.0, -1.0)[None, :]      # the refocusing flips the static phase
    se = replay(traj, dt_tr, Z, dt, chi_perp=chi,
                       susceptibility=prov, eps_P=eps)
    assert se[0] > gre[0] + 0.1                    # SE refocuses the static dephasing
    assert abs(gre[0]) < 0.05                       # GRE strongly dephased


# ── (c) MT replay Z-spectrum vs the analytic two-pool oracle ─────────────────────
def test_mt_replay_zspectrum_matches_oracle():
    """Emergent MT Z-spectrum by replay (simulate_mt_trajectories + replay_bloch
    bound-pool blend) vs the analytic relaxation.mt_z_spectrum oracle.  RF rotates the bound spins
    too, so the saturation transfer is emergent; the broad short-T2b pool produces the dip."""
    D, N, seed, R = 1.5e-9, 2000, 3, 5e-6
    kappa_MT, dwell = 3.3e-5, 5.5e-3
    T2, T1, T2b, T1b = 80e-3, 1.0, 1e-5, 1.0
    w1_hz, t_sat, dt = 80.0, 10e-3, 40e-6
    offsets = np.array([-2000., -800., -250., 0., 250., 800., 2000.])
    geom = d.Sphere(radius=R)
    S_V = 3.0 / R
    k_f, k_r = kappa_MT * S_V, 1.0 / dwell

    oracle = relaxation.mt_z_spectrum(offsets, w1_hz=w1_hz, t_sat=t_sat, T1a=T1, T2a=T2,
                              T1b=T1b, T2b=T2b, k_f=k_f, k_r=k_r)
    walk = simulate_mt_trajectories(
        N, D, geom, t_sat, dt, kappa_MT, dwell, seed=seed, require_gpu=False, raw_subset=N)
    traj, dt_tr, subs, bfrac = walk.raw_positions, walk.h, walk.sub_steps, walk.raw_bound.astype(float)
    # the equilibrated occupancy should track f_b = k_f/(k_f+k_r)
    assert abs(float(np.asarray(bfrac, float).mean()) - k_f / (k_f + k_r)) < 0.03

    Z = np.zeros((1, traj.shape[1], 3))
    flip = 360.0 * w1_hz * t_sat
    rep = np.empty_like(offsets)
    # the Bloch route reads the bound pool's occupancy averaged over each piece of the walk (the block grid cut at every
    # RF instant), from the walk's exact bind / unbind events
    occ, desc = encode_events_occupancy({"comp": (walk.compartment, walk.comp_events),
                                         "bound": (walk.bound_start, walk.bound_events)})
    comp_col, bound_col = desc["columns"]
    for i, off in enumerate(offsets):
        rf = [RFEvent(t_sat / 2, flip, axis_deg=0.0, duration_s=t_sat, offset_hz=float(off))]
        edges = _bloch_timeline(rf, traj.shape[1], dt_tr)[0]
        # event_clock_offset=0.0: the walk's events and the Bloch timeline share one clock, from the walk's start
        _, f_bound = occupancy_pieces(occ, comp_col, edges, 2, bound_column=bound_col, event_clock_offset=0.0)
        Ml, _ = replay_bloch(traj, dt_tr, Z, dt, rf, T2=T2, T1=T1,
                                     bound_frac=f_bound, T2_bound=T2b, T1_bound=T1b,
                                     return_walker_signals=True)
        rep[i] = float(np.mean(Ml[2]))

    assert np.sqrt(np.mean((rep - oracle) ** 2)) < 0.03
    assert np.max(np.abs(rep - oracle)) < 0.06
    # MT contrast: an on-resonance saturation dip well below the far wings
    assert rep[3] < rep[0] - 0.3


# ── packed-myelin MT: _walk_geometry carries the bound state of a binding walk ───
def test_simulate_trajectories_packed_myelin_mt_channel():
    """kappa_MT == 0 keeps the walk bit-for-bit (no binding column); kappa_MT > 0 adds the bound state of every
    block end (0 free, 1 bound) and the walk's start state (RNG-preserved packed-myelin walk)."""
    geom_kw = dict(inner_radii=np.full(3, 2e-6), g_ratios=np.full(3, 0.7),
                   centers=np.array([[0., 0.], [12e-6, 0.], [-12e-6, 0.]]),
                   cell_size=40e-6, N_max=3)
    D, N, T, dt, seed = 2e-9, 400, 8e-3, 0.4e-3, 1

    base = _walk_geometry(N, D, d.PackedMyelinatedCylinders(**geom_kw, compartments=d.Compartments(intra=d.Pool(D=2e-9), myelin=d.Pool(D=0.0), extra=d.Pool(D=2e-9))), T, dt,
                                 seed=seed, require_gpu=False)
    off = _walk_geometry(N, D, d.PackedMyelinatedCylinders(**geom_kw, compartments=d.Compartments(intra=d.Pool(D=2e-9), myelin=d.Pool(D=0.0), extra=d.Pool(D=2e-9))), T, dt,
                                seed=seed, require_gpu=False,
                                kappa_MT=0.0)
    assert not base.has_binding and not off.has_binding and base.bound_start is None and off.bound_start is None
    assert np.array_equal(base.position_coeffs, off.position_coeffs)          # positions bit-identical
    assert np.array_equal(base.boundary_bands, off.boundary_bands)            # dlog bit-identical

    on = _walk_geometry(N, D, d.PackedMyelinatedCylinders(**geom_kw, compartments=d.Compartments(intra=d.Pool(D=2e-9), myelin=d.Pool(D=0.0), extra=d.Pool(D=2e-9))), T, dt,
                               seed=seed, require_gpu=False,
                               kappa_MT=5e-5, dwell_time=3e-3, raw_subset=N)
    assert on.has_binding
    bf = np.asarray(on.raw_bound, dtype=float)
    assert bf.shape == (N, base.n_blocks + 1)                          # (n_walkers, block ends)
    assert bf.min() >= 0.0 and bf.max() <= 1.0 and bf.mean() > 0.0


# ── JAX vectorisation parity (hard pulses) ───────────────────────────────────────
def test_bloch_replay_jax_matches_numpy():
    """replay_bloch_jax reproduces the numpy primitive for hard pulses."""
    D, N, seed = 1.5e-9, 2000, 5
    TE, dt = 12e-3, 0.15e-3
    n_t = int(round(TE / dt)) + 1
    G = np.zeros((1, n_t, 3)); G[0, :, 0] = 0.015
    geom, T2 = d.Sphere(radius=8e-6), 100e-3
    walk = _walk_geometry(N, D, geom, TE, dt, seed=seed, require_gpu=False, tiers=(), raw_subset=N, sub_steps=1)
    traj, dt_tr = walk.raw_positions, walk.h
    rf = [RFEvent(0.0, 90.0, axis_deg=90.0, duration_s=0.0),
          RFEvent(TE / 2, 180.0, axis_deg=0.0, duration_s=0.0)]
    num = replay_bloch(traj, dt_tr, G, dt, rf, T2=T2)
    jx = replay_bloch_jax(traj, dt_tr, G, dt, rf, T2=T2)
    assert abs(np.real(num[0]) - np.real(jx[0])) < 2e-3


# ── pure-function unit checks (cheap) ────────────────────────────────────────────
def test_finite_180_longitudinal_dwell():
    """Coherent on-resonance spin never visits z; a uniformly dephased ensemble
    averages to tau_180/4."""
    tau = 2e-3
    assert finite_180_longitudinal_dwell(0.0, tau) == pytest.approx(0.0)
    phi = np.linspace(0, 2 * np.pi, 100_000, endpoint=False)
    assert finite_180_longitudinal_dwell(phi, tau).mean() == pytest.approx(tau / 4, rel=1e-3)
