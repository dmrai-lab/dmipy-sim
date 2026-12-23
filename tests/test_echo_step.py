"""The direct simulation stops at the echo, not one step after it.

One rule -- :func:`dmipy_sim.engine.sequence_grid.played_steps` -- fixes which steps a grid of ``n_t``
samples plays (``n_t - 1`` steps: the samples ``0 .. n_t - 2``, each held over one step; the grid's last
sample is held over nothing) and which state belongs to sample ``i`` (the state after step ``i - 1``; the
final carry after the last played step is the state at the grid's last sample). Every forward engine reads
that one rule. These tests pin it in each engine against closed forms, at step sizes where one extra played
step or one late readout would show far above the tolerance. Tolerances are derived from the error model
beside each assertion: float32 compounding of the per-step exponential (``n_steps`` roundings of relative
size ``eps/2``) for the deterministic clocks, and the Monte-Carlo standard error for the walkers that meet
a wall.
"""
from dataclasses import replace

import numpy as np
import pytest

from dmipy_replay import ScannerSequence, RFEvent, SequenceTiming, pgse
from dmipy_analytic.constants import GAMMA

from dmipy_sim import FreeDiffusion, Sphere, simulate
from dmipy_sim.engine.bloch import _simulate_bloch
from dmipy_sim.engine._fused import simulate_fused

D = 2e-9
T2 = 20e-3
TE = 40e-3


def _zero_wave(n_t, dt, rf=()):
    """A gradient-free grid of ``n_t`` samples on ``dt`` (span ``(n_t - 1) * dt``)."""
    return ScannerSequence(G=np.zeros((1, n_t, 3)), dt=dt, rf=rf)


def _still_spin(TE, dt, rf):
    """A zero-gradient grid spanning exactly ``TE`` with the given RF events."""
    return _zero_wave(int(round(TE / dt)) + 1, dt, rf=rf)


# ── the transverse clock: exp(-TE/T2) in every engine, at three step sizes ────────
@pytest.mark.parametrize("dt", [0.4e-3, 0.1e-3, 0.025e-3])
def test_still_spin_t2_stops_at_the_echo_bloch(dt):
    """Bloch engine: a still spin decays over TE, not TE + dt. One extra played step would cost
    exp(-dt/T2) - 1 = -1.98 % / -0.50 % / -0.12 % -- thousands of times the tolerance."""
    seq = _still_spin(TE, dt, rf=(RFEvent(0.0, 90.0, axis_deg=90.0),))
    s = _simulate_bloch(64, D, seq, FreeDiffusion(), T2=T2, seed=0)
    # float32 compounds one rounding per played step: 1601 steps * eps/2 ~ 5e-5 relative worst case.
    assert abs(s[0]) == pytest.approx(np.exp(-TE / T2), abs=1e-5)


@pytest.mark.parametrize("dt", [0.4e-3, 0.1e-3, 0.025e-3])
def test_still_spin_t2_stops_at_the_echo_fused_route(dt):
    """The phase route of ``simulate`` (the fused oracle) decays over TE as well."""
    seq = _still_spin(TE, dt, rf=())
    s = simulate_fused(64, D, seq, FreeDiffusion(), T2=T2, seed=0, require_gpu=False)
    assert float(s[0]) == pytest.approx(np.exp(-TE / T2), abs=1e-5)


def test_echo_train_reads_each_echo_at_its_own_sample():
    """Echo k of a train is the state at k*TE: exp(-k*TE/T2). A readout one step late would cost
    exp(-dt/T2) - 1 = -0.17 % per echo -- 170x the tolerance."""
    dt, TEc, n_echo, T2c = 1e-4, 4e-3, 4, 0.06
    n_t = n_echo * int(round(TEc / dt)) + 1
    echoes = tuple(int(round((k + 1) * TEc / dt)) for k in range(n_echo))
    rf = ([RFEvent(0.0, 90.0, axis_deg=90.0)]
          + [RFEvent((2 * k + 1) * (TEc / 2), 180.0, axis_deg=0.0) for k in range(n_echo)])
    ec = _simulate_bloch(64, D, replace(_zero_wave(n_t, dt), rf=rf, readout=echoes),
                         FreeDiffusion(), T2=T2c, seed=0)[0]
    for k in range(n_echo):
        assert abs(ec[k]) == pytest.approx(np.exp(-(k + 1) * TEc / T2c), abs=1e-5)


# ── the longitudinal clock ────────────────────────────────────────────────────────
@pytest.mark.parametrize("dt", [0.5e-3, 0.1e-3])
def test_t1_inversion_recovery_stops_at_the_echo(dt):
    """Mz after a 180 at t=0 read at TE is 1 - 2 exp(-TE/T1); one extra step of T1 would move it by
    2 exp(-TE/T1) (1 - exp(-dt/T1)) ~ 1.2e-3 at dt = 0.5 ms -- 100x the tolerance."""
    T1 = 0.8
    seq = _still_spin(TE, dt, rf=(RFEvent(0.0, 180.0, axis_deg=0.0),))
    _, mz = _simulate_bloch(64, D, seq, FreeDiffusion(), T1=T1, M0=1.0, seed=0, return_mz=True)
    assert float(mz[0]) == pytest.approx(1.0 - 2.0 * np.exp(-TE / T1), abs=1e-5)


def test_fused_t1_acts_over_exactly_the_played_stored_steps():
    """Fused route, pathway-gated wave: T2 accrues over the played transverse steps, T1 over the played
    stored steps -- the grid's last sample (the readout here) is held over nothing, so a gate value AT
    it acts over nothing. One extra played step reading the stored last sample would add dt/T1 =
    5e-4 relative -- 50x the tolerance."""
    dt, T1 = 0.4e-3, 0.8
    n_t = int(round(TE / dt)) + 1
    gate = np.ones(n_t)
    gate[-1] = 0.0                                     # stored AT the grid's last sample: held over nothing
    seq = ScannerSequence(G=np.zeros((1, n_t, 3)), dt=dt, gate=gate)
    s = simulate_fused(64, D, seq, FreeDiffusion(), T2=T2, T1=T1, seed=0, require_gpu=False)
    assert float(s[0]) == pytest.approx(np.exp(-(n_t - 1) * dt / T2), abs=1e-5)

    gate2 = np.ones(n_t)
    gate2[-2:] = 0.0                                   # stored over the last PLAYED step too
    seq2 = ScannerSequence(G=np.zeros((1, n_t, 3)), dt=dt, gate=gate2)
    s2 = simulate_fused(64, D, seq2, FreeDiffusion(), T2=T2, T1=T1, seed=0, require_gpu=False)
    assert float(s2[0]) == pytest.approx(np.exp(-(n_t - 2) * dt / T2 - dt / T1), abs=1e-5)


# ── the binding (MT) engine ───────────────────────────────────────────────────────
def test_binding_engine_clock_stops_at_the_echo():
    """The MT engine plays the same rule. On a sphere the walkers never reach (R = 1 m) nothing binds,
    so the clock is deterministic. The bound-fraction series has one entry per PLAYED step
    (n_t - 1 entries, not n_t), and the signal is exp(-(n_t - 1 - 1/2) dt / T2): the hard 90 at t=0
    is Strang-split across step 0 (half-relax, rotate, half-relax), so the transverse exists for half
    of step 0 -- the half step is the pulse's own splitting, not a missing step. One extra played step
    would cost exp(-dt/T2) - 1 = -2 % -- 2000x the tolerance."""
    dt = 0.4e-3
    n_t = int(round(TE / dt)) + 1
    seq = _still_spin(TE, dt, rf=(RFEvent(0.0, 90.0, axis_deg=90.0),))
    signals, bf = _simulate_bloch(64, D, seq, Sphere(radius=1.0), T2=T2, kappa_MT=1e-5, dwell_time=5e-3,
                                  T2_bound=1e-5, T1_bound=1.0, equilibrate_binding='off', seed=0,
                                  return_bound_frac=True, sub_steps=1)
    n_played = n_t - 1                       # the grid's last sample is held over nothing
    assert np.asarray(bf).shape == (n_played,)
    model = np.exp(-((n_played - 0.5) * dt) / T2)
    assert abs(signals[0]) == pytest.approx(model, abs=1e-5)


# ── the loss at walls ─────────────────────────────────────────────────────────────
def test_wall_loss_stops_at_the_echo():
    """Surface relaxivity on a sphere, still spin: the decay rate is the exact Brownstein-Tarr value
    (imported from the surface-relaxivity physics tests), not one step of contact more. At dt = 0.2 ms
    one extra played step would add lambda*dt/TE = 0.059 /s to the rate -- twice the tolerance, and
    ten times the Monte-Carlo standard error (measured seed spread ~0.006 /s at 20000 walkers)."""
    from tests.physics.test_surface_relaxivity_t1 import sphere_robin_decay

    R, rho, dt = 5e-6, 2e-5, 0.2e-3
    oracle = float(sphere_robin_decay(TE, D, R, rho)[0])
    lam_exact = -np.log(oracle) / TE
    seq = _still_spin(TE, dt, rf=(RFEvent(0.0, 90.0, axis_deg=90.0),))
    geom = Sphere(radius=R, surface_relaxivity_t2=rho)
    s = _simulate_bloch(20000, D, seq, geom, surface_relaxivity=rho, seed=0)
    lam = -np.log(abs(s[0])) / TE
    assert lam == pytest.approx(lam_exact, abs=0.03)


# ── the diffusion weighting: a user wave whose last sample carries gradient ────────
def _constant_gradient_spin_echo(n_t, dt, g):
    """A user-given constant-gradient spin echo: G = g on EVERY sample including the last (the readout
    sample), 90 at t=0, a hard 180 at T/2 with T = (n_t-1)*dt the grid span. The encoding refocuses,
    so the closed form is b = gamma^2 g^2 T^3 / 12."""
    T = (n_t - 1) * dt
    G = np.zeros((1, n_t, 3))
    G[0, :, 0] = g
    rf = (RFEvent(0.0, 90.0, axis_deg=90.0), RFEvent(T / 2.0, 180.0, axis_deg=0.0))
    return ScannerSequence(G=G, dt=dt, rf=rf), T


@pytest.mark.parametrize("n_t,dt", [(41, 1e-3), (81, 0.5e-3)])
def test_constant_gradient_to_the_last_sample_gives_the_closed_form_b(n_t, dt):
    """Free diffusion under a constant gradient held to the last sample attenuates at the closed form
    over the grid span T = (n_t-1)*dt. Playing one step more would hold the last sample's gradient
    over [T, T+dt] and over-count b by 15.5 % (dt/T = 1/40) / 7.8 % (1/80) -- measured, and far
    outside the tolerance, which covers the walk's own quadrature (< 0.2 % at sub_steps=8) and the
    Monte-Carlo error (~0.4 % at 40000 walkers)."""
    T = (n_t - 1) * dt
    g = float(np.sqrt(12.0 / (GAMMA ** 2 * T ** 3 * D)))       # closed-form b * D = 1
    seq, _ = _constant_gradient_spin_echo(n_t, dt, g)
    b_closed = GAMMA ** 2 * g ** 2 * T ** 3 / 12.0
    N = 40000
    sf = simulate_fused(N, D, seq, FreeDiffusion(), seed=0, require_gpu=False, sub_steps=8)
    sb = _simulate_bloch(N, D, seq, FreeDiffusion(), seed=0, sub_steps=8)
    for s in (float(sf[0]), abs(sb[0])):
        b_measured = -np.log(s) / D
        assert b_measured == pytest.approx(b_closed, rel=0.03)


# ── forward engine and replay of the same walk agree, without preparation ─────────
def test_forward_and_replay_agree_without_preparation():
    """No preparation time: the forward Bloch engine and the coefficient-walk replay route (exact)
    give the same still-spin signal, exp(-TE/T2), to float32 compounding. With preparation the two
    already agreed; the rule must hold without it too."""
    dt = 0.4e-3
    seq = _still_spin(TE, dt, rf=(RFEvent(0.0, 90.0, axis_deg=90.0),))
    fwd = _simulate_bloch(64, D, seq, FreeDiffusion(), T2=T2, seed=0)
    pack = simulate(64, D, seq, FreeDiffusion(), T2=T2, seed=0, require_gpu=False)
    exact = np.exp(-TE / T2)
    assert abs(fwd[0]) == pytest.approx(exact, abs=1e-5)
    assert float(pack[0]) == pytest.approx(exact, abs=1e-5)
    assert abs(fwd[0]) == pytest.approx(float(pack[0]), abs=1e-5)


def test_forward_and_replay_agree_with_preparation():
    """The prepared case is unchanged by the rule (it already cut the last step): forward and replay
    still agree at the prepared readout."""
    te, t2 = 40e-3, 50e-3
    budget = SequenceTiming(0.0, 0.0, 0.0, t_prep=4e-3)
    seq = pgse([1, 0, 0], 4e-3, 20e-3, bvalues=0, TE=te, n_t=401, timing=budget)
    fwd = _simulate_bloch(1, D, seq, FreeDiffusion(), T2=t2, seed=0)
    pack = simulate(1, D, seq, FreeDiffusion(), T2=t2, seed=0, require_gpu=False)
    exact = np.exp(-te / t2)
    assert abs(fwd[0]) == pytest.approx(exact, abs=2e-5)
    assert float(pack[0]) == pytest.approx(exact, abs=2e-5)


# ── named refusals at the rule's edges ────────────────────────────────────────────
def test_readout_at_sample_zero_is_refused():
    """Sample 0 is the grid's first instant: its state is the initial condition, which no played step
    emits -- refused by name, never read as scan output -1 (the last state)."""
    seq = replace(_zero_wave(11, 1e-3), readout=(0,))
    with pytest.raises(ValueError, match="readout sample 0"):
        _simulate_bloch(8, D, seq, FreeDiffusion(), T2=T2, seed=0)
    with pytest.raises(ValueError, match="readout sample 0"):
        simulate_fused(8, D, seq, FreeDiffusion(), seed=0, require_gpu=False)


def test_multi_echo_readout_has_no_fused_counterpart():
    seq = replace(_zero_wave(11, 1e-3), readout=(5, 10))
    with pytest.raises(ValueError, match="multi-echo readout"):
        simulate_fused(8, D, seq, FreeDiffusion(), seed=0, require_gpu=False)


def test_fused_readout_before_the_grid_end_is_refused():
    """The fused route returns the final carry -- the state at the grid's last sample. A readout before
    it has no fused counterpart; the coefficient-walk route reads at any readout sample."""
    seq = replace(_zero_wave(11, 1e-3), readout=(5,))
    with pytest.raises(ValueError, match="before the grid's last sample"):
        simulate_fused(8, D, seq, FreeDiffusion(), seed=0, require_gpu=False)


def test_bloch_reads_an_early_readout_at_its_own_sample():
    """A grid that runs past its readout: the Bloch engine plays the grid's n_t - 1 steps but reads the
    state at the readout sample -- exp(-k*dt/T2), not the grid end's exp(-(n_t-1)*dt/T2) (here a factor
    e^-1 away, 60000x the tolerance)."""
    dt, T2c, n_t, k = 0.4e-3, 20e-3, 101, 50
    seq = replace(_zero_wave(n_t, dt), rf=(RFEvent(0.0, 90.0, axis_deg=90.0),), readout=(k,))
    s = _simulate_bloch(64, D, seq, FreeDiffusion(), T2=T2c, seed=0)
    assert abs(s[0]) == pytest.approx(np.exp(-k * dt / T2c), abs=1e-5)


def test_hard_pulse_at_the_readout_instant_is_refused():
    """A hard pulse beginning exactly at the grid's last sample (the readout instant here) would act over
    the sample held over nothing; clamping it onto the last played step would move it a whole step early."""
    seq = replace(_zero_wave(11, 1e-3), rf=(RFEvent(10e-3, 90.0),))
    with pytest.raises(ValueError, match="rf_pulse_at_readout"):
        _simulate_bloch(8, D, seq, FreeDiffusion(), seed=0)
