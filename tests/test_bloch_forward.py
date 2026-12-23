"""Forward vector-Bloch engine (Piece B of the MT staging ladder).

Pins ``dmipy_sim.engine.bloch._simulate_bloch`` -- the single-pass engine that carries
M=(Mx,My,Mz) through real RF pulses + gradient + relaxation (no replay, no
susceptibility) -- against analytic Bloch results and against the scalar cos-phi
engine (``core.simulate``), which it must reproduce on the identical walk.

Free diffusion (no restriction) so a coarse dt already resolves the walk; small
walker counts suffice because with G=0 every walker is coherent.
"""

from dataclasses import replace
import numpy as np
from dmipy_replay import ScannerSequence
from dmipy_replay import RFEvent
import pytest
from scipy.linalg import expm

from dmipy_analytic.constants import GAMMA
from dmipy_replay.acquisition.rf import B1Pulse
from dmipy_replay.replay.bloch import replay_bloch

from dmipy_sim import simulate, FreeDiffusion
from dmipy_replay import pgse, set_b
from dmipy_sim.engine.bloch import _simulate_bloch

D = 2e-9


def _zero_waveform(n_t, dt):
    """A gradient-free timeline of ``n_t`` steps (pure RF + relaxation studies)."""
    return ScannerSequence(G=np.zeros((1, n_t, 3), dtype=np.float64), dt=dt)


# ── 1. transverse relaxation: 90 then free decay -> exp(-t/T2) ──────────────────
def test_transverse_decays_at_T2():
    n_t, dt, T2 = 200, 2e-4, 0.05
    wf = _zero_waveform(n_t, dt)                       # no gradient
    exc = [RFEvent(0.0, 90.0, axis_deg=90.0)]   # 90_y -> Mx
    s = _simulate_bloch(2000, D, replace(wf, rf=exc), FreeDiffusion(), T2=T2, seed=0)
    T = n_t * dt
    assert abs(s[0]) == pytest.approx(np.exp(-T / T2), rel=0.02)
    assert abs(np.angle(s[0])) < 1e-3                 # no gradient/offset -> no phase


# ── 2. inversion recovery: 180 then Mz -> M0(1 - 2 e^{-t/T1}) ────────────────────
def test_inversion_recovery_T1():
    n_t, dt, T1 = 300, 5e-4, 0.8
    wf = _zero_waveform(n_t, dt)
    inv = [RFEvent(0.0, 180.0, axis_deg=0.0)]    # 180_x inverts Mz
    _, mz = _simulate_bloch(2000, D, replace(wf, rf=inv), FreeDiffusion(), T1=T1, M0=1.0, seed=0, return_mz=True)
    T = n_t * dt
    assert mz[0] == pytest.approx(1.0 - 2.0 * np.exp(-T / T1), abs=0.01)


# ── 3. off-resonance free precession: phase = 2 pi f T, magnitude preserved ──────
def test_off_resonance_precession():
    n_t, dt, f = 200, 1e-5, 200.0                     # fine dt; f*T=0.4 turn (no wrap)
    wf = _zero_waveform(n_t, dt)
    exc = [RFEvent(0.0, 90.0, axis_deg=90.0)]
    s = _simulate_bloch(2000, D, replace(wf, rf=exc), FreeDiffusion(), off_resonance_hz=f, seed=0)     # no relaxation
    T = n_t * dt
    assert abs(s[0]) == pytest.approx(1.0, rel=1e-3)   # magnitude conserved
    assert np.angle(s[0]) == pytest.approx(2.0 * np.pi * f * T, rel=1e-3)


# ── 4. PGSE parity vs the scalar engine (identical walk) + analytic exp(-bD) ─────
def test_pgse_parity_with_scalar_engine():
    b = 1.0e9
    wf = set_b(pgse([[1., 0., 0.]], 0.01, 0.03, gradient_strengths=0.05, n_t=300), b)
    geom, N, seed = FreeDiffusion(), 16000, 7
    scalar = simulate(N, D, wf, geom, seed=seed, require_gpu=False)  # <cos phi>
    # 90_y -> Mx = cos phi, then the waveform's own 180: G is the physical same-sign pair, the pulse refocuses
    rf = [RFEvent(0.0, 90.0, axis_deg=90.0)] + [e for e in wf.rf if e.flip_deg == 180]
    vec = _simulate_bloch(N, D, replace(wf, rf=rf), geom, seed=seed)              # no relaxation
    tol = max(0.02, 1.0 / np.sqrt(N))
    # same seed + FreeDiffusion (identity reflect) => bit-identical walk
    assert np.real(vec[0]) == pytest.approx(float(scalar[0]), abs=tol)
    assert np.real(vec[0]) == pytest.approx(np.exp(-b * D), abs=tol)  # free-diffusion truth


# ── 5. emergent CPMG refocusing: a 180 train refocuses a static off-resonance ────
def test_cpmg_refocuses_static_offset():
    dt, TE, n_echo, T2, f = 1e-4, 4e-3, 4, 0.06, 100.0
    half = int(round((TE / 2) / dt))
    n_t = n_echo * int(round(TE / dt)) + 1
    wf = _zero_waveform(n_t, dt)
    echo_steps = [int(round((k + 1) * TE / dt)) for k in range(n_echo)]

    exc = [RFEvent(0.0, 90.0, axis_deg=90.0)]         # 90_y
    refocus = [RFEvent((2 * k + 1) * (TE / 2), 180.0, axis_deg=0.0)
               for k in range(n_echo)]                               # 180_x train

    ec = _simulate_bloch(4000, D, replace(wf, rf=exc + refocus, readout=echo_steps), FreeDiffusion(), T2=T2, off_resonance_hz=f, seed=0)[0]
    # echoes track T2 and the static offset is REFOCUSED (phase ~0 at every echo)
    for k in range(n_echo):
        t = (k + 1) * TE
        assert abs(ec[k]) == pytest.approx(np.exp(-t / T2), rel=0.03)
        assert abs(np.angle(ec[k])) < 0.15

    # control: WITHOUT the 180 train the same static offset dephases the phase away
    free = _simulate_bloch(4000, D, replace(wf, rf=exc, readout=echo_steps), FreeDiffusion(), T2=T2, off_resonance_hz=f, seed=0)[0]
    assert abs(np.angle(free[-1])) > 1.0                            # large unrefocused phase


def _spin_rotation(x, y, z):
    """Exact rotation for the integrated angular velocity (x, y, z)."""
    return expm(np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]))


def _water_frame(rf, stop, field):
    """Exact water-frame solution of rectangular pulses in a constant field."""
    magnetization = np.array([0.0, 0.0, 1.0])
    time = 0.0
    for event in rf:
        start, end = event.window
        magnetization = _spin_rotation(0, 0, 2 * np.pi * field * (start - time)) @ magnetization
        flip, axis = np.deg2rad([event.flip_deg, event.axis_deg])
        detuning = 2 * np.pi * (field - event.offset_hz) * event.duration_s
        rotation = _spin_rotation(flip * np.cos(axis), flip * np.sin(axis), detuning)
        carrier = _spin_rotation(0, 0, 2 * np.pi * event.offset_hz * event.duration_s)
        magnetization = carrier @ rotation @ magnetization
        time = end
    return _spin_rotation(0, 0, 2 * np.pi * field * (stop - time)) @ magnetization


def _forward_state(wf, geometry, **kwargs):
    signal, mz = _simulate_bloch(4, D, wf, geometry, return_mz=True, **kwargs)
    return np.array([signal[0].real, signal[0].imag, mz[0]])


@pytest.mark.parametrize("offsets", [(731.0, 731.0), (731.0, 0.0, -413.0)])
def test_fractional_carrier_train_matches_water_frame_and_reader(offsets):
    dt, steps, field = 1e-5, 1200, 113.0
    rf = [RFEvent(0.0012 + i * 0.00317, 58.0 + 8.0 * i, axis_deg=13.0 + 51.0 * i,
                  duration_s=0.0012, offset_hz=offset) for i, offset in enumerate(offsets)]
    expected = _water_frame(rf, steps * dt, field)
    wf = replace(_zero_waveform(steps, dt), rf=rf)
    actual = _forward_state(wf, FreeDiffusion(), off_resonance_hz=field)
    extra = np.full((1, steps + 1), 2 * np.pi * field * dt)
    replayed, _ = replay_bloch(np.zeros((1, steps + 1, 3)), dt, np.zeros((1, steps + 1, 3)),
                               dt, rf, extra_phase_per_step=extra, return_state=True)
    # Forward uses RF then precession on each step. The reader centres the RF.
    np.testing.assert_allclose(actual, expected, atol=0.02, rtol=0)
    np.testing.assert_allclose(replayed[0, :, 0], expected, atol=0.001, rtol=0)
    np.testing.assert_allclose(actual, replayed[0, :, 0], atol=0.02, rtol=0)


def test_positive_carrier_selects_positive_slice_and_matches_turning_envelope():
    dt, steps, gradient, z = 2e-6, 1000, 0.01, 0.01
    frequency = GAMMA * gradient * z / (2 * np.pi)
    pulse = RFEvent(0.001, 90.0, axis_deg=27.0, duration_s=0.0012, offset_hz=frequency)
    times = (np.arange(600) + 0.5) * dt
    phase = 2 * np.pi * frequency * times
    b1 = (np.pi / 2) / (GAMMA * pulse.duration_s)
    turning = replace(pulse, offset_hz=0.0, envelope=B1Pulse(b1 * np.exp(1j * phase), dt))
    G = np.zeros((1, steps, 3))
    G[..., 2] = gradient
    geom = FreeDiffusion()
    states = []
    for position in (z, -z):
        r0 = np.array([[0.0, 0.0, position]])
        expected = _water_frame([pulse], steps * dt, GAMMA * gradient * position / (2 * np.pi))
        wf = ScannerSequence(G=G, dt=dt, rf=[pulse])
        signal, mz = _simulate_bloch(1, 1e-14, wf, geom, r0=r0, return_mz=True)
        explicit, explicit_mz = _simulate_bloch(1, 1e-14, replace(wf, rf=[turning]), geom,
                                                r0=r0, return_mz=True)
        state = np.array([signal[0].real, signal[0].imag, mz[0]])
        np.testing.assert_allclose(state, expected, atol=0.035, rtol=0)
        np.testing.assert_allclose(state, [explicit[0].real, explicit[0].imag, explicit_mz[0]],
                                   atol=0.035, rtol=0)
        states.append(state)
    assert abs(states[0][2]) < 0.01
    assert states[1][2] > 0.99
