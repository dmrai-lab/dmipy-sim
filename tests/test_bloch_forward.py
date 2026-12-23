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
    """A gradient-free grid of ``n_t`` samples on ``dt`` (span ``(n_t - 1) * dt``; the last sample is the
    readout, held over nothing -- pure RF + relaxation studies)."""
    return ScannerSequence(G=np.zeros((1, n_t, 3), dtype=np.float64), dt=dt)


# ── 1. transverse relaxation: 90 then free decay -> exp(-t/T2) ──────────────────
def test_transverse_decays_at_T2():
    n_t, dt, T2 = 200, 2e-4, 0.05
    wf = _zero_waveform(n_t, dt)                       # no gradient
    exc = [RFEvent(0.0, 90.0, axis_deg=90.0)]   # 90_y -> Mx
    s = _simulate_bloch(2000, D, replace(wf, rf=exc), FreeDiffusion(), T2=T2, seed=0)
    T = (n_t - 1) * dt        # the grid spans (n_t-1)*dt: the readout sample is held over nothing
    assert abs(s[0]) == pytest.approx(np.exp(-T / T2), rel=0.02)
    assert abs(np.angle(s[0])) < 1e-3                 # no gradient/offset -> no phase


# ── 2. inversion recovery: 180 then Mz -> M0(1 - 2 e^{-t/T1}) ────────────────────
def test_inversion_recovery_T1():
    n_t, dt, T1 = 300, 5e-4, 0.8
    wf = _zero_waveform(n_t, dt)
    inv = [RFEvent(0.0, 180.0, axis_deg=0.0)]    # 180_x inverts Mz
    _, mz = _simulate_bloch(2000, D, replace(wf, rf=inv), FreeDiffusion(), T1=T1, M0=1.0, seed=0, return_mz=True)
    T = (n_t - 1) * dt        # grid span, not n_t*dt: the readout sample is held over nothing
    assert mz[0] == pytest.approx(1.0 - 2.0 * np.exp(-T / T1), abs=0.01)


# ── 3. off-resonance free precession: phase = 2 pi f T, magnitude preserved ──────
def test_off_resonance_precession():
    n_t, dt, f = 200, 1e-5, 200.0                     # fine dt; f*T=0.4 turn (no wrap)
    wf = _zero_waveform(n_t, dt)
    exc = [RFEvent(0.0, 90.0, axis_deg=90.0)]
    s = _simulate_bloch(2000, D, replace(wf, rf=exc), FreeDiffusion(), off_resonance_hz=f, seed=0)     # no relaxation
    T = (n_t - 1) * dt        # grid span: the readout sample is held over nothing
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
    # steps+1 samples play `steps` steps: the readout sample is held over nothing, so the grid needs one
    # sample more than the number of steps it plays.
    wf = replace(_zero_waveform(steps + 1, dt), rf=rf)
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
    G = np.zeros((1, steps + 1, 3))          # steps+1 samples play `steps` steps (readout held over nothing)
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


def _relaxing_water_frame(rf, steps, dt, field, T1, T2, reads):
    """Midpoint exponential of the augmented Bloch system in the stationary frame."""
    h = dt / 4
    times = (np.arange(steps * 4) + 0.5) * h
    b1 = np.zeros(times.size, dtype=complex)
    for event in rf:
        start, end = event.window
        live = (times >= start) & (times < end)
        phase = np.deg2rad(event.axis_deg) + 2 * np.pi * event.offset_hz * (times[live] - start)
        b1[live] += np.deg2rad(event.flip_deg) / (end - start) * np.exp(1j * phase)
    wz = 2 * np.pi * field
    m = np.array([0.0, 0.0, 1.0, 1.0])
    out = []
    for i, b in enumerate(b1, 1):
        generator = [[-1 / T2, -wz, b.imag, 0], [wz, -1 / T2, -b.real, 0],
                     [-b.imag, b.real, -1 / T1, 1 / T1], [0, 0, 0, 0]]
        m = expm(h * np.asarray(generator)) @ m
        if i % 4 == 0 and i // 4 in reads:
            out.append(m[:3])
    return np.asarray(out)


@pytest.mark.parametrize('count,frequency,length,period', [(2, 500.0, 100, 200), (4, 1000.0, 38, 107)])
@pytest.mark.parametrize('gradient', [0.0, 0.01], ids=['no-slice', 'slice'])
@pytest.mark.parametrize('route', ['free', 'substeps', 'permeable', 'binding', 'trajectory'])
def test_offset_train_with_relaxation_in_water_frame(route, gradient, count, frequency, length, period):
    from dmipy_sim import Sphere
    from dmipy_sim.replay.trajectories import replay_bloch as replay_trajectory

    dt, T1, T2, z = 1e-5, 0.09, 0.025, 0.002
    # The cases state timings on a 20 us grid. Resolve them on two forward steps.
    length, period = 2 * length, 2 * period
    rf = [RFEvent((20 + i * period + length / 2) * dt, 60.0, axis_deg=23 + 31 * i,
                  duration_s=length * dt, offset_hz=frequency) for i in range(count)]
    steps = 40 + (count - 1) * period + length
    field = 113.0 + GAMMA * gradient * z / (2 * np.pi)
    expected = _relaxing_water_frame(rf, steps, dt, field, T1, T2, (steps,))[0]
    G = np.zeros((1, steps + 1, 3))          # steps+1 samples play `steps` steps (readout held over nothing)
    G[..., 2] = gradient
    if route == 'trajectory':
        trajectory = np.broadcast_to([0.0, 0.0, z], (1, steps + 1, 3))
        phase = np.full((1, steps + 1), 2 * np.pi * 113.0 * dt)
        state, _ = replay_trajectory(trajectory, dt, G, dt, rf, T1=T1, T2=T2,
                                     extra_phase_per_step=phase, return_state=True)
        actual = state[0, :, 0]
    else:
        geometry = FreeDiffusion() if route == 'free' else Sphere(radius=0.01)
        if route == 'permeable':
            geometry = Sphere(radius=0.01, permeability=1e-5)
        opts = dict(sub_steps=1 if route == 'free' else 2)
        if route == 'binding':
            # Equal rates isolate the RF operator from exchange. Start away from the wall
            # so the constant-gradient oracle also describes the nearly static walk.
            opts.update(kappa_MT=1e-5, dwell_time=0.005, T1_bound=T1, T2_bound=T2,
                        off_resonance_bound=0.0, equilibrate_binding='off')
        seq = ScannerSequence(G=G, dt=dt, rf=rf)
        signal, mz = _simulate_bloch(1, 1e-16, seq, geometry, r0=np.array([[0.0, 0.0, z]]),
                                     off_resonance_hz=113.0, T1=T1, T2=T2, return_mz=True, **opts)
        actual = [signal[0].real, signal[0].imag, mz[0]]
    # The forward engines turn by the pulse and then by the gradient in each step, a first-order error that halves with the
    # step. The replay of a trajectory takes both at once, and so does the binding engine for a uniform field.
    exact = route == 'trajectory' or (route == 'binding' and gradient == 0.0)
    np.testing.assert_allclose(actual, expected, atol=1e-3 if exact else 0.035, rtol=0)


@pytest.mark.parametrize('length', [1, 2, 37, 38, 75])
@pytest.mark.parametrize('start', [0, 1, 10, 130])
def test_a_pulse_starts_on_its_own_step_however_its_centre_is_written(length, start):
    from dmipy_sim.engine.bloch import _build_rf_schedule

    dt = 2e-5
    centre = start * dt + length * dt / 2
    for written in (centre, (start + length / 2) * dt, np.nextafter(centre, 0.0), np.nextafter(centre, 1.0)):
        flips, *_ = _build_rf_schedule([RFEvent(written, 60.0, duration_s=length * dt)], dt, 400)
        assert np.flatnonzero(flips).tolist() == list(range(start, start + length))


@pytest.mark.parametrize('offset', [0.0, 731.0])
@pytest.mark.parametrize('centre', [0.0, 2e-4, 5.9e-4])
def test_a_pulse_that_begins_before_the_sequence_is_refused_with_the_nearest_valid_one(centre, offset):
    """A finite pulse is stated by its centre, so one centred earlier than half its length begins before step 0. It is
    neither started at step 0 nor cut: it is refused by name, and the message states the same pulse centred at half
    its length."""
    from dmipy_sim.engine.bloch import _build_rf_schedule

    dt, length = 1e-5, 1.2e-3
    pulse = RFEvent(centre, 60.0, axis_deg=13.0, duration_s=length, offset_hz=offset)
    for play in (lambda: _build_rf_schedule([pulse], dt, 400),
                 lambda: _simulate_bloch(1, D, replace(_zero_waveform(400, dt), rf=[pulse]), FreeDiffusion())):
        with pytest.raises(ValueError, match='rf_pulse_starts_before_sequence') as refused:
            play()
        assert f't_s = {length / 2:.6g} s (half its length)' in str(refused.value)
        assert f'SequenceTiming, state t_prep = {length / 2:.6g} s or more' in str(refused.value)
        assert f'begins at {centre - length / 2:.6g} s' in str(refused.value)


def test_a_hard_pulse_at_zero_is_not_refused():
    from dmipy_sim.engine.bloch import _build_rf_schedule

    flips, *_ = _build_rf_schedule([RFEvent(0.0, 90.0)], 1e-5, 40)
    assert np.flatnonzero(flips).tolist() == [0]


@pytest.mark.parametrize('offset', [0.0, 731.0])
@pytest.mark.parametrize('written', ['centre', 'half-length', 'just-before'])
def test_the_nearest_valid_pulse_and_a_pulse_that_begins_at_zero_match_the_water_frame_in_both_engines(written, offset):
    """The pulse the refusal names, centred at half its length, begins at 0 and is played by the forward engine and
    read by the reader, each to its own step error against the water frame (the forward engine turns by the pulse and then
    by the field in each step, a first-order error; the reader takes both at once). A centre one rounding below half the
    length is within the tolerance (1e-9 of the step) and is played too."""
    dt, steps, field, length = 1e-5, 400, 113.0, 1.2e-3
    centre = {'centre': 6e-4, 'half-length': length / 2.0, 'just-before': np.nextafter(length / 2.0, 0.0)}[written]
    rf = [RFEvent(centre, 60.0, axis_deg=13.0, duration_s=length, offset_hz=offset)]
    expected = _water_frame(rf, steps * dt, field)
    # steps+1 samples play `steps` steps: the readout sample is held over nothing.
    actual = _forward_state(replace(_zero_waveform(steps + 1, dt), rf=rf), FreeDiffusion(), off_resonance_hz=field)
    extra = np.full((1, steps + 1), 2 * np.pi * field * dt)
    replayed, _ = replay_bloch(np.zeros((1, steps + 1, 3)), dt, np.zeros((1, steps + 1, 3)),
                               dt, rf, extra_phase_per_step=extra, return_state=True)
    np.testing.assert_allclose(actual, expected, atol=0.02, rtol=0)
    np.testing.assert_allclose(replayed[0, :, 0], expected, atol=0.001, rtol=0)
    np.testing.assert_allclose(actual, replayed[0, :, 0], atol=0.02, rtol=0)


@pytest.mark.parametrize('binding', [False, True], ids=['plain', 'binding'])
def test_an_echo_inside_a_carrier_pulse_uses_the_water_frame(binding):
    from dmipy_sim import Sphere

    dt, T1, T2, field = 2e-5, 0.09, 0.025, 113.0
    rf = [RFEvent(47.5 * dt, 60.0, axis_deg=23.0, duration_s=75 * dt, offset_hz=500.0),
          RFEvent(149 * dt, 60.0, axis_deg=54.0, duration_s=38 * dt, offset_hz=1000.0)]
    reads = (157, 190)
    expected = _relaxing_water_frame(rf, reads[-1], dt, field, T1, T2, reads)
    # readout sample i is the state at i*dt (after step i-1), so the grid needs reads[-1]+1 samples to
    # play reads[-1] steps and read the samples `reads` themselves.
    seq = ScannerSequence(G=np.zeros((1, reads[-1] + 1, 3)), dt=dt, rf=rf, readout=reads)
    opts = {}
    if binding:
        opts.update(kappa_MT=1e-5, dwell_time=0.005, T1_bound=T1, T2_bound=T2,
                    off_resonance_bound=0.0, equilibrate_binding='off')
    signal = _simulate_bloch(1, 1e-16, seq, Sphere(radius=0.01), r0=np.zeros((1, 3)),
                             T1=T1, T2=T2, off_resonance_hz=field, sub_steps=2, **opts)
    np.testing.assert_allclose(signal[0], expected[:, 0] + 1j * expected[:, 1], atol=1e-3 if binding else 0.035, rtol=0)


@pytest.mark.parametrize('offsets', [(0.0, 0.0), (500.0, 1000.0)], ids=['on-resonance', 'offset'])
@pytest.mark.parametrize('binding', [False, True], ids=['plain', 'binding'])
def test_a_sequence_that_ends_inside_a_pulse_is_the_longer_one_read_there(binding, offsets):
    from dmipy_sim import Sphere

    dt = 2e-5
    rf = [RFEvent(47.5 * dt, 60.0, axis_deg=23.0, duration_s=75 * dt, offset_hz=offsets[0]),
          RFEvent(149 * dt, 60.0, axis_deg=54.0, duration_s=38 * dt, offset_hz=offsets[1])]
    opts = dict(kappa_MT=1e-5, dwell_time=0.005, T1_bound=0.09, T2_bound=0.025, off_resonance_bound=0.0,
                equilibrate_binding='off') if binding else {}

    def play(steps, readout):
        seq = ScannerSequence(G=np.zeros((1, steps, 3)), dt=dt, rf=rf, readout=readout)
        return _simulate_bloch(1, 1e-16, seq, Sphere(radius=0.01), r0=np.zeros((1, 3)), T1=0.09, T2=0.025,
                               off_resonance_hz=113.0, sub_steps=2, **opts)[0]

    ends = (131, 149, 157, 168, 169)                       # the second pulse plays steps 130 to 167
    longer = play(190, tuple(end - 1 for end in ends))
    np.testing.assert_allclose([np.ravel(play(end, (end - 1,)))[0] for end in ends], longer, atol=1e-6, rtol=0)


def test_a_pulse_that_begins_after_the_sequence_is_refused():
    from dmipy_sim.engine.bloch import _build_rf_schedule

    for duration in (0.0, 40e-5):
        with pytest.raises(ValueError, match="after the sequence's end"):
            _build_rf_schedule([RFEvent(130e-5, 60.0, duration_s=duration)], 1e-5, 100)



def test_prepared_builder_echo_is_coherent_in_the_forward_and_replay_engines():
    from dmipy_replay import SequenceTiming
    from dmipy_sim.replay.trajectories import replay_bloch as read_trajectories

    dt, te, length = 20e-6, 40e-3, 2e-3
    budget = SequenceTiming(length, 0.12e-3, 2e-3, t_prep=length / 2)
    seq = pgse([1, 0, 0], 4e-3, 20e-3, bvalues=0, TE=te, n_t=2001, timing=budget)
    hard = replace(seq, rf=[replace(event, duration_s=0.0) for event in seq.rf])
    fields = np.linspace(-100.0, 100.0, 5)
    extra = np.broadcast_to(2 * np.pi * dt * fields[:, None], (len(fields), seq.n_t))
    walk = np.zeros((*extra.shape, 3))
    def forward(wf):
        return np.array([_simulate_bloch(1, D, wf, FreeDiffusion(), off_resonance_hz=f, seed=0)[0] for f in fields])

    def replay(wf):
        return read_trajectories(walk, dt, wf.G, wf.dt, wf.rf, extra_phase_per_step=extra,
                                 echo_steps=wf.readout, echo_per_walker=True)[0, 0]

    delay = (2 / np.pi - 0.5) * length + budget.t_refocus / 2 + dt
    floor = np.mean(np.cos(2 * np.pi * fields * delay))
    for engine in (forward, replay):
        hard_xy = engine(hard)
        unit = hard_xy / np.abs(hard_xy)
        np.testing.assert_allclose(unit, np.full(fields.size, unit[2]), atol=2e-5, rtol=0)
        relative = engine(seq) / hard_xy
        coherence = abs(relative.mean()) / np.abs(relative).mean()
        print(f"{engine.__name__}: finite coherence {coherence:.8f}, bound {floor:.8f}")
        assert coherence >= floor


def test_the_forward_t2_clock_stops_at_the_prepared_readout():
    from dmipy_replay import SequenceTiming

    dt, te, t2 = 1e-4, 40e-3, 50e-3
    budget = SequenceTiming(0.0, 0.0, 0.0, t_prep=4e-3)
    seq = pgse([1, 0, 0], 4e-3, 20e-3, bvalues=0, TE=te, n_t=401, timing=budget)
    signal = _simulate_bloch(1, D, seq, FreeDiffusion(), T2=t2, seed=0)
    # The forward scan compounds a float32 exponential at every step.
    np.testing.assert_allclose(abs(signal), [np.exp(-te / t2)], atol=2e-5, rtol=0)
