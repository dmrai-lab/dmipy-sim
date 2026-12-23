"""Pulseq (.seq) interoperability: from_pulseq / to_pulseq round-trips.

dmipy-sim speaks the field's lingua franca: import any .seq and simulate it,
export ours back out.  The round-trip b-value is the consistency/safety check on
the bridge.
"""
import os
import tempfile
from dataclasses import replace

import warnings

import numpy as np
from dmipy_replay import RFEvent
import pytest

pytest.importorskip("pypulseq")
import pypulseq as pp

from dmipy_replay.sequences import ogse, pgse
from dmipy_replay.acquisition.scanner_sequence import ScannerSequence
from dmipy_replay.sequences.pulseq import from_pulseq
from dmipy_sim.sequences import to_pulseq, make_system, PULSEQ_SYSTEMS
from dmipy_analytic.constants import GAMMA
import jax.numpy as jnp

BVEC = np.array([[1., 0., 0.]], dtype=np.float32)


def _b(wf):
    return float(wf.b()[0])


def test_scanner_catalogue_opts():
    """Named scanners resolve to a pypulseq Opts with dmipy-sim's gamma."""
    for name in PULSEQ_SYSTEMS:
        sysd = make_system(name)
        assert abs(sysd.gamma - GAMMA / (2 * np.pi)) < 1.0          # Hz/T
        assert sysd.max_grad > 0 and sysd.max_slew > 0


def test_roundtrip_slew_limited_preserves_bvalue():
    """A realizable (slew-limited) gradient built to a budget -- every pulse in its own window -- survives
    ScannerSequence -> .seq -> ScannerSequence with the diffusion b-value preserved to <0.1% and the grid intact."""
    from dmipy_replay.acquisition.timing import SequenceTiming
    wf = ogse(BVEC, 1 / (2 * 0.01), 0.01, gradient_strengths=0.05, shape="trapezoid", Delta=0.04, n_t=400, slew_rate=200.0,
              timing=SequenceTiming(t_excite=1e-3, t_refocus=2e-3, t_readout_pre_echo=1e-3))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rt.seq")
        to_pulseq(wf, filename=p)
        wf2 = from_pulseq(p)
    assert abs(_b(wf2) - _b(wf)) <= 1e-3 * _b(wf)
    assert int(wf2.echo_idx) == int(wf.echo_idx)
    # RF schedule preserved via definitions
    flips = sorted(e.flip_deg for e in (wf2.rf or []))
    assert 90.0 in flips


def test_roundtrip_square_incurs_expected_ramp_cost():
    """A SQUARE (infinite-slew) pgse cannot be represented exactly by Pulseq
    (which must ramp the edges) -- the b-value shifts by a few percent.  This is
    correct physics (Pulseq describes realizable gradients), not a bridge bug, so
    we assert it stays bounded rather than exact.

    Exported with native_rf=False so this measures the RASTER cost alone. With native RF the excitation of
    a square waveform lands on live gradient and must interrupt it, which adds its own duration -- a real
    and separately-tested cost, but not the one this test is about."""
    def cost(n_t):
        wf = pgse(BVEC, 0.01, 0.04, gradient_strengths=0.05, n_t=n_t, slew_rate=np.inf)   # explicitly the idealized square waveform
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sq.seq")
            to_pulseq(wf, filename=p, native_rf=False)
            wf2 = from_pulseq(p)
        return abs(_b(wf2) - _b(wf)) / _b(wf), float(wf.dt) / 0.01
    # The cost is the raster's: every edge of a lobe becomes a one-sample ramp, so b moves by a few samples' worth
    # of a lobe and halves when the grid is halved (measured 2.2 dt / delta at 200, 400 and 800 samples;
    # dmipy-sim#405). A fixed percentage would encode one grid's cost.
    rel_200, frac_200 = cost(200)
    rel_400, frac_400 = cost(400)
    assert rel_200 < 3.0 * frac_200 and rel_400 < 3.0 * frac_400
    assert rel_200 / rel_400 == pytest.approx(2.0, rel=0.1)


def test_from_pulseq_native_file():
    """Import a .seq built natively by pypulseq (no dmipy definitions): the
    gradient is rasterised and the 90/180 RF schedule is recovered from Pulseq's
    own event times."""
    sysd = make_system('siemens_prisma', grad_raster_time=1e-5)
    seq = pp.Sequence(system=sysd)
    delta, Delta, g_T = 8e-3, 24e-3, 0.03
    trap = pp.make_trapezoid('x', amplitude=g_T * sysd.gamma, flat_time=delta, system=sysd)
    seq.add_block(pp.make_block_pulse(np.pi / 2, duration=1e-3, system=sysd))
    seq.add_block(trap)
    gap = Delta - delta - pp.calc_duration(trap) + 1e-3
    seq.add_block(pp.make_delay(gap))
    seq.add_block(pp.make_block_pulse(np.pi, duration=1e-3, system=sysd, use='refocusing'))
    seq.add_block(trap)
    seq.add_block(pp.make_delay(gap))                        # the readout sits at the spin echo, as far after the 180 as the 90 before it
    seq.add_block(pp.make_adc(num_samples=1, duration=1e-5, system=sysd))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "native.seq")
        seq.write(p)
        wf = from_pulseq(p, dt=5e-5)

    G = np.asarray(wf.G)
    assert G.shape[0] == 1 and G.shape[2] == 3
    assert abs(float(np.abs(G).max()) - g_T) < 1e-3          # peak gradient recovered (T/m)
    flips = sorted(e.flip_deg for e in wf.rf)                # gamma int |B1| dt of the played pulses (RFEvent)
    assert flips == pytest.approx([90.0, 180.0], abs=1e-9)   # clean schedule, no duplicates
    t180 = [e.t_s for e in wf.rf if e.label == "refocus"][0]
    assert t180 > 0                                          # refocusing after excitation
    assert 0 <= int(wf.echo_idx) <= G.shape[1] - 1

    # folding the physical gradient at the 180 yields a positive, finite diffusion b
    i180 = int(round(t180 / wf.dt))
    Gf = G.copy(); Gf[:, i180:, :] *= -1.0
    b_eff = _b(ScannerSequence(G=jnp.asarray(Gf), dt=wf.dt, readout=(wf.echo_idx,)))
    assert b_eff > 0 and np.isfinite(b_eff)


def test_pulseq_timing_extracts_spin_echo_budget():
    """pulseq_timing reads the 90/180/ADC schedule from a .seq → the diffusion
    spin-echo timing budget (RF durations, TE, readout-pre-echo) that feeds
    dmipy_design.SequenceTiming."""
    from dmipy_replay.sequences.pulseq import pulseq_timing
    sysm = pp.Opts(max_grad=80, grad_unit='mT/m', max_slew=200, slew_unit='T/m/s',
                   rf_dead_time=1e-4, rf_ringdown_time=3e-5, adc_dead_time=1e-5,
                   grad_raster_time=1e-5)
    seq = pp.Sequence(system=sysm)
    seq.add_block(pp.make_block_pulse(flip_angle=np.pi / 2, duration=2e-3, system=sysm))
    seq.add_block(pp.make_delay(15e-3))                       # pre-180 gap
    seq.add_block(pp.make_block_pulse(flip_angle=np.pi, duration=3e-3, system=sysm))
    seq.add_block(pp.make_delay(5e-3))                        # post-180 gap
    seq.add_block(pp.make_adc(num_samples=64, duration=20e-3, system=sysm))
    tm = pulseq_timing(seq)
    assert abs(tm['t_excite'] - 2e-3) < 1e-6
    assert abs(tm['t_refocus'] - 3e-3) < 1e-6
    assert abs(tm['readout_duration'] - 20e-3) < 1e-6
    # 90 centre ≈1.1 ms, 180 centre ≈18.7 ms → TE ≈35.2 ms; echo lands inside the ADC
    assert abs(tm['TE'] - 0.0352) < 6e-4
    assert 0.0 < tm['t_readout_pre_echo'] < tm['readout_duration']
    assert abs(tm['t_readout_pre_echo'] - 0.0111) < 6e-4


def test_stimulated_echo_state_survives_the_round_trip():
    """TM and stimulated_echo must round-trip, DERIVED from the RF schedule rather than stored.

    A PGSTE's mixing time is a gap with no gradient on it, so a bridge that inspects only G loses it
    silently: the waveform still round-trips, the b-value (the existing check above) still round-trips,
    and nothing raises -- but the reimported sequence is a spin echo. Anything branching on
    TM/stimulated_echo (the T1 term in the step function, pathway signs, replay envelope summaries) then
    takes the wrong branch for the rest of the run.

    It is recovered from the pulses, which are what define a stimulated echo: storage and recall 90s, with
    TM the gap between them. That holds for any sequence whose RF is described, not only for files we
    wrote, and leaves no stored copy to disagree with the schedule.
    """
    from dmipy_replay.sequences import pgste

    w = pgste([[1, 0, 0]], 5e-3, 20e-3, gradient_strengths=0.04, n_t=400)
    assert w.TM is not None and w.stimulated_echo, "precondition: pgste must set the STE state"

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ste.seq")
        to_pulseq(w, 0, filename=path)
        back = from_pulseq(path)

    assert back.TM == pytest.approx(w.TM), "mixing time lost on round-trip"
    assert back.stimulated_echo is True, "stimulated-echo flag lost on round-trip"


def test_spin_echo_round_trip_does_not_invent_a_mixing_time():
    """The converse: a 90/180 spin echo must yield TM=None rather than a default."""
    w = pgse([[1, 0, 0]], 5e-3, 20e-3, gradient_strengths=0.04, n_t=400)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "se.seq")
        to_pulseq(w, 0, filename=path)
        back = from_pulseq(path)
    assert back.TM is None
    assert back.stimulated_echo is False


def test_mixing_time_is_derived_from_the_pulses_not_from_a_stored_value():
    """The derivation must read the schedule, not a cached number.

    Pinned by feeding a schedule directly: a stored value could agree with the waveform by construction
    while the rule that produced it is wrong, so the rule is exercised on its own. Covers both the labelled
    form and the bare flip-angle pattern a foreign file would present.
    """
    from dmipy_replay.acquisition.rf import RFSchedule

    labelled = [RFEvent(0.0, 90, 'Mz→Mxy'),
                RFEvent(5e-3, 90, 'store'),
                RFEvent(25e-3, 90, 'recall')]
    tm, ste_ = RFSchedule(labelled).mixing_time
    assert ste_ and tm == pytest.approx(20e-3)

    # same pulses, no labels -- the flip-angle pattern alone must still give the mixing time
    bare = [RFEvent(e.t_s, e.flip_deg) for e in labelled]
    tm2, ste2 = RFSchedule(bare).mixing_time
    assert ste2 and tm2 == pytest.approx(20e-3)

    # a spin echo is not a stimulated echo
    se = [RFEvent(0.0, 90), RFEvent(12e-3, 180)]
    assert RFSchedule(se).mixing_time == (None, False)
    assert RFSchedule([]).mixing_time == (None, False)


def test_native_rf_export_is_scanner_shaped_and_costs_time_when_there_is_no_gap():
    """Native RF export emits real pulses and the PHYSICAL gradient, and says what that costs.

    Whether a pulse has somewhere to go is a property of the sequence, not of its family. A PGSE built to a
    timing budget keeps its lobes out of the pulse windows, so export is free and the round trip exact. An
    OGSE with instantaneous pulses and no budget oscillates right up to each pulse, so each must be inserted
    and the sequence lengthens -- what it would cost on a scanner, warned about rather than hidden, and
    asserted here rather than assumed.
    """
    from dmipy_replay.sequences import pgse, ogse
    from dmipy_replay.acquisition.timing import SequenceTiming

    free = pgse([[1, 0, 0]], 5e-3, 20e-3, gradient_strengths=0.04, n_t=400,
                timing=SequenceTiming(t_excite=2e-3, t_refocus=4e-3, t_readout_pre_echo=2e-3))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        seq = to_pulseq(free, 0)
        assert not [x for x in w if issubclass(x.category, RuntimeWarning)], \
            "pulses sit in gradient gaps here, so native export should cost nothing"
    back = from_pulseq(seq)
    assert abs(_b(back) - _b(free)) <= 2e-3 * _b(free)

    # real RF blocks, not one excitation plus metadata
    flips = sorted({round(e.flip_deg) for e in (back.rf or [])})
    assert flips == [90, 180], f"expected a 90/180 schedule read from the blocks, got {flips}"

    # An OGSE with instantaneous pulses oscillates right up to its 90 (the block starts at t = 0), so that pulse
    # has no free raster and must be inserted; the 180 sits between the two blocks and may or may not find one
    # (the grid's rounding decides). Assert the CONSEQUENCE -- the exported sequence is longer by one sample per
    # inserted pulse, at least one and at most all -- rather than the wording of the warning.
    tight = ogse([[1, 0, 0]], 100.0, (40e-3) / 2, gradient_strengths=0.04, shape="cosine", slew_rate=np.inf, n_t=400)
    n_pulses = len(tight.rf or [])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        seq_t = to_pulseq(tight, 0)
        assert any(issubclass(x.category, RuntimeWarning) for x in w), \
            "inserting RF changes the timing; that must be announced"
    n_exported = int(seq_t.definitions["dmipy_n_t"])
    assert 400 < n_exported <= 400 + n_pulses, \
        "each inserted pulse must lengthen the exported sequence by its own duration"

    back_t = from_pulseq(seq_t)
    assert np.asarray(back_t.G).shape[1] == n_exported

    # the gradient is paused, not notched: every original sample survives, in order
    g0 = np.asarray(tight.G)[0, :, 0]
    g1 = np.asarray(back_t.G)[0, :, 0]
    assert np.count_nonzero(g1) >= np.count_nonzero(g0) - 2 * n_pulses, \
        "inserting a pulse must not delete gradient samples"


def test_a_gradient_free_train_inserts_nothing():
    """A CPMG is a 90 and a train of 180s; with no gradient of its own every pulse already has a slot.

    Guards against treating "many pulses" as "must lengthen": the cost comes from the gradient being on,
    not from the number of pulses. Adding the optional constant diffusion gradient -- which is never off --
    is what forces room to be made for all five.
    """
    from dmipy_replay.sequences import cpmg

    plain = cpmg(4, 10e-3, gradient_strengths=0.0, gradient_directions=[[1, 0, 0]], n_t_per_echo=50)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        seq = to_pulseq(plain, 0)
        assert not [x for x in w if issubclass(x.category, RuntimeWarning)], \
            "a gradient-free echo train costs nothing to export natively"
    n0 = np.asarray(plain.G).shape[1]
    assert int(seq.definitions["dmipy_n_t"]) == n0
    assert len(plain.rf) == 5                      # the pulses are there; they simply fit

    weighted = cpmg(4, 10e-3, gradient_strengths=0.04, gradient_directions=[[1, 0, 0]], n_t_per_echo=50)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        seq_w = to_pulseq(weighted, 0)
        assert [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert int(seq_w.definitions["dmipy_n_t"]) == n0 + 5


def test_a_coarse_grid_plays_as_ramps_on_a_real_scanner_or_is_refused():
    """On a real system the grid must sit on the scanner's raster; each step is then a linear ramp between the
    samples (the b the scanner encodes differs from the step function the walk integrates by O(dt / lobe)),
    and a grid off the raster is refused naming the ones that fit."""
    from dmipy_replay.acquisition.timing import SequenceTiming
    tm = SequenceTiming(t_excite=2e-3, t_refocus=4e-3, t_readout_pre_echo=2e-3)
    on = pgse(BVEC, 8e-3, 30e-3, gradient_strengths=0.04, TE=0.08, n_t=81, timing=tm)         # dt = 1 ms = 100 rasters
    seq = to_pulseq(on, system=make_system("siemens_prisma"))
    ok, err = seq.check_timing()
    assert ok, err
    back = from_pulseq(seq)
    assert abs(_b(back) - _b(on)) <= 0.05 * _b(on)                 # ramps, not steps: a few percent
    for t_prep in (0.0, 1e-3):                          # the grids are those of the echo time asked for, preparation or not
        timing = replace(tm, t_prep=t_prep)
        off = pgse(BVEC, 8e-3, 30e-3, gradient_strengths=0.04, TE=0.08, n_t=100, timing=timing)    # dt = 808 us
        with pytest.raises(ValueError, match=r"not a whole number of the 10 us gradient raster.*TE = 80.00 ms.*n_t = \[81, 101\]"):
            to_pulseq(off, system=make_system("siemens_prisma"))
        for n_t in (81, 101):
            fits = pgse(BVEC, 8e-3, 30e-3, gradient_strengths=0.04, TE=0.08, n_t=n_t, timing=timing)
            assert to_pulseq(fits, system=make_system("siemens_prisma")).check_timing()[0]


def test_the_prescription_travels_through_pulseq(tmp_path):
    """A prescribed acquisition writes Pulseq's own FOV definition plus the full object, and reads back equal;
    an unprescribed one writes neither and reads back with none."""
    from dmipy_replay import Prescription
    from dmipy_replay import sequences
    from dmipy_replay.sequences.pulseq import from_pulseq
    from dmipy_sim.sequences import to_pulseq
    p = Prescription(isocenter_m=(0.0, 0.01, 0.0), voxel_size_m=(2e-3, 2e-3, 3e-3), matrix=(64, 64, 20), axes="LPS")
    seq = sequences.pgse([[0, 0, 1]], 0.010, 0.030, bvalues=[1e9], TE=0.060).with_prescription(p)
    f = tmp_path / "p.seq"
    pseq = to_pulseq(seq, filename=str(f))
    assert list(pseq.definitions["FOV"]) == pytest.approx([0.128, 0.128, 0.06])
    back = from_pulseq(str(f))
    assert back.prescription == p
    plain = sequences.pgse([[0, 0, 1]], 0.010, 0.030, bvalues=[1e9], TE=0.060)
    pseq0 = to_pulseq(plain, filename=str(tmp_path / "q.seq"))
    assert "FOV" not in pseq0.definitions and "dmipy_prescription" not in pseq0.definitions
    assert from_pulseq(str(tmp_path / "q.seq")).prescription is None


def test_from_pulseq_keeps_trapezoid_flat_tops():
    """dmipy-sim#230: pypulseq exports a trapezoid as its four corners, so its flat top is two samples far apart;
    the reader must take the event's extent from the block, not from the sample spacing, or the lobe is deleted
    and only the ramps survive. Checked against the closed-form b of a trapezoid pair with ramps."""
    sysd = make_system('siemens_prisma', grad_raster_time=1e-5)
    seq = pp.Sequence(system=sysd)
    delta, Delta, g_T, eps = 10e-3, 40e-3, 0.06, 0.3e-3
    lobe = pp.make_trapezoid('y', amplitude=g_T * sysd.gamma, flat_time=delta, rise_time=eps, system=sysd)
    anti = pp.make_trapezoid('y', amplitude=-g_T * sysd.gamma, flat_time=delta, rise_time=eps, system=sysd)
    seq.add_block(pp.make_delay(1e-3))
    seq.add_block(lobe)
    seq.add_block(pp.make_delay(Delta - pp.calc_duration(lobe)))
    seq.add_block(anti)                                       # effective form: no RF, a bipolar pair
    seq.add_block(pp.make_delay(5e-3))
    seq.add_block(pp.make_adc(num_samples=1, duration=1e-5, system=sysd))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "trap.seq")
        seq.write(p)
        wf = from_pulseq(p, dt=1e-5)
    G = np.asarray(wf.G)[0, :, 1]
    n_flat = int(np.sum(np.abs(np.abs(G) - g_T) < 1e-6 * g_T))
    assert abs(n_flat - 2 * delta / 1e-5) <= 4               # both flat tops present, sample for sample
    # b of a trapezoid pair with ramps eps, delta counted from the start of the ramp up to the start of the ramp
    # down (Price 1997): gamma^2 G^2 [delta^2 (Delta - delta/3) + eps^3/30 - delta eps^2/6]
    gam = 2 * np.pi * sysd.gamma
    d_eff = delta + eps
    b_ref = gam ** 2 * g_T ** 2 * (d_eff ** 2 * (Delta - d_eff / 3) + eps ** 3 / 30 - d_eff * eps ** 2 / 6)
    b_read = _b(ScannerSequence(G=jnp.asarray(np.asarray(wf.G)), dt=wf.dt, readout=(wf.echo_idx,)))
    assert abs(b_read / b_ref - 1.0) < 2e-3
