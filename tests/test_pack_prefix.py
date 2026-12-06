"""``ReplayPack.prefix`` (#199): a walk re-encoded to a shorter echo time at the same bands per second, with its own
certificate; and the pack's temporal band as a frequency."""
from tests._certificate import OPT_IN
import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.engine.core import _walk_geometry
from dmipy_replay import sequences
from dmipy_replay import read_rpk
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_replay.spec.tissue import Tissue
from tests._envelope import TEST_BAND_HZ, battery_reach, stated, walk_envelope
from dmipy_sim.replay.reencode import prefix_pack


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    g = d.PackedCylinders([1e-6], [[0.0, 0.0]], 10e-6)
    walk = _walk_geometry(600, 2e-9, g, 20e-3, 2.5e-4, seed=7, require_gpu=False)      # 81 saves, 20 ms
    p = tmp_path_factory.mktemp("pk") / "parent.rpk"
    _float_pack(walk, id="test/parent", license="x", citation="x", K=16, out_path=str(p))
    return read_rpk(str(p), **OPT_IN)


def test_the_band_is_a_frequency(parent, tmp_path):
    assert parent.temporal_bandwidth_hz == pytest.approx(parent.K / (2 * 20e-3))
    assert parent.meta["compression"]["temporal_bandwidth_hz"] == pytest.approx(parent.temporal_bandwidth_hz)
    g = d.PackedCylinders([1e-6], [[0.0, 0.0]], 10e-6)
    walk = _walk_geometry(100, 2e-9, g, 10e-3, 2.5e-4, seed=1, require_gpu=False)
    pk = _float_pack(walk, id="t", license="x", citation="x", temporal_bandwidth_hz=400.0)
    assert pk.K == 8 and pk.temporal_bandwidth_hz == pytest.approx(400.0)                         # K = 2 T f


def test_a_prefix_keeps_the_bands_per_second_and_replays_like_the_parent(parent, tmp_path):
    half = prefix_pack(parent, 10e-3, out_path=tmp_path / "half.rpk")
    prov = half.meta["provenance"]["prefix"]
    assert half.n_t == 41 and prov["K_tried"][0] == 8 and half.K in (8, 16)      # the parent's bands per second first, doubled if the window needs it
    assert prov["parent_digest"] == parent.digest and prov["TE_s"] == pytest.approx(10e-3)
    assert half.meta["fidelity"]["err_reprojection"] <= 2.0 * half.meta["fidelity"]["floor_max"] and "reprojection" in half.meta["fidelity"]["terms"]
    np.testing.assert_array_equal(half.spin_weights, parent.spin_weights)
    np.testing.assert_allclose(half.substrate_frame, parent.substrate_frame)
    # the same acquisition, inside the prefix, on both packs: the same signal to the prefix's certified error
    seq = sequences.pgse([[1, 0, 0], [0, 0, 1]], 2e-3, 5e-3, gradient_strengths=[0.3, 0.3], TE=10e-3)
    S_parent = parent.replay(seq, complex_signal=True)
    S_half = half.replay(seq, complex_signal=True)
    np.testing.assert_allclose(S_half, S_parent, atol=3 * half.meta["fidelity"]["err_max"] + 1e-6)
    # with the compartment channel: relaxation replays on both
    np.testing.assert_allclose(half.replay(seq, tissue=Tissue(T2={"extra": 0.02, "intra": 0.02})), parent.replay(seq, tissue=Tissue(T2={"extra": 0.02, "intra": 0.02})),
                               atol=3 * half.meta["fidelity"]["err_max"] + 1e-6)
    # the start positions are the parent's, exactly
    np.testing.assert_allclose(half.r0, parent.r0, atol=1e-12)
    back = read_rpk(str(tmp_path / "half.rpk"), **OPT_IN)
    np.testing.assert_array_equal(back.position_coeffs, half.position_coeffs)


def test_a_prefix_outside_the_walk_or_below_the_floor_is_refused(parent):
    with pytest.raises(ValueError, match="not a prefix"):
        prefix_pack(parent, 30e-3)
    with pytest.raises(ValueError, match="not a prefix"):
        prefix_pack(parent, 1e-4)
    # forcing far too few bands fails the certificate rather than writing a pack
    with pytest.raises(ValueError, match="Monte-Carlo floor"):
        prefix_pack(parent, 10e-3, K=2, tol=0.01)
    # left to itself the band starts at the parent's bands per second and doubles until the certificate passes
    tight = prefix_pack(parent, 5e-3, tol=0.5)
    tried = tight.meta["provenance"]["prefix"]["K_tried"]
    assert tried[0] == 4 and tight.K == tried[-1] and tight.meta["fidelity"]["err_reprojection"] <= 0.5 * tight.meta["fidelity"]["floor_max"]


def test_a_short_acquisition_relaxes_to_its_own_echo_on_a_longer_walk(parent):
    """The TE-prefix property on the replay side: the walk beyond the echo is not part of the acquisition, so
    relaxation and surface terms stop there, whatever the pack's length."""
    seq = sequences.pgse([[1, 0, 0]], 2e-3, 5e-3, gradient_strengths=[0.3], TE=10e-3)
    S0 = parent.replay(seq)
    S = parent.replay(seq, tissue=Tissue(T2={"extra": 0.02, "intra": 0.02}))
    assert S[0] / S0[0] == pytest.approx(np.exp(-10e-3 / 0.02), rel=2e-2)          # exp(-TE/T2), not exp(-T/T2)


def test_a_prefix_of_a_field_pack_re_projects_the_path_channel_and_certifies_it(tmp_path):
    """The path-field channel has no grid in the pack to re-sample from: the prefix re-projects the parent's modes
    onto the window's own cosine basis (``bank.mode_window_matrix``) and certifies the result against the parent's
    exact reading of the window on the producer's battery (GRE, SE, the CPMG train it advertises)."""
    from tests.test_bank import _susc_walk, _lean_env
    from dmipy_replay.replay.field import susc_path_decode
    env = dict(_lean_env(), B0_list=[7.0], theta_deg=[0, 90])
    parent = _float_pack(_susc_walk(300), id="test/slab-susc", envelope=env, K=16, susc_path_K=16, license="CC-BY-4.0", citation="test")
    T = (parent.n_t - 1) * parent.dt
    half = prefix_pack(parent, T / 2)
    pm = half.meta["compression"]["channels"]["susc_field_basis"]
    K_half = int(np.ceil(16 * (half.n_t - 1) / (parent.n_t - 1)))                # the same modes per second
    assert pm["K"] == K_half and pm["T"] == pytest.approx(T / 2) and pm["max_refocus_pulses"] == K_half // 2 and half.meta["replay_envelope"]["field"]
    assert half.meta["replay_envelope"]["acquisition"]["max_refocusing_pulses"] == K_half // 2
    f = half.meta["fidelity"]
    assert 0 <= f["err_reprojection"] <= 2.0 * f["floor_max"] and "field" in f["terms"]["quadrature"]
    assert f["err_max"] >= f["err_reprojection"]
    # the child's decoded series is the parent's decoded prefix, channel for channel, to the re-projection's error
    b_parent, names = susc_path_decode(parent.arrays, parent.meta["compression"]["channels"]["susc_field_basis"], n_t=parent.n_t)
    b_half, names_half = susc_path_decode(half.arrays, pm, n_t=half.n_t, n_w=half.n_walkers)
    assert names_half == names and b_half.shape == b_parent[:, :, :half.n_t].shape
    # the window's mean (its k = 0 mode) is the parent's function averaged over the window, to the block means' own quadrature
    mean_half = b_half[:, :, 1:].mean(-1); mean_par = b_parent[:, :, 1:half.n_t].mean(-1)
    assert np.abs(mean_half - mean_par).max() < 2e-2 * np.abs(mean_par).max()


def test_a_short_acquisition_dephases_in_the_field_to_its_own_echo(tmp_path):
    """The field route ends at the echo too: a spin echo or gradient echo shorter than the walk integrates the
    off-resonance under ITS gate, zero beyond its echo, so the parent and its prefix agree to the certificate."""
    from tests.test_bank import _susc_walk, _lean_env
    from dmipy_replay.replay.field import susc_path_decode, susc_path_field
    from dmipy_analytic.constants import GAMMA
    env = dict(_lean_env(), B0_list=[7.0], theta_deg=[0, 90])
    parent = _float_pack(_susc_walk(300), id="test/slab-susc", envelope=env, K=16, susc_path_K=16, license="CC-BY-4.0", citation="test")
    T = (parent.n_t - 1) * parent.dt
    half = prefix_pack(parent, T / 2)
    TE = (half.n_t - 1) * half.dt
    se = sequences.pgse([[0, 0, 1]], 0.15 * TE, 0.5 * TE, gradient_strengths=[0.01], TE=TE, n_t=4000)
    gre = sequences.gre(TE, n_t=4000)
    for seq in (se, gre):
        S_p = parent.replay(seq, scanner=7.0, tissue=Tissue(chi_iso=1.06e-6), complex_signal=True, tol=None)
        S_h = half.replay(seq, scanner=7.0, tissue=Tissue(chi_iso=1.06e-6), complex_signal=True, tol=None)
        np.testing.assert_allclose(S_h, S_p, atol=3 * half.meta["fidelity"]["err_max"] + 5e-4)
    # the gradient echo by hand on the parent: the block means over the first n_t' blocks only, +1 throughout
    b, _ = susc_path_decode(parent.arrays, parent.meta["compression"]["channels"]["susc_field_basis"], n_t=parent.n_t)
    dB = susc_path_field(b, (0.0, 0.0, 1.0), B0=7.0, chi_iso=1.06e-6)
    n_cut = half.n_t
    phi = GAMMA * parent.dt * dB[:, 1:n_cut].sum(1)
    S_hand = np.exp(1j * phi).mean()
    S_p = parent.replay(gre, scanner=7.0, tissue=Tissue(chi_iso=1.06e-6), complex_signal=True, tol=None)[0]
    assert abs(S_p - S_hand) < 5e-3
    phi_full = GAMMA * parent.dt * dB[:, 1:].sum(1)                                # what a gate over the whole walk would integrate
    assert abs(S_p - np.exp(1j * phi_full).mean()) > 5e-2 or abs(S_hand - np.exp(1j * phi_full).mean()) < 5e-3


def test_a_prefix_is_one_window_whatever_the_parents_save_grid(tmp_path):
    """A parent declared as one window of its own duration, on a save grid that does not divide the storage rule's
    0.1 s, prefixed past 0.1 s: the prefix is one window of its own duration, not a refusal of the default windows
    (found by the paper's Swoop train on the 1 s grey-matter pack)."""
    g = d.Cylinder(radius=3e-6, orientation=(0.0, 0.0, 1.0))
    T, n_t = 0.3, 1302                                                  # dt = 0.3 / 1301: 0.1 s is not a whole number of saves
    walk = _walk_geometry(200, 2e-9, g, T, T / (n_t - 1), seed=3, require_gpu=False, K=16, window_T=T)
    p = tmp_path / "parent.rpk"
    _float_pack(walk, id="test/one-window", license="x", citation="x", K=16, out_path=str(p), window_T=T)
    parent = read_rpk(str(p), **OPT_IN)
    assert parent.n_windows == 1
    pre = prefix_pack(parent, 0.15, out_path=str(tmp_path / "prefix.rpk"))
    assert pre.n_windows == 1 and abs((pre.n_t - 1) * pre.dt - 0.15) < pre.dt


def test_the_path_channel_read_on_a_cut_is_the_whole_one_cut():
    """The field modes evaluated at samples ``start .. n_cut - 1`` equal the whole reading cut there."""
    from dmipy_replay.replay.field import susc_path_decode
    from dmipy_sim.replay.bank import susc_path_encode_modes
    from dmipy_replay.replay.field import CHANNEL_NAMES
    rng = np.random.default_rng(8)
    n_w, n_t, K = 300, 240, 9
    C = rng.normal(size=(n_w, K, 7))
    pa, pm = susc_path_encode_modes(C, list(CHANNEL_NAMES[:7]), T=(n_t - 1) * 1e-4, container=((None, 16),))
    pwhole, _ = susc_path_decode(pa, pm, n_t=n_t)
    for start, stop in ((0, 60), (59, 120), (120, 240), (1, 2), (239, 240)):
        np.testing.assert_allclose(susc_path_decode(pa, pm, n_t=n_t, start=start, n_cut=stop)[0], pwhole[:, :, start:stop], atol=1e-9)


def test_a_prefix_inside_a_later_window_is_refused_by_name(tmp_path):
    """A parent of three 0.1 s windows prefixed to 0.25 s: the cut falls inside window 2, and a prefix re-projects
    one window of the parent only (the windows are separate functions), so it is refused naming the windows; a
    prefix on whole windows is a range."""
    g = d.Cylinder(radius=3e-6, orientation=(0.0, 0.0, 1.0))
    walk = _walk_geometry(300, 2e-9, g, 0.3, 0.1 / 200, seed=9, require_gpu=False, K=16)
    p = tmp_path / "parent.rpk"
    _float_pack(walk, id="t/windows", license="x", citation="x", K=16, out_path=str(p))
    parent = read_rpk(str(p), **OPT_IN)
    assert parent.n_windows == 3
    with pytest.raises(ValueError, match="window"):
        prefix_pack(parent, 0.25, out_path=str(tmp_path / "prefix.rpk"))
    pre = prefix_pack(parent, 0.2, out_path=str(tmp_path / "prefix.rpk"))
    assert pre.n_windows == 2 and abs((pre.n_t - 1) * pre.dt - 0.2) < 1e-9
    seq = sequences.pgse([[1, 0, 0], [0, 0, 1]], 20e-3, 60e-3, gradient_strengths=[0.05, 0.05], TE=0.2)
    np.testing.assert_array_equal(pre.replay(seq), parent.replay(seq))


def _float_pack(*a, **k):
    """``build_replay_pack`` in the float containers: this module compares packs and replays to the bit, which the
    derived integer default does not promise."""
    from dmipy_sim.replay.bank import build_replay_pack
    k.setdefault("position_container", None); k.setdefault("blt_container", None); k.setdefault("field_container", None)
    if isinstance(k.get("envelope"), dict):                          # the test's certificate settings: its envelope and battery
        settings = k.pop("envelope")
        k.update(stated(settings, G_max=settings.get("G_max", battery_reach(a[0].T_window, settings)), of=a[0]))
    return build_replay_pack(*a, **{"envelope": walk_envelope(G_max=battery_reach(a[0].T_window), band_hz=TEST_BAND_HZ,
                                                              of=a[0]), **k})       # the walk's own bands, read on its battery
