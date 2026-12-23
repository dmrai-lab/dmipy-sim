"""One consume path: `ReplayPack.replay(waveform, ...)` applies every tier the pack carries and the
request asks for, on any waveform, and refuses a tier the pack does not have. `load` / `save` round-trip.
"""
from tests._envelope import stated
import numpy as np
import pytest

import dmipy_sim as d

import dmipy_replay as dr
from dmipy_sim.engine.core import _walk_geometry
from dmipy_replay import ReplayPack
from dmipy_replay.replay.replay import compile_scheme, replay_signal
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_replay.replay.compression import occupancy_at
from dmipy_replay import sequences as _seqmod
from dmipy_replay.spec.tissue import Tissue
from tests.conftest import dense_relaxation_logweight
from dmipy_sim.replay.container import save_pack

D0 = 2e-9
ENV = dict(bvals=[0.0, 1e9, 3e9], dirs=[[1, 0, 0], [0, 0, 1]], ogse_periods=[2], shortd_b=1e9,
           shortd_deltas_frac=[0.05], theta_deg=[0], delta_frac=0.2, Delta_frac=0.5, rho2_list=[1e-5])
T2 = {"extra": 0.08, "intra": 0.03}; T1 = {"extra": 1.0, "intra": 1.2}    # by pool name, given at replay


@pytest.fixture(scope="module")
def packs():
    walk = _walk_geometry(300, D0, d.Cylinder(2e-6, (0, 0, 1)), 0.01, 5e-4, seed=0, require_gpu=False)
    full = build_replay_pack(walk, id="test/full", K=8, **stated(ENV, of=walk), license="x", citation="x")
    plain_walk = _walk_geometry(300, D0, d.Cylinder(2e-6, (0, 0, 1)), 0.01, 5e-4, seed=0,
                                         require_gpu=False, tiers=())
    plain = build_replay_pack(plain_walk, id="test/plain", K=8, **stated(ENV, of=plain_walk), license="x", citation="x")
    return full, plain


def _wf(n_t, dt):
    return dr.set_b(dr.pgse([[1, 0, 0], [0, 0, 1]], 2e-3, 6e-3, gradient_strengths=0.1, n_t=n_t, slew_rate=np.inf), [1e9, 1e9])


def _W(pack, wf):
    """The compiled scheme of ``wf`` on the pack grid, by hand: what pack.replay must reproduce."""
    return compile_scheme(np.asarray(wf.G_eff), wf.dt, pack.K, T=pack.T_window)


def test_gradient_replay_is_the_mode_space_contraction(packs):
    full, plain = packs
    wf = _wf(plain.n_t, plain.dt)
    # estimator="naive": the reference is the plain per-walker contraction; the reader's default replay now averages
    # over this cylinder pack's declared axial symmetry, which differs from the plain mean by the estimator's own
    # statistics, not by a codec error (the reader's changelog: naive returns the previous numbers bit for bit)
    np.testing.assert_allclose(plain.replay(wf, tol=None, estimator="naive"), replay_signal(plain, _W(plain, wf)), rtol=1e-12)     # every stored band: the reference's
    np.testing.assert_allclose(full.replay(wf, tol=None, estimator="naive"), replay_signal(full, _W(full, wf)), rtol=1e-12)


def test_relaxation_applies_the_packs_per_pool_rates(packs):
    full, plain = packs
    wf = _wf(full.n_t, full.dt)
    ch = full.meta["compression"]["channels"]["compartment"]
    # event_clock_offset=0.0: `full` is a whole one-window pack, so its walk clock is the stored event clock
    comp = occupancy_at(full.arrays, next(c for c in ch["columns"] if c["name"] == "comp"),
                        np.arange(full.n_t) * full.dt, event_clock_offset=0.0)   # the pool at every block end (an impermeable pack: static)
    from dmipy_replay.replay._replay_kernel import bin_gate
    chi = bin_gate(np.ones(wf.n_t), wf.dt, full.n_t, full.dt)[0]     # the acquisition ends at its echo: no relaxation
    logw = dense_relaxation_logweight(comp, [0.08, 0.03], [1.0, 1.2], full.dt, chi, chi)   # counted over the walk beyond it
    W = _W(full, wf)
    from dmipy_replay.replay.compression import read_position_coeffs
    C = read_position_coeffs(full.arrays, dtype=np.float64)
    phi = C.reshape(C.shape[0], -1) @ W
    ref = np.abs((np.exp(logw)[:, None] * np.exp(1j * phi)).sum(0) / C.shape[0])
    np.testing.assert_allclose(full.replay(wf, tissue=Tissue(T2=T2, T1=T1), tol=None, estimator="naive"), ref, rtol=1e-12)
    assert full.replay(wf, tissue=Tissue(T2=T2, T1=T1))[0] < full.replay(wf)[0]         # T2 costs signal, also at b = 0
    with pytest.raises(ValueError, match="no compartment channel"):
        plain.replay(wf, tissue=Tissue(T2=T2))
    with pytest.raises(ValueError, match=r"no value for the pool\(s\) \['intra'\]"):
        full.replay(wf, tissue=Tissue(T2={"extra": 0.08}))                      # a partial mapping is refused, not zero-filled
    with pytest.raises(ValueError, match="does not have"):
        full.replay(wf, tissue=Tissue(T2={"extra": 0.08, "intra": 0.03, "lumen": 0.1}))
    with pytest.raises(ValueError, match="one number is the closed form's"):
        full.replay(wf, tissue=Tissue(T2=0.08))                                 # a pack has named pools
    with pytest.raises(TypeError, match="list by pool id"):
        Tissue(T2=[0.08, 0.03])                                                 # the file form is not a call form
    for key in ("per_comp", "mt", "T2", "rho2"):
        assert key not in full.meta, "a pack carries channels, never a physical value"
    np.testing.assert_array_equal(full.replay(wf), full.replay(wf, tissue=full.nominal))   # a bare geometry declares no values
    with pytest.raises(TypeError, match="a Tissue .* or None"):
        full.replay(wf, tissue="nominal")                                     # no strings: the nominal values are pack.nominal


def test_surface_relaxivity_uses_the_recorded_diffusivity(packs):
    full, plain = packs
    wf = _wf(full.n_t, full.dt)
    W = _W(full, wf)
    rho2 = 1e-5
    from dmipy_replay.replay._replay_kernel import bin_gate
    ref = replay_signal(full, W, rho2_over_D=rho2 / D0, gate=np.ones(wf.n_t), dt_gate=wf.dt)   # contact after the echo is not in it
    np.testing.assert_allclose(full.replay(wf, tissue=Tissue(rho2=rho2), tol=None, estimator="naive"), ref, rtol=1e-12)
    np.testing.assert_allclose(full.replay(wf, tissue=Tissue(rho2=rho2, D=D0), tol=None, estimator="naive"), ref, rtol=1e-12)
    # The reader now answers "no C2 channel" first. Tighten this to that message
    # when the CI reader pin includes that change (the lab's ticket on the CI reader pin).
    with pytest.raises(ValueError, match="no C2|beyond this pack's contact envelope"):
        plain.replay(wf, tissue=Tissue(rho2=rho2))
    np.testing.assert_array_equal(full.replay(wf, scanner=3.0), full.replay(wf))      # its spec declares no field source


def test_any_waveform_grid_and_a_sequence_are_accepted(packs):
    full, _ = packs
    wf_fine = _wf(4 * full.n_t, full.dt / 4)                            # the same pulses, four times the samples
    # estimator="naive" on both sides: the reference is the plain per-walker contraction (see the note in
    # test_gradient_replay_is_the_mode_space_contraction)
    fine = full.replay(wf_fine, tol=None, estimator="naive")
    np.testing.assert_allclose(fine, replay_signal(full, _W(full, wf_fine)), rtol=1e-12)   # resampled onto the pack grid
    same = full.replay(_wf(full.n_t, full.dt), estimator="naive")
    np.testing.assert_allclose(fine, same, rtol=0.1)                    # two discretisations of one waveform
    seq = _seqmod.pgse([[1, 0, 0]], 2e-3, 6e-3, bvalues=[1e9], n_t=200, slew_rate=np.inf)
    s = full.replay(seq)
    assert s.shape == (1,) and 0 < s[0] < 1
    per_pool = full.replay(_wf(full.n_t, full.dt), compartment=1)
    assert per_pool.shape == (2,)
    with pytest.raises(ValueError, match="matched no walkers"):
        full.replay(_wf(full.n_t, full.dt), compartment=2)


def test_save_and_load_round_trip(packs, tmp_path):
    full, _ = packs
    path = save_pack(full, tmp_path / "full.rpk")
    back = ReplayPack.load(path)
    assert back.has_relaxation and back.has_surface and not back.has_field
    wf = _wf(full.n_t, full.dt)
    np.testing.assert_array_equal(back.replay(wf, tissue=Tissue(rho2=1e-5, T2=T2)), full.replay(wf, tissue=Tissue(rho2=1e-5, T2=T2)))
    assert back.diffusivity == pytest.approx(D0)


def test_r0_is_the_stored_start_read_without_decoding(tmp_path):
    """The start of every walk is an exact entry of the position codec, so it is the same number at any K, is
    read from one slice of the coefficient block, and matches the first sample of the decoded path to float32
    rounding -- the property a voxel partition of a walk rests on (dmipy-sim#76, #186)."""
    import dmipy_sim as d
    import dmipy_replay as dr
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_replay import read_rpk
    from dmipy_sim.replay.bank import build_replay_pack
    g = d.PackedCylinders([1e-6], [[0.0, 0.0]], 10e-6)
    walk = _walk_geometry(200, 2e-9, g, 2e-3, 5e-4, seed=3, require_gpu=False)
    r0 = {}
    for K in (2, 4):
        out = tmp_path / f"k{K}.rpk"
        build_replay_pack(walk, id="t", license="x", citation="x", K=K, out_path=str(out), **stated(of=walk))
        pk = read_rpk(str(out))
        r0[K] = pk.r0
        assert r0[K].shape == (200, 3) and r0[K].dtype == np.float64
        np.testing.assert_allclose(r0[K], pk.positions()[:, 0, :], atol=1e-12)     # the path starts where r0 says
    np.testing.assert_array_equal(r0[2], r0[4])                                       # K-independent, to the bit
    x0 = np.asarray(walk.position_coeffs)[:, 0, 0, :]                                # the walk's own start
    np.testing.assert_allclose(r0[4], x0, atol=2e-10)                                # float32 of a 10 um coordinate


def test_a_substrate_with_no_field_source_replays_at_any_B0_as_a_zero_field(packs):
    """A spec with no magnetic pool has no field, and neither has its pack: B0 = 3 T is the gradient-only replay
    through the direct and the pose routes, and a tissue chi is refused (#593); the field is read from the embedded
    spec's pools, so a pack without one is refused (#597)."""
    full, plain = packs
    assert full.susceptibility_field == "absent" and not full.has_field
    wf = _wf(full.n_t, full.dt)
    np.testing.assert_array_equal(full.replay(wf, scanner=3.0), full.replay(wf))
    np.testing.assert_array_equal(full.pose_response(wf, scanner=3.0, keep=(4, 0)).coeffs, full.pose_response(wf, keep=(4, 0)).coeffs)
    with pytest.raises(ValueError, match="field absent"):
        full.replay(wf, scanner=3.0, tissue=Tissue(chi_iso=1e-7))
    import copy
    bare = ReplayPack(dict(full.arrays), {k: v for k, v in copy.deepcopy(full.meta).items() if k != "substrate"})
    with pytest.raises(ValueError, match="embeds no substrate spec"):
        bare.replay(wf, scanner=3.0)


def test_relaxation_and_contact_end_at_the_readout(packs):
    """An acquisition of ``TE = n dt`` relaxes and accrues contact over exactly ``n`` save intervals: its readout
    sample is held over nothing (dmipy-sim#225: the gate counted one interval more, so an FID at ``T2 = TE``
    replayed ``exp(-(n + 1) / n)`` and the surface term was the walk's one save later, 1 % at 0.2 um)."""
    full, _ = packs
    n = 8; TE = n * full.dt
    fid = _seqmod.gre(TE, n_t=n * 4 + 1)                                        # a pure FID on a finer grid
    s = full.replay(fid, tissue=Tissue(T2={"extra": TE, "intra": TE}, T1={"extra": np.inf, "intra": np.inf}))
    np.testing.assert_allclose(np.abs(s), np.exp(-1.0), rtol=1e-9)
    # an FID has no longitudinal period: T1 acts over none of it, and none of the walk beyond its echo
    np.testing.assert_allclose(np.abs(full.replay(fid, tissue=Tissue(T2={"extra": np.inf, "intra": np.inf}, T1={"extra": TE, "intra": TE}))), 1.0, rtol=1e-9)
    # the contact term against the walk's own cumulative local time at save n (not n + 1)
    walk = _walk_geometry(300, D0, d.Cylinder(2e-6, (0, 0, 1)), 0.01, 5e-4, seed=0, require_gpu=False, raw_subset=300)
    pk = build_replay_pack(walk, id="test/blt", K=8, blt_temporal_K=full.n_t, **stated(ENV, of=walk), license="x", citation="x")
    rho2 = 1e-5
    cum = np.cumsum(np.asarray(walk.raw_boundary, np.float64), axis=1)   # per-block log-weight at rho2 / D = 1
    ref = np.exp(rho2 / D0 * cum[:, n]).mean()
    off = np.exp(rho2 / D0 * cum[:, n + 1]).mean()
    got = float(np.abs(pk.replay(fid, tissue=Tissue(rho2=rho2))[0]))
    assert abs(got - ref) < 0.1 * abs(off - ref), (got, ref, off)
