"""A pack replays at another diffusivity: the block divided by the ratio, nothing decoded (dmipy-sim#289).

A path walked at ``D`` and read on a grid divided by ``a`` is a path walked at ``a D``. The replay at ``a D`` is a
view of the same arrays on the new grid, the bands renormalised by ``a^(-1/2)`` (the basis of a window ``a`` times
shorter), and every channel follows in its own space. A walk at ``2 D`` from the same seed on the halved block is the
same walk to the bit, its ends identical and its bands those of the walk at ``D`` over ``sqrt(2)`` to the float32 they
are stored in, so the view of the pack walked at ``D`` must replay as the pack walked at ``2 D`` does to that rounding.
"""
import dmipy_replay.replay.compression as _r_compression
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

D0, T, DT = 2.0e-9, 40e-3, 5e-4
N_WALK = 150      # the identities need no count; the one statistic (a free-diffusion signal against exp(-bD)) is held to 4 / sqrt(N_WALK), 4 sigma of a signal of unit spread
#: the view against the walk at 2 D: their bands agree to the float32 they are stored in
RTOL = 2e-6


def _same_walk(a, b):
    """One axis's stored coefficients of the walk at ``D`` and of the walk at ``2 D`` on the halved block: the ends
    identical, the bands over ``sqrt(2)`` to float32."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    np.testing.assert_array_equal(a[:, :2], b[:, :2])
    np.testing.assert_allclose(a[:, 2:] / np.sqrt(2.0), b[:, 2:], rtol=1e-6, atol=1e-7 * np.abs(b[:, 2:]).max())


def _pack(tmp, geometry, D, T_, dt, name, seed=3, K=12, **kw):
    walk = _walk_geometry(N_WALK, D, geometry, T_, dt, seed=seed, require_gpu=False, K=K)
    out = tmp / f"{name}.rpk"
    _float_pack(walk, id=f"test/{name}", license="x", citation="x", K=K, out_path=str(out), **kw)
    return read_rpk(str(out))


@pytest.fixture(scope="module")
def free(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("free")
    return _pack(tmp, d.FreeDiffusion(), D0, T, DT, "d"), _pack(tmp, d.FreeDiffusion(), 2 * D0, T / 2, DT / 2, "2d")


@pytest.fixture(scope="module")
def permeable(tmp_path_factory):
    """A permeable cylinder: the walk at (D, kappa) and, from the same seed on the halved grid, at (2D, 2kappa) --
    the same crossings, since the probability per encounter goes as kappa sqrt(dt / D)."""
    tmp = tmp_path_factory.mktemp("perm")
    K = 2e-5
    return (_pack(tmp, d.Cylinder(radius=4e-6, orientation=(0, 0, 1), permeability=K), D0, T, DT, "d"),
            _pack(tmp, d.Cylinder(radius=4e-6, orientation=(0, 0, 1), permeability=2 * K), 2 * D0, T / 2, DT / 2, "2d"), K)


@pytest.fixture(scope="module")
def pore(tmp_path_factory):
    """A cylinder with a surface relaxivity, so the surface tier is live and its 1/D divisor matters."""
    tmp = tmp_path_factory.mktemp("pore")
    g = d.Cylinder(radius=4e-6, orientation=(0, 0, 1), surface_relaxivity_t2=2e-5)
    return _pack(tmp, g, D0, T, DT, "d"), _pack(tmp, g, 2 * D0, T / 2, DT / 2, "2d")


def _seq(TE):
    return sequences.pgse([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], 4e-3, 10e-3, bvalues=[1.5e9, 1.5e9], TE=TE, n_t=81)


def test_the_view_is_the_walk_at_the_other_diffusivity_to_the_bit(free):
    pk_d, pk_2d = free
    view = pk_d.at_diffusivity(2 * D0)
    assert view.diffusivity == 2 * D0 and view.dt == pytest.approx(DT / 2) and view.n_t == pk_d.n_t
    assert view.temporal_bandwidth_hz == pytest.approx(2 * pk_d.temporal_bandwidth_hz)
    for k in ("pos_x", "pos_y", "pos_z"):
        if k in pk_d.arrays:
            _same_walk(pk_d.arrays[k], pk_2d.arrays[k])                          # the same walk, coded
    seq = _seq(T / 2)
    np.testing.assert_allclose(view.replay(seq, complex_signal=True), pk_2d.replay(seq, complex_signal=True), rtol=RTOL)
    np.testing.assert_allclose(np.abs(view.replay(seq)), np.exp(-np.asarray(seq.b()) * 2 * D0), atol=4.0 / np.sqrt(N_WALK))
    assert view.meta["provenance"]["diffusivity_scaled"]["a"] == 2.0


def test_tissue_d_is_the_knob_on_every_route(free):
    pk_d, pk_2d = free
    seq = _seq(T / 2)
    t = Tissue(D=2 * D0)
    np.testing.assert_allclose(pk_d.replay(seq, tissue=t, complex_signal=True), pk_2d.replay(seq, complex_signal=True), rtol=RTOL)
    w1, e1, E1 = pk_d.walker_signals(seq, tissue=t)
    w2, e2, E2 = pk_2d.walker_signals(seq)
    np.testing.assert_allclose(E1, E2, rtol=RTOL)
    np.testing.assert_allclose(pk_d.walker_phases(seq, tissue=t)[2], pk_2d.walker_phases(seq)[2], rtol=RTOL, atol=1e-6)   # radians
    r1 = pk_d.pose_response(seq, tissue=t)
    r2 = pk_2d.pose_response(seq)
    np.testing.assert_allclose(r1.coeffs, r2.coeffs, rtol=RTOL, atol=1e-9)
    np.testing.assert_allclose(pk_d.replay_bloch(seq, tissue=t, complex_signal=True),
                               pk_2d.replay_bloch(seq, complex_signal=True), rtol=RTOL)
    # and the walked diffusivity, or none, replays the pack as it is
    np.testing.assert_array_equal(pk_d.replay(seq, tissue=Tissue(D=D0)), pk_d.replay(seq))


def test_the_surface_term_changes_with_the_diffusivity_and_the_replay_is_still_exact(pore):
    """dmipy-sim#289's retraction, as a test: the surface term does NOT cancel under the rescaling -- only its
    mean exposure does, and the signal is an average of exponentials. The replay reproduces the change rather
    than cancelling it: per walker it is the walk at 2 D, and that walk's own pack agrees to float32."""
    pk_d, pk_2d = pore
    seq = _seq(T / 2)
    rho2 = 2e-5
    at_d = pk_d.replay(seq, tissue=Tissue(rho2=rho2))
    at_2d = pk_d.replay(seq, tissue=Tissue(rho2=rho2, D=2 * D0))
    own = pk_2d.replay(seq, tissue=Tissue(rho2=rho2))
    np.testing.assert_allclose(at_2d, own, rtol=RTOL)
    w1, e1, _ = pk_d.walker_signals(seq, tissue=Tissue(rho2=rho2, D=2 * D0))
    w2, e2, _ = pk_2d.walker_signals(seq, tissue=Tissue(rho2=rho2))
    np.testing.assert_allclose(e1, e2, rtol=RTOL)                       # per walker, the same weights
    assert not np.allclose(at_2d, at_d, rtol=1e-3)                       # and the signal moved


def test_the_slower_view_is_the_walk_at_the_slower_diffusivity_to_the_bit(free):
    """The same identity the other way: the walk at ``2 D`` read on a clock twice as long (``a = 1/2``) is the walk at
    ``D`` from the same seed, to the float32 its bands are stored in. Its band and its ``G_max`` are half the walk's:
    the 12 bands spread over twice the time."""
    pk_d, pk_2d = free
    view = pk_2d.at_diffusivity(D0)
    assert view.diffusivity == D0 and view.dt == pytest.approx(DT) and view.n_t == pk_2d.n_t
    assert view.temporal_bandwidth_hz == pytest.approx(0.5 * pk_2d.temporal_bandwidth_hz)
    assert view.temporal_bandwidth_hz == pytest.approx(pk_d.temporal_bandwidth_hz)
    assert view.envelope.G_max == pytest.approx(0.5 * pk_2d.envelope.G_max)
    seq = _seq(T / 2)
    np.testing.assert_allclose(view.replay(seq, complex_signal=True), pk_d.replay(seq, complex_signal=True), rtol=RTOL)
    np.testing.assert_allclose(pk_2d.replay(seq, tissue=Tissue(D=D0), complex_signal=True), pk_d.replay(seq, complex_signal=True),
                               rtol=RTOL)
    assert view.meta["provenance"]["diffusivity_scaled"]["a"] == 0.5


def test_a_slower_view_holds_its_band_and_the_walk_must_cover_the_acquisition(free):
    pk_d, _ = free
    quarter = pk_d.at_diffusivity(0.25 * D0)                            # the 12 bands over 160 ms
    assert quarter.temporal_bandwidth_hz == pytest.approx(0.25 * pk_d.temporal_bandwidth_hz)
    pk_d.replay(_seq(T / 2))
    with pytest.raises(ValueError, match=r"beyond this pack's temporal band: it needs .*time-scaled view, a = 0\.25"):
        quarter.replay(_seq(T / 2))                                      # the walk's band, not the view's
    with pytest.raises(ValueError, match=r"beyond this pack's temporal band: it needs .*time-scaled view, a = 0\.25"):
        pk_d.replay(_seq(T / 2), tissue=Tissue(D=0.25 * D0))
    with pytest.raises(ValueError, match="positive"):
        pk_d.at_diffusivity(-1.0)
    assert pk_d.at_diffusivity(D0) is pk_d
    # the faster view's walk is half as long, and an acquisition that fit the walk need not fit the view
    with pytest.raises(ValueError, match="echo_beyond_walk"):
        pk_d.replay(_seq(0.8 * T), tissue=Tissue(D=2 * D0))


def test_the_prefix_of_a_view_is_the_view_of_the_prefix(tmp_path):
    # a band the prefix's walk-free certificate accepts: free diffusion's bridge has all its bands, and a K = 12 pack
    # over 40 ms (150 Hz) certifies at 2.6 x its floor already, which a prefix cannot improve
    pk_d = _pack(tmp_path, d.FreeDiffusion(), D0, T, DT, "pd", K=24)
    pk_2d = _pack(tmp_path, d.FreeDiffusion(), 2 * D0, T / 2, DT / 2, "p2d", K=24)
    seq = sequences.pgse([[1.0, 0.0, 0.0]], 1.5e-3, 4e-3, bvalues=[1.0e9], TE=T / 4, n_t=41, slew_rate=np.inf)
    a = prefix_pack(pk_d.at_diffusivity(2 * D0), T / 4, out_path=str(tmp_path / "a.rpk"))
    b = prefix_pack(pk_2d, T / 4, out_path=str(tmp_path / "b.rpk"))
    np.testing.assert_allclose(a.replay(seq), b.replay(seq), rtol=1e-6)
    assert a.dt == pytest.approx(b.dt)


def test_nothing_is_decoded_on_the_way(free, monkeypatch):
    """The no-decode lock of the coefficient-space replay, extended to the scaled view."""
    from dmipy_replay import ReplayPack
    pk_d, _ = free
    seq = _seq(T / 2)

    def boom(*a, **k):
        raise AssertionError("a track was decoded")
    monkeypatch.setattr(_r_compression, "local_time_at", boom)
    monkeypatch.setattr(_r_compression, "positions_at", boom)
    monkeypatch.setattr(_r_compression, "decode_occupancy", boom)
    monkeypatch.setattr(ReplayPack, "positions", boom)
    pk_d.replay(seq, tissue=Tissue(D=2 * D0))
    pk_d.walker_signals(seq, tissue=Tissue(D=2 * D0))


def test_a_study_refuses_a_tissue_at_another_diffusivity_and_takes_the_view(free):
    """The name keeps the refusal this test once checked; the reader changed underneath it. A study no longer
    contracts the primitives once on the walked grid and applies every tissue to them -- it replays each pair in
    full -- so a tissue at another diffusivity is now served as the time-scaled view (every term recomputed, not
    the half-transformation a mismatched ``Tissue.D`` used to apply silently), and what is still refused by name
    is an acquisition that does not fit that view. The view is verified against the pack walked at that
    diffusivity."""
    from dmipy_replay.replay.study import Acquisition, StudyProtocol, Study
    pk_d, pk_2d = free
    seq = _seq(T / 2)
    S_tissue = pk_d.study(Study(StudyProtocol([Acquisition(seq)]), tissues=[Tissue(D=2 * D0)]))
    S_view = pk_d.at_diffusivity(2 * D0).study(Study(StudyProtocol([Acquisition(seq)]), tissues=[None]))
    S_own = pk_2d.study(Study(StudyProtocol([Acquisition(seq)]), tissues=[None]))
    np.testing.assert_allclose(np.asarray(S_tissue), np.asarray(S_view), rtol=RTOL)
    np.testing.assert_allclose(np.asarray(S_view), np.asarray(S_own), rtol=RTOL)
    with pytest.raises(ValueError, match="echo_beyond_walk"):
        pk_d.study(Study(StudyProtocol([Acquisition(_seq(0.8 * T))]), tissues=[Tissue(D=2 * D0)]))


def test_the_walk_serves_its_line_of_diffusivity_and_permeability_pairs_and_no_other(permeable):
    """The compute optimisation. One walk serves every setting on its line -- the same ratio kappa / D -- as a view,
    faster and slower; a pair off the line needs its own walk."""
    pk_d, pk_2d, K = permeable
    seq = _seq(T / 2)
    assert pk_d.permeability == K and pk_2d.permeability == 2 * K
    for k in ("pos_x", "pos_y", "pos_z"):
        if k in pk_d.arrays:
            _same_walk(pk_d.arrays[k], pk_2d.arrays[k])                          # the same crossings, coded
    own = pk_2d.replay(seq, complex_signal=True)
    np.testing.assert_allclose(pk_d.replay(seq, tissue=Tissue(kappa=2 * K), complex_signal=True), own, rtol=RTOL)
    np.testing.assert_allclose(pk_d.replay(seq, tissue=Tissue(D=2 * D0), complex_signal=True), own, rtol=RTOL)
    np.testing.assert_allclose(pk_d.replay(seq, tissue=Tissue(D=2 * D0, kappa=2 * K), complex_signal=True), own, rtol=RTOL)
    view = pk_d.at_permeability(2 * K)
    assert view.diffusivity == pytest.approx(2 * D0)
    assert view.meta["provenance"]["diffusivity_scaled"]["permeability"]["wall_0.in_to_out"]["replayed"] == pytest.approx(2 * K)
    with pytest.raises(ValueError, match="not on this walk's line"):
        pk_d.replay(seq, tissue=Tissue(D=2 * D0, kappa=K))
    # and slower on the line: the walk at (2 D, 2 kappa) read at kappa is the walk at (D, kappa)
    np.testing.assert_allclose(pk_2d.replay(seq, tissue=Tissue(kappa=K), complex_signal=True),
                               pk_d.replay(seq, complex_signal=True), rtol=RTOL)


def test_a_permeability_needs_a_permeable_wall(free):
    pk_d, _ = free
    assert pk_d.permeability is None
    with pytest.raises(ValueError, match="no permeable wall"):
        pk_d.replay(_seq(T / 2), tissue=Tissue(kappa=1e-5))
    t = Tissue(D=2 * D0, kappa=3e-5)
    assert Tissue.from_meta(t.to_meta()) == t


@pytest.fixture(scope="module")
def sheathed(tmp_path_factory):
    """A sheathed axon with its field basis, walked at (D, T, dt) and at (2D, T/2, dt/2) from one seed: three
    pools, walls with contact, and the susceptibility path channel -- every tier a pack can carry."""
    from dmipy_sim.fields.susceptibility_field import field_grid_of
    tmp = tmp_path_factory.mktemp("sheath")
    g = d.PackedMyelinatedCylinders(
        [1.0e-6],
        0.7,
        [[0.0, 0.0]],
        30e-6,
        N_max=2,
        compartments=d.Compartments(intra=d.Pool(D=D0), extra=d.Pool(D=D0), myelin=d.Pool(D=0.0)),
    )
    g2 = d.PackedMyelinatedCylinders(
        [1.0e-6],
        0.7,
        [[0.0, 0.0]],
        30e-6,
        N_max=2,
        compartments=d.Compartments(intra=d.Pool(D=2 * D0), extra=d.Pool(D=2 * D0), myelin=d.Pool(D=0.0)),
    )
    out = []
    for geom, D, T_, dt, name in ((g, D0, 6e-3, 3e-4, "d"), (g2, 2 * D0, 3e-3, 1.5e-4, "2d")):
        # the field read once per block in both: the same path read at the same instants of its own clock (a read
        # each pilot derives depends on the pilot's QV against the absolute floor, not on the clock's scale)
        walk = _walk_geometry(N_WALK, D, geom, T_, dt, seed=0, require_gpu=False, K=8,
                                       field_basis=field_grid_of(geom, res=0.2e-6), field_read_interval=dt)
        path = tmp / f"{name}.rpk"
        _float_pack(walk, id=f"test/{name}", license="x", citation="x", K=8,
                          susc_path_K=16, out_path=str(path))
        out.append(read_rpk(str(path)))
    return out


def test_the_field_and_the_relaxation_channels_follow_the_rescale(sheathed):
    """The path channel is the field per block, a function of position only; the occupancy runs are per block.
    Both follow the new grid in their own space: the field's gate is taken on it and its phase carries the
    new dt, the relaxation gates read the new dt. The view of the pack walked at D must replay as the pack
    walked at 2D from the same seed does, under a field, under T2 per pool, and under both with a pose."""
    pk_d, pk_2d = sheathed
    assert pk_d.has_field and pk_2d.has_field and pk_d.has_relaxation
    for k in ("pos_x", "pos_y", "pos_z"):
        if k in pk_d.arrays:
            _same_walk(pk_d.arrays[k], pk_2d.arrays[k])
    n_t, dt = pk_2d.n_t, pk_2d.dt
    seq = sequences.pgse([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], 0.4e-3, 1.2e-3, bvalues=[2e8, 2e8],
                         TE=(n_t - 1) * dt, n_t=n_t, slew_rate=np.inf)
    chi = Tissue(chi_iso=-0.1e-6, chi_aniso=-0.1e-6)
    t2 = Tissue(T2={"extra": 0.08, "intra": 0.03, "myelin": 0.01})
    both = Tissue(chi_iso=-0.1e-6, chi_aniso=-0.1e-6, T2={"extra": 0.08, "intra": 0.03, "myelin": 0.01})
    bare = pk_2d.replay(seq, complex_signal=True, tol=None)         # every stored band and mode: the tier is read whatever its size
    # the tier is live: a spin echo refocuses the static part of the field, so what survives of it is the
    # diffusion through it, small at this TE; the relaxation moves the signal by percent
    for tissue, kw, live in ((chi, dict(scanner=3.0), 1e-7), (t2, {}, 1e-3), (both, dict(scanner=7.0), 1e-3)):
        own = pk_2d.replay(seq, tissue=tissue, complex_signal=True, tol=None, **kw)
        view = pk_d.replay(seq, tissue=tissue.replace(D=2 * D0), complex_signal=True, tol=None, **kw)
        np.testing.assert_allclose(view, own, rtol=RTOL, err_msg=repr(tissue))
        assert np.abs(view - bare).max() > live * np.abs(bare).max(), repr(tissue)
    # and through the pose expansion, which reads the field's grid on its own
    R = so3_rotation(0.3, 0.7, -0.4)
    own = pk_2d.replay(seq, tissue=both, scanner=3.0, orientation=R, complex_signal=True)
    view = pk_d.replay(seq, tissue=both.replace(D=2 * D0), scanner=3.0, orientation=R, complex_signal=True)
    np.testing.assert_allclose(view, own, rtol=RTOL)


def test_the_slower_view_follows_every_channel_within_its_field_scale(sheathed):
    """The other direction on every tier: the walk at 2D read at D replays as the walk at D under a field, T2 per pool
    and both. B0 chi on the view is B0 chi / a on the walk, so the slower view (a = 1/2) holds half the walk's field
    scale, and a susceptibility the walk at 2D serves at the full scale is refused on it by name."""
    pk_d, pk_2d = sheathed
    slow = pk_2d.at_diffusivity(D0)
    assert slow.envelope.chi_max == pytest.approx(0.5 * pk_2d.envelope.chi_max)
    n_t, dt = pk_d.n_t, pk_d.dt
    seq = sequences.pgse([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], 0.8e-3, 2.4e-3, bvalues=[2e8, 2e8],
                         TE=(n_t - 1) * dt, n_t=n_t, slew_rate=np.inf)
    c = 0.25 * pk_2d.envelope.chi_max                                   # |chi_iso| + |chi_aniso| at half the view's scale
    chi = Tissue(chi_iso=-c, chi_aniso=-c)
    t2 = Tissue(T2={"extra": 0.08, "intra": 0.03, "myelin": 0.01})
    both = Tissue(chi_iso=-c, chi_aniso=-c, T2={"extra": 0.08, "intra": 0.03, "myelin": 0.01})
    bare = pk_d.replay(seq, complex_signal=True, tol=None)
    for tissue, kw, live in ((chi, dict(scanner=3.0), 1e-7), (t2, {}, 1e-3), (both, dict(scanner=7.0), 1e-3)):
        own = pk_d.replay(seq, tissue=tissue, complex_signal=True, tol=None, **kw)
        view = pk_2d.replay(seq, tissue=tissue.replace(D=D0), complex_signal=True, tol=None, **kw)
        np.testing.assert_allclose(view, own, rtol=RTOL, err_msg=repr(tissue))
        assert np.abs(view - bare).max() > live * np.abs(bare).max(), repr(tissue)
    full = Tissue(chi_iso=-pk_2d.envelope.chi_max)
    pk_2d.replay(sequences.gre(0.5 * (n_t - 1) * dt), tissue=full, scanner=7.0)  # the walk at 2D at its own scale
    with pytest.raises(ValueError, match="certified field scale"):
        slow.replay(sequences.gre((n_t - 1) * dt), tissue=full, scanner=7.0)     # twice its scale on that walk


def so3_rotation(a, b, c):
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("zyx", [a, b, c]).as_matrix()


def _float_pack(*a, **k):
    """``build_replay_pack`` in the float containers: this module compares packs and replays to float32, which the
    derived integer default does not promise."""
    from dmipy_sim.replay.bank import build_replay_pack
    k.setdefault("position_container", None); k.setdefault("blt_container", None); k.setdefault("field_container", None)
    if isinstance(k.get("envelope"), dict):                          # the test's certificate settings: its envelope and battery
        settings = k.pop("envelope")
        k.update(stated(settings, G_max=settings.get("G_max", battery_reach(a[0].T_window, settings)), of=a[0]))
    return build_replay_pack(*a, **{"envelope": walk_envelope(G_max=battery_reach(a[0].T_window), band_hz=TEST_BAND_HZ,
                                                              of=a[0]), **k})       # the walk's own bands, read on its battery
