"""A pool confined to a wall's surface (a straight cylinder): the declaration, the exact surface walk, its dithered
path basis {cos n phi, sin n phi, n = 1 .. N_b} (N_b = 16 by default: 32 channels) and its pack, against closed forms
and the Bloch-Torrey equation on the circle.

1. On the surface: every stored position is at the instance's radius to float32, its angle is s / r.
2. Uniform start: Kolmogorov-Smirnov on the start angle and the axial start; on many instances, the instance drawn in
   proportion to its radius (chi-square).
3. Motion: the msd in s and in z is 2 D t; <cos 2 dphi> = exp(-4 D t / r^2), <cos dphi> = exp(-D t / r^2), at 5 times;
   and the basis reads of every order n <= N_b: <cos n phi_t cos n phi_0 + sin n phi_t sin n phi_0> = exp(-n^2 D t /
   r^2) (the channels are the orders they are named for).
4. The signal oracle: the Bloch-Torrey equation on the circle with the field A + sum_n B_n cos n (phi - phi_n) in the
   Fourier basis (one matrix exponential per piece; the oracle below), the decoded pack within 3 SE plus its certified
   err_max, at 3 of the 9 radii of the reference ladder (the inner lamella of the small sheath, the middle of the
   g = 0.7 sheath, the outer of the large one) x the 5 reads (PGSE b = 6 ms/um^2 along x without and along y with the
   field, SE 20 ms, GRE 10 and 40 ms) at the oracle's D = 0.8 um^2/ms with the sheath's own field (n = 2), the middle
   lamella's 5 at D = 2 um^2/ms, the middle lamella's field reads with every order 1 .. 16 present, and a pool on
   three instances at once (each walker its own circle and field).
5. The path basis, PER CHANNEL: for each of the 2 N_b channels the decoded modes equal the walk's within the dither's
   stated error (half a step, subtractive), and their mean over walkers carries no coherent offset, per (channel,
   mode) and per channel in a gradient echo's phase, per circle (family-wise thresholds, Bonferroni at 1e-3).
6. Planted faults that must fail: the radius from the wrong instance, D halved, a walker leaking off the surface (a
   build that reflects it into the volume), the basis rounded to nearest without dither (the coherent offset: on a
   narrowed set of walkers, see the test), the channels of two orders swapped.
   Each is a monkeypatch of this module's tests only (``SURFACE_POOL_PLANT=<name>`` applies one to every test here,
   which is how the failing runs are recorded); the engine carries none.
"""
import json
import os

import numpy as np
import pytest
from scipy import stats
from scipy.linalg import expm
from scipy.stats import norm

from dmipy_analytic.constants import GAMMA as _GAMMA

D_POOL = 2e-9                 # the pool's diffusivity (m^2/s)
D_ORACLE = 0.8e-9             # the oracle ladder's
GAMMA = 2.6752218744e8
B0, CHI_I, CHI_A = 7.0, -1e-7, -1e-7
BVAL, DL, DS = 6e9, 10.97e-3, 6.14e-3
G6 = np.sqrt(BVAL / (GAMMA ** 2 * DS ** 2 * (DL - DS / 3)))
SHEATHS = {"small": (0.525e-6, 0.75e-6), "g07": (1.0e-6, 1.0e-6 / 0.7), "large": (1.797e-6, 2.567e-6)}
#: the circles of the oracle test: (sheath, which lamella)
CIRCLES = (("small", "inner"), ("g07", "middle"), ("large", "outer"))
N_ORACLE = 4000
K_ORACLE, T_ORACLE = 64, 0.04
DT_WF = 1e-6
N_B = 16                      # default angular order of the stored path basis


def z_family(n, fw=1e-3):
    """The two-sided z threshold of ``n`` comparisons at family-wise false-failure rate ``fw`` (Bonferroni)."""
    return float(norm.isf(fw / (2.0 * n)))


# ------------------------------------------------------------------------------------------------------ the plants
def _plant_wrong_instance(mp):
    import dmipy_sim.spec.surface_pool as m
    orig = m._instance_geometry
    mp.setattr(m, "_instance_geometry", lambda s, i, w: orig(s, 0, w))


def _plant_D_half(mp):
    import dmipy_sim.engine.surface_pool as m
    orig = m._step_sigma
    mp.setattr(m, "_step_sigma", lambda D, dt: orig(0.5 * D, dt))


def _plant_leak(mp):
    import dmipy_sim.engine.surface_pool as m
    orig = m._surface_step

    def leaking(state, xi, sigma, radius):        # the radial coordinate random-walks and reflects into the lumen
        s, z, rho = orig(state, xi, sigma, radius)
        return s, z, radius - abs(rho - radius + 0.5 * sigma * xi[0])
    mp.setattr(m, "_surface_step", leaking)


def _plant_round_to_nearest(mp):
    import dmipy_sim.replay.bank as m
    mp.setattr(m, "surface_path_dither", lambda seed, w0, n_w, n_ch, K: np.zeros((n_w, n_ch, K)))


def _plant_swap_orders(mp):                     # the channels of orders 2 and 3 exchanged in the walk's basis
    import dmipy_sim.engine.surface_pool as m
    orig = m._basis

    def swapped(s, radius, order):
        b = orig(s, radius, order)
        idx = list(range(b.shape[0]))
        idx[2:4], idx[4:6] = idx[4:6], idx[2:4]
        return b[np.array(idx)]
    mp.setattr(m, "_basis", swapped)


def _plant_arc_as_angle(mp):
    from dmipy_sim.engine import surface_pool as m
    basis = m._basis
    mp.setattr(m, "_basis", lambda arc, radius, order: basis(arc, 1.0, order))


def _plant_missing_centre(mp):
    from dmipy_sim.engine import surface_pool as m
    lab = m._lab
    mp.setattr(m, "_lab", lambda arc, z, rho, r, centre, e1, e2, axis: lab(arc, z, rho, r, 0, e1, e2, axis))


def _plant_unknown_pool_as_volume(mp):
    from importlib import import_module

    m = import_module("dmipy_sim.spec.walk")
    door = m._spec_of_door

    def use_volume(spec):
        stated = door(spec)
        if any(pid not in {p.id for p in stated.pools} for pid in stated.seeding.pools):
            return type(stated).from_dict(_volume_spec())
        return stated

    mp.setattr(m, "_spec_of_door", use_volume)


def _plant_weights_left_out(mp):
    from dmipy_sim.engine import surface_pool as m
    mp.setattr(m, "_instance_weights", lambda counts, radii: np.ones(len(counts)))


def _plant_weights_inverse_counts(mp):
    from dmipy_sim.engine import surface_pool as m
    mp.setattr(m, "_instance_weights", lambda counts, radii: counts.sum() / (len(counts) * counts))


def _plant_radius_exchanged(mp):             # the weights read the radii of the other end of the list
    from dmipy_sim.engine import surface_pool as m
    orig = m._instance_weights
    mp.setattr(m, "_instance_weights", lambda counts, radii: orig(counts, radii[::-1]))


def _plant_voxel_floor_unweighted(mp):
    from dmipy_sim.replay import bank
    orig = bank.voxel_floor_coded
    def unweighted(*a, w=None, **k):
        return orig(*a, w=None, **k)
    unweighted.__wrapped__ = orig
    mp.setattr(bank, "voxel_floor_coded", unweighted)


PLANTS = {"weights_left_out": _plant_weights_left_out, "weights_inverse_counts": _plant_weights_inverse_counts,
          "radius_exchanged": _plant_radius_exchanged, "voxel_floor_unweighted": _plant_voxel_floor_unweighted,
          "wrong_instance": _plant_wrong_instance, "D_half": _plant_D_half, "leak": _plant_leak,
          "round_to_nearest": _plant_round_to_nearest, "swap_orders": _plant_swap_orders, "arc_as_angle": _plant_arc_as_angle,
          "missing_centre": _plant_missing_centre, "unknown_pool_as_volume": _plant_unknown_pool_as_volume}


@pytest.fixture(autouse=True)
def _env_plant(monkeypatch):
    """``SURFACE_POOL_PLANT=<name>`` plants one fault for every test of this module (the record of a failing run)."""
    name = os.environ.get("SURFACE_POOL_PLANT")
    if name:
        PLANTS[name](monkeypatch)
    yield


# ------------------------------------------------------------------------------------------------------ the oracle
def own_AB(r, a, b, phiH=0.0):
    """The sheath's own field on the lamella of radius r, ``(A, ((2, B, phi_H),))`` (rad/s): w(phi) = A + B cos 2(phi -
    phi_H)."""
    from dmipy_analytic.fields import hollow_cylinder_basis
    phi = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    pts = np.stack([r * np.cos(phi), r * np.sin(phi), 0 * phi], -1)
    Bv = hollow_cylinder_basis(pts, np.tile([0, 0, 1.0], (64, 1)), np.full(64, a), np.full(64, b))
    H = np.array([np.cos(phiH), np.sin(phiH)])
    HP = Bv[:, 1] * H[0] ** 2 + Bv[:, 2] * H[1] ** 2 + 2 * Bv[:, 3] * H[0] * H[1]
    HA = Bv[:, 6] * H[0] ** 2 + Bv[:, 7] * H[1] ** 2 + 2 * Bv[:, 9] * H[0] * H[1]
    w = GAMMA * B0 * (CHI_I * (Bv[:, 0] - HP) + CHI_A * HA)
    c2 = np.mean(w * np.exp(-2j * phi))
    A, Bc = w.mean(), 2 * abs(c2); ph = -np.angle(c2) / 2
    assert np.max(np.abs(w - A - Bc * np.cos(2 * (phi - ph)))) < 1e-9 * max(1.0, abs(A))
    return float(A), ((2, float(Bc), float(ph)),)


def oracle(r, pieces, M, D):
    """pieces: list of (duration, Gx, Gy, s, A, terms), terms ((n, B_n, phi_n), ...). Returns the echo (complex),
    uniform start: the Bloch-Torrey equation on the circle in the Fourier basis e^{ik phi}, |k| <= M, dc/dt = -(D
    k^2/r^2) c - i s(t) [gamma G(t).(r cos phi, r sin phi) + A + sum_n B_n cos n(phi - phi_n)] c, one matrix
    exponential per piece."""
    k = np.arange(-M, M + 1); n = k.size; c = np.zeros(n, complex); c[M] = 1.0

    def shift(m, coef):      # matrix of multiplication by coef * e^{i m phi}: [k + m, k] = coef
        S = np.zeros((n, n), complex)
        for j in range(n):
            if 0 <= j + m < n: S[j + m, j] = coef
        return S
    cache = {}
    for (tau, gx, gy, s, A, terms) in pieces:
        key = (tau, gx, gy, s, A, terms)
        if key not in cache:
            g = GAMMA * r * (gx - 1j * gy)
            W = shift(1, g / 2) + shift(-1, np.conj(g) / 2) + A * np.eye(n)
            for (o, B, ph) in terms:
                W = W + shift(o, B * np.exp(-1j * o * ph) / 2) + shift(-o, B * np.exp(1j * o * ph) / 2)
            W = s * W
            L = -np.diag(D * k ** 2 / r ** 2) - 1j * W
            cache[key] = expm(L * tau)
        c = cache[key] @ c
    return complex(c[M])


NO_FIELD = (0.0, ())


def pgse(G, d, Dl, field=NO_FIELD, axis=(1.0, 0.0)):
    A, t = field
    return [(d, G * axis[0], G * axis[1], 1, A, t), (Dl - d, 0, 0, 1, A, t), (d, G * axis[0], G * axis[1], -1, A, t)]


def se(TE, field):
    A, t = field; return [(TE / 2, 0, 0, 1, A, t), (TE / 2, 0, 0, -1, A, t)]


def gre(TE, field):
    A, t = field; return [(TE, 0, 0, 1, A, t)]


def coefficients(field, order=N_B):
    """``(A, a, b)`` of a field ``(A, terms)`` for :func:`surface_signal`."""
    from dmipy_sim.replay.surface_pack import field_coefficients
    A, terms = field
    return field_coefficients(order, A, terms)


def rates_of(field, order=N_B, floor=0.0):
    """The per-order amplitude ``sqrt(a_n^2 + b_n^2)`` of a field ``(A, terms)`` (rad/s; the terms of one order
    combined), at least ``floor``."""
    _A, a, b = coefficients(field, order)
    return np.maximum(np.hypot(a, b), float(floor))


def reads_of(f):
    return {"PGSE_b6_x": pgse(G6, DS, DL), "PGSE_b6_y_field": pgse(G6, DS, DL, f, (0.0, 1.0)),
            "SE_TE20": se(0.02, f), "GRE_TE10": gre(0.01, f), "GRE_TE40": gre(0.04, f)}


def sampled(pieces, dt):
    """The pieces as sample-and-hold arrays on ``dt``: the EFFECTIVE gradient (n, 3) and the gate (n,)."""
    G, s = [], []
    for (tau, gx, gy, sg, *_) in pieces:
        n = int(round(tau / dt)); G += [[gx * sg, gy * sg, 0.0]] * n; s += [sg] * n
    return np.array(G), np.array(s, float)


# ------------------------------------------------------------------------------------------------- the substrate
def lamella_radius(sheath, which):
    a, b = SHEATHS[sheath]
    return {"inner": a + 3.75e-9, "middle": 0.5 * (a + b), "outer": b - 3.75e-9}[which]


def spec_of(r, D=D_POOL, *, other_radius=None, kind="cylinder", half=5e-6, boundary="open"):
    """A spec dict holding one surface pool on a cylinder of radius ``r``: instance 1 of a two-instance wall whose
    instance 0 has ``other_radius`` (1.6 r by default, the wrong instance a planted fault reads), centred off the
    origin, so the instance, the centre and the radius all have to be read."""
    other = 1.6 * r if other_radius is None else other_radius
    surf = {"kind": kind, "axis": [0.0, 0.0, 1.0],
            "instances": {"centers": [[-0.3 * half, 0.0, 0.0], [0.25e-6, -0.15e-6, 0.0]], "radii": [other, r]}}
    return {"substrate_spec_version": "0.1", "id": "test/surface-pool",
            "domain": {"box_min": [-half] * 3, "box_max": [half] * 3, "boundary": ["periodic", "periodic", boundary]},
            "pools": [{"id": 0, "name": "extra", "D": None, "water_fraction": 1.0},
                      {"id": 1, "name": "lamella", "on_surface": {"wall": "sheath", "instance": 1}, "D": D}],
            "walls": [{"name": "sheath", "surface": surf, "inside_pool": 0, "outside_pool": None,
                       "permeability": {"in_to_out": 0.0, "out_to_in": 0.0}}],
            "seeding": {"pools": [1], "rule": "uniform_by_area"},
            "validity": {"smallest_feature": r, "tiers": ["gradient"]}}


CENTRE = np.array([0.25e-6, -0.15e-6])


def _walk(r, D, n, T, K, *, seed=1029, raw=0, sub_steps=8):
    from dmipy_sim.engine.surface_pool import walk_surface_pool
    return walk_surface_pool(spec_of(r, D), n, T, K=K, sub_steps=sub_steps, seed=seed, raw_subset=raw)


def multi_spec_of(radii, centers, D=D_POOL, half=5e-6):
    """A spec dict holding one surface pool on EVERY instance of a wall (``instance: "all"``)."""
    d = spec_of(1e-6, D, half=half)
    d["walls"][0]["surface"]["instances"] = {"centers": [list(c) for c in centers], "radii": list(radii)}
    d["pools"][1]["on_surface"]["instance"] = "all"
    return d


def _pack(w, rate_max=200.0, bits=8, dither_seed=7, *, err_share=2.0):
    # Codec and signal tests allow the full range of absolute complex signal error.
    from dmipy_replay.replay.envelope import Envelope
    from dmipy_sim.replay.surface_pack import surface_pack
    env = Envelope(name="surface-pool-test", band_hz=w.K / (2 * w.T), G_max=float(G6), B0_list=(), chi_max=None,
                   rho2_max=None, max_refocusing_pulses=None)
    return surface_pack(w, envelope=env, rate_max=rate_max, err_share=err_share, dither_seed=dither_seed,
                        basis_bits=bits)


@pytest.fixture(scope="module")
def neighbour_rates():
    # Per-order neighbour amplitudes (rad/s) at the upper edge of the first populated radius bin.
    return np.array([126.54057126178057, 75.46913048273274, 47.74000552971369, 20.695341070755916,
                     7.781317768931857, 3.4599568050249965, 1.5479442557768, 0.9589724701747836,
                     0.4201056642769115, 0.16358830114104606, 0.06889874166020216, 0.026874665488456816,
                     0.01765303645334379, 0.007314840026694461, 0.003060296775232119, 0.0011035944318098004])


@pytest.fixture(scope="module")
def certificate_rates(neighbour_rates):
    from tools.surface_pool_rate_cert import own_n2_max

    rates = neighbour_rates.copy()
    rates[1] += own_n2_max(2.5e-7, 7.0, chi_ratio=np.inf)[0]
    return rates


def _certificate_walk(sub_steps):
    from dmipy_sim.engine.surface_pool import walk_surface_pool
    from tools.surface_pool_rate_cert import spec_of as cylinder_spec

    # One seeded walker suffices to separate the numerical certificates from the share.
    return walk_surface_pool(cylinder_spec(0.523e-6, 2e-9), 1, 0.135, K=208, sub_steps=sub_steps, seed=1029)


@pytest.fixture(scope="module")
def resolved_certificate_walk():
    return _certificate_walk(256)


def test_surface_certificate_exceeds_share(certificate_rates):
    w = _certificate_walk(96)
    _, meta = _pack(w, rate_max=certificate_rates, bits=8, err_share=1e-2)
    fid = meta["fidelity"]
    largest = max((key for key in fid if key.startswith("err_") and key not in ("err_max", "err_share")),
                  key=fid.__getitem__)
    with pytest.raises(ValueError, match="^surface_certificate_exceeds_share: ") as exc:
        _pack(w, rate_max=certificate_rates, bits=8, err_share=1e-3)
    message = str(exc.value)
    assert f"err_max={fid['err_max']!r}" in message
    assert "err_share=0.001" in message
    assert f"largest term {largest}={fid[largest]!r}" in message


def test_surface_certificate_below_share_is_accepted(resolved_certificate_walk, certificate_rates):
    arrays, meta = _pack(resolved_certificate_walk, rate_max=certificate_rates, bits=16, err_share=1e-3)
    assert arrays["susc_path_dct"].dtype == np.int16
    assert meta["fidelity"]["err_max"] < 1e-3


def test_surface_certificate_records_share(resolved_certificate_walk, certificate_rates):
    share = 2e-3
    _, meta = _pack(resolved_certificate_walk, rate_max=certificate_rates, bits=16, err_share=share)
    assert meta["fidelity"]["err_share"] == share


def test_surface_certificate_equal_to_share_is_accepted(monkeypatch, resolved_certificate_walk, certificate_rates):
    from dmipy_sim.replay import bank

    share = 7e-4
    monkeypatch.setattr(bank, "_derived_certificate", lambda *args, **kwargs: {"err_max": share, "err_truncation": share})
    _, meta = _pack(resolved_certificate_walk, rate_max=certificate_rates, bits=16, err_share=share)
    assert meta["fidelity"]["err_max"] == meta["fidelity"]["err_share"] == share


def test_surface_certificate_matches_pack(monkeypatch, resolved_certificate_walk, certificate_rates):
    from dmipy_sim.replay import bank
    from dmipy_sim.replay.surface_pack import surface_certificate, surface_pack
    from tools.surface_pool_bin_cert import envelope_of

    w = resolved_certificate_walk
    settings = dict(envelope=envelope_of(w, float(G6)), rate_max=certificate_rates, basis_bits=16, dither_seed=7)
    arrays, meta = surface_pack(w, **settings, err_share=1e-3)
    expected = meta["fidelity"].copy()
    del expected["err_share"]

    # The quantisation bound uses the step sizes, which are independent of the dither seed.
    # Check the measured encoding against the pack as well as comparing their reported terms.
    quantise = bank.quantise_surface_path
    encoded = []

    def record_encoding(*args, **kwargs):
        path, descriptor = quantise(*args, **kwargs)
        encoded.append((path, descriptor))
        return path, descriptor

    monkeypatch.setattr(bank, "quantise_surface_path", record_encoding)
    actual = surface_certificate(w, **settings)
    assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    [(path, descriptor)] = encoded
    assert descriptor["dither"] == meta["compression"]["channels"]["susc_field_basis"]["dither"]
    for key in path:
        assert path[key].tobytes() == arrays[key].tobytes()


def test_surface_bin_certificate_reports_over_share(tmp_path, capsys, neighbour_rates):
    from tools import surface_pool_bin_cert

    rates_file = tmp_path / "rates.json"
    rates_file.write_text(json.dumps({"packs": {"example": [
        dict(lo_um=0.523, hi_um=0.6, n_sheaths=1, rate_g_range=neighbour_rates.tolist()),
    ]}}))
    args = [str(rates_file), "cert", "--err-share", "1e-3", "--sub-steps", "96", "256", "--T", "0.135",
            "--K", "208", "--walkers", "1", "--seed", "1029", "--bins", "0", "--D", "2e-9",
            "--rate-key", "rate_g_range", "--chi-ratios", "inf", "--drop-below", "0", "--bits", "16"]
    assert surface_pool_bin_cert.main(args) is None
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    measured = [row for row in rows if "sub_steps" in row]
    assert [row["sub_steps"] for row in measured] == [96] * 3 + [256] * 3
    for row in measured:
        assert row["err_share"] == 1e-3
        assert row["within_share"] is (row["err_max"] <= 1e-3)
    full = {row["sub_steps"]: row for row in measured if row.get("variant") == "all"}
    assert full[96]["within_share"] is False
    assert full[256]["within_share"] is True


# ------------------------------------------------------------------------------------- the checks (plants reuse them)
def check_on_surface(w, arrays, r):
    """Every stored position (the raw block ends and the pack's exact endpoints) at radius ``r`` about the declared
    centre within float32's error of the lab coordinates, and its angle that of the walk's arc length."""
    eps = 8 * np.finfo(np.float32).eps * (np.abs(CENTRE).max() + r)
    pts = [w.raw_positions.reshape(-1, 3)]
    for a in ("pos_x", "pos_y", "pos_z"):
        assert a in arrays
    start = np.stack([arrays[a][:, 0] for a in ("pos_x", "pos_y", "pos_z")], 1).astype(np.float64)
    end = start + np.stack([arrays[a][:, 1] for a in ("pos_x", "pos_y", "pos_z")], 1).astype(np.float64)
    pts += [start, end]
    rho_err = max(float(np.abs(np.hypot(p[:, 0] - CENTRE[0], p[:, 1] - CENTRE[1]) - r).max()) for p in pts)
    p = w.raw_positions
    ang = np.arctan2(p[..., 1] - CENTRE[1], p[..., 0] - CENTRE[0])
    d = np.angle(np.exp(1j * (ang - w.stepping["raw_arc"] / r)))
    return dict(ok=bool(rho_err <= 2 * eps and np.abs(d).max() <= 1e-5), rho_err=rho_err, tol=2 * eps,
                angle_err=float(np.abs(d).max()))


def check_motion(w, r, D):
    """msd in s and z against 2 D t (s unwrapped), <cos 2 dphi> and <cos dphi> against their closed forms, at 5 block
    ends; and the walk's own basis reads of every order ``n``, ``<cos n phi_t cos n phi_0 + sin n phi_t sin n phi_0>``
    against ``exp(-n^2 D t / r^2)`` at 4 early block ends and the same 5; each a z-score against the walkers' standard
    error, held to the family-wise threshold over all of them."""
    s, z = w.stepping["raw_arc"], w.stepping["raw_axial"]       # unwrapped (a block's angle step reaches ~2 rad)
    ang = s / r                                                  # the stored angle is s / r: test_on_surface
    nb = s.shape[1] - 1
    late = np.linspace(nb / 5, nb, 5).round().astype(int)
    out = []
    for j in late:
        t = j * w.h
        ds2, dz2 = (s[:, j] - s[:, 0]) ** 2, (z[:, j] - z[:, 0]) ** 2
        dphi = ang[:, j] - ang[:, 0]
        for name, x, want in (("msd_s", ds2, 2 * D * t), ("msd_z", dz2, 2 * D * t),
                              ("cos2dphi", np.cos(2 * dphi), np.exp(-4 * D * t / r ** 2)),
                              ("cosdphi", np.cos(dphi), np.exp(-D * t / r ** 2))):
            zs = abs(x.mean() - want) / (x.std() / np.sqrt(x.size) + 1e-300)
            out.append(dict(t=t, what=name, got=float(x.mean()), want=float(want), z=float(zs)))
    reads = np.asarray(w.raw_field, np.float64)                  # (n, 1 + n_blocks * reads_per_block, 2 N_b)
    per = (reads.shape[1] - 1) // nb
    order = reads.shape[2] // 2
    for j in np.concatenate([[1, 2, 4, 8], late]):
        t = j * w.h
        c0, s0 = reads[:, 0, 0::2], reads[:, 0, 1::2]
        ct, st = reads[:, j * per, 0::2], reads[:, j * per, 1::2]
        x = ct * c0 + st * s0                                    # cos n (phi_t - phi_0), (n, N_b)
        for n in range(1, order + 1):
            xn = x[:, n - 1]
            want = np.exp(-n ** 2 * D * t / r ** 2)
            zs = abs(xn.mean() - want) / (xn.std() / np.sqrt(xn.size) + 1e-300)
            out.append(dict(t=t, what=f"basis_order_{n}", got=float(xn.mean()), want=float(want), z=float(zs)))
    thr = z_family(len(out))
    return dict(ok=all(o["z"] <= thr for o in out), rows=out, max_z=max(o["z"] for o in out), threshold=thr)


def check_basis(w, arrays, meta, field):
    """The decoded path basis against the walk's own modes, PER CHANNEL: for each of the 2 N_b channels, every value
    within half a step (the subtractive dither's stated bound); the mean over walkers of the error per (channel, mode)
    a z-score against the stated error (``step / sqrt(12) / sqrt(n)``); per channel, the phase error of a gradient echo
    over the window from that channel alone, its mean over walkers a z-score against its spread; and the circle's own
    field ``(A, terms)`` in that echo. The (channel, mode) z-scores are held to the family-wise threshold over the live
    values, the per-channel echo z-scores over the channels, the circle's echo to 4."""
    from dmipy_sim.replay.bank import dequantise_surface_path
    from dmipy_replay.replay import compression as _r
    pm = meta["compression"]["channels"]["susc_field_basis"]
    names = list(pm["channels"])
    dec = dequantise_surface_path(arrays, pm)                                                 # (n, 2 N_b, Kc)
    raw = np.transpose(np.asarray(w.field_coeffs, np.float64)[:, 0], (0, 2, 1))
    step = np.asarray(arrays["susc_path_scale"], np.float64)
    err = dec - raw
    n_w, n_ch, Kc = err.shape
    within = (np.abs(err) / step[None]).max(axis=(0, 2))                                      # (n_ch,)
    live = step > 1e-30
    z = np.abs(err.mean(axis=0)) / (step / np.sqrt(12.0) / np.sqrt(n_w))
    thr_mode = z_family(int(live.sum()))
    n_t = int(round(w.T / DT_WF))
    g = _r.cosine_projection(np.ones((1, n_t, 1)), DT_WF, w.T, Kc)[0, :, 0]
    dch = np.einsum("wck,k->wc", err, g)                                                     # (n, n_ch)
    ch_z = np.abs(dch.mean(axis=0)) / (dch.std(axis=0) / np.sqrt(n_w) + 1e-300)
    thr_ch = z_family(n_ch)
    A, a, b = coefficients(field, n_ch // 2)
    dphi = dch @ np.stack([a, b], axis=-1).reshape(-1)
    phase_z = float(abs(dphi.mean()) / (dphi.std() / np.sqrt(dphi.size) + 1e-300))
    per_channel = {names[c]: dict(within_steps=float(within[c]), offset_z=float(z[c][live[c]].max()),
                                  gre_z=float(ch_z[c])) for c in range(n_ch)}
    ok = bool((within <= 0.5 + 1e-6).all() and (z[live] <= thr_mode).all() and (ch_z <= thr_ch).all()
              and phase_z <= 4.0)
    return dict(ok=ok, n_channels=n_ch, within_steps=float(within.max()), offset_z=float(z[live].max()),
                offset_threshold=thr_mode, channel_gre_z=float(ch_z.max()), channel_threshold=thr_ch,
                gre_phase_offset_rad=float(dphi.mean()), gre_phase_z=phase_z, per_channel=per_channel)


# --------------------------------------------------------------------------------------------- shared walks (lazy)
_CACHE = {}


def _oracle_walk(circle, D=D_ORACLE, rate_max=200.0):
    """The walk and the pack of one circle of the oracle test, built on first use and kept for the module."""
    key = (circle, D, os.environ.get("SURFACE_POOL_PLANT"), tuple(np.atleast_1d(rate_max)))
    if key not in _CACHE:
        r = lamella_radius(*circle)
        wkey = (circle, D, os.environ.get("SURFACE_POOL_PLANT"))
        if wkey not in _CACHE:
            _CACHE[wkey] = _walk(r, D, N_ORACLE, T_ORACLE, K_ORACLE)
        w = _CACHE[wkey]
        _CACHE[key] = (r, w) + _pack(w, rate_max=rate_max)
    return _CACHE[key]


def every_order_field(r, a, b):
    """The sheath's own field plus every order 1 .. N_b at ``30 / sqrt(n)`` rad/s, at fixed phases: a field whose
    reading needs every channel of the basis."""
    A, own = own_AB(r, a, b)
    rng = np.random.default_rng(16)
    extra = tuple((n, 30.0 / np.sqrt(n), float(rng.uniform(0, 2 * np.pi))) for n in range(1, N_B + 1))
    return A, own + extra


# --------------------------------------------------------------------------------------------------------- tests
def test_declaration_refuses_by_name():
    from dmipy_sim.spec.surface_pool import surface_pool_of, surface_instances_of, SurfacePoolError, basis_channels
    from dmipy_replay.spec.substrate import SubstrateSpec
    sp = surface_pool_of(spec_of(1e-6))
    assert sp.radius == 1e-6 and sp.instance == 1 and np.allclose(sp.center[:2], CENTRE) and sp.D == D_POOL
    assert sp.z_min == -5e-6 and sp.z_max == 5e-6
    assert sp.order == N_B and surface_pool_of(spec_of(1e-6), order=3).order == 3
    assert basis_channels(2) == ("cos1phi", "sin1phi", "cos2phi", "sin2phi") and len(basis_channels(N_B)) == 32
    many = surface_instances_of(multi_spec_of([1e-6, 2e-6], [[0, 0, 0], [3e-6, 0, 0]]))
    assert many.n == 2 and many.instance == "all" and np.allclose(many.radii, [1e-6, 2e-6])
    cases = {"surface_pool_kind": lambda d: d["walls"][0]["surface"].update(kind="sphere"),
             "surface_pool_instance": lambda d: d["pools"][1]["on_surface"].update(instance=2),
             "surface_pool_wall": lambda d: d["pools"][1]["on_surface"].update(wall="nowhere"),
             "surface_pool_seeding": lambda d: d["seeding"].update(rule="uniform_by_volume"),
             "surface_pool_volume": lambda d: d["pools"][1].update(water_fraction=0.5),
             "surface_pool_domain": lambda d: d["domain"].update(boundary=["periodic", "periodic", "reflect"]),
             "surface_pool_axis": lambda d: d["walls"][0]["surface"].update(axis=[0.0, 1.0, 1.0]),
             "surface_pool_declaration": lambda d: d["pools"][1]["on_surface"].update(extra=1)}
    for code, edit in cases.items():
        d = spec_of(1e-6)
        edit(d)
        with pytest.raises(SurfacePoolError, match=code) as e:
            surface_pool_of(d)
        assert e.value.code == code
    for bad in (0, 2.5, True, {"order": 4}):
        with pytest.raises(SurfacePoolError, match="surface_pool_basis"):
            surface_pool_of(spec_of(1e-6), order=bad)
    obsolete = spec_of(1e-6)
    obsolete["pools"][1]["path_basis"] = {"order": 4}
    with pytest.raises(SurfacePoolError, match="surface_pool_basis"):
        surface_pool_of(obsolete)
    with pytest.raises(SurfacePoolError, match="surface_pool_instance"):       # "all" is read by surface_instances_of
        surface_pool_of(multi_spec_of([1e-6], [[0, 0, 0]]))
    d = multi_spec_of([1e-6, 1e-6], [[0, 0, 0], [0, 0, 0]])
    d["domain"]["boundary"] = ["open", "open", "open"]
    d["walls"][0]["surface"]["instances"]["centers"][1] = [4.5e-6, 0, 0]       # leaves an open face
    with pytest.raises(SurfacePoolError, match="surface_pool_domain"):
        surface_instances_of(d)
    with pytest.raises(SurfacePoolError, match="surface_pool_declaration"):
        surface_pool_of(SubstrateSpec.from_dict({k: v for k, v in _volume_spec().items()}))


def _volume_spec():
    from dmipy_sim import Cylinder
    return Cylinder(radius=1e-6, orientation=(0, 0, 1)).spec.to_dict()


def test_on_surface():
    r = 0.7e-6
    w = _walk(r, D_POOL, 512, 0.01, 32, raw=512)
    assert w.field_coeffs.shape[-1] == 2 * N_B
    arrays, _ = _pack(w)
    res = check_on_surface(w, arrays, r)
    assert res["ok"], res


def test_uniform_start():
    from dmipy_sim.engine.surface_pool import surface_starts
    from dmipy_sim.spec.surface_pool import surface_pool_of, surface_instances_of
    sp = surface_pool_of(spec_of(1e-6))
    s0, z0, _, _ = surface_starts(sp, 20000, seed=3)
    p_phi = stats.kstest(np.asarray(s0, np.float64) / sp.radius / (2 * np.pi), "uniform").pvalue
    p_z = stats.kstest((np.asarray(z0, np.float64) - sp.z_min) / (sp.z_max - sp.z_min), "uniform").pvalue
    assert p_phi > 1e-3 and p_z > 1e-3, (p_phi, p_z)
    w = _walk(1e-6, D_POOL, 2000, 0.002, 8, raw=2000)                 # the walk's own starts, from its positions
    ang = np.arctan2(w.raw_positions[:, 0, 1] - CENTRE[1], w.raw_positions[:, 0, 0] - CENTRE[0]) % (2 * np.pi)
    assert stats.kstest(ang / (2 * np.pi), "uniform").pvalue > 1e-3
    assert stats.kstest((w.raw_positions[:, 0, 2] + 5e-6) / 1e-5, "uniform").pvalue > 1e-3
    radii = np.array([0.4, 0.9, 1.3, 2.0]) * 1e-6                      # by area: an instance in proportion to r
    many = surface_instances_of(multi_spec_of(radii, [[-2e-6, -2e-6, 0], [2e-6, -2e-6, 0], [-2e-6, 2e-6, 0],
                                                      [2e-6, 2e-6, 0]]))
    s0, _, _, which = surface_starts(many, 20000, seed=4)
    counts = np.bincount(which, minlength=4)
    assert stats.chisquare(counts, 20000 * radii / radii.sum()).pvalue > 1e-3, counts
    s0 = np.asarray(s0, np.float64) / radii[which] / (2 * np.pi)
    assert stats.kstest(s0, "uniform").pvalue > 1e-3


@pytest.mark.parametrize("r", [0.5e-6, 1.5e-6])
def test_motion(r):
    w = _walk(r, D_POOL, 4000, 0.02, 32, raw=4000, seed=5)
    res = check_motion(w, r, D_POOL)
    assert res["ok"], {k: v for k, v in res.items() if k != "rows"} | {"worst": max(res["rows"], key=lambda o: o["z"])}


def _oracle_rows(circle, D=D_ORACLE, field_of=None, names=None):
    from dmipy_sim.replay.surface_pack import surface_signal
    r = lamella_radius(*circle)
    a, b = SHEATHS[circle[0]]
    f = own_AB(r, a, b) if field_of is None else field_of(r, a, b)
    _, w, arrays, meta = _oracle_walk(circle, D, rate_max=rates_of(f, floor=1.0))
    rows = []
    for name, pcs in reads_of(f).items():
        if names is not None and name not in names:
            continue
        ex = oracle(r, pcs, 64 if field_of is not None else 48, D).real
        G, gate = sampled(pcs, DT_WF)
        A, ca, cb = coefficients((pcs[0][4], pcs[0][5]))
        z, se_ = surface_signal(arrays, meta, G, gate, DT_WF, A=A, a=ca, b=cb)
        tol = 3 * se_ + meta["fidelity"]["err_max"]
        rows.append(dict(read=name, pack=float(z.real), oracle=ex, se=float(se_), err_max=meta["fidelity"]["err_max"],
                         ok=bool(abs(z.real - ex) <= tol), z=float(abs(z.real - ex) / se_)))
    return rows


@pytest.mark.parametrize("circle", CIRCLES, ids=["-".join(c) for c in CIRCLES])
def test_signal_oracle(circle):
    rows = _oracle_rows(circle)
    assert all(x["ok"] for x in rows), rows


def test_signal_oracle_at_the_pool_D():
    rows = _oracle_rows(("g07", "middle"), D_POOL)
    assert all(x["ok"] for x in rows), rows


def test_signal_oracle_every_order():
    """The field reads with every order 1 .. N_b present (the sheath's own n = 2 plus 30 / sqrt(n) rad/s per order):
    each channel of the basis carries a share of the phase, and the pack meets the oracle within 3 SE + err_max."""
    rows = _oracle_rows(("g07", "middle"), field_of=every_order_field,
                        names=("PGSE_b6_y_field", "SE_TE20", "GRE_TE10", "GRE_TE40"))
    assert all(x["ok"] for x in rows), rows


def test_oracle_matches_the_matrix_method():
    """The oracle at A = B = 0 against dmipy-analytic's PeriodicPore.circle (an independent route)."""
    from dmipy_analytic.restricted.matrix_method import PeriodicPore
    r, dt = 1.0e-6, 1e-6
    e1 = oracle(r, pgse(G6, DS, DL), 40, D_ORACLE)
    n1, n0 = int(round(DS / dt)), int(round((DL - DS) / dt))
    g = np.zeros((2 * n1 + n0, 2)); g[:n1, 0] = G6; g[n1 + n0:, 0] = -G6
    e2 = complex(PeriodicPore.circle(2 * r, D_ORACLE, n_modes=40).signal(g, dt))
    assert abs(e1 - e2) < 2.5e-5


MANY_RADII = np.array([0.53e-6, 1.21e-6, 2.56e-6])
MANY_CENTRES = [[-2.0e-6, -1.5e-6, 0.0], [2.2e-6, -1.0e-6, 0.0], [0.0, 1.8e-6, 0.0]]


def test_many_instances_against_the_oracle():
    """One pool on three instances at once (``instance: "all"``): every walker on its own instance's circle about its
    centre; the signal under a per-instance field (each its own sheath-like n = 2 term plus an n = 1 and an n = 5 one)
    is the area-weighted sum of the three circles' oracles, within 3 SE + err_max."""
    from dmipy_sim.engine.surface_pool import walk_surface_pool
    from dmipy_sim.replay.surface_pack import surface_signal
    w = walk_surface_pool(multi_spec_of(MANY_RADII, MANY_CENTRES, D_ORACLE), 6000, T_ORACLE, K=K_ORACLE, seed=31,
                          raw_subset=200)
    which = w.stepping["instance"]
    p = w.raw_positions
    for i, (r, c) in enumerate(zip(MANY_RADII, MANY_CENTRES)):
        sel = which[:200] == i
        rho = np.hypot(p[sel, :, 0] - c[0], p[sel, :, 1] - c[1])
        assert np.abs(rho - r).max() <= 16 * np.finfo(np.float32).eps * 5e-6
    fields = [(-40.0 + 30 * i, ((1, 10.0, 0.3 * i), (2, 60.0 - 15 * i, 0.5 + i), (5, 8.0, 1.1 * i)))
              for i in range(3)]
    coef = [coefficients(f) for f in fields]
    A = np.array([c[0] for c in coef]); a = np.stack([c[1] for c in coef]); b = np.stack([c[2] for c in coef])
    rate = np.max([rates_of(f, floor=1.0) for f in fields], axis=0)
    arrays, meta = _pack(w, rate_max=rate)
    assert np.array_equal(arrays["surface_instance"], which)
    wts = MANY_RADII / MANY_RADII.sum()
    for TE, build in ((0.04, gre), (0.02, se), (0.01, gre)):
        ex = sum(wi * oracle(r, build(TE, f), 64, D_ORACLE).real for wi, r, f in zip(wts, MANY_RADII, fields))
        G, gate = sampled(build(TE, fields[0]), DT_WF)
        z, se_ = surface_signal(arrays, meta, G, gate, DT_WF, A=A, a=a, b=b)
        assert abs(z.real - ex) <= 3 * se_ + meta["fidelity"]["err_max"], (TE, z.real, ex, se_)


@pytest.mark.parametrize("circle", CIRCLES, ids=["-".join(c) for c in CIRCLES])
def test_path_basis(circle):
    r, w, arrays, meta = _oracle_walk(circle)
    res = check_basis(w, arrays, meta, own_AB(r, *SHEATHS[circle[0]]))
    assert res["ok"], {k: v for k, v in res.items() if k != "per_channel"}
    assert res["n_channels"] == 2 * N_B


def test_reading_refuses_an_order_beyond_the_basis_or_its_rate():
    from dmipy_sim.engine.surface_pool import walk_surface_pool
    from dmipy_sim.replay.surface_pack import surface_signal, field_coefficients, SurfaceBasisError
    w = walk_surface_pool(spec_of(1e-6), 256, 0.005, K=16, seed=2, order=4)
    assert w.field_coeffs.shape[-1] == 8 and w.work["basis"]["order"] == 4
    arrays, meta = _pack(w)
    G, gate = np.zeros((5000, 3)), np.ones(5000)
    with pytest.raises(SurfaceBasisError, match="surface_basis_order"):
        surface_signal(arrays, meta, G, gate, DT_WF, A=0.0, a=np.ones(5), b=np.zeros(5))
    with pytest.raises(SurfaceBasisError, match="surface_basis_order"):
        field_coefficients(4, 0.0, [(5, 1.0, 0.0)])
    z, _ = surface_signal(arrays, meta, G, gate, DT_WF, A=0.0, a=np.r_[np.ones(4), 0.0], b=np.zeros(5))
    assert np.isfinite(z)
    with pytest.raises(SurfaceBasisError, match="surface_basis_rate"):          # certified to 200 rad/s per order
        surface_signal(arrays, meta, G, gate, DT_WF, A=0.0, a=np.array([0, 150.0, 0, 0]), b=np.array([0, 150.0, 0, 0]))


def test_dither_is_recorded_and_rederived():
    from dmipy_sim.replay.bank import surface_path_dither
    r, w, arrays, meta = _oracle_walk(CIRCLES[0])
    d = meta["compression"]["channels"]["susc_field_basis"]["dither"]
    assert d["seed"] == 7 and d["first_walker"] == 0 and "step^2 / 12" in d["error"]
    full = surface_path_dither(7, 0, 100, 2 * N_B, 5)
    assert np.array_equal(full[40:60], surface_path_dither(7, 40, 20, 2 * N_B, 5))  # a walker range on its own
    assert -0.5 <= full.min() and full.max() < 0.5 and abs(full.mean()) < 0.05


def test_no_volume():
    w = _walk(1e-6, D_POOL, 64, 0.002, 8)
    assert w.work["volume_fraction"] == 0.0 and w.work["pool_rule"] == "surface"


# ------------------------------------------------------------------------------------------ the planted faults
def test_plant_wrong_instance_fails(monkeypatch):
    _plant_wrong_instance(monkeypatch)
    r = 0.7e-6
    w = _walk(r, D_POOL, 256, 0.005, 16, raw=256)
    arrays, _ = _pack(w)
    assert not check_on_surface(w, arrays, r)["ok"]


def test_plant_D_half_fails(monkeypatch):
    _plant_D_half(monkeypatch)
    r = 1.5e-6
    w = _walk(r, D_POOL, 4000, 0.02, 32, raw=4000, seed=5)
    assert not check_motion(w, r, D_POOL)["ok"]


def test_plant_leak_fails(monkeypatch):
    _plant_leak(monkeypatch)
    r = 0.7e-6
    w = _walk(r, D_POOL, 256, 0.005, 16, raw=256)
    arrays, _ = _pack(w)
    assert not check_on_surface(w, arrays, r)["ok"]


def test_plant_swap_orders_fails(monkeypatch):
    _plant_swap_orders(monkeypatch)
    r = 1.5e-6
    w = _walk(r, D_POOL, 4000, 0.004, 8, raw=4000, seed=5)
    res = check_motion(w, r, D_POOL)
    assert not res["ok"]
    assert {o["what"] for o in res["rows"] if o["z"] > res["threshold"]} <= {"basis_order_2", "basis_order_3"}


def _narrowed(n=4000, seed=0):
    """A narrowed set of walkers' modes ``(n, K, n_ch)`` (one window): every walker's value of channel 0 within a
    small fraction of a step of the same ``0.37`` step (one walker at the scale that sets the step, 126 steps), as a
    pool whose walkers have all averaged the same field would give: rounding to nearest sends them all the same way."""
    rng = np.random.default_rng(seed)
    c = np.zeros((n, 3, 2))
    c[:, :, 0] = 1e-3 * (0.37 + 0.01 * rng.standard_normal((n, 3)))
    c[0, :, 0] = 126.5e-3
    c[:, :, 1] = 1e-3 * 30 * rng.standard_normal((n, 3))           # a channel whose spread covers many steps
    return c


def test_plant_round_to_nearest_shows_the_coherent_offset(monkeypatch):
    """With no constant channel, the basis' channels of a real lamella spread over many steps and rounding them is not
    coherent (recorded, not asserted: ``check_basis`` of the undithered container on the circle). On a NARROWED set
    (every walker within a step of the same value) the dithered container carries no offset and the planted rounding
    to nearest carries the whole fraction of a step in every walker: the offset fails at z far above the threshold."""
    from dmipy_sim.replay.bank import quantise_surface_path, dequantise_surface_path
    c = _narrowed()

    def offset_z(arrays, meta):
        dec = dequantise_surface_path(arrays, meta)
        err = dec[1:, 0] - np.transpose(c, (0, 2, 1))[1:, 0]
        step = np.asarray(arrays["susc_path_scale"], np.float64)[0]
        return float((np.abs(err.mean(axis=0)) / (step / np.sqrt(12) / np.sqrt(err.shape[0]))).max())
    names = ["cos1phi", "sin1phi"]
    good = offset_z(*quantise_surface_path(c, names, T=0.04, bits=8, dither_seed=3))
    _plant_round_to_nearest(monkeypatch)
    bad = offset_z(*quantise_surface_path(c, names, T=0.04, bits=8, dither_seed=3))
    assert good <= z_family(3) and bad >= 5.0 * z_family(3), (good, bad)


@pytest.fixture
def surface_spec_type():
    from dataclasses import fields
    from dmipy_replay.spec.substrate import PoolSpec, SubstrateSpec

    if "on_surface" not in {field.name for field in fields(PoolSpec)}:
        pytest.skip("surface spec integration requires a reader with PoolSpec.on_surface")
    return SubstrateSpec


def _surface_envelope(T, K, G_max=0.15):
    from dmipy_replay.replay.envelope import Envelope

    return Envelope(name="surface-test", band_hz=K / (2 * T), G_max=G_max, B0_list=(),
                    chi_max=None, rho2_max=None, max_refocusing_pulses=None)


def test_surface_walk_entry_and_shards(surface_spec_type):
    from dmipy_sim import walk
    from dmipy_sim.coefficient_walk import join_walks
    from dmipy_sim.engine.surface_pool import walk_surface_pool
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.surface_pack import surface_pack
    from dmipy_sim.spec.walk import walk_cost

    data = multi_spec_of([1e-6, 2e-6], [[-3e-6, 0, 0], [3e-6, 0, 0]], D_ORACLE, half=12e-6)
    spec = surface_spec_type.from_dict(data)
    T, K = 0.004, 8
    envelope = _surface_envelope(T, K)
    options = dict(envelope=envelope, seed=19)
    whole = walk(spec, 77, T, **options, raw_subset=4)
    direct = walk_surface_pool(spec, 77, T, K=K, seed=19, raw_subset=4)
    joined = join_walks([walk(spec, 31, T, **options, raw_subset=4),
                         walk(spec, 46, T, **options, first_walker=31)])
    for key in ("position_coeffs", "field_coeffs", "qv_positions", "qv_field", "qv_field_increments",
                "raw_positions", "raw_field"):
        np.testing.assert_array_equal(getattr(whole, key), getattr(direct, key))
        np.testing.assert_array_equal(getattr(whole, key), getattr(joined, key))
    for key in whole.stepping:
        np.testing.assert_array_equal(whole.stepping[key], joined.stepping[key])
    assert joined.block == whole.block and joined.work == whole.work
    assert whole.spec is spec and whole.envelope is envelope
    with pytest.raises(ValueError, match="surface_pack_format"):
        build_replay_pack(whole, id="cylinder-surface", license="CC0", citation=[])
    short_basis = walk(spec, 2, T, **options, surface_basis_order=3)
    assert short_basis.spec.to_dict() == whole.spec.to_dict()
    assert short_basis.field_coeffs.shape[-1] == 6 and whole.field_coeffs.shape[-1] == 32
    settings = dict(envelope=envelope, rate_max=0.0, err_share=2.0, dither_seed=2)
    a, header = surface_pack(whole, **settings)
    b, joined_header = surface_pack(joined, **settings)
    assert header == joined_header
    assert header["compression"]["channels"]["susc_field_basis"]["order"] == N_B
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
    cost = walk_cost(spec, 77, T, **options)
    assert cost.wall_hits == whole.work["n_hits"] == 0
    assert cost.walker_steps == whole.work["walker_steps"] == 77 * whole.block["n_blocks"] * whole.sub_steps
    assert cost.scheduled_walker_steps == 96 * whole.block["n_blocks"] * whole.sub_steps
    assert cost.dt_sim == whole.dt_sim and cost.binding_rule == "path_basis"
    aligned = walk_cost(spec, 26, T, block_h=0.001, sub_steps=4, **options)
    assert aligned.dt_sim == 0.00025 and aligned.walker_steps == 26 * 4 * 4


def test_surface_walk_keeps_instance_centre(surface_spec_type):
    from dmipy_sim import walk

    r, T, K = 5e-6, 0.004, 8
    spec = surface_spec_type.from_dict(spec_of(r, D_ORACLE, other_radius=1e-6, half=25e-6))
    result = walk(spec, 6, T, envelope=_surface_envelope(T, K), raw_subset=6)
    phi = result.stepping["raw_arc"] / r
    xy = CENTRE + r * np.stack([np.cos(phi), np.sin(phi)], axis=-1)
    np.testing.assert_allclose(result.raw_positions[..., :2], xy, rtol=0, atol=8 * np.finfo(np.float32).eps * r)


def test_surface_walk_records_angular_basis(surface_spec_type):
    from dmipy_sim import walk

    r, T, K = 5e-6, 0.004, 8
    spec = surface_spec_type.from_dict(spec_of(r, D_ORACLE, other_radius=1e-6, half=25e-6))
    result = walk(spec, 6, T, envelope=_surface_envelope(T, K), raw_subset=6)
    phi = result.stepping["raw_arc"][:, 0] / r
    np.testing.assert_allclose(result.raw_field[:, 0, :2], np.stack([np.cos(phi), np.sin(phi)], axis=-1),
                               rtol=0, atol=4 * np.finfo(np.float32).eps)


def test_surface_walk_refuses_unknown_pool(surface_spec_type):
    from dataclasses import replace
    from dmipy_replay.spec.substrate import SpecError
    from dmipy_sim import walk

    spec = surface_spec_type.from_dict(spec_of(5e-6, D_ORACLE, other_radius=1e-6, half=25e-6))
    invalid = replace(spec, seeding=replace(spec.seeding, pools=[9]))
    with pytest.raises(SpecError, match=r"seeding.pools.*9"):
        walk(invalid, 4, 0.004, envelope=_surface_envelope(0.004, 8), diffusivity=D_ORACLE)


def _surface_spec_with_volume_pools():
    data = spec_of(1e-6)
    data["pools"].append(dict(id=2, name="intra", D=D_ORACLE, water_fraction=1.0))
    data["walls"][0].update(inside_pool=2, outside_pool=0)
    return data


def test_surface_walk_refuses_incompatible_specs(surface_spec_type):
    from dmipy_replay.spec.substrate import SpecError
    from dmipy_sim import walk
    from dmipy_sim.spec.build import geometry_from_spec

    env = _surface_envelope(0.004, 8)
    cases = {
        "surface_pool_seeding": lambda d: d["seeding"].update(pools=[0, 1]),
        "surface_pool_kind": lambda d: d["walls"][0]["surface"].update(kind="sphere"),
    }
    for refusal, change in cases.items():
        bad = _surface_spec_with_volume_pools()
        change(bad)
        with pytest.raises(SpecError, match=refusal):
            walk(surface_spec_type.from_dict(bad), 4, 0.004, envelope=env)
    with pytest.raises(SpecError, match="surface_pool_geometry"):
        geometry_from_spec(surface_spec_type.from_dict(_surface_spec_with_volume_pools()))


@pytest.mark.parametrize("feature, refusal, capability", [
    ("permeability", "surface_pool_permeability", "stays on its cylinder"),
    ("relaxivity", "surface_pool_relaxivity", "records diffusion without wall relaxation"),
    ("susceptibility", "surface_pool_field", "field coefficients supplied at replay"),
    ("magnetisation_transfer", "surface_pool_mt", "follows diffusion without binding"),
    ("end_caps", "surface_pool_kind", "follows an infinite cylinder"),
])
def test_surface_physics_is_refused_by_plan_and_walk(feature, refusal, capability, monkeypatch):
    from dmipy_replay.spec.substrate import SpecError, SubstrateSpec
    from dmipy_sim import walk
    from dmipy_sim.engine import surface_pool
    from dmipy_sim.spec.walk import walk_cost

    data = _surface_spec_with_volume_pools()
    wall = data["walls"][0]
    if feature == "permeability":
        wall["permeability"]["in_to_out"] = 1e-6
    elif feature == "relaxivity":
        wall["surface_relaxivity"] = dict(inside=1e-6, outside=0.0)
    elif feature == "susceptibility":
        data["pools"][1]["susceptibility"] = dict(chi_iso=1e-6)
        data["validity"]["tiers"].append("field")
    elif feature == "magnetisation_transfer":
        wall["mt_reactivity"] = dict(inside=1e-6, outside=0.0)
        wall["mt_dwell"] = dict(inside=0.01, outside=0.0)
    elif feature == "end_caps":
        wall["surface"]["length"] = 8e-6

    def unexpected_starts(*args, **kwargs):
        pytest.fail("surface starts were drawn before the spec was refused")

    monkeypatch.setattr(surface_pool, "surface_starts", unexpected_starts)
    spec = SubstrateSpec.from_dict(data)
    T, K = 0.001, 2
    env = _surface_envelope(T, K)
    for operation in (walk_cost, walk, surface_pool.walk_surface_pool):
        with pytest.raises(SpecError, match=rf"^{refusal}: .*{capability}"):
            operation(spec, 4, T, envelope=env, K=K)
    with pytest.raises(SpecError, match=rf"^{refusal}:"):
        surface_pool.walk_surface_pool(data, 4, T, K=K)


def _assert_same_surface_walk(before, after):
    for name in ("position_coeffs", "field_coeffs", "qv_positions", "qv_field", "qv_field_increments",
                 "raw_positions", "raw_field"):
        np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
    for name in before.stepping:
        np.testing.assert_array_equal(before.stepping[name], after.stepping[name])


def test_surface_axial_periodicity_keeps_unwrapped_paths():
    from dmipy_replay.spec.substrate import SubstrateSpec
    from dmipy_sim import walk
    from dmipy_sim.spec.walk import walk_cost

    data = spec_of(1e-6)
    data["domain"]["box_min"][2] = -1e-8
    data["domain"]["box_max"][2] = 1e-8
    open_spec = SubstrateSpec.from_dict(data)
    data["domain"]["boundary"] = ["periodic"] * 3
    periodic_spec = SubstrateSpec.from_dict(data)
    T, K = 0.001, 2
    env = _surface_envelope(T, K)
    before = walk(open_spec, 4, T, envelope=env, raw_subset=4, seed=7)
    after = walk(periodic_spec, 4, T, envelope=env, raw_subset=4, seed=7)
    _assert_same_surface_walk(before, after)
    assert np.any(np.abs(after.stepping["raw_axial"]) > 1e-8)
    cost = walk_cost(periodic_spec, 4, T, envelope=env)
    assert any("Axial periodic" in note and "unwrapped" in note for note in cost.notes)
    assert after.work["surface_notes"] == list(cost.notes)


def test_surface_walk_keeps_other_pool_and_wall_physics_out_of_scope():
    from dmipy_replay.spec.substrate import SubstrateSpec
    from dmipy_sim import walk
    from dmipy_sim.spec.walk import walk_cost

    data = _surface_spec_with_volume_pools()
    before_spec = SubstrateSpec.from_dict(data)
    data["pools"][2]["susceptibility"] = dict(chi_iso=1e-6)
    data["validity"]["tiers"] = ["gradient", "field"]
    data["walls"].append(dict(name="volume-wall", surface=dict(kind="sphere", radius=0.5e-6),
                              inside_pool=2, outside_pool=0, permeability=dict(in_to_out=1e-6, out_to_in=0.0),
                              surface_relaxivity=dict(inside=1e-6, outside=0.0),
                              mt_reactivity=dict(inside=1e-6, outside=0.0), mt_dwell=dict(inside=0.01, outside=0.0)))
    data["domain"]["surface_relaxivity"] = 1e-6
    after_spec = SubstrateSpec.from_dict(data)
    T, K = 0.001, 2
    env = _surface_envelope(T, K)
    before = walk(before_spec, 4, T, envelope=env, raw_subset=4)
    after = walk(after_spec, 4, T, envelope=env, raw_subset=4)
    _assert_same_surface_walk(before, after)
    cost = walk_cost(after_spec, 4, T, envelope=env)
    assert any("other walls" in note and "volume-wall" in note for note in cost.notes)
    assert any("Susceptibility on other pools" in note and "intra" in note for note in cost.notes)
    assert any("Domain surface relaxivity" in note and "local time" in note for note in cost.notes)
    assert after.work["surface_notes"] == list(cost.notes)


def test_surface_payload_from_file_against_circle(tmp_path, surface_spec_type):
    from dmipy_analytic.restricted.matrix_method import PeriodicPore
    from dmipy_replay.replay.container import read_safetensors, loads_header
    from dmipy_replay.replay.surface_read import SurfaceRung, surface_signal
    from dmipy_sim import walk
    from dmipy_sim.replay.container import write_rpk
    from dmipy_sim.replay.surface_pack import surface_pack

    r, T, K, G_amp = 5e-6, 0.024, 48, 0.15
    delta, separation, dt = 0.004, 0.016, 0.0001
    spec = surface_spec_type.from_dict(spec_of(r, D_ORACLE, other_radius=1e-6, half=25e-6))
    env = _surface_envelope(T, K, G_amp)
    result = walk(spec, 2048, T, envelope=env, block_h=dt, seed=137, surface_basis_order=3)
    field = (0.0, ((1, 21.0, 0.2), (3, 35.0, 0.4)))
    A, a, b = coefficients(field, order=3)
    arrays, meta = surface_pack(result, envelope=env, rate_max=np.hypot(a, b), err_share=0.02,
                                dither_seed=7, basis_bits=16)
    path = tmp_path / "surface-payload.rpk"
    write_rpk(path, arrays, meta)
    stored, header = read_safetensors(path)
    rung = SurfaceRung(stored, loads_header(header["rpk"]), str(path))
    assert rung.order == 3 and rung.radius == r

    G, gate = sampled(pgse(G_amp, delta, separation), dt)
    axial_b = (float(_GAMMA) * G_amp * delta) ** 2 * (separation - delta / 3)
    axial = np.exp(-D_ORACLE * axial_b)
    axial_G = G[:, [1, 2, 0]]
    cross = complex(PeriodicPore.circle(2 * r, D_ORACLE, n_modes=40).signal(G[:, :2], dt))
    oblique = (G + axial_G) / np.sqrt(2.0)
    # The matrix exponential in the Fourier eigenbasis includes joint gradient/field phase on the circle.
    pieces = pgse(G_amp / np.sqrt(2.0), delta, separation, field)
    expected = oracle(r, pieces, 40, D_ORACLE).conjugate() * np.sqrt(axial)
    assert abs(expected - oracle(r, pieces, 32, D_ORACLE).conjugate() * np.sqrt(axial)) < 1e-10
    zero = np.zeros_like(a)
    for grad, ca, cb, exact in ((G, zero, zero, cross), (axial_G, zero, zero, axial), (oblique, a, b, expected)):
        signal = surface_signal(rung, grad, gate, dt, s=1.0, D=D_ORACLE, A=A, a=ca, b=cb)
        assert abs(signal.value - exact) <= z_family(6) * signal.se + signal.err_max, (signal, exact)


# ------------------------------------------------------------------ surface water without a field: an ordinary pack
RADII3, CENTRES3 = [.53e-6, 1.37e-6, 2.61e-6], [(-2.5e-6, 0, 0), (2.5e-6, 0, 0), (0, 3e-6, 0)]
DE, DL, T_FILE, K_FILE = .00614, .01097, .04, 64
B_FILE = [1.7e9, 4.3e9]
DIRECTIONS = {"along": (0, 0, 1), "across": (1, 0, 0), "oblique": (.61, .35, .71)}


def _file_walk(spec_dict, n, *, counts=None, seed=11, **kw):
    from dmipy_sim import walk
    from dmipy_replay.spec.substrate import SubstrateSpec
    return walk(SubstrateSpec.from_dict(spec_dict), n, T_FILE, envelope=_surface_envelope(T_FILE, K_FILE, G_max=0.5), seed=seed,
                surface_basis_order=0, walkers_per_instance=counts, **kw)


def _read_back(tmp_path, w, name="surface.rpk"):
    """The walk's pack written by the ordinary writer and opened as any user opens it."""
    from dmipy_replay import read_rpk
    from dmipy_sim.replay.bank import build_replay_pack
    build_replay_pack(w, id="test/" + name, license="CC0", citation=[], out_path=str(tmp_path / name))
    return read_rpk(str(tmp_path / name))


def _exact_circle(R, D, u, b):
    u = np.asarray(u, float) / np.linalg.norm(u)
    g = np.sqrt(b / (GAMMA ** 2 * DE ** 2 * (DL - DE / 3)))
    return abs(oracle(R, pgse(g * np.hypot(u[0], u[1]), DE, DL), 24, D)) * np.exp(-b * u[2] ** 2 * D)


def _read_signals(f, u):
    from dmipy_replay.sequences import pgse as scanner_pgse
    u = np.asarray(u, float) / np.linalg.norm(u)
    return f.replay(scanner_pgse([u, u], DE, DL, bvalues=B_FILE, slew_rate=np.inf, n_t=4001))


def _stated_error(f, z=4.0):
    fid = f.meta["fidelity"]
    return fid["err_max"] + z * fid["floor_max"]


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_surface_file_cylinder_against_the_circle(tmp_path, direction):
    r = 5e-6
    f = _read_back(tmp_path, _file_walk(spec_of(r, D_ORACLE, other_radius=1e-6, half=25e-6), 6000))
    assert f.meta["compression"]["channels"] == {"susc_field_basis": {"declared": "absent"}}
    assert not any(k.startswith("susc_path") for k in f.arrays)
    got = _read_signals(f, DIRECTIONS[direction])
    exact = [_exact_circle(r, D_ORACLE, DIRECTIONS[direction], b) for b in B_FILE]
    assert np.abs(got - exact).max() <= _stated_error(f), (got, exact)


@pytest.mark.parametrize("counts", ([3000, 3000, 3000], [4500, 2500, 1000]))
def test_surface_file_three_circles_is_the_area_mean(tmp_path, counts):
    D = D_ORACLE
    f = _read_back(tmp_path, _file_walk(multi_spec_of(RADII3, CENTRES3, D, half=6e-6), sum(counts), counts=counts))
    assert f.arrays["surface_instance"].tolist() == sum(([i] * n for i, n in enumerate(counts)), [])
    u = DIRECTIONS["across"]          # the circles differ most across the axis: the weights are what the read depends on
    exact = [sum(R * _exact_circle(R, D, u, b) for R in RADII3) / sum(RADII3) for b in B_FILE]
    assert np.abs(_read_signals(f, u) - exact).max() <= _stated_error(f, z=3.0)


def test_surface_file_voxel_floor_is_the_weighted_floor(tmp_path):
    from dmipy_sim.replay import bank
    from dmipy_sim.replay.bank import stated_envelope
    voxel_floor_coded = getattr(bank.voxel_floor_coded, "__wrapped__", bank.voxel_floor_coded)   # the real one, even under a plant
    f = _read_back(tmp_path, _file_walk(multi_spec_of(RADII3, CENTRES3, D_ORACLE, half=6e-6), 1500, counts=[900, 400, 200]))
    w = np.asarray(f.arrays["spin_weights"], np.float64)
    assert abs(w.mean() - 1) < 1e-6 and w[0] / w[-1] < 1      # the walkers of the smallest circle weigh least here
    pv = f.meta["fidelity"]["per_voxel"]
    cert = np.asarray(f.arrays["voxel_certificate"], np.float64)[..., 1]
    from dmipy_replay.phantom.grid import Grid
    ijk, pools, n, floor, _ = voxel_floor_coded(f.arrays, float(f.dt), int(f.n_t), Grid.from_meta(pv["grid"]), None,
                                                stated_envelope(f), w=w, cell_wide=True)
    np.testing.assert_allclose(cert.ravel(), floor.ravel(), rtol=1e-5)


def test_surface_file_shards_join_to_the_one_walk(tmp_path):
    from dmipy_sim.coefficient_walk import join_walks
    data, counts = multi_spec_of(RADII3, CENTRES3, D_ORACLE, half=6e-6), [40, 30, 20]
    whole = _file_walk(data, 90, counts=counts)
    parts = [_file_walk(data, 35, counts=counts), _file_walk(data, 55, counts=counts, first_walker=35)]
    a = _read_back(tmp_path, whole, "whole.rpk")
    b = _read_back(tmp_path, join_walks(parts), "joined.rpk")
    assert a.arrays.keys() == b.arrays.keys()
    for name in a.arrays:
        np.testing.assert_array_equal(a.arrays[name], b.arrays[name], err_msg=name)


def test_surface_file_refuses_a_field_and_a_wall_relaxivity(tmp_path):
    from dmipy_replay.spec.tissue import Tissue
    f = _read_back(tmp_path, _file_walk(spec_of(2e-6, D_ORACLE, half=10e-6), 300))
    from dmipy_replay.sequences import pgse as scanner_pgse
    seq = scanner_pgse([[1, 0, 0]], DE, DL, bvalues=[1e9], slew_rate=np.inf, n_t=401)
    with pytest.raises(Exception, match="(?i)susceptib|field"):
        f.replay(seq, tissue=Tissue(chi_iso=-1e-7, chi_aniso=-1e-7), scanner=3.0)
    with pytest.raises(Exception, match="(?i)rho2|relaxivity|surface"):
        f.replay(seq, tissue=Tissue(rho2=1e-6))


def test_surface_pack_with_a_field_is_still_refused():
    from dmipy_sim import walk
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_replay.spec.substrate import SubstrateSpec
    w = walk(SubstrateSpec.from_dict(spec_of(2e-6, D_ORACLE, half=10e-6)), 4, .004, envelope=_surface_envelope(.004, 8))
    with pytest.raises(ValueError, match="surface_pack_format"):
        build_replay_pack(w, id="x", license="CC0", citation=[])


def test_surface_counts_refused_by_name():
    for bad in ([10, 10], [10, 0, 5], [10.0, 10, 10]):
        with pytest.raises(ValueError, match="surface_pool_counts"):
            _file_walk(multi_spec_of(RADII3, CENTRES3, D_ORACLE, half=6e-6), 12, counts=bad)
    with pytest.raises(ValueError, match="surface_pool_counts"):          # more walkers than the counts hold
        _file_walk(multi_spec_of(RADII3, CENTRES3, D_ORACLE, half=6e-6), 16, counts=[5, 5, 5])


def _plant_fails(monkeypatch, plant, test, *args):
    plant(monkeypatch)
    with pytest.raises(AssertionError):
        test(*args)


def test_plant_weights_left_out_fails(monkeypatch, tmp_path):
    _plant_fails(monkeypatch, _plant_weights_left_out, test_surface_file_three_circles_is_the_area_mean, tmp_path,
                 [3000, 3000, 3000])


def test_plant_weights_inverse_counts_fails(monkeypatch, tmp_path):
    _plant_fails(monkeypatch, _plant_weights_inverse_counts, test_surface_file_three_circles_is_the_area_mean, tmp_path,
                 [3000, 3000, 3000])


def test_plant_radius_exchanged_fails(monkeypatch, tmp_path):
    _plant_fails(monkeypatch, _plant_radius_exchanged, test_surface_file_three_circles_is_the_area_mean, tmp_path,
                 [3000, 3000, 3000])


def test_plant_voxel_floor_unweighted_fails(monkeypatch, tmp_path):
    _plant_fails(monkeypatch, _plant_voxel_floor_unweighted, test_surface_file_voxel_floor_is_the_weighted_floor, tmp_path)
