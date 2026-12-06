"""A pool confined to a wall's surface (a straight cylinder): the declaration, the exact surface walk, its dithered
path basis {1, cos 2 phi, sin 2 phi} and its pack, against closed forms and the Bloch-Torrey equation on the circle.

1. On the surface: every stored position is at the instance's radius to float32, its angle is s / r.
2. Uniform start: Kolmogorov-Smirnov on the start angle and the axial start.
3. Motion: the msd in s and in z is 2 D t; <cos 2 dphi> = exp(-4 D t / r^2), <cos dphi> = exp(-D t / r^2), at 5 times.
4. The signal oracle: the Bloch-Torrey equation on the circle with the field A + B cos 2 (phi - phi_H) in the Fourier
   basis (one matrix exponential per piece; the oracle below), the decoded pack within 3 SE plus its certified
   err_max, at 3 of the 9 radii of the reference ladder (the inner lamella of the small sheath, the middle of the
   g = 0.7 sheath, the outer of the large one) x the 5 reads (PGSE b = 6 ms/um^2 along x without and along y with the
   field, SE 20 ms, GRE 10 and 40 ms) at the oracle's D = 0.8 um^2/ms, and the middle lamella's 5 at D = 2 um^2/ms.
5. The path basis: the decoded modes equal the walk's within the dither's stated error (half a step, subtractive),
   and their mean over walkers carries no coherent offset, per mode and in a gradient echo's phase, per circle.
6. Planted faults that must fail: the radius from the wrong instance, D halved, a walker leaking off the surface (a
   build that reflects it into the volume), the basis rounded to nearest without dither (the coherent offset).
   Each is a monkeypatch of this module's tests only (``SURFACE_POOL_PLANT=<name>`` applies one to every test here,
   which is how the failing runs are recorded); the engine carries none.
"""
import os

import numpy as np
import pytest
from scipy import stats
from scipy.linalg import expm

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


PLANTS = {"wrong_instance": _plant_wrong_instance, "D_half": _plant_D_half, "leak": _plant_leak,
          "round_to_nearest": _plant_round_to_nearest}


@pytest.fixture(autouse=True)
def _env_plant(monkeypatch):
    """``SURFACE_POOL_PLANT=<name>`` plants one fault for every test of this module (the record of a failing run)."""
    name = os.environ.get("SURFACE_POOL_PLANT")
    if name:
        PLANTS[name](monkeypatch)
    yield


# ------------------------------------------------------------------------------------------------------ the oracle
def own_AB(r, a, b, phiH=0.0):
    """A, B (rad/s) of the sheath's own field on the lamella of radius r: w(phi) = A + B cos 2(phi - phi_H)."""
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
    return float(A), float(Bc), float(ph)


def oracle(r, pieces, M, D):
    """pieces: list of (duration, Gx, Gy, s, A, B, phiH). Returns the echo (complex), uniform start: the Bloch-Torrey
    equation on the circle in the Fourier basis e^{ik phi}, |k| <= M, dc/dt = -(D k^2/r^2) c - i s(t) [gamma G(t).(r
    cos phi, r sin phi) + A + B cos 2(phi - phi_H)] c, one matrix exponential per piece."""
    k = np.arange(-M, M + 1); n = k.size; c = np.zeros(n, complex); c[M] = 1.0

    def shift(m, coef):      # matrix of multiplication by coef * e^{i m phi}: [k + m, k] = coef
        S = np.zeros((n, n), complex)
        for j in range(n):
            if 0 <= j + m < n: S[j + m, j] = coef
        return S
    cache = {}
    for (tau, gx, gy, s, A, B, ph) in pieces:
        key = (tau, gx, gy, s, A, B, ph)
        if key not in cache:
            g = GAMMA * r * (gx - 1j * gy)
            W = s * (shift(1, g / 2) + shift(-1, np.conj(g) / 2) + A * np.eye(n)
                     + shift(2, B * np.exp(-2j * ph) / 2) + shift(-2, B * np.exp(2j * ph) / 2))
            L = -np.diag(D * k ** 2 / r ** 2) - 1j * W
            cache[key] = expm(L * tau)
        c = cache[key] @ c
    return complex(c[M])


def pgse(G, d, Dl, field=(0.0, 0.0, 0.0), axis=(1.0, 0.0)):
    A, B, ph = field
    return [(d, G * axis[0], G * axis[1], 1, A, B, ph), (Dl - d, 0, 0, 1, A, B, ph), (d, G * axis[0], G * axis[1], -1, A, B, ph)]


def se(TE, field):
    A, B, ph = field; return [(TE / 2, 0, 0, 1, A, B, ph), (TE / 2, 0, 0, -1, A, B, ph)]


def gre(TE, field):
    A, B, ph = field; return [(TE, 0, 0, 1, A, B, ph)]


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
            "seeding": {"pools": [1], "rule": "uniform_by_area", "weights": "water_fraction"}}


CENTRE = np.array([0.25e-6, -0.15e-6])


def _walk(r, D, n, T, K, *, seed=1029, raw=0, sub_steps=8):
    from dmipy_sim.engine.surface_pool import walk_surface_pool
    return walk_surface_pool(spec_of(r, D), n, T, K=K, sub_steps=sub_steps, seed=seed, raw_subset=raw)


def _pack(w, rate_max=200.0, bits=8, dither_seed=7):
    from dmipy_replay.replay.envelope import Envelope
    from dmipy_sim.replay.surface_pack import surface_pack
    env = Envelope(name="surface-pool-test", band_hz=w.K / (2 * w.T), G_max=float(G6), B0_list=(), chi_max=None,
                   rho2_max=None, max_refocusing_pulses=None)
    return surface_pack(w, envelope=env, rate_max=rate_max, dither_seed=dither_seed, basis_bits=bits)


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
    ends; each a z-score against the walkers' standard error, held to 4 (20 comparisons)."""
    s, z = w.stepping["raw_arc"], w.stepping["raw_axial"]       # unwrapped (a block's angle step reaches ~2 rad)
    ang = s / r                                                  # the stored angle is s / r: test_on_surface
    nb = s.shape[1] - 1
    out = []
    for j in np.linspace(nb / 5, nb, 5).round().astype(int):
        t = j * w.h
        ds2, dz2 = (s[:, j] - s[:, 0]) ** 2, (z[:, j] - z[:, 0]) ** 2
        dphi = ang[:, j] - ang[:, 0]
        for name, x, want in (("msd_s", ds2, 2 * D * t), ("msd_z", dz2, 2 * D * t),
                              ("cos2dphi", np.cos(2 * dphi), np.exp(-4 * D * t / r ** 2)),
                              ("cosdphi", np.cos(dphi), np.exp(-D * t / r ** 2))):
            zs = abs(x.mean() - want) / (x.std() / np.sqrt(x.size) + 1e-300)
            out.append(dict(t=t, what=name, got=float(x.mean()), want=float(want), z=float(zs)))
    return dict(ok=all(o["z"] <= 4.0 for o in out), rows=out, max_z=max(o["z"] for o in out))


def check_basis(w, arrays, meta, coefs):
    """The decoded path basis against the walk's own modes: within half a step per value (the subtractive dither's
    stated bound); the mean over walkers of the error per channel and mode a z-score against the stated error
    (``step / sqrt(12) / sqrt(n)``), held to 4.5 over the 3 (K_c3) modes; and the circle's own coherent offset: the
    phase error of a gradient echo over the window under the circle's ``coefs = (A, B, phi_H)``, its mean over
    walkers a z-score against its spread, held to 4."""
    from dmipy_sim.replay.bank import dequantise_surface_path
    pm = meta["compression"]["channels"]["susc_field_basis"]
    dec = dequantise_surface_path(arrays, pm)                                                 # (n, 3, Kc)
    raw = np.transpose(np.asarray(w.field_coeffs, np.float64)[:, 0], (0, 2, 1))
    step = np.asarray(arrays["susc_path_scale"], np.float64)
    err = dec - raw
    within = float((np.abs(err) / step[None]).max())
    live = step > 1e-30
    z = np.abs(err.mean(axis=0)) / (step / np.sqrt(12.0) / np.sqrt(err.shape[0]))
    zmax = float(z[live].max())
    worst = np.unravel_index(np.argmax(np.where(live, z, 0)), z.shape)
    from dmipy_replay.replay import compression as _r
    A, B, ph = coefs
    n_t = int(round(w.T / DT_WF))
    g = _r.cosine_projection(np.ones((1, n_t, 1)), DT_WF, w.T, err.shape[2])[0, :, 0]
    dphi = np.einsum("wck,c,k->w", err, np.array([A, B * np.cos(2 * ph), B * np.sin(2 * ph)]), g)
    phase_z = float(abs(dphi.mean()) / (dphi.std() / np.sqrt(dphi.size) + 1e-300))
    return dict(ok=bool(within <= 0.5 + 1e-6 and zmax <= 4.5 and phase_z <= 4.0), within_steps=within, offset_z=zmax,
                worst=(["one", "cos2phi", "sin2phi"][worst[0]], int(worst[1])),
                channel_z=[float(z[c][live[c]].max()) for c in range(3)],
                gre_phase_offset_rad=float(dphi.mean()), gre_phase_z=phase_z)


# --------------------------------------------------------------------------------------------- shared walks (lazy)
_CACHE = {}


def _oracle_walk(circle, D=D_ORACLE):
    """The walk and the pack of one circle of the oracle test, built on first use and kept for the module."""
    key = (circle, D, os.environ.get("SURFACE_POOL_PLANT"))
    if key not in _CACHE:
        r = lamella_radius(*circle)
        w = _walk(r, D, N_ORACLE, T_ORACLE, K_ORACLE)
        _CACHE[key] = (r, w) + _pack(w)
    return _CACHE[key]


# --------------------------------------------------------------------------------------------------------- tests
def test_declaration_refuses_by_name():
    from dmipy_sim.spec.surface_pool import surface_pool_of, SurfacePoolError
    from dmipy_replay.spec.substrate import SubstrateSpec
    sp = surface_pool_of(spec_of(1e-6))
    assert sp.radius == 1e-6 and sp.instance == 1 and np.allclose(sp.center[:2], CENTRE) and sp.D == D_POOL
    assert sp.z_min == -5e-6 and sp.z_max == 5e-6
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
    with pytest.raises(SurfacePoolError, match="surface_pool_declaration"):
        surface_pool_of(SubstrateSpec.from_dict({k: v for k, v in _volume_spec().items()}))


def _volume_spec():
    from dmipy_sim import Cylinder
    return Cylinder(radius=1e-6, orientation=(0, 0, 1)).spec.to_dict()


def test_on_surface():
    r = 0.7e-6
    w = _walk(r, D_POOL, 512, 0.01, 32, raw=512)
    arrays, _ = _pack(w)
    res = check_on_surface(w, arrays, r)
    assert res["ok"], res


def test_uniform_start():
    from dmipy_sim.engine.surface_pool import surface_starts
    from dmipy_sim.spec.surface_pool import surface_pool_of
    sp = surface_pool_of(spec_of(1e-6))
    s0, z0, _ = surface_starts(sp, 20000, seed=3)
    p_phi = stats.kstest(np.asarray(s0, np.float64) / sp.radius / (2 * np.pi), "uniform").pvalue
    p_z = stats.kstest((np.asarray(z0, np.float64) - sp.z_min) / (sp.z_max - sp.z_min), "uniform").pvalue
    assert p_phi > 1e-3 and p_z > 1e-3, (p_phi, p_z)
    w = _walk(1e-6, D_POOL, 2000, 0.002, 8, raw=2000)                 # the walk's own starts, from its positions
    ang = np.arctan2(w.raw_positions[:, 0, 1] - CENTRE[1], w.raw_positions[:, 0, 0] - CENTRE[0]) % (2 * np.pi)
    assert stats.kstest(ang / (2 * np.pi), "uniform").pvalue > 1e-3
    assert stats.kstest((w.raw_positions[:, 0, 2] + 5e-6) / 1e-5, "uniform").pvalue > 1e-3


@pytest.mark.parametrize("r", [0.5e-6, 1.5e-6])
def test_motion(r):
    w = _walk(r, D_POOL, 4000, 0.02, 32, raw=4000, seed=5)
    res = check_motion(w, r, D_POOL)
    assert res["ok"], res


def _oracle_rows(circle, D=D_ORACLE):
    from dmipy_sim.replay.surface_pack import surface_signal
    r, w, arrays, meta = _oracle_walk(circle, D)
    a, b = SHEATHS[circle[0]]
    rows = []
    for name, pcs in reads_of(own_AB(r, a, b)).items():
        ex = oracle(r, pcs, 48, D).real
        G, gate = sampled(pcs, DT_WF)
        z, se_ = surface_signal(arrays, meta, G, gate, DT_WF, A=pcs[0][4], B=pcs[0][5], phi_H=pcs[0][6])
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


def test_oracle_matches_the_matrix_method():
    """The oracle at A = B = 0 against dmipy-analytic's PeriodicPore.circle (an independent route)."""
    from dmipy_analytic.restricted.matrix_method import PeriodicPore
    r, dt = 1.0e-6, 1e-6
    e1 = oracle(r, pgse(G6, DS, DL), 40, D_ORACLE)
    n1, n0 = int(round(DS / dt)), int(round((DL - DS) / dt))
    g = np.zeros((2 * n1 + n0, 2)); g[:n1, 0] = G6; g[n1 + n0:, 0] = -G6
    e2 = complex(PeriodicPore.circle(2 * r, D_ORACLE, n_modes=40).signal(g, dt))
    assert abs(e1 - e2) < 2.5e-5


@pytest.mark.parametrize("circle", CIRCLES, ids=["-".join(c) for c in CIRCLES])
def test_path_basis(circle):
    r, w, arrays, meta = _oracle_walk(circle)
    res = check_basis(w, arrays, meta, own_AB(r, *SHEATHS[circle[0]]))
    assert res["ok"], res


def test_dither_is_recorded_and_rederived():
    from dmipy_sim.replay.bank import surface_path_dither
    r, w, arrays, meta = _oracle_walk(CIRCLES[0])
    d = meta["compression"]["channels"]["susc_field_basis"]["dither"]
    assert d["seed"] == 7 and d["first_walker"] == 0 and "step^2 / 12" in d["error"]
    full = surface_path_dither(7, 0, 100, 3, 5)
    assert np.array_equal(full[40:60], surface_path_dither(7, 40, 20, 3, 5))       # a walker range on its own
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


def test_plant_round_to_nearest_shows_the_coherent_offset(monkeypatch):
    r, w, arrays, meta = _oracle_walk(CIRCLES[0])
    _plant_round_to_nearest(monkeypatch)
    arrays_n, meta_n = _pack(w)
    res = check_basis(w, arrays_n, meta_n, own_AB(r, *SHEATHS[CIRCLES[0][0]]))
    assert not res["ok"] and res["offset_z"] >= 5.0 and res["gre_phase_z"] >= 5.0, res
