"""The host dither (positions and field) and the linked field channels of the writer (``replay/host_dither.py``).

T1: off, the writer's bytes match the reference writer without host dither. T2: decoded minus float is uniform on
one step per value. T3: the attenuation the dither costs, corrected, against Monte Carlo, on a linked pair whose
weights partly cancel. T4: any walker slice re-derives the full shard's dither, which is the stated stream. T5: the
float check links what holds and refuses what does not; mixed shards are refused at merge. T7: the field, positions
and surface streams are distinct and uncorrelated. Requires: a dithered or linked pack names the features a reader
must implement in its header's ``requires`` (one window, the windows joined, the shards merged, the file written); a
pack with neither carries none.

The walks are ``tests/data/host_dither/`` (``make_fixtures.py`` beside them; their sha256 checked here).
"""
import dataclasses
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[1] / "data" / "host_dither"
WALK_SHA256 = {
    "cell_walk": "061895e5525e4e743ab080b5f29262a79e5f02913407fb151973bda4b4a5b899",
    "sheath_walk": "7f6b2bae08d746085d324444ef23f1b68176c6283de6c06e0f321ca579b373d2",
    "lumen_walk": "fc17d055989182365211d50c63df395883575d8f08282cbc0da188e8a9827c77",
}
BUILDS = ("derived", "ranges", "native8")
FULL = ['iso_local', 'iso_P_xx', 'iso_P_yy', 'iso_P_xy', 'iso_P_xz', 'iso_P_yz',
        'aniso_G_xx', 'aniso_G_yy', 'aniso_G_zz', 'aniso_G_xy', 'aniso_G_xz', 'aniso_G_yz']
PAIRS = (("aniso_G_xx", "iso_P_xx"), ("aniso_G_yy", "iso_P_yy"), ("aniso_G_xy", "iso_P_xy"))


def _fixtures():
    import sys
    sys.path.insert(0, str(DATA))
    import make_fixtures
    return make_fixtures


@lru_cache(maxsize=None)
def walk_of(name):
    from dmipy_sim.coefficient_walk import CoefficientWalk

    path = DATA / f"{name}.safetensors"
    assert sha256(path.read_bytes()).hexdigest() == WALK_SHA256[name], f"{path} is not the committed fixture"
    return CoefficientWalk.load(str(path))


def build(walk, name="derived", **kw):
    return _fixtures().build(walk, name, **kw)


@lru_cache(maxsize=None)
def dithered(name="cell_walk", build_name="derived"):
    return build(walk_of(name), build_name, host_dither=True, link_field=True)


def field_pm(pack):
    return pack.meta["compression"]["channels"]["susc_field_basis"]


def ref_seed(walk_seed, label, window=0):
    """The stream seed by the descriptor's stated rule, derived here without the module under test."""
    from dmipy_sim.replay.bank import _splitmix64

    key = int.from_bytes(sha256(label.encode()).digest()[:8], "little")
    s = _splitmix64(_splitmix64(np.asarray([walk_seed], np.uint64)) ^ np.uint64(key))
    if window:
        s = _splitmix64(_splitmix64(s) ^ _splitmix64(np.asarray([window], np.uint64)))
    return int(s[0])


def window_arrays(pack, i):
    if i == 0:
        return {k: v for k, v in pack.arrays.items() if "/" not in k}
    return {k.split("/", 1)[1]: v for k, v in pack.arrays.items() if k.startswith(f"s{i}/")}


# ------------------------------------------------------------------------------------------------------------ T1
@pytest.mark.parametrize("walk_name", ["cell_walk", "sheath_walk"])
@pytest.mark.parametrize("build_name", BUILDS)
def test_t1_dither_off_writes_the_base_bytes(walk_name, build_name):
    """Off (the default, and stated), the pack's arrays and compression record are the base writer's, byte for byte."""
    mf = _fixtures()
    baseline = json.loads((DATA / "baseline.json").read_text())["packs"][f"{walk_name}/{build_name}"]
    walk = walk_of(walk_name)
    assert mf.pack_digests(build(walk, build_name)) == baseline
    assert mf.pack_digests(build(walk, build_name, host_dither=False, link_field=False)) == baseline


# ------------------------------------------------------------------------------------------------------------ T2
def _uniform_checks(err, where):
    """``err`` ``(n, m)`` in steps: per column, KS against U(-1/2, 1/2), mean 0 and variance 1/12 within MC."""
    from scipy.stats import kstest

    n = err.shape[0]
    for j in range(err.shape[1]):
        e = err[:, j]
        assert np.abs(e).max() <= 0.5 + 1e-9, (where, j)
        assert kstest(e, "uniform", args=(-0.5, 1.0)).pvalue > 1e-4, (where, j)
        assert abs(e.mean()) < 5 * np.sqrt(1 / 12 / n), (where, j, e.mean())
        se_var = np.sqrt((1 / 80 - 1 / 144) / n)
        assert abs(e.var() - 1 / 12) < 5 * se_var, (where, j, e.var())


def test_t2_field_round_trip_is_uniform_on_a_narrowed_fixture():
    """Walkers within one step of one another: decoded minus float is uniform on +-step/2 per (channel, mode)."""
    from dmipy_sim.replay.bank import susc_path_encode_modes
    from dmipy_sim.replay.host_dither import decode_field

    rng = np.random.default_rng(1)
    n, K = 20_000, 4
    c0 = np.zeros((K, 12)); c0[:, 1:4] = rng.uniform(0.5, 1.0, (K, 3)) * np.array([1, -1, 1]); c0[:, 6] = 0.3
    coeffs = c0[None] * (1 + 2e-3 * rng.standard_normal((n, K, 12)))
    arrays, pm = susc_path_encode_modes(coeffs, FULL, T=0.1, container=((2, 6), (K, 8)),
                                        dither=dict(seed=11, first_walker=100, window=0))
    C, names = decode_field(arrays, pm)
    step = np.asarray(arrays["susc_path_scale"], np.float64)
    assert (step.max(1) > 4 * 2e-3 * np.abs(c0.T[[FULL.index(c) for c in pm["channels"]]]).max(1)).all()   # narrowed
    for i, ch in enumerate(pm["channels"]):
        err = (C[:, names.index(ch)] - coeffs[:, :, FULL.index(ch)]) / step[i][None]
        _uniform_checks(err, ch)


def test_t2_positions_round_trip_is_uniform_on_a_narrowed_fixture():
    from dmipy_sim.replay import host_dither as hd
    from dmipy_sim.replay.compression import pack_position_arrays

    rng = np.random.default_rng(2)
    n, K = 20_000, 5
    C = np.zeros((n, K + 2, 3)); C[:, :2] = rng.standard_normal((n, 2, 3)) * 1e-6
    b0 = rng.uniform(0.5, 1.0, (K, 3)) * 1e-6
    C[:, 2:] = b0[None] * (1 + 2e-3 * rng.standard_normal((n, K, 3)))
    rec = hd.record(hd.POSITION_LABEL, 5, 7, n)
    u = np.transpose(hd.descriptor_dither(rec, 0, n, 3, K), (0, 2, 1))
    arrays = pack_position_arrays(C, container=((2, 6), (K, 10)), dither=u)
    dec = hd.read_positions(arrays, rec)
    assert np.array_equal(dec[:, :2], C[:, :2].astype(np.float32).astype(np.float64))
    step = np.asarray(arrays["pos_band_scale"], np.float64)[0]                       # (3, K)
    err = (dec[:, 2:] - C[:, 2:]) / step.T[None]
    _uniform_checks(err.reshape(n, -1), "positions")


# ------------------------------------------------------------------------------------------------------------ T3
def test_t3_linked_attenuation_against_monte_carlo():
    """The corrected dequantised read (reference decode, the dither subtracted; divided by the attenuation with the
    linked pair's effective weight ``w_src + f w_link``) against the float read: no bias within MC, and the per-walker
    phase error's variance is the dither's ``sigma_q^2``. At B0 along (1, 1, 0) and ``chi_aniso = -3 chi_iso`` the
    linked channel's weight ``f w_link`` is half of ``w_src`` and of the opposite sign."""
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.replay import compression as rc
    from dmipy_sim.replay import host_dither as hd
    from dmipy_sim.replay.bank import _battery_gates, field_channel_weights, stored_field_weights, susc_path_encode_modes

    rng = np.random.default_rng(3)
    n, K, T = 200_000, 4, 0.1
    src = np.zeros((n, K, 12))
    src[:, :, 1:4] = np.array([8e-3, -8e-3, 4e-3])[None, None] * (1 + 0.02 * rng.standard_normal((n, K, 3)))
    for link, s in PAIRS:                                                       # the identity, exact in float64
        src[:, :, FULL.index(link)] = -src[:, :, FULL.index(s)] / 6
    arrays, pm = susc_path_encode_modes(src, FULL, T=T, container=((K, 4),), link=True,
                                        dither=dict(seed=21, first_walker=0, window=0))
    assert [(e["channel"], e["source"], e["factor"]) for e in pm["linked"]] == [(a, b, "-1/6") for a, b in PAIRS]
    assert pm["channels"] == ["iso_P_xx", "iso_P_yy", "iso_P_xy"]
    d = np.array([[1.0, 1.0, 0.0]]) / np.sqrt(2)
    B0, chi_i = 7.0, 5e-6
    chi_a = -3 * chi_i
    W_full = field_channel_weights(FULL, B0=B0, chi_iso=chi_i, chi_aniso=chi_a, directions=d)[0]            # (12,)
    w_src = W_full[[FULL.index(s) for _, s in PAIRS]]
    w_link = W_full[[FULL.index(c) for c, _ in PAIRS]]
    w_eff = w_src - w_link / 6                                                   # the physics, independent of the module
    assert np.allclose(np.abs(w_eff), 0.5 * np.abs(w_src))
    W_eff = stored_field_weights(pm["channels"], B0=B0, chi_iso=chi_i, chi_aniso=chi_a, linked=pm["linked"], directions=d)[0]
    n_t = 401
    g = rc.cosine_projection(np.stack(_battery_gates(n_t, 1))[1:2, :-1, None], T / (n_t - 1), T, K)[0, :, 0]   # the spin echo
    C, names = hd.decode_field(arrays, pm)
    assert names == FULL
    phi_f = GAMMA * np.einsum("nkc,c,k->n", src, W_full, g)
    phi_d = GAMMA * np.einsum("nck,c,k->n", C, W_full, g)
    A = hd.field_attenuation(arrays, pm, g, W_eff)
    step = np.asarray(arrays["susc_path_scale"], np.float64)                     # (3, K)
    a_true = np.prod(np.sinc(GAMMA * np.abs(w_eff)[:, None] * np.abs(g)[None] * step / 2 / np.pi))
    a_src = np.prod(np.sinc(GAMMA * np.abs(w_src)[:, None] * np.abs(g)[None] * step / 2 / np.pi))
    assert 0.8 < a_true < 0.95 and a_src < a_true - 0.1, (a_true, a_src)              # the read is sensitive to both plants
    diff = np.exp(1j * phi_d) / A - np.exp(1j * phi_f)
    se = np.abs(diff).std() / np.sqrt(n)
    bias = abs(hd.corrected_signal(phi_d, A) - np.exp(1j * phi_f).mean())
    assert bias < 4 * se, (bias, se, float(A[0]), a_true)
    eps = phi_d - phi_f
    sigma_q2 = float(np.sum((GAMMA * W_eff[:, None] * g[None] * step) ** 2) / 12)
    se_var = np.sqrt(np.var((eps - eps.mean()) ** 2) / n)
    assert abs(eps.var() - sigma_q2) < 5 * se_var, (eps.var(), sigma_q2, se_var)


# ------------------------------------------------------------------------------------------------------------ T4
@pytest.mark.parametrize("rows", [(0, 64), (5, 23), (40, 64), (63, 64)])
def test_t4_any_slice_rederives_the_shards_dither(rows):
    """A walker slice's decode is the full shard's rows; its codes are the stated stream's (``surface_path_dither`` at
    the label's seed, at the walkers' own indices), in each storage window."""
    from dmipy_replay.replay.compression import read_position_coeffs
    from dmipy_replay.replay.field import susc_path_coeffs
    from dmipy_replay.replay.host_dither import FIELD_KEY, POSITION_KEY
    from dmipy_sim.replay import host_dither as hd
    from dmipy_sim.replay.bank import surface_path_dither

    walk, pack = walk_of("cell_walk"), dithered()
    a, b = rows
    pm = field_pm(pack)
    record = pack.meta["compression"]["dither"]
    assert np.array_equal(hd.decode_field(pack.arrays, pm, rows=rows)[0], hd.decode_field(pack.arrays, pm)[0][a:b])
    for w in range(pack.n_windows):
        arr = window_arrays(pack, w)
        assert np.array_equal(hd.read_positions(arr, record, rows=rows, window=w),
                              hd.read_positions(arr, record, window=w)[a:b])
        # Inspect the stored integer codes independently of the reader's dither subtraction.
        arr = {key: value for key, value in arr.items() if key not in (POSITION_KEY, FIELD_KEY)}
        # the field: the stored codes against the stated stream
        names = list(pm["channels"]); n_ch = len(names)
        seed = ref_seed(walk.seed, "host_field", w)
        assert pm["dither"]["runs"] == [[ref_seed(walk.seed, "host_field"), int(walk.first_walker), 64]]
        base = {k: v for k, v in pm.items() if k not in ("dither", "linked", "linked_check", "linked_refused")}
        Q, full = susc_path_coeffs(arr, base)
        step = np.asarray(arr["susc_path_scale"], np.float64)
        q = np.rint(np.asarray(Q)[a:b][:, [full.index(c) for c in names]] / step[None])
        c = np.transpose(np.asarray(walk.field_coeffs, np.float64)[a:b, w][:, :step.shape[1]], (0, 2, 1))[:, [FULL.index(x) for x in names]]
        u = surface_path_dither(seed, int(walk.first_walker) + a, b - a, n_ch, step.shape[1])
        assert np.array_equal(q, np.rint(c / step[None] + u)), w
        # the positions
        rec = pack.meta["compression"]["dither"]
        assert rec["runs"] == [[ref_seed(walk.seed, "host_pos"), int(walk.first_walker), 64]]
        P = read_position_coeffs(arr, dtype=np.float64)
        scale = np.asarray(arr["pos_band_scale"], np.float64)[0]                          # (3, K)
        K = scale.shape[1]
        qp = np.rint(np.transpose(P[a:b, 2:], (0, 2, 1)) / scale[None])
        cp = np.transpose(np.asarray(walk.position_coeffs, np.float64)[a:b, w, 2:K + 2], (0, 2, 1))
        up = surface_path_dither(ref_seed(walk.seed, "host_pos", w), int(walk.first_walker) + a, b - a, 3, K)
        assert np.array_equal(qp, np.rint(cp / scale[None] + up)), w


# ------------------------------------------------------------------------------------------------------------ T5
def test_t5_z_aligned_cell_links_all_three_pairs():
    pack = dithered()
    pm = field_pm(pack)
    assert pm["channels"] == ["iso_P_xx", "iso_P_yy", "iso_P_xy"]
    assert pm["linked"] == [{"channel": "aniso_G_xx", "source": "iso_P_xx", "factor": "-1/6"},
                            {"channel": "aniso_G_yy", "source": "iso_P_yy", "factor": "-1/6"},
                            {"channel": "aniso_G_xy", "source": "iso_P_xy", "factor": "-1/6"}]
    assert pm["linked_check"]["rule"] == "float/1" and pm["linked_check"]["tol"] == 0.05
    assert 0 <= pm["linked_check"]["max_abs_dev_over_step"] <= 0.05
    assert "linked_refused" not in pm
    assert not any(k.startswith("aniso") for k in pm["channels"])


def test_t5_sheath_walkers_store_the_channels_and_record_why():
    pack = build(walk_of("sheath_walk"), "derived", host_dither=True, link_field=True)
    pm = field_pm(pack)
    assert pm["linked"] == []
    assert [(r["channel"], r["source"]) for r in pm["linked_refused"]] == list(PAIRS)
    assert all(r["max_abs_dev_over_step"] > 0.05 for r in pm["linked_refused"])
    assert {"iso_P_xx", "iso_P_yy", "iso_P_xy", "aniso_G_xx", "aniso_G_yy", "aniso_G_xy"} <= set(pm["channels"])


def test_t5_sheathed_lumens_break_xx_and_yy_at_the_constant_mode_and_xy_links():
    """A sheathed axon's lumen reads its sheath's uniform anisotropic field on ``aniso_G_xx`` and ``aniso_G_yy`` alike
    (nothing on ``iso_P``): those two pairs are refused, ``aniso_G_xy`` links."""
    walk = walk_of("lumen_walk")
    pm = field_pm(build(walk, "derived", host_dither=True, link_field=True))
    assert [e["channel"] for e in pm["linked"]] == ["aniso_G_xy"]
    assert [(r["channel"], r["source"]) for r in pm["linked_refused"]] == list(PAIRS[:2])
    fc = np.asarray(walk.field_coeffs, np.float64)
    names = list(walk.field_basis.channel_names)
    dev = np.abs(fc[..., names.index("aniso_G_xx")] + fc[..., names.index("iso_P_xx")] / 6).max(axis=(0, 1))   # (K,)
    assert dev[0] > 1e3 * dev[1:].max()                                         # the constant mode alone


def perturbed(walk, channel="aniso_G_xx", seed=None):
    """``walk`` with one walker's ``channel`` moved off the linked identity by a tenth of the channel's largest value."""
    fc = np.array(walk.field_coeffs, np.float32, copy=True)
    i = list(walk.field_basis.channel_names).index(channel)
    fc[7, :, 1, i] += 0.1 * np.abs(fc[..., i]).max()
    return dataclasses.replace(walk, field_coeffs=fc, **({} if seed is None else dict(seed=seed)))


def test_t5_a_perturbed_channel_is_stored_and_the_others_link():
    pack = build(perturbed(walk_of("cell_walk")), "derived", host_dither=True, link_field=True)
    pm = field_pm(pack)
    assert [e["channel"] for e in pm["linked"]] == ["aniso_G_yy", "aniso_G_xy"]
    assert [(r["channel"], r["source"]) for r in pm["linked_refused"]] == [("aniso_G_xx", "iso_P_xx")]
    assert pm["channels"] == ["iso_P_xx", "iso_P_yy", "iso_P_xy", "aniso_G_xx"]


def _misread_walk(*, walker=7, seed=3, read_count=0.5):
    """Plant a trapezoid-weighted read and move that walker's xx mode by a tenth of its channel maximum."""
    walk = perturbed(walk_of("cell_walk").window(0), seed=seed)
    fc = np.array(walk.field_coeffs, copy=True)
    fc[walker, 0, 0, FULL.index("iso_local")] = read_count * walk.field_read_interval / (3 * np.sqrt(walk.T))
    return dataclasses.replace(walk, field_coeffs=fc)


def test_t5a_misread_only_break_links_and_records_both_classes(tmp_path):
    from dmipy_sim.replay import host_dither as hd

    walk = _misread_walk()
    pack = build(walk, "native8", link_field=True)
    pm = field_pm(pack)
    assert pm["linked"] == hd.linked_declaration(PAIRS)
    written = written_header(pack, tmp_path / "misread.rpk")
    assert written["compression"]["channels"]["susc_field_basis"]["linked_check"] == pm["linked_check"]
    fc = np.asarray(walk.field_coeffs, np.float64)
    expected_time = 3 * np.sqrt(walk.T) * fc[7, 0, 0, FULL.index("iso_local")]
    assert expected_time == pytest.approx(walk.field_read_interval / 2)
    for record, (link, src) in zip(pm["linked_check"]["pairs"], PAIRS, strict=True):
        assert (record["channel"], record["source"]) == (link, src)
        assert record["misread_walkers"] == 1
        assert record["misread_time_s"] == expected_time
        assert 0.0 <= record["clean_max_abs_dev_over_step"] <= hd.LINK_TOL
    xx = pm["linked_check"]["pairs"][0]
    from dmipy_sim.replay.compression import field_step
    target = fc[:, 0, :, FULL.index("aniso_G_xx")]
    source = fc[:, 0, :, FULL.index("iso_P_xx")]
    step = field_step(np.abs(target).max(axis=0), 8)
    dev = np.abs(target + source / 6) / step
    assert xx["clean_max_abs_dev_over_step"] == pytest.approx(np.delete(dev, 7, axis=0).max(), abs=1e-12)
    assert xx["misread_max_abs_dev_over_step"] == pytest.approx(dev[7].max(), abs=1e-12)
    assert xx["misread_max_abs_dev_over_step"] > hd.LINK_TOL


def test_t5b_clean_break_is_stored_even_when_other_walkers_misread():
    walk = _misread_walk(walker=8)
    pm = field_pm(build(walk, "native8", link_field=True))
    assert [(r["channel"], r["source"]) for r in pm["linked_refused"]] == [PAIRS[0]]
    assert "aniso_G_xx" in pm["channels"]
    assert pm["linked_check"]["pairs"][0]["clean_max_abs_dev_over_step"] > 0.05


def test_t5c_merge_shards_combines_distinct_link_check_measurements():
    from dmipy_sim.replay import host_dither as hd
    from dmipy_sim.replay.bank import merge_packs
    from dmipy_sim.replay.compression import field_step

    a, b = _misread_walk(seed=3), _misread_walk(seed=4, read_count=1)
    fc = np.array(a.field_coeffs, copy=True)
    xx = FULL.index("aniso_G_xx")
    step = field_step(np.abs(fc[:, 0, 1, xx]).max(), 8)
    fc[8, 0, 1, xx] += 0.02 * step  # a larger clean deviation still within the link tolerance
    a = dataclasses.replace(a, field_coeffs=fc)

    fc = np.array(b.field_coeffs, copy=True)
    local = FULL.index("iso_local")
    fc[8, 0, 0, local] = fc[7, 0, 0, local]
    fc[7, 0, 1, xx] += 0.1 * np.abs(fc[..., xx]).max()  # b has the larger misread deviation
    b = dataclasses.replace(b, field_coeffs=fc)

    packs = []
    for walk in (a, b):
        times = hd.misread_times(walk)
        fc = np.array(walk.field_coeffs, copy=True)
        fc[..., FULL.index("iso_local")] = 0.0
        packs.append(build(dataclasses.replace(walk, field_coeffs=fc), "native8", link_field=True,
                           field_misread_times_s=times))
    checks = [field_pm(p)["linked_check"] for p in packs]
    left_xx, right_xx = (c["pairs"][0] for c in checks)
    assert left_xx["channel"] == right_xx["channel"] == "aniso_G_xx"
    assert left_xx["clean_max_abs_dev_over_step"] > right_xx["clean_max_abs_dev_over_step"]
    assert left_xx["misread_max_abs_dev_over_step"] < right_xx["misread_max_abs_dev_over_step"]
    assert (left_xx["misread_walkers"], right_xx["misread_walkers"]) == (1, 2)
    assert left_xx["misread_time_s"] < right_xx["misread_time_s"]
    assert checks[0]["max_abs_dev_over_step"] > checks[1]["max_abs_dev_over_step"]

    merged = field_pm(merge_packs(packs, id="merged"))["linked_check"]
    assert merged["shards"] == checks
    assert merged["max_abs_dev_over_step"] == max(c["max_abs_dev_over_step"] for c in checks)
    for combined, left, right in zip(merged["pairs"], *(c["pairs"] for c in checks), strict=True):
        assert combined["misread_walkers"] == left["misread_walkers"] + right["misread_walkers"]
        assert combined["misread_time_s"] == left["misread_time_s"] + right["misread_time_s"]
        for key in ("clean_max_abs_dev_over_step", "misread_max_abs_dev_over_step"):
            assert combined[key] == max(left[key], right[key])


def test_t5d_link_check_uses_each_windows_misread_times():
    from dmipy_sim.replay.host_dither import LINK_TOL

    walk = walk_of("cell_walk")
    fc = np.array(perturbed(walk).field_coeffs, copy=True)
    fc[:, :1] = _misread_walk().field_coeffs
    target, source = PAIRS[0]
    xx = FULL.index(target)
    # Keep the pair stored in the shared layout with a clean break in window 0.
    # Walker 7 misreads there and carries the clean break in window 1.
    fc[8, 0, 1, xx] += fc[7, 0, 1, xx] - walk.field_coeffs[7, 0, 1, xx]
    fc[7, 0, 1, xx] = walk.field_coeffs[7, 0, 1, xx]
    pack = build(dataclasses.replace(walk, field_coeffs=fc), "native8", link_field=True)
    assert pack.n_windows == 2
    pm = field_pm(pack)
    assert [(r["channel"], r["source"]) for r in pm["linked_refused"]] == [(target, source)]
    assert target in pm["channels"]
    assert all(r["channel"] != target for r in pm["linked"])

    first, second = (next(r for r in check["pairs"] if (r["channel"], r["source"]) == (target, source))
                     for check in pm["linked_check"]["windows"])
    assert first["misread_walkers"] == 1
    assert second["clean_max_abs_dev_over_step"] > LINK_TOL, "window 1 must count the link break as clean"
    assert second["misread_walkers"] == 0
    assert second["misread_time_s"] == 0.0


def test_t5_mixed_shards_are_refused_at_merge_and_agreeing_ones_merge(tmp_path):
    from dmipy_replay import read_rpk
    from dmipy_sim.replay import host_dither as hd
    from dmipy_sim.replay.bank import merge_packs

    walk = walk_of("cell_walk")
    a = dithered("cell_walk", "native8")
    mixed = build(perturbed(walk, seed=4), "native8", host_dither=True, link_field=True)
    with pytest.raises(ValueError, match="host coding.*linked"):
        merge_packs([a, mixed], id="mixed")
    b = build(dataclasses.replace(walk, seed=4), "native8", host_dither=True, link_field=True)
    path = tmp_path / "merged.rpk"
    m = merge_packs([a, b], id="merged", out_path=str(path))
    pm = field_pm(m)
    assert pm["dither"]["runs"] == field_pm(a)["dither"]["runs"] + field_pm(b)["dither"]["runs"]
    assert m.meta["compression"]["dither"]["runs"] == a.meta["compression"]["dither"]["runs"] + b.meta["compression"]["dither"]["runs"]
    assert m.meta["requires"] == ["host_dither/1", "linked_channels/1"]
    reopened = read_rpk(path)
    assert reopened.meta["requires"] == m.meta["requires"]
    C = hd.decode_field(m.arrays, pm)[0]
    assert np.allclose(C, np.concatenate([hd.decode_field(p.arrays, field_pm(p))[0] for p in (a, b)]), rtol=0, atol=1e-12)
    P = hd.read_positions(m.arrays, m.meta["compression"]["dither"])
    assert np.allclose(P, np.concatenate([hd.read_positions(p.arrays, p.meta["compression"]["dither"]) for p in (a, b)]),
                       rtol=0, atol=1e-18)
    rec = field_pm(a)["dither"]
    with pytest.raises(ValueError, match="dither would repeat"):
        hd.join_records([rec, rec], [64, 64])                  # one stream value never serves two walkers
    with pytest.raises(ValueError, match="dithered and others do not|some shards"):
        hd.join_records([rec, None], [64, 64])


# ------------------------------------------------------------------------------------------------------------ T7
def test_t7_streams_are_distinct_and_uncorrelated():
    """For one walk seed the field's, the positions' and a surface pool's streams (which takes the seed as given)
    differ and are uncorrelated; the pack records each at its own label's seed."""
    from dmipy_sim.replay import host_dither as hd
    from dmipy_sim.replay.bank import surface_path_dither

    n, n_ch, K = 4000, 3, 8
    walk, pack = walk_of("cell_walk"), dithered()
    s = int(walk.seed)
    u = {lab: surface_path_dither(ref_seed(s, lab), 0, n, n_ch, K).ravel() for lab in ("host_field", "host_pos")}
    u["surface"] = surface_path_dither(s, 0, n, n_ch, K).ravel()
    labs = list(u)
    for i in range(3):
        for j in range(i):
            assert not np.array_equal(u[labs[i]], u[labs[j]])
            r = np.corrcoef(u[labs[i]], u[labs[j]])[0, 1]
            assert abs(r) < 4 / np.sqrt(u[labs[i]].size), (labs[i], labs[j], r)
    f_seed = field_pm(pack)["dither"]["runs"][0][0]
    p_seed = pack.meta["compression"]["dither"]["runs"][0][0]
    assert f_seed == ref_seed(s, "host_field") and p_seed == ref_seed(s, "host_pos") and f_seed != p_seed != s
    assert field_pm(pack)["dither"]["label"] == "host_field" and pack.meta["compression"]["dither"]["label"] == "host_pos"
    assert hd.stream_seed(s, "host_field") == f_seed and hd.stream_seed(s, "host_pos") == p_seed


# ------------------------------------------------------------------------------------------------------------ refusals
def test_routes_that_do_not_subtract_refuse_a_dithered_pack():
    from dmipy_sim.replay.bank import window_of_pack
    from dmipy_sim.replay.continuation import append_windows

    pack = dithered()
    with pytest.raises(ValueError, match="subtractive dither"):
        window_of_pack(pack, 0.0, 1e-4)
    with pytest.raises(ValueError, match="subtractive dither"):
        append_windows(pack, walk_of("cell_walk"), seed=5)


def test_dither_and_link_need_an_integer_container_and_one_seed():
    walk = walk_of("cell_walk")
    with pytest.raises(ValueError, match="float container"):
        build(walk, "derived", host_dither=True, field_container=None)
    with pytest.raises(ValueError, match="ONE walk seed"):
        build(dataclasses.replace(walk, seed=[3, 4]), "derived", host_dither=True)


# ------------------------------------------------------------------------------------------------------------ requires
def written_header(pack, path):
    """The ``rpk`` header a pack is written with, read from the file's bytes (no reader in between)."""
    import struct
    from dmipy_sim.replay.container import write_rpk

    write_rpk(str(path), {k: v for k, v in pack.arrays.items() if v is not None}, pack.meta)
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    return json.loads(json.loads(raw[8:8 + n])["__metadata__"]["rpk"])


@lru_cache(maxsize=None)
def one_window(name="cell_walk", **kw):
    pack = build(walk_of(name).window(0), "derived", **dict(kw))
    assert pack.n_windows == 1
    return pack


def test_position_dither_of_uses_the_only_window_or_the_view_index():
    from dmipy_sim.replay.bank import _window_view, position_dither_of

    single = one_window(host_dither=True)
    assert position_dither_of(single) == (single.meta["compression"]["dither"], 0)

    pack = dithered()
    view = _window_view(pack, 1, pack.n_windows)
    assert position_dither_of(view) == (pack.meta["compression"]["dither"], 1)


def test_position_dither_of_refuses_a_whole_multi_window_pack():
    from types import SimpleNamespace

    from dmipy_sim.replay.bank import position_dither_of

    pack = dithered()
    for whole_pack in (SimpleNamespace(meta=pack.meta), pack):
        with pytest.raises(ValueError, match="position_dither_of: .*multi-window pack.*per window view"):
            position_dither_of(whole_pack)


def test_certificate_refuses_missing_reader_position_decoder_by_name(monkeypatch):
    from dmipy_replay.replay import host_dither as reader_dither
    from dmipy_sim.replay.bank import _walker_coeffs, position_dither_of

    pack = one_window(host_dither=True)
    dither = position_dither_of(pack)
    monkeypatch.delattr(reader_dither, "decode_position_coeffs")
    with pytest.raises(RuntimeError, match=(
        r"^reader_feature_missing: decode_position_coeffs "
        r"\(dmipy-replay must provide host_dither\.decode_position_coeffs\)$"
    )):
        _walker_coeffs([pack.arrays], [0, pack.n_walkers], 1, 2, [dither])


def test_requires_a_dithered_pack_lists_host_dither(tmp_path):
    walk = walk_of("cell_walk")
    pack = build(walk, "derived", host_dither=True)
    assert pack.n_windows == 2 and "linked" not in field_pm(pack)
    assert pack.meta["requires"] == ["host_dither/1"]
    assert one_window(host_dither=True).meta["requires"] == ["host_dither/1"]
    assert written_header(pack, tmp_path / "d.rpk")["requires"] == ["host_dither/1"]


def test_field_dither_keeps_the_nearest_rounded_position_bands(tmp_path):
    from dmipy_replay import read_rpk
    from dmipy_replay.replay.host_dither import decode_field

    walk = walk_of("cell_walk")
    path = tmp_path / "field-only.rpk"
    both_path = tmp_path / "both.rpk"
    build(walk, host_dither=True, position_dither=False, out_path=str(path))
    build(walk, host_dither=True, out_path=str(both_path))
    encoded = read_rpk(str(path))
    off = build(walk)
    both = read_rpk(str(both_path))
    assert encoded.meta["requires"] == ["host_dither/1"]
    assert encoded.n_windows == off.n_windows == 2
    for i in range(encoded.n_windows):
        window, plain, dithered_window = encoded.window(i), off.window(i), both.window(i)
        assert "dither" not in window.meta["compression"]
        assert field_pm(window)["dither"] == field_pm(dithered_window)["dither"]
        assert "linked" not in field_pm(window)
        pos = [name for name in plain.arrays if name.startswith("pos_")]
        assert "pos_band_scale" in pos
        for name in pos:
            np.testing.assert_array_equal(window.arrays[name], plain.arrays[name])
        seen, names = decode_field(window)
        expected, expected_names = decode_field(dithered_window)
        assert names == expected_names
        np.testing.assert_array_equal(seen, expected)


def test_requires_a_linked_pack_lists_linked_channels(tmp_path):
    pack = build(walk_of("cell_walk"), "derived", link_field=True)
    assert "dither" not in field_pm(pack) and "dither" not in pack.meta["compression"]
    assert len(field_pm(pack)["linked"]) == 3
    assert pack.meta["requires"] == ["linked_channels/1"]
    assert one_window(link_field=True).meta["requires"] == ["linked_channels/1"]
    assert written_header(pack, tmp_path / "l.rpk")["requires"] == ["linked_channels/1"]


def test_requires_a_dithered_and_linked_pack_lists_both(tmp_path):
    pack = dithered()
    assert pack.meta["requires"] == ["host_dither/1", "linked_channels/1"]
    assert one_window(host_dither=True, link_field=True).meta["requires"] == ["host_dither/1", "linked_channels/1"]
    assert written_header(pack, tmp_path / "b.rpk")["requires"] == ["host_dither/1", "linked_channels/1"]


@pytest.mark.parametrize("build_name", BUILDS)
def test_requires_neither_lists_nothing(build_name, tmp_path):
    """Neither feature: no ``requires`` key, in memory or in the written header (the base header's keys); a link asked
    for that the float check refuses on every pair links nothing and requires nothing."""
    walk = walk_of("cell_walk")
    for pack in (build(walk, build_name), build(walk, build_name, host_dither=False, link_field=False),
                 build(walk.window(0), build_name)):
        assert "requires" not in pack.meta
        assert "requires" not in written_header(pack, tmp_path / "n.rpk")
    pm = field_pm(build(walk_of("sheath_walk"), build_name, link_field=True))
    assert pm["linked"] == [] and len(pm["linked_refused"]) == 3
    assert "requires" not in build(walk_of("sheath_walk"), build_name, link_field=True).meta


def test_requires_a_multi_window_dithered_pack_keeps_the_list():
    """The join of the windows states the features of every window, each window's own header stating them too."""
    from dmipy_sim.replay.bank import join_windows

    walk = walk_of("cell_walk")
    pack = build(walk, "native8", host_dither=True)
    assert pack.n_windows == 2 and pack.meta["walk_params"]["windows"]["n"] == 2
    assert pack.meta["requires"] == ["host_dither/1"]
    w0, w1 = (build(walk.window(i), "native8", host_dither=True) for i in range(2))
    assert w0.meta["requires"] == w1.meta["requires"] == ["host_dither/1"]
    _, meta = join_windows([w0, w1], fidelity=w0.meta["fidelity"], walks=[dict(first=0, last=1, seed=3)],
                           walkers_shuffled=True)
    assert meta["requires"] == ["host_dither/1"]


def test_dithered_windows_store_bounded_voxel_rows_and_honest_surface_flag(monkeypatch, tmp_path):
    from dmipy_replay.phantom.grid import Grid
    from dmipy_sim.replay import bank
    from tests._envelope import walk_envelope

    walk = walk_of("cell_walk")
    grid = Grid(shape=(2, 1, 1), voxel_size_m=(1e-3,) * 3, origin_m=(-1e-3, -5e-4, -5e-4))
    measure = bank.voxel_floor_coded
    rows = []

    def measure_window(*args, dithers, **kwargs):
        assert [window for _, window in dithers] == [len(rows)]
        result = measure(*args, dithers=dithers, **kwargs)
        rows.append(result)
        return result

    monkeypatch.setattr(bank, "voxel_floor_coded", measure_window)
    pack = bank.build_replay_pack(
        walk, id="test/dithered-voxels", license="CC0-1.0", citation="test fixture",
        envelope=walk_envelope(of=walk.spec, rho2_max=None), voxel_grid=grid,
        position_container=((3, 8),), field_container=8, host_dither=True, link_field=True,
    )
    assert pack.n_windows == 2
    ijk, _, counts, floor0, err0 = rows[0]
    _, _, _, floor1, err1 = rows[1]
    assert np.any(floor1 > floor0)
    expected = np.stack([counts, np.fmax(floor0, floor1), err0 + err1], axis=-1).astype(np.float32)
    np.testing.assert_array_equal(pack.arrays["voxel_ijk"], ijk)
    np.testing.assert_array_equal(pack.arrays["voxel_certificate"], expected)
    assert "s1/voxel_certificate" not in pack.arrays
    assert pack.fidelity["per_voxel"]["floor_max"] == pytest.approx(np.nanmax(expected[..., 1]), rel=5e-6)

    header = written_header(pack, tmp_path / "dithered-voxels.rpk")
    assert header["requires"] == ["host_dither/1", "linked_channels/1"]
    assert len(field_pm(pack)["linked"]) == 3
    assert pack.has_surface
    assert header["compression"]["channels"]["boundary_local_time"]["declared"] == "present"
    assert header["replay_envelope"]["surface_relaxivity"] is False
    assert header["replay_envelope"]["tissue"]["rho2_over_D_max"] == 0.0


def test_state_requires_merges_in_order_without_duplicates():
    from dmipy_sim.replay import host_dither as hd

    plain = {"compression": {}}
    assert "requires" not in hd.state_requires(dict(plain))
    assert hd.state_requires(dict(plain, requires=[]))["requires"] == []           # a stated empty list is kept
    shared = ["other/2"]
    meta = dict(compression={"dither": {}, "channels": {"susc_field_basis": {"linked": [{}]}}}, requires=shared)
    out = hd.state_requires(meta, [["linked_channels/1", "x/1"], None])
    assert out["requires"] == ["other/2", "linked_channels/1", "x/1", "host_dither/1"]
    assert shared == ["other/2"]                                                    # a piece's list is never changed
    assert hd.state_requires(dict(plain), [["x/1"], ["x/1"]])["requires"] == ["x/1"]
    with pytest.raises(ValueError, match="requires is a list of strings"):
        hd.state_requires(dict(plain, requires="host_dither/1"))
    with pytest.raises(ValueError, match="piece 0.*requires is a list of strings"):
        hd.state_requires(dict(plain), [[1]])
    assert (hd.FEATURE_HOST_DITHER, hd.FEATURE_LINKED_CHANNELS) == ("host_dither/1", "linked_channels/1")


def test_consolidate_shard_set_records_a_dithered_shard_without_links(tmp_path):
    from dmipy_sim.replay.bank import cell_grid
    from dmipy_sim.replay.consolidate import consolidate_shard_set

    path = tmp_path / "shard.rpk"
    pack = build(walk_of("cell_walk"), host_dither=True, out_path=str(path))
    grid = cell_grid(pack.meta["substrate"]["domain"])
    manifest, _ = consolidate_shard_set([path], tmp_path / "out", grid=grid, id="c")
    assert manifest["meta"]["requires"] == ["host_dither/1"]
    origin, = manifest["meta"]["columnar"]["origin_shards"]
    assert origin["position_dither"] == pack.meta["compression"]["dither"]
    assert origin["susc_field_basis"] == field_pm(pack)
