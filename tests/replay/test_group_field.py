"""The field accumulated per source group beside an unchanged host (:mod:`dmipy_sim.fields.groups`,
:mod:`dmipy_sim.replay.group_field`, ``_walk_geometry(field_groups=)``).

(a) without a group map the fixture walk and its pack are the bits of the walk code before the feature (hashes
    recorded at that revision for this test's CPU family and JAX build; skipped elsewhere, as the recorded-bits tests
    are);
(b) with a map the ordinary channels and the total field are (a)'s bit for bit, and the coupling digest is equal;
(c) the decoded groups sum to the decoded total within the two codecs' stated steps;
(d) the dither leaves no coherent per-group offset over walkers with near-equal values;
(e) G = 1 reproduces the total;
and the per-group values against an independent oracle: each group's modes are the total modes of a walk whose
field is that group's sources alone (the same walkers: a field is read, it does not move a walker).

The walks are built on first use and shared by the module (no work at collection)."""
import functools
import hashlib

import numpy as np
import pytest

D = 2e-9
R = 2e-6
L_CELL = 4.4 * R
OUTER = np.array([R, 0.8 * R, R, 0.9 * R])
CENTRES = np.array([[0.0, 0.0], [2.2, 0.0], [0.0, 2.2], [2.2, 2.2]]) * R
G_RATIOS = np.array([0.7, 1.0, 0.7, 0.75])        # cylinders 0, 2, 3 sheathed (the field's sources), 1 plain
G = 16
LABELS = np.array([3, 11, 3])                     # one label per SOURCE, in the field's source order (objects 0, 2, 3)
N, T_MAX, H, K, K_C3, DT_F, WINDOW = 256, 5e-4, 6.25e-5, 4, 4, 6.25e-5, 2.5e-4
SEED = 3
DITHER_SEED = 20261206


def _cell():
    from dmipy_sim import Compartments, Pool
    from dmipy_sim.geometry import PackedMyelinatedCylinders
    return PackedMyelinatedCylinders(OUTER * G_RATIOS, G_RATIOS, CENTRES, L_CELL, N_max=4, kappa_inner=4e-5,
                                     kappa_outer=4e-5,
                                     compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D)))


def _walk(field=None, groups=None):
    """The fixture walk: the cell with its exactly periodic field (or ``field``), two windows, a stated band and read.
    Runs on the walk code of any revision that has ``_walk_geometry``; ``groups`` only where the feature exists."""
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.compression import certificate_settings
    from tests._envelope import walk_envelope
    cell = _cell()
    env = walk_envelope(of=cell.spec)
    kw = {} if groups is None else dict(field_groups=groups)
    w = _walk_geometry(N, D, cell, T_max=T_MAX, block_h=H, seed=SEED, tiers="all", window_T=WINDOW,
                       field_basis=HollowCylinderField.of(cell) if field is None else field, K_c3=K_C3,
                       field_read_interval=DT_F, K=K, envelope=certificate_settings(env), require_gpu=False,
                       f_band=float(env.band_hz), **kw)
    return w, env


def _pack(w, env):
    from dmipy_sim.replay.bank import build_replay_pack
    return build_replay_pack(w, id="group-field-fixture", license="CC0-1.0", citation="test fixture", envelope=env)


#: the walk's arrays and every array of its pack that (a) holds to the bit
WALK_ARRAYS = ("position_coeffs", "boundary_endpoint", "boundary_bands", "compartment", "field_coeffs", "qv_field",
               "qv_field_increments", "qv_positions", "qv_boundary")


def _hashes(w, pk):
    out = {}
    for k in WALK_ARRAYS:
        a = getattr(w, k)
        out["walk." + k] = None if a is None else hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    ev = w.comp_events
    out["walk.comp_events"] = None if ev is None else hashlib.sha256(
        b"".join(np.ascontiguousarray(x).tobytes() for x in (ev.offsets, ev.t, ev.label))).hexdigest()
    for k in sorted(pk.arrays):
        out["pack." + k] = hashlib.sha256(np.ascontiguousarray(np.asarray(pk.arrays[k])).tobytes()).hexdigest()
    return out


#: (a)'s reference: :func:`_hashes` of the fixture walk and its pack run on the walk code BEFORE the feature, per
#: (jax, jaxlib) build and CPU family canary (``tests/recorded_bits.canary``), recorded by running :func:`_walk`,
#: :func:`_pack` and :func:`_hashes` with the package of that revision
BASE_HASHES = {
    ('0.10.2', '0.10.2'): {
        'e74c68c7486e5194fea424efc88122e001a185a20b6925b53b1b9f79a1cef439': {
            'pack.blt_b0u3': 'a2f949c80ba5c5f5eba4c8b094facef9259ef0685a1c0c0d121b4cb9bd9a82eb',
            'pack.blt_band_scale': 'f316e0ca18e56cac7c34aaff15cd4339f49e4be3d77da16a154c96e9b036824f',
            'pack.blt_endpoint': '2d8c2172ef42c8fcbb63d36f197c8f93d8e44921099537578f7872d4297decc2',
            'pack.blt_start': '5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef',
            'pack.comp_events_label': '35b58c2d0eb6da0eab0642abf92fd666c2b0b2276002273e49df9b5c0a86d0f5',
            'pack.comp_events_offsets': '1ce3f214bc75e284b7198d9062ece0a2f2613ca118c269de2836c76b7a5fb14a',
            'pack.comp_events_t': 'f155199e17424d838262d3b34c75972edba6f0a2861feba6880a2f9d1113e1f3',
            'pack.pos_band_scale': '41417cc7fcc1645d1c88596d431aafc56e0a0892dcedbb78835eb48b236ce224',
            'pack.pos_x_b0u3': '422633cdd1e101a82ed242beb092190176945065b5d723f1edc870f9e97b322e',
            'pack.pos_x_ends': 'e8bc8d36989111635313d07ed0600c56dbc648e95b224747d2151f22adff900a',
            'pack.pos_y_b0u3': 'fb6c1be03feeb367fcbcef9401aa2c78950943bce35dd5973a785e84962cad30',
            'pack.pos_y_ends': '02ca99081e85d32e156f2ac495ed56c414dec620dec012440bf05a43c1d348ba',
            'pack.pos_z_b0u3': '4adc527e2079ed51e7a544b1e3b28a84384996773369223c64fe8485cd6dc0d3',
            'pack.pos_z_ends': '70195fe86bd9ce88e10998c64a9088e6b309305e5cc753a40c2fb79381cfd11b',
            'pack.s1/blt_b0u3': '8649b0a74db1c114cf97a7bcf66a1915e34f8aacedc84e9b12a97fb3baa4b022',
            'pack.s1/blt_band_scale': '960bc5dcca06f7b9eeceacee2f013cd1e8b5e2876088949ff94134476df120f6',
            'pack.s1/blt_endpoint': 'c20f9eca84bacbbea58c8e875d805b82f8a8bd78478edf13e31ffdc5b674aa1d',
            'pack.s1/blt_start': '5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef',
            'pack.s1/comp_events_label': '6219bc3c9354a69765384e49c8fc2186d115e42b501b35035b6d9efdf44ac6d7',
            'pack.s1/comp_events_offsets': '58b21b231f196db5c6bee095e11cb2fba6fdb3cae9d71f99b25ba0f5fa7a89c7',
            'pack.s1/comp_events_t': '0e939c8f2273a41e81ab61a7d94677d03c9f4aa170d6f3855f76987d9dd3691b',
            'pack.s1/pos_band_scale': '2d02fe622ae535af793ccd43153f0fdb984c62295a5b862ddfba3935c1063940',
            'pack.s1/pos_x_b0u3': '81404b25a62c298daa29c1b8b596aa32745b4dfbe35e32d0556c9e27e1551d47',
            'pack.s1/pos_x_ends': '5fdcee2623fe60e330414a4b77055a9eb7c7710a4558e88862d47ffc15c9c9a1',
            'pack.s1/pos_y_b0u3': '031f350a7377b89dc5071350f15b17ad91b6e76c448f60ec239e90913c168a19',
            'pack.s1/pos_y_ends': '643ccdf1127f34dddef0850d5d84bf8e1d93436c153b5ddd25d0e14de4b6db16',
            'pack.s1/pos_z_b0u3': 'fcaee5caa03eb36262819c97eb5f80362d548ec8533371125711bf42445b4ca5',
            'pack.s1/pos_z_ends': 'df11b33e2c87763a3b43bddc95e8cfad99c09c8b378421134120c05fa52e076c',
            'pack.s1/susc_path_dct_b0u5': '4cad91dcf091aa5cd9eda5b875bba24df832ab77bac6faf3e6bb881739f27438',
            'pack.s1/susc_path_scale': '92612611199d20461aac217e30dfad0e970d200718cf3c03195e6157ef5ed84b',
            'pack.susc_path_dct_b0u5': 'a65683cac0140eed60dd729bec841503fdcaf902fee2cba5c47e04a02ba74523',
            'pack.susc_path_scale': 'd6cf33a4212eac565c50aec9bb6736a93a137899e9cff74edb7872d5409a2361',
            'walk.boundary_bands': '49510604f86e16c0864b74df65d4699bc52a89f0f0bc6af434212856364527f7',
            'walk.boundary_endpoint': '2e73f093fa1ec2780c74ad527bf685a61cc20daed0d013ea72d8d740cfb09803',
            'walk.comp_events': '577b3fdc18d970e1e35e60cc5ff83f128039255fde3e3ce12d88f9f718586eb7',
            'walk.compartment': 'cb856b0ed2572b0fd1263633f5cacf695b29a359cdfc18902c6494eecb5117b0',
            'walk.field_coeffs': 'c820f2b23e91b7db0acd928b3b2ae576d26625fd73ba0bd818f6a2700e0667a6',
            'walk.position_coeffs': '822eaecbb3181fc2fb7af221aace55971238ed6d8e02e01ae950e8f84468a6f2',
            'walk.qv_boundary': '8c064881b655fa7cc23f350565faa4e4ff9c9aad77871857c220cb293c0d0873',
            'walk.qv_field': '07b741baa3770a1a7bb6d4599816576dae668c2ffb17460e6e7a08567091dd4d',
            'walk.qv_field_increments': '190e494486c584d59bbb9481b2f3d4360cafeb859599609e71abe9d5c419d3ff',
            'walk.qv_positions': '9d8a73245fcf066da7faeebefde3a80292eb581e208d0e67c09559c2e5765556',
        },
    },
}


@functools.lru_cache(maxsize=None)
def _plain():
    w, env = _walk()
    return w, env, _pack(w, env)


@functools.lru_cache(maxsize=None)
def _grouped(G_=G, labels=tuple(LABELS)):
    from dmipy_sim.fields.groups import FieldGroups
    w, env = _walk(groups=FieldGroups(np.array(labels), G_))
    return w, env, _pack(w, env)


def _encode(w, pk, window=0, **kw):
    from dmipy_sim.replay.group_field import encode_group_field
    host = pk.meta["compression"]["channels"]["susc_field_basis"] if window == 0 else None
    if host is None:
        host = pk.window(window).meta["compression"]["channels"]["susc_field_basis"]
    idx = w.first_walker + np.arange(w.position_coeffs.shape[0])
    return encode_group_field(w.group_field_coeffs[:, window], host, seed=DITHER_SEED, walker_index=idx, window=window,
                              channel_names=w.field_basis.channel_names, **kw), host, idx


# ------------------------------------------------------------------------------------------------------------- (a)
def test_without_a_map_the_walk_is_the_bits_before_the_feature():
    import jax
    import jaxlib
    from tests.recorded_bits import canary
    build = (jax.__version__, jaxlib.__version__)
    if build not in BASE_HASHES:
        pytest.skip(f"(a)'s reference is recorded for {sorted(BASE_HASHES)}; this is jax / jaxlib {build}")
    fam = canary()
    if fam not in BASE_HASHES[build]:
        pytest.skip(f"(a)'s reference is recorded for CPU families {sorted(BASE_HASHES[build])}; this host's canary is {fam}")
    w, env, pk = _plain()
    assert w.group_field_coeffs is None
    got, want = _hashes(w, pk), BASE_HASHES[build][fam]
    assert got == want, sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))


# ------------------------------------------------------------------------------------------------------------- (b)
def test_with_a_map_the_ordinary_channels_and_the_total_are_the_bits_without_one():
    from dmipy_sim.replay.group_field import coupling_digest
    wa, _, pa = _plain()
    wb, _, pb = _grouped()
    # the coupling digest first: what a member compares against its host row at write and at read
    np.testing.assert_array_equal(coupling_digest(pb.arrays), coupling_digest(pa.arrays))
    for k in WALK_ARRAYS:
        a, b = getattr(wa, k), getattr(wb, k)
        assert (a is None) == (b is None), k
        if a is not None:
            assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), k
    for x, y in zip((wa.comp_events.offsets, wa.comp_events.t, wa.comp_events.label),
                    (wb.comp_events.offsets, wb.comp_events.t, wb.comp_events.label)):
        np.testing.assert_array_equal(x, y)
    assert sorted(pa.arrays) == sorted(pb.arrays)
    for k in pa.arrays:                                         # every host tensor, the field channel included
        assert np.asarray(pa.arrays[k]).tobytes() == np.asarray(pb.arrays[k]).tobytes(), k
    assert wb.group_field_coeffs.shape == (N, 2, G, K_C3, 12)
    assert wb.work["field_groups"]["sha256"] and wb.work["field_groups"]["counts"][3] == 2


def test_the_coupling_digest_reads_every_ordinary_channel_of_one_walker():
    """One byte changed in one walker's row of any digested tensor changes that walker's digest and no other's;
    a changed shared scale table changes every walker's; the field channel is not read."""
    from dmipy_sim.replay.group_field import _coupling_names, coupling_digest
    _, _, pk = _plain()
    arrays = {k: np.array(v) for k, v in pk.arrays.items()}
    base = coupling_digest(arrays)
    assert base.dtype == np.uint64 and len(np.unique(base)) == N
    walker, shared = _coupling_names(arrays)
    assert {k.split("/")[-1].split("_b")[0] for k in walker} >= {"pos_x", "pos_y", "pos_z", "blt"}
    assert any(k.endswith("_ends") for k in walker) and any("blt_endpoint" in k for k in walker)
    assert not any("susc" in k for k in walker + shared) and shared
    for k in walker:
        a = arrays[k]
        mod = dict(arrays)
        b = a.copy()
        b.reshape(N, -1).view(np.uint8)[7, 0] ^= 1
        mod[k] = b
        d = coupling_digest(mod)
        assert d[7] != base[7] and np.array_equal(np.delete(d, 7), np.delete(base, 7)), k
    mod = dict(arrays)
    mod[shared[0]] = arrays[shared[0]] * np.float32(1.0000001)
    assert np.all(coupling_digest(mod) != base)
    mod = dict(arrays)
    k = next(k for k in arrays if "susc_path" in k and "scale" not in k)
    mod[k] = arrays[k] ^ np.uint8(1) if arrays[k].dtype == np.uint8 else arrays[k] + 1
    np.testing.assert_array_equal(coupling_digest(mod), base)


# ------------------------------------------------------------------------------------------------------------- (c)
def test_the_decoded_groups_sum_to_the_decoded_total_within_the_two_steps():
    from dmipy_replay.replay.field import susc_path_coeffs
    from dmipy_sim.replay.group_field import GROUP_SUM_RTOL, check_group_sum, decode_group_field
    wb, _, pb = _grouped()
    assert check_group_sum(wb.field_coeffs, wb.group_field_coeffs) <= 1.0
    for win in range(2):
        pw = pb if win == 0 else pb.window(win)
        (arrays, meta), host, idx = _encode(wb, pb, window=win)
        dec = decode_group_field(arrays, meta, walker_index=idx)                      # (n, G, n_st, K)
        tot, names = susc_path_coeffs(pw.arrays, host)                                 # (n, 12, K) canonical order
        tot = np.asarray(tot, np.float64)[:, [list(names).index(c) for c in host["channels"]], :]
        s_tot = np.asarray(pw.arrays["susc_path_scale"], np.float64)                    # (n_st, K): the host's step
        s_g = np.asarray(arrays["group_field_scale"], np.float64)                       # (G, n_st, K)
        exact = np.transpose(np.asarray(wb.field_coeffs[:, win], np.float64)[:, :host["K"], :], (0, 2, 1))
        exact = exact[:, [list(wb.field_basis.channel_names).index(c) for c in host["channels"]]]
        reorder = GROUP_SUM_RTOL * np.abs(exact).max(axis=2, keepdims=True) * (1 + G)
        bound = 0.5 * s_tot[None] + 0.5 * s_g.sum(axis=0)[None] + reorder
        err = np.abs(dec.sum(axis=1) - tot)
        assert np.all(err <= bound), float((err / bound).max())
        assert (err / bound).max() > 1e-3                                              # the bound is not vacuous
        # each group alone is within its own stated step of its float modes
        g_exact = np.transpose(np.asarray(wb.group_field_coeffs[:, win], np.float64)[:, :, :host["K"], :], (0, 1, 3, 2))
        g_exact = g_exact[:, :, [list(wb.field_basis.channel_names).index(c) for c in host["channels"]]]
        assert np.all(np.abs(dec - g_exact) <= 0.5 * s_g[None] * (1 + 1e-6))


def test_the_groups_are_the_walks_of_their_sources_alone():
    """The independent oracle of each group's VALUES: a walk whose field is the group's sources alone (the same
    cell, seed and walkers) has as its total field modes the group's modes, to float32 reordering; an empty group is
    zero. A source in the wrong group fails it by the source's whole field."""
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.group_field import GROUP_SUM_RTOL
    wb, _, _ = _grouped()
    full = wb.field_basis
    for g in range(G):
        sel = np.flatnonzero(LABELS == g)
        got = np.asarray(wb.group_field_coeffs[:, :, g], np.float64)
        if sel.size == 0:
            assert not got.any(), g
            continue
        sub = HollowCylinderField(full.centers[sel], full.inner_radii[sel], full.outer_radii[sel], L=full.L, read="exact")
        ws, _ = _walk(field=sub)
        np.testing.assert_array_equal(ws.position_coeffs, wb.position_coeffs)
        want = np.asarray(ws.field_coeffs, np.float64)
        scale = np.abs(want).max(axis=2, keepdims=True) + np.abs(got).max(axis=2, keepdims=True)
        assert np.all(np.abs(got - want) <= GROUP_SUM_RTOL * scale), g
        assert np.abs(want).max() > 0


# ------------------------------------------------------------------------------------------------------------- (d)
def _near_equal(n=20000, G_=2, K_=8, seed=0):
    """Synthetic group modes: walker 0 sets each element's scale, every other walker holds a value a fixed fraction
    of a step off the grid, plus noise far below a step (the shared-rounding case)."""
    rng = np.random.default_rng(seed)
    x = np.empty((n, G_, K_, 12))
    x[0] = 1.0
    x[1:] = 0.4 * (1.0 / (2 ** 4 - 1.5)) * 1.0 + 0.137 + rng.normal(0, 1e-7, (n - 1, G_, K_, 12))
    host = dict(K=K_, T=1.0, channels=["iso_local", "iso_P_xx", "aniso_G_xy"], container=[{"modes": [0, K_], "bits": 5}])
    return x, host


@pytest.mark.parametrize("subtract", [True, False])
def test_the_dither_leaves_no_coherent_offset_over_near_equal_walkers(subtract):
    from dmipy_sim.replay.group_field import decode_group_field, encode_group_field
    x, host = _near_equal()
    n = x.shape[0]
    idx = np.arange(n) + 1000
    arrays, meta = encode_group_field(x, host, seed=DITHER_SEED, walker_index=idx)
    dec = decode_group_field(arrays, meta, walker_index=idx, subtract=subtract)
    ch = [0, 1, 9]
    err = dec[1:] - np.transpose(x[1:][..., ch], (0, 1, 3, 2))                      # (n-1, G, n_st, K)
    s = np.asarray(arrays["group_field_scale"], np.float64)
    var = (1 / 12 if subtract else 1 / 6) * s ** 2
    z = err.mean(axis=0) / np.sqrt(var / (n - 1))                                  # each element's mean error in SEs
    assert np.abs(z).max() < 5.0, float(np.abs(z).max())                        # 48 elements: P(|z| > 5) ~ 3e-5
    assert np.abs(err).max() <= (0.5 if subtract else 1.0) * s.max() * (1 + 1e-9)
    # the same values rounded without the dither: every walker shares one offset, many SEs from zero
    a0, m0 = encode_group_field(x, host, seed=DITHER_SEED, walker_index=idx, dither_on=False)
    e0 = decode_group_field(a0, m0, walker_index=idx)[1:] - np.transpose(x[1:][..., ch], (0, 1, 3, 2))
    assert np.abs(e0.mean(axis=0) / np.sqrt(var / (n - 1))).min() > 50


def test_the_dither_is_a_counter_hash_of_the_walker():
    """A walker's dither depends on the seed, its index and the window, not on the batch it was encoded with."""
    from dmipy_sim.replay.group_field import dither
    a = dither(7, np.arange(100), 1, (16, 8, 4))
    b = dither(7, np.arange(40, 60), 1, (16, 8, 4))
    np.testing.assert_array_equal(a[40:60], b)
    assert not np.array_equal(dither(8, np.arange(100), 1, (16, 8, 4)), a)
    assert not np.array_equal(dither(7, np.arange(100), 0, (16, 8, 4)), a)
    assert a.min() >= -0.5 and a.max() < 0.5 and abs(a.mean()) < 0.01 and abs(a.var() - 1 / 12) < 0.01


# ------------------------------------------------------------------------------------------------------------- (e)
def test_one_group_reproduces_the_total():
    from dmipy_sim.replay.group_field import check_group_sum
    w1, _, p1 = _grouped(1, (0, 0, 0))
    wa, _, pa = _plain()
    np.testing.assert_array_equal(w1.field_coeffs, wa.field_coeffs)
    one = np.asarray(w1.group_field_coeffs[:, :, 0], np.float64)
    tot = np.asarray(wa.field_coeffs, np.float64)
    ulp = np.spacing(np.abs(tot).max(axis=2, keepdims=True).astype(np.float32)).astype(np.float64)
    assert np.all(np.abs(one - tot) <= 64 * ulp), float((np.abs(one - tot) / ulp).max())
    assert check_group_sum(wa.field_coeffs, w1.group_field_coeffs) <= 1.0


# ---------------------------------------------------------------------------------------------------------- refusals
def test_a_map_is_refused_where_it_cannot_split_the_field():
    from dmipy_sim.fields.groups import FieldGroups
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.group_field import check_group_sum
    with pytest.raises(ValueError, match=r"in \[0, 16\)"):
        FieldGroups(np.array([0, 16, 1]), 16)
    fb = HollowCylinderField.of(_cell())
    with pytest.raises(ValueError, match="one label per source"):
        FieldGroups(np.array([0, 1, 2, 3]), 16).check_basis(fb)               # one per OBJECT is not the map
    nf = HollowCylinderField(fb.centers, fb.inner_radii, fb.outer_radii, L=fb.L, read="near_far", order=4, near_cells=1)
    with pytest.raises(ValueError, match="near / far"):
        FieldGroups(LABELS, 16).check_basis(nf)
    t = np.ones((2, 1, 3, 12))
    g = np.zeros((2, 1, 2, 3, 12)); g[:, :, 0] = 1.0
    assert check_group_sum(t, g) == 0.0
    g[1, 0, 1, 2, 5] = 1e-3                                                      # a stray share: refused by name
    with pytest.raises(ValueError, match="group_sum"):
        check_group_sum(t, g)
