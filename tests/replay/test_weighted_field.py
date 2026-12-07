"""Weighted susceptibility channels on connected walks."""
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from struct import pack

import numpy as np
import pytest


D = 2e-9
R = 2e-6
L = 4.4 * R
OUTER = R * np.array([1., .8, 1., .9])
CENTRES = R * np.array([[0., 0.], [2.2, 0.], [0., 2.2], [2.2, 2.2]])
RATIO = np.array([.7, 1., .7, .75])
N, H, K = 40, 6.25e-5, 4
K_POSITION = 3
MASK = np.arange(N) % 4 == 1
ARRAYS = ("position_coeffs", "boundary_endpoint", "boundary_bands", "compartment", "field_coeffs",
          "qv_field", "qv_field_increments", "qv_positions", "qv_boundary", "raw_positions", "raw_field")


def cell(*, static=False):
    from dmipy_sim import Compartments, Pool
    from dmipy_sim.geometry import PackedMyelinatedCylinders

    return PackedMyelinatedCylinders(OUTER * RATIO, RATIO, CENTRES, L, N_max=4, kappa_inner=0.,
                                     kappa_outer=np.zeros(4) if static else np.array([0., 4e-5, 0., 0.]),
                                     compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=0.), extra=Pool(D=D)),
                                     split_lumens=True, seed_pools=("extra",) if static else ("extra", "intra_exchanging"))


def run_walk(*, geometry=None, **kwargs):
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.compression import certificate_settings
    from tests._envelope import walk_envelope

    geometry = cell() if geometry is None else geometry
    env = walk_envelope(of=geometry.spec)
    settings = dict(field_basis=HollowCylinderField.of(geometry, read="exact"), K_c3=K,
                    field_read_interval=H, K=K_POSITION, envelope=certificate_settings(env), f_band=float(env.band_hz),
                    window_T=4 * H, seed=3, require_gpu=False, block_order=0, events_capacity=24,
                    raw_subset=N)
    return _walk_geometry(N, D, geometry, 8 * H, H, **(settings | kwargs)), env


def make_pack(walk, env, **kwargs):
    from dmipy_sim.replay.bank import build_replay_pack

    return build_replay_pack(walk, id="weighted-field-fixture", license="CC0-1.0", citation="test fixture",
                             envelope=env, position_container=((K_POSITION, 12),),
                             field_container=((2, 10), (K, 16)), **kwargs)


def array_digests(walk, pack):
    arrays = {f"walk.{name}": getattr(walk, name) for name in ARRAYS}
    arrays.update({f"pack.{name}": a for name, a in pack.arrays.items()})
    return {name: sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for name, a in arrays.items() if a is not None}


def assert_same_bits(actual, expected, name):
    a, b = np.asarray(actual), np.asarray(expected)
    assert a.dtype == b.dtype and a.shape == b.shape, name
    assert a.tobytes() == b.tobytes(), name


def caller_weights(radii, dataset_id="synthetic-cylinder-cell"):
    """Build the caller's signed hash buckets and radius moments on a public synthetic fixture."""
    W = np.zeros((len(radii), 15))
    for i in range(len(radii)):
        bucket = int.from_bytes(sha256(f"{dataset_id}|g-group/2|{i}".encode()).digest()[:8], "big") % 12
        W[i, bucket] = 1. if sha256(f"{dataset_id}|g-sign/2|{i}".encode()).digest()[0] & 1 else -1.
    x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    W[:, 12:] = np.polynomial.legendre.legvander(x, 3)[:, 1:]
    return W


@lru_cache(maxsize=1)
def ordinary():
    return run_walk()


@lru_cache(maxsize=1)
def weighted():
    field = ordinary()[0].field_basis
    W = caller_weights(field.outer_radii)
    walk, env = run_walk(field_weights=W, field_mask=MASK, field_partition=tuple(range(12)))
    return walk, env, W


def test_native_subset_and_roundtrip(tmp_path):
    from dmipy_replay import read_rpk
    from dmipy_sim.coefficient_walk import CoefficientWalk
    from dmipy_sim.replay.bank import merge_packs
    from dmipy_sim.replay.weighted_field import SEEDS, decode_weighted_field, encode_walk_field

    base, _ = ordinary()
    walk, env, W = weighted()
    assert walk.weighted_field_coeffs.nbytes == MASK.sum() * 2 * 15 * 2 * K * np.dtype("float32").itemsize
    for name in ARRAYS:
        assert_same_bits(getattr(walk, name), getattr(base, name), name)
    for name in ("offsets", "t", "label"):
        assert_same_bits(getattr(walk.comp_events, name), getattr(base.comp_events, name), name)
    np.testing.assert_array_equal(walk.weighted_field_rows, np.flatnonzero(MASK))
    path = tmp_path / "walk.safetensors"
    walk.save(path)
    restored = CoefficientWalk.load(path)
    take = restored.take([5, 3, 1])
    np.testing.assert_array_equal(take.weighted_field_rows, [0, 2])
    np.testing.assert_array_equal(take.weighted_field_indices, [5, 1])
    np.testing.assert_array_equal(take.window(1).weighted_field_coeffs, walk.weighted_field_coeffs[[1, 0], 1:2])
    pack_path = tmp_path / "weighted.rpk"
    make_pack(restored, env, out_path=str(pack_path))
    pack = read_rpk(pack_path)
    rec = pack.meta["compression"]["channels"]["weighted_field"]
    for i, meta in enumerate(rec["windows"]):
        prefix = "" if i == 0 else f"s{i}/"
        arrays = {name[len(prefix):]: data for name, data in pack.arrays.items()
                  if name.startswith(prefix + "weighted_field")}
        decoded = decode_weighted_field(dict(arrays, **{SEEDS: pack.arrays[SEEDS]}), meta, walker_index=pack.arrays["weighted_field_indices"],
                                        expected_weights=W)
        expected = walk.weighted_field_coeffs[:, i]
        assert decoded.shape == expected.shape
        assert np.all(np.abs(decoded - expected) <= .5 * arrays["weighted_field_scale"])
        assert arrays["weighted_field_b0u10"].shape == (MASK.sum(), 15, 2, 3)
    np.testing.assert_array_equal(pack.arrays["weighted_field_rows"], np.flatnonzero(MASK))
    host = pack.meta["compression"]["channels"]["susc_field_basis"]
    isolated, descriptor = encode_walk_field(restored.window(1), host, window=0)
    assert descriptor["dither"]["window"] == 1
    for name, array in isolated.items():
        np.testing.assert_array_equal(array, pack.arrays[f"s1/{name}"])
    unweighted_pack = make_pack(base, env)
    for name, array in unweighted_pack.arrays.items():
        assert_same_bits(pack.arrays[name], array, name)
    merged = merge_packs([pack], id="weighted-merge")
    for name in pack.arrays:
        if name.split("/")[-1].startswith("weighted_field_"):
            assert_same_bits(merged.arrays[name], pack.arrays[name], name)


def test_indicators_and_ones():
    from dmipy_sim.fields.weighted import check_modes, host_components, indicator_weights

    indicators = indicator_weights([0, 1, 2], 3)
    fractional = np.array([-.25, .6, -1.3])
    W = np.column_stack((indicators, np.ones(3), fractional))
    walk, _ = run_walk(field_weights=W, field_mask=MASK, field_partition=[0, 1, 2], block_order=3)
    modes = walk.weighted_field_coeffs
    total = walk.field_coeffs[MASK].swapaxes(-2, -1)
    compact_total = np.stack((-2 * total[..., 1, :], 2 * total[..., 3, :]), axis=-2)
    assert_same_bits(modes[:, :, 3], compact_total, "all-ones column")
    check_modes(host_components(modes[:, :, :3].sum(axis=2)), total, "indicator partition")
    oracle = np.einsum("rwscm,s->rwcm", modes[:, :, :3], fractional)
    check_modes(modes[:, :, 4], oracle, "signed fractional column")


def test_signed_and_legendre_against_direct_quadrature(x64):
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.compression import block_table

    walk, _, W = weighted()
    assert set(W[:, 12]) == {-1., 1.}
    basis = walk.field_basis
    points = walk.raw_positions[MASK]
    sources = []
    for i, center in enumerate(basis.centers):
        one = HollowCylinderField([center], basis.inner_radii[i:i+1], basis.outer_radii[i:i+1], L=basis.L)
        sources.append(one.channels(points.reshape(-1, 3), dtype=np.float64).reshape(*points.shape[:2], 12))
    direct = np.einsum("srtc,sw->rtwc", np.asarray(sources), W)
    means = (direct[:, :-1] + direct[:, 1:]) / 2
    table = block_table(1., K, K-1, 0)[:, :, 0]
    mode = np.einsum("rbwc,bm->rwmc", means[:, :K], table) * H / np.sqrt(K * H)
    mode[:, :, 1:] *= np.sqrt(2.)
    expected = np.stack((-2 * mode[..., 1], 2 * mode[..., 3]), axis=-2)
    np.testing.assert_allclose(walk.weighted_field_coeffs[:, 0], expected, atol=np.max(np.abs(expected)) * 2**-13, rtol=0)


def test_weight_binding_and_map_at_write(monkeypatch):
    import dmipy_sim.replay.weighted_field as codec

    walk, env, W = weighted()
    pack = make_pack(walk, env)
    rec = pack.meta["compression"]["channels"]["weighted_field"]["windows"][0]
    codec.check_weight_rule(rec, W)
    for change in ("permute", "perturb", "flip_sign"):
        mutated = W.copy()
        if change == "permute":
            mutated[:, 12] = mutated[::-1, 12]
        elif change == "perturb":
            mutated[0, 12] += 0.1
        else:
            mutated[0, :12] *= -1
            np.testing.assert_array_equal(np.abs(mutated[:, :12]), np.abs(W[:, :12]))
        with pytest.raises(ValueError, match="weighted_field_weights"):
            codec.check_weight_rule(rec, mutated)

    project = codec.host_components

    def wrong_sign(compact):
        result = project(compact)
        result[..., 3, :] *= -1
        return result

    monkeypatch.setattr(codec, "host_components", wrong_sign)
    with pytest.raises(ValueError, match="weighted_field_map"):
        make_pack(walk, env)


def test_dither_removes_coherent_rounding(monkeypatch):
    import dmipy_sim.replay.weighted_field as codec

    n = 4096
    keys = np.arange(n)
    x = np.full((n, 1, 2, 1), .6)
    x[0] = 1
    host = {"K": 1, "T": H, "bits": 8}
    sample = x[:1]
    reference = codec.host_components(sample)
    W = np.ones((1, 1))
    from dmipy_sim.fields.weighted import weight_digest

    def bias():
        arrays, meta = codec.encode_weighted_field(x, host, seed=42, walker_index=keys, window=0,
                                                   sample=sample, reference=reference)
        meta["weights"] = {"sha256": weight_digest(W)}
        decoded = codec.decode_weighted_field(arrays, meta, walker_index=keys, expected_weights=W)
        return abs(((decoded[1:] - x[1:]) / arrays["weighted_field_scale"][1:]).mean())

    limit = 5 / np.sqrt(12 * (n - 1))
    assert bias() < limit
    monkeypatch.setattr(codec, "dither", lambda seed, walker_index, window, shape: np.zeros((len(walker_index),) + shape))
    assert bias() > limit


@pytest.fixture
def weighted_field_baseline():
    path = Path(__file__).parent.parent / "data" / "weighted_field_baseline.json"
    return json.loads(path.read_text())


def test_thresholds_and_empty_subset(weighted_field_baseline):
    from dmipy_sim.fields.weighted import voxel_mask

    keys = np.arange(2 * N, dtype=np.uint32).reshape(N, 2)
    voxels = (np.arange(N) % 2).astype(np.int32)
    np.testing.assert_array_equal(voxel_mask(keys, voxels, [0, 2**64]), voxels == 1)
    selected = voxel_mask(keys, voxels, [2**63, 2**63])
    np.testing.assert_array_equal(np.flatnonzero(selected), weighted_field_baseline["half_threshold_rows"])

    words = (0x12345678, 0x90ABCDEF)
    digest = sha256(b"g-subset/1|" + pack("<II", *words)).digest()
    value = int.from_bytes(digest[:8], "big")
    big_endian_keys = np.array([words, words], dtype=">u4")
    np.testing.assert_array_equal(voxel_mask(big_endian_keys, [0, 1], [value, value + 1]), [False, True])

    W = np.ones((3, 1))
    walk, env = run_walk(field_weights=W, field_voxel_thresholds=[0, 0], start_voxel=voxels)
    assert walk.weighted_field_coeffs.shape == (0, 2, 1, 2, K)
    assert make_pack(walk, env).arrays["weighted_field_b0u10"].shape[0] == 0


def test_subset_independent_of_design_arm():
    from scipy.stats import chi2_contingency

    from dmipy_sim.fields.weighted import voxel_mask

    n = 4096
    keys = np.arange(2 * n, dtype=np.uint32).reshape(n, 2)
    # Assign the two reference-design arms using the high bit of the unprefixed key hash.
    arm = np.fromiter((sha256(pack("<II", *row)).digest()[0] >> 7 for row in keys), dtype=np.intp, count=n)
    selected = voxel_mask(keys, np.zeros(n, dtype=np.intp), [2**62])
    counts = np.zeros((2, 2), dtype=np.intp)
    np.add.at(counts, (selected.astype(np.intp), arm), 1)
    p = chi2_contingency(counts, correction=False).pvalue
    assert p > 1e-3, f"N={n}, selected × design arm counts={counts.tolist()}, p={p:.9g}"


def test_connected_only():
    with pytest.raises(ValueError, match="open plain lumens"):
        run_walk(field_weights=np.ones((3, 1)), field_mask=MASK, r0=np.zeros((N, 3), np.float32))


def test_sealed_lumen_signed_neighbours(x64):
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.fields.weighted import check_sealed_lumen_field
    from dmipy_sim.replay.weighted_field import decode_weighted_field

    walk, env, W = weighted()
    field = walk.field_basis
    at = np.c_[field.centers, np.zeros(len(field.centers))]
    per_source = []
    for i, center in enumerate(field.centers):
        one = HollowCylinderField([center], field.inner_radii[i:i+1], field.outer_radii[i:i+1], L=field.L)
        values = one.channels(at, np.float64)
        per_source.append(np.stack((-2 * values[:, 1], 2 * values[:, 3]), axis=-1))
    compact = np.einsum("src,sw->rwc", np.asarray(per_source), W)
    sources = np.arange(len(at))
    check_sealed_lumen_field(field, at, sources, W, compact)
    check_sealed_lumen_field(field, np.tile(at, (12, 1)), np.tile(sources, 12), W,
                             np.tile(compact, (12, 1, 1)))
    evidence = (at, sources, compact)
    pack = make_pack(walk, env, expected_field_weights=W, sealed_lumen_field=evidence)
    meta = pack.meta["compression"]["channels"]["weighted_field"]["windows"][0]
    decode_weighted_field(pack.arrays, meta, walker_index=walk.weighted_field_indices, expected_weights=W,
                          field=field, sealed_lumens=evidence)
    flipped = W.copy()
    flipped[0, :12] *= -1
    with pytest.raises(ValueError, match="weighted_field_pore"):
        check_sealed_lumen_field(field, at, sources, flipped, compact)
    with pytest.raises(ValueError, match="weighted_field_weights"):
        make_pack(walk, env, expected_field_weights=flipped)


def test_no_weights_matches_main_bits(weighted_field_baseline):
    import jax
    import jaxlib
    from tests.recorded_bits import canary

    # These bytes were generated by the unmodified producer at e0202be with this same public fixture.
    baseline = weighted_field_baseline
    if [jax.__version__, jaxlib.__version__] != baseline["jax"] or canary() != baseline["canary"]:
        pytest.skip("weighted field baseline is recorded for one JAX build and CPU arithmetic family")
    walk, env = ordinary()
    assert array_digests(walk, make_pack(walk, env)) == baseline["digests"]


def test_public_walk_uses_stratified_start_labels():
    from dmipy_replay.phantom import Grid
    from dmipy_sim import walk
    from dmipy_sim.spec.seeding import StratifiedByVoxel
    from tests._envelope import walk_envelope

    spec = cell().spec
    grid = Grid(shape=(2, 1, 1), voxel_size_m=(L / 2, L, L))
    draw = StratifiedByVoxel(grid, {"extra": 4, "intra_exchanging": 2})
    with pytest.warns(UserWarning, match="do not start at spatial equilibrium"):
        cw = walk(spec, T_max=4 * H, block_h=H, K=K_POSITION, block_order=0, K_c3=K,
                  field_read_interval=H, events_capacity=24, envelope=walk_envelope(of=spec),
                  seeding=draw, field_source_read="exact", field_weights=np.ones((3, 1)),
                  field_voxel_thresholds=[0, 2**64], require_gpu=False)
    assert np.unique(cw.start_voxel).tolist() == [0, 1]
    np.testing.assert_array_equal(cw.weighted_field_rows, np.flatnonzero(cw.start_voxel == 1))
    plain_lumen = next(pool.id for pool in spec.pools if pool.name == "intra_exchanging")
    assert plain_lumen in cw.compartment[cw.weighted_field_rows]
    total = cw.field_coeffs[cw.weighted_field_rows]
    compact_total = np.stack((-2 * total[..., 1], 2 * total[..., 3]), axis=-2)
    assert_same_bits(cw.weighted_field_coeffs[:, :, 0], compact_total, "single all-ones column")
