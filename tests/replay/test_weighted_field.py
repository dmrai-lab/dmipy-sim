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


def run_walk(*, geometry=None, n=N, **kwargs):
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
    return _walk_geometry(n, D, geometry, 8 * H, H, **(settings | kwargs)), env


TEST_HOST = dict(K=K, container=[dict(modes=[0, 2], bits=10), dict(modes=[2, K], bits=16)])


def field_plan(walk, **kwargs):
    from dmipy_sim.replay.weighted_field import plan_weighted_field

    coeffs = np.asarray(walk.weighted_field_coeffs)
    return plan_weighted_field(np.abs(coeffs).max(axis=1), TEST_HOST, seed=walk.seed,
                               a_max_source="pilot_max_abs_across_windows", **kwargs)


def make_pack(walk, env, **kwargs):
    from dmipy_sim.replay.bank import build_replay_pack

    if walk.weighted_field_coeffs is not None and "weighted_field_plan" not in kwargs:
        kwargs["weighted_field_plan"] = field_plan(walk)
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
    from dmipy_sim.replay.weighted_field import CODES, SEEDS, decode_weighted_field, encode_walk_field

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
    with pytest.raises(ValueError, match="weighted_field_plan"):
        make_pack(restored, env, weighted_field_plan=None)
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
        decoded = decode_weighted_field(dict(arrays, **{SEEDS: pack.arrays[SEEDS]}), rec,
                                        walker_index=pack.arrays["weighted_field_indices"], expected_weights=W, window=i)
        expected = walk.weighted_field_coeffs[:, i]
        assert decoded.shape == expected.shape
        assert np.all(np.abs(decoded - expected) <= .5 * np.asarray(rec["steps"]))
        assert arrays[CODES].shape == (MASK.sum(), 15 * 2 * (2 * 10 + 2 * 16) // 8)
        assert "steps" not in meta
    np.testing.assert_array_equal(pack.arrays["weighted_field_rows"], np.flatnonzero(MASK))
    host = pack.meta["compression"]["channels"]["susc_field_basis"]
    isolated, descriptor = encode_walk_field(restored.window(1), host, rec, window=0)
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
    plan = codec.plan_weighted_field(sample, host, seed=6)
    W = np.ones((1, 1))
    from dmipy_sim.fields.weighted import weight_digest

    def bias():
        arrays, meta = codec.encode_weighted_field(x, host, plan, seed=42, walker_index=keys, window=0,
                                                   sample=sample, reference=reference)
        meta["weights"] = {"sha256": weight_digest(W)}
        decoded = codec.decode_weighted_field(arrays, dict(plan, windows=[meta]), walker_index=keys, expected_weights=W)
        return abs(((decoded[1:] - x[1:]) / np.asarray(plan["steps"])).mean())

    limit = 5 / np.sqrt(12 * (n - 1))
    assert bias() < limit
    monkeypatch.setattr(codec, "dither", lambda seed, walker_index, window, shape: np.zeros((len(walker_index),) + shape))
    assert bias() > limit


def test_dither_attenuation_matches_quantisation(record_property):
    from dmipy_sim.replay.weighted_field import dither_attenuation

    coefficients = np.array([0.61, -0.37, 0.14, 0.53])
    weights = np.array([1.25, -0.75, 0.0, 0.5])
    step_scales = np.array([0.45, 0.90, 1.0, 1.5])
    steps = step_scales[:, None] * np.array([0.8, 0.6, 1.1, 0.8])
    attenuation = dither_attenuation(steps, weights)
    rng = np.random.default_rng(42)
    # |phase error| <= 1.3875, so cos(phase error) has range < 0.82.
    # With this sample count, four SE is at most 0.007 by the range bound.
    n = 65_536
    for scale, step, expected in zip(step_scales, steps, attenuation, strict=True):
        dither = rng.uniform(-0.5, 0.5, size=(n, coefficients.size))
        codes = np.rint(coefficients / step + dither)
        decoded = (codes - dither) * step
        # Symmetry makes the mean imaginary part zero.
        samples = np.cos(np.sum((decoded - coefficients) * weights, axis=-1))
        mc = samples.mean()
        se = samples.std(ddof=1) / np.sqrt(n)
        comparison = dict(scale=scale, steps=step.tolist(), formula=expected, mc=mc, se=se)
        record_property(f"dither_attenuation_{scale:g}", json.dumps(comparison))
        assert abs(mc - expected) <= 4 * se, comparison


@pytest.fixture(scope="module")
def fixed_field_case():
    from dmipy_sim.replay.weighted_field import plan_weighted_field

    host = dict(K=4, T=H, container=[dict(modes=[0, 1], bits=3), dict(modes=[1, 2], bits=5),
                                     dict(modes=[2, 4], bits=6)])
    peak = np.array([1., 2., 1.5, 2.5])[None, None, :] * np.array([1., .5, 2.])[:, None, None]
    peak = peak * np.array([1., .75])[None, :, None]
    rng = np.random.default_rng(59)
    pilot = np.stack([peak, -peak])
    coeffs = rng.uniform(-.45, .45, (2, N, 3, 2, K)) * peak
    plan = plan_weighted_field(pilot, host, seed=59)
    return coeffs, pilot, host, plan


def encode_fixed(coeffs, host, plan, indices, window=0):
    from dmipy_sim.fields.weighted import host_components, weight_digest
    from dmipy_sim.replay.weighted_field import encode_weighted_field

    weights = np.eye(coeffs.shape[1])
    sample = coeffs[:4]
    arrays, record = encode_weighted_field(coeffs, host, plan, seed=23, walker_index=indices,
                                          window=window, sample=sample, reference=host_components(sample))
    record["weights"] = dict(sha256=weight_digest(weights))
    return arrays, dict(plan, windows=[record]), weights


def test_fixed_steps_round_trip(fixed_field_case, record_property):
    from dmipy_sim.replay.weighted_field import decode_weighted_field

    coeffs, _, host, plan = fixed_field_case
    steps = plan["steps"]
    assert steps.dtype == np.float64
    assert steps.shape == (3, 2, K)
    maxima = np.zeros(steps.shape)
    for window, original in enumerate(coeffs):
        indices = np.arange(len(original))
        arrays, channel, weights = encode_fixed(original, host, plan, indices, window)
        decoded = decode_weighted_field(arrays, channel, walker_index=indices, expected_weights=weights)
        maxima = np.maximum(maxima, np.max(np.abs(decoded - original) / steps, axis=0))
    by_range = np.stack([maxima[..., k0:k1].max(axis=(1, 2))
                         for k0, k1 in (r["modes"] for r in plan["bits"])], axis=1)
    record_property("max_error_over_step_by_column_and_range", json.dumps(by_range.tolist()))
    assert np.all(maxima <= .5), by_range
    for c, bounds in enumerate(plan["error"]["per_column"]):
        assert bounds["half_step_max"] == steps[c].max() / 2
        assert bounds["variance_max"] == pytest.approx((steps[c] ** 2 / 12).max())
    assert plan["pilot"]["seed"] == 59
    assert plan["pilot"]["n_walkers"] == 2
    assert plan["pilot"]["headroom"] == 1.25


@pytest.mark.parametrize("cut", [1, 20, 39])
def test_fixed_sparse_codes_are_shard_independent(fixed_field_case, cut):
    from dmipy_sim.replay.weighted_field import CODES

    coeffs, _, host, plan = fixed_field_case
    indices = np.flatnonzero(np.arange(N) % 5 != 2)
    for window, original in enumerate(coeffs):
        full, _, _ = encode_fixed(original[indices], host, plan, indices, window)
        parts = [encode_fixed(original[rows], host, plan, rows, window)[0][CODES]
                 for rows in (indices[indices < cut], indices[indices >= cut])]
        assert_same_bits(np.concatenate(parts), full[CODES], f"split at {cut}, window {window}")


def test_fixed_steps_code_bytes(fixed_field_case):
    from dmipy_sim.replay.weighted_field import CODES, ESCAPE_INDEX, ESCAPE_VALUE

    coeffs, _, host, plan = fixed_field_case
    indices = np.flatnonzero(np.arange(N) % 5 != 2)
    baselines = (
        "db253185d1ad3b2123b4f2efb89168e143ad6f3c7801ec773b026ace70baa358",
        "1f8451d2c669b6f174f1c235fe3d221c91d7c5ceee1942336c828d19da150800",
    )
    for window, (original, digest) in enumerate(zip(coeffs, baselines, strict=True)):
        arrays, channel, _ = encode_fixed(original[indices], host, plan, indices, window)
        expected_bits = len(indices) * original.shape[1] * 2 * sum(
            (k1 - k0) * r["bits"] for r in plan["bits"] for k0, k1 in [r["modes"]])
        assert set(arrays) == {CODES, ESCAPE_INDEX, ESCAPE_VALUE}
        assert arrays[CODES].dtype == np.uint8
        assert 8 * arrays[CODES].nbytes == expected_bits
        assert sha256(arrays[CODES].tobytes()).hexdigest() == digest
        assert channel["windows"][0]["escapes"] == 0
        assert_same_bits(arrays[ESCAPE_INDEX], np.empty((0, 4), np.int64), ESCAPE_INDEX)
        assert_same_bits(arrays[ESCAPE_VALUE], np.empty(0, np.float64), ESCAPE_VALUE)


@pytest.fixture
def escape_case(fixed_field_case, monkeypatch):
    import dmipy_sim.replay.weighted_field as codec

    coeffs, pilot, host, plan = fixed_field_case
    monkeypatch.setattr(codec, "SLICE_BYTES", 400)
    x = coeffs[0].copy()
    keys = np.array([[10, 0, 1, 3], [10, 1, 0, 1], [11, 2, 0, 0]], dtype=np.int64)
    locations = tuple(keys.T)
    reach = pilot[0] * plan["pilot"]["headroom"]
    x[locations] = 10 * reach[tuple(keys[:, 1:].T)]
    x[10, 0, 1, 3] = np.nextafter(-x[10, 0, 1, 3], -np.inf)
    walkers = np.arange(100, 100 + N)
    arrays, channel, weights = encode_fixed(x, host, plan, walkers)
    return x, keys, arrays, channel, weights, walkers


def test_weighted_field_escape_round_trip(escape_case, fixed_field_case):
    from dmipy_sim.replay.weighted_field import CODES, ESCAPE_INDEX, ESCAPE_VALUE, decode_weighted_field

    x, keys, arrays, channel, weights, walkers = escape_case
    locations = tuple(keys.T)
    assert channel["windows"][0]["escapes"] == len(keys)
    assert_same_bits(arrays[ESCAPE_INDEX], keys, ESCAPE_INDEX)
    assert_same_bits(arrays[ESCAPE_VALUE], x[locations], ESCAPE_VALUE)
    decoded = decode_weighted_field(arrays, channel, walker_index=walkers, expected_weights=weights)
    assert_same_bits(decoded[locations], x[locations], "decoded escapes")

    original, _, host, plan = fixed_field_case
    plain, legacy, _ = encode_fixed(original[0], host, plan, walkers)
    del legacy["windows"][0]["escapes"]
    ordinary = decode_weighted_field({CODES: plain[CODES]}, legacy, walker_index=walkers, expected_weights=weights)
    keep = np.ones(x.shape, dtype=bool)
    keep[locations] = False
    assert_same_bits(decoded[keep], ordinary[keep], "non-escaped coefficients")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_weighted_field_refuses_nonfinite_stored_escapes(escape_case, value):
    from dmipy_sim.replay.weighted_field import ESCAPE_VALUE, decode_weighted_field

    _, _, arrays, channel, weights, walkers = escape_case
    arrays[ESCAPE_VALUE][0] = value
    with pytest.raises(ValueError, match="weighted_field_escape_nonfinite"):
        decode_weighted_field(arrays, channel, walker_index=walkers, expected_weights=weights)


@pytest.mark.parametrize("escape_rows", [0, 1])
def test_pack_writer_states_requirement_from_stored_escape_rows(tmp_path, escape_rows):
    from dmipy_replay.replay.container import read_safetensors, write_safetensors
    from dmipy_replay.replay.features import WEIGHTED_FIELD_ESCAPE_CONTRACT, WEIGHTED_FIELD_ESCAPES
    from dmipy_sim.replay.container import write_rpk

    metadata = {"id": "test", "escape_requested": True,
                "compression": {"channels": {"weighted_field": {"windows": [{"escapes": 1}]}}}}
    tensors = {"weighted_field_codes_escape_index": np.zeros((escape_rows, 4), np.int64),
               "weighted_field_codes_escape_value": np.ones(escape_rows, np.float64)}
    path = tmp_path / "written.rpk"
    write_rpk(path, tensors, metadata)
    if escape_rows:
        _, header = read_safetensors(path)
        written = json.loads(header["rpk"])
        assert written["requires"] == [WEIGHTED_FIELD_ESCAPES]
        assert written[WEIGHTED_FIELD_ESCAPE_CONTRACT] is True
    else:
        previous = tmp_path / "previous.rpk"
        write_safetensors(previous, tensors, {"rpk": json.dumps(metadata)})
        assert path.read_bytes() == previous.read_bytes()


@pytest.mark.parametrize("reason", ["missing", "unused", "count_mismatch", "order", "duplicate"])
def test_weighted_field_escape_refusals(escape_case, reason):
    from dmipy_sim.replay.weighted_field import ESCAPE_INDEX, ESCAPE_VALUE, decode_weighted_field

    _, keys, arrays, channel, weights, walkers = escape_case
    if reason == "missing":
        arrays[ESCAPE_INDEX] = keys[1:]
        arrays[ESCAPE_VALUE] = arrays[ESCAPE_VALUE][1:]
        channel["windows"][0]["escapes"] -= 1
    elif reason == "unused":
        arrays[ESCAPE_INDEX] = keys.copy()
        arrays[ESCAPE_INDEX][0, 0] -= 1
    elif reason == "count_mismatch":
        arrays[ESCAPE_VALUE] = arrays[ESCAPE_VALUE][1:]
    elif reason == "order":
        arrays[ESCAPE_INDEX] = keys[::-1]
    else:
        arrays[ESCAPE_INDEX] = keys[[0, 0, 2]]
        reason = "order"
    with pytest.raises(ValueError, match=f"weighted_field_escape_{reason}"):
        decode_weighted_field(arrays, channel, walker_index=walkers, expected_weights=weights)


@pytest.mark.parametrize("headroom,factor", [(1.25, 1.5 * 1.25), (1.0, 1.001)],
                         ids=["default-headroom", "no-headroom"])
def test_fixed_steps_refuse_overflow(fixed_field_case, headroom, factor):
    """A decoder refuses an overflow code when its required escape entry was lost."""
    from dmipy_sim.replay.weighted_field import CODES, ESCAPE_INDEX, decode_weighted_field, plan_weighted_field

    coeffs, pilot, host, _ = fixed_field_case
    plan = plan_weighted_field(pilot, host, seed=59, headroom=headroom)
    x = coeffs[0].copy()
    x[10, 1, 0, 1] = factor * pilot[0, 1, 0, 1]
    walkers = np.arange(100, 100 + N)
    arrays, channel, weights = encode_fixed(x, host, plan, walkers)
    np.testing.assert_array_equal(arrays[ESCAPE_INDEX], [[10, 1, 0, 1]])
    del channel["windows"][0]["escapes"]
    with pytest.raises(ValueError, match="weighted_field_escape_missing"):
        decode_weighted_field({CODES: arrays[CODES]}, channel, walker_index=walkers, expected_weights=weights)


def test_weighted_field_refuses_nonfinite_coefficients(fixed_field_case):
    coeffs, _, host, plan = fixed_field_case
    x = coeffs[0].copy()
    x[10, 1, 0, 1] = np.inf
    with pytest.raises(ValueError, match="weighted_field coefficients must be finite"):
        encode_fixed(x, host, plan, np.arange(100, 100 + N))


@pytest.mark.parametrize("headroom", [1.25, 2.0])
def test_fixed_steps_carry_the_stated_headroom(fixed_field_case, headroom):
    """The planned step is field_step(a_max x headroom, bits) per mode range, exactly; at headroom 1 it is
    smaller by the headroom. The walk's admission and its codes both rest on the headroom (GEV at 1 - 1/N_pack, lead
    2520), so a planner that drops it must fail here."""
    from dmipy_sim.replay.compression import field_step
    from dmipy_sim.replay.weighted_field import plan_weighted_field

    _, pilot, host, _ = fixed_field_case
    a_max = np.max(np.abs(pilot), axis=0)
    plan = plan_weighted_field(pilot, host, seed=59, headroom=headroom)
    plain = plan_weighted_field(pilot, host, seed=59, headroom=1.0)
    assert plan["pilot"]["headroom"] == headroom
    for entry in plan["bits"]:
        k0, k1 = entry["modes"]
        expected = field_step(a_max[..., k0:k1] * headroom, entry["bits"])
        np.testing.assert_array_equal(plan["steps"][..., k0:k1], expected)
    live = a_max > 0
    np.testing.assert_allclose(plan["steps"][live] / plain["steps"][live], headroom, rtol=1e-12)
    assert plan["steps_sha256"] != plain["steps_sha256"]


def test_fixed_steps_admit_and_round_trip_inside_the_headroom(fixed_field_case):
    """A coefficient beyond the pilot's a_max but inside a_max x headroom is ADMITTED and decodes within half a step:
    the headroom is real room in the codes, not only in the admission check."""
    from dmipy_sim.replay.weighted_field import decode_weighted_field, plan_weighted_field

    coeffs, pilot, host, _ = fixed_field_case
    plan = plan_weighted_field(pilot, host, seed=59, headroom=1.25)
    x = coeffs[0].copy()
    x[10, 1, 0, 1] = 1.2 * pilot[0, 1, 0, 1]
    x[11, 2, 1, 3] = -1.2 * pilot[0, 2, 1, 3]
    indices = np.arange(100, 100 + N)
    arrays, channel, weights = encode_fixed(x, host, plan, indices)
    decoded = decode_weighted_field(arrays, channel, walker_index=indices, expected_weights=weights)
    assert np.all(np.abs(decoded - x) <= 0.5 * plan["steps"] * (1 + 1e-9))


def test_fixed_steps_refuse_host_bit_limit(fixed_field_case):
    from dmipy_sim.replay.weighted_field import plan_weighted_field

    _, pilot, host, plan = fixed_field_case
    budget = plan["steps"].copy()
    budget[1, 0, 1] /= 2
    with pytest.raises(ValueError, match=r"weighted_field_bits: column 1.*mode range \[1, 2\).*5 bits"):
        plan_weighted_field(pilot, host, seed=59, max_step=budget)


def test_p1_all_rows_has_only_fixed_codes_per_window():
    from dmipy_sim.replay.weighted_field import (CODES, ESCAPE_INDEX, ESCAPE_VALUE, INDICES, ROWS, SHARED,
                                                decode_weighted_field, descriptor, is_weighted_tensor)

    weights = np.ones((3, 1))
    walk, env = run_walk(field_weights=weights, field_voxel_thresholds=[2**64],
                         start_voxel=np.zeros(N, np.int32))
    pack = make_pack(walk, env)
    channel = descriptor(pack.meta)
    np.testing.assert_array_equal(pack.arrays[ROWS], np.arange(N))
    assert channel["windows"][0]["weights"]["selector"]["thresholds"] == [2**64]
    names = {name for name in pack.arrays if is_weighted_tensor(name)}
    assert names == {*SHARED, *(prefix + name for prefix in ("", "s1/")
                                for name in (CODES, ESCAPE_INDEX, ESCAPE_VALUE))}
    for i, original in enumerate(walk.weighted_field_coeffs.swapaxes(0, 1)):
        assert channel["windows"][i]["escapes"] == 0
        arrays = pack.window(i).arrays
        decoded = decode_weighted_field(arrays, channel, walker_index=pack.arrays[INDICES], expected_weights=weights, window=i)
        assert np.all(np.abs(decoded - original) <= .5 * np.asarray(channel["steps"]))
        assert arrays[CODES].nbytes == N * 2 * (2 * 10 + 2 * 16) // 8


@pytest.fixture
def weighted_field_baseline():
    path = Path(__file__).parent.parent / "data" / "weighted_field_baseline.json"
    return json.loads(path.read_text())


def half_threshold_rows(keys, voxels):
    """Return walker indices selected at a one-half threshold in each voxel."""
    from dmipy_sim.fields.weighted import voxel_mask

    return np.flatnonzero(voxel_mask(keys, voxels, [2**63, 2**63])).tolist()


def threshold_inputs():
    """Return the deterministic two-voxel selector inputs."""
    return np.arange(2 * N, dtype=np.uint32).reshape(N, 2), (np.arange(N) % 2).astype(np.int32)


def test_thresholds_and_empty_subset(weighted_field_baseline):
    from dmipy_sim.fields.weighted import voxel_mask
    from dmipy_sim.replay.weighted_field import CODES

    keys, voxels = threshold_inputs()
    np.testing.assert_array_equal(voxel_mask(keys, voxels, [0, 2**64]), voxels == 1)
    np.testing.assert_array_equal(half_threshold_rows(keys, voxels), weighted_field_baseline["half_threshold_rows"])

    words = (0x12345678, 0x90ABCDEF)
    digest = sha256(b"g-subset/1|" + pack("<II", *words)).digest()
    value = int.from_bytes(digest[:8], "big")
    big_endian_keys = np.array([words, words], dtype=">u4")
    np.testing.assert_array_equal(voxel_mask(big_endian_keys, [0, 1], [value, value + 1]), [False, True])

    W = np.ones((3, 1))
    walk, env = run_walk(field_weights=W, field_voxel_thresholds=[0, 0], start_voxel=voxels)
    assert walk.weighted_field_coeffs.shape == (0, 2, 1, 2, K)
    pilot, _ = run_walk(field_weights=W, field_mask=MASK)
    assert make_pack(walk, env, weighted_field_plan=field_plan(pilot)).arrays[CODES].shape[0] == 0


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
    channel = pack.meta["compression"]["channels"]["weighted_field"]
    decode_weighted_field(pack.arrays, channel, walker_index=walk.weighted_field_indices, expected_weights=W,
                          field=field, sealed_lumens=evidence)
    flipped = W.copy()
    flipped[0, :12] *= -1
    with pytest.raises(ValueError, match="weighted_field_pore"):
        check_sealed_lumen_field(field, at, sources, flipped, compact)
    with pytest.raises(ValueError, match="weighted_field_weights"):
        make_pack(walk, env, expected_field_weights=flipped)


VOXEL_CERTIFICATE_KEYS = {"pack.voxel_certificate", "pack.voxel_ijk"}


def baseline_skip_reason(baseline):
    """Return the reason the baseline cannot be compared on this host, if any."""
    import jax
    import jaxlib
    from tests.recorded_bits import canary

    build = [jax.__version__, jaxlib.__version__]
    if build != baseline["jax"]:
        return f"weighted field baseline requires jax / jaxlib {baseline['jax']}, found {build}"
    runner_canary = canary()
    if runner_canary != baseline["canary"]:
        return f"weighted field baseline requires CPU canary {baseline['canary']}, found {runner_canary}"
    return None


def test_no_weights_matches_main_bits(weighted_field_baseline):
    baseline = weighted_field_baseline
    if baseline_skip_reason(baseline) is not None:
        pytest.skip("weighted field baseline is recorded for one JAX build and CPU arithmetic family")
    walk, env = ordinary()
    pack = make_pack(walk, env)
    actual = array_digests(walk, pack)
    certificate_keys = VOXEL_CERTIFICATE_KEYS
    assert actual.keys() - baseline["digests"].keys() == certificate_keys
    assert {k: v for k, v in actual.items() if k not in certificate_keys} == baseline["digests"]
    assert pack.arrays["voxel_certificate"][..., 0].sum() == walk.n_walkers


def test_weighted_field_maker_matches_observed(weighted_field_baseline, monkeypatch, capsys):
    import sys
    from tools import record_weighted_field_baseline

    reason = baseline_skip_reason(weighted_field_baseline)
    if reason is not None:
        pytest.skip(reason)

    walk, env = ordinary()
    observed = array_digests(walk, make_pack(walk, env))
    expected = {
        "canary": weighted_field_baseline["canary"],
        "digests": {k: v for k, v in observed.items() if k not in VOXEL_CERTIFICATE_KEYS},
        "half_threshold_rows": half_threshold_rows(*threshold_inputs()),
        "jax": weighted_field_baseline["jax"],
    }
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(sys, "argv", ["record_weighted_field_baseline.py", "--json"])

    record_weighted_field_baseline.main()

    assert json.loads(capsys.readouterr().out) == expected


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


@lru_cache(maxsize=2)
def grouped_fixture(window_T=4 * H, *, dense=False):
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.bank import mode_window_matrix
    from dmipy_sim.replay.weighted_field import plan_weighted_field

    geometry = cell(static=True)
    radii = HollowCylinderField.of(geometry, read="exact").outer_radii
    scaled = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    matrix = np.zeros((len(radii), 11))
    moments = [4, 5, 6]
    buckets = [10, 0, 9, 1, 8, 2, 7, 3]
    matrix[:, moments] = np.polynomial.legendre.legvander(scaled, 3)[:, 1:]
    settings = dict(geometry=geometry, raw_subset=0, window_T=window_T, walker_batch_size=19,
                    first_walker=17, field_weights=matrix, start_voxel=np.zeros(N, np.int32),
                    field_sketch=dict(rule="salted-hash/1", G=len(buckets), columns=buckets),
                    field_selections=[dict(columns=[moments[0]], selector="all"),
                                      dict(columns=[*buckets, *moments[1:]],
                                           selector="all" if dense else {"g-subset/1": [2**63]})])
    walk, env = run_walk(**settings)
    maxima = np.empty((1, matrix.shape[1], 2, K))
    for group in walk.weighted_groups:
        coeffs = group["coeffs"]
        if window_T == 8 * H:
            # The fixed plan serves the parent and both planned half-duration projections.
            projections = [mode_window_matrix(8 * H, K, i * 4 * H, 4 * H, K) for i in range(2)]
            coeffs = np.concatenate((coeffs, *(np.einsum("jk,wcrk->wcrj", m, coeffs[:, 0])[:, None]
                                               for m in projections)), axis=1)
        maxima[:, group["columns"]] = np.abs(coeffs).max(axis=(0, 1))
    plan = plan_weighted_field(maxima, TEST_HOST, seed=walk.seed, headroom=2)
    return walk, env, matrix, plan, settings


def grouped_escape_fixture():
    """A two-window grouped walk with one coefficient at ten times its planned reach."""
    from dataclasses import replace

    walk, env, matrix, plan, settings = grouped_fixture()
    key = (5, 0, 1, 3)
    dense, sparse = walk.weighted_groups
    planted = np.asarray(sparse["coeffs"]).copy()
    planted[(key[0], 1, *key[1:])] = 10 * plan["pilot"]["headroom"] * np.asarray(
        plan["pilot"]["a_max"])[sparse["columns"][key[1]], key[2], key[3]]
    walk = replace(walk, weighted_groups=[dense, dict(sparse, coeffs=planted)])
    return walk, env, matrix, plan, settings, key


def test_grouped_roundtrip_and_dense_bytes(tmp_path, record_property):
    from dmipy_replay.replay.features import WEIGHTED_FIELD_ESCAPES
    from dmipy_replay import read_rpk
    from dmipy_sim.coefficient_walk import CoefficientWalk
    from dmipy_sim.replay.weighted_field import decode_weighted_field, descriptor, group_columns, is_weighted_tensor

    walk, env, matrix, plan, settings, key = grouped_escape_fixture()
    walk_path = tmp_path / "walk.safetensors"
    walk.save(walk_path)
    path = tmp_path / "grouped.rpk"
    built = make_pack(CoefficientWalk.load(walk_path), env, weighted_field_plan=plan, out_path=str(path))
    assert WEIGHTED_FIELD_ESCAPES in built.meta["requires"]
    pack = read_rpk(path)
    assert WEIGHTED_FIELD_ESCAPES in pack.meta["requires"]
    channel = descriptor(pack.meta)
    assert channel["steps_sha256"] == plan["steps_sha256"]
    assert channel["weights"]["sketch"] == walk.work["weighted_field"]["sketch"]
    assert channel["weights"]["sha256"] == walk.work["weighted_field"]["sha256"]
    assert group_columns(pack.meta) == {c: (int(c != 4), c == 4) for c in range(11)}
    assert len(walk.weighted_groups[1]["rows"]) == 17
    code_names = {f"{prefix}weighted_field_g{g}_codes" for prefix in ("", "s1/") for g in range(2)}
    assert {name for name in pack.arrays if is_weighted_tensor(name)} == code_names | {
        f"{name}{suffix}" for name in code_names for suffix in ("_escape_index", "_escape_value")
    } | {f"weighted_field_g1_{kind}" for kind in ("rows", "indices", "keys", "seeds")}
    for window in range(walk.n_windows):
        arrays = pack.window(window).arrays
        for group, original in enumerate(walk.weighted_groups):
            decoded = decode_weighted_field(pack.arrays, channel, expected_weights=matrix, group=group, window=window,
                                            expected_selections=settings["field_selections"])
            np.testing.assert_array_equal(decoded, decode_weighted_field(
                arrays, channel, expected_weights=matrix, group=group, window=window))
            record = channel["windows"][window]
            assert "escapes" not in record
            assert record["groups"][group]["escapes"] == int(window == 1 and group == 1)
            if window == 1 and group == 1:
                np.testing.assert_array_equal(arrays["weighted_field_g1_codes_escape_index"], [key])
                expected = np.asarray(original["coeffs"][(key[0], window, *key[1:])], np.float64)
                assert_same_bits(decoded[key], expected, "grouped escape")
            difference = np.abs(decoded - original["coeffs"][:, window])
            steps = plan["steps"][original["columns"]]
            assert np.all(difference <= 0.5 * steps)
            record_property(f"group_{group}_window_{window}", dict(
                rows=len(decoded), max_error=float(difference.max()), max_steps=float((difference / steps).max())))
        dense = arrays["weighted_field_g0_codes"]
        assert dense.dtype == np.uint8 and dense.shape == (pack.n_walkers, 13)
        assert dense.nbytes == pack.n_walkers * 13
    channel["selections_digest"] = "0" * 64
    with pytest.raises(ValueError, match="selections_digest"):
        decode_weighted_field(pack.arrays, channel, expected_weights=matrix)


def test_grouped_map_check_on_each_group():
    from dataclasses import replace
    from dmipy_sim.fields.weighted import MAP_SAMPLE_WALKERS

    walk, env, _, plan, _ = grouped_fixture()
    for group in walk.weighted_groups:
        assert len(group["sample"]) == min(len(group["rows"]), MAP_SAMPLE_WALKERS)
        np.testing.assert_array_equal(group["sample"], group["coeffs"][:MAP_SAMPLE_WALKERS])
    first, second = walk.weighted_groups
    wrong = second["reference"].copy()
    wrong[0, 0, 0, 0, 0] += 1
    planted = replace(walk, weighted_groups=[first, dict(second, reference=wrong)])
    with pytest.raises(ValueError, match=r"group 1: weighted_field_map"):
        make_pack(planted, env, weighted_field_plan=plan)
