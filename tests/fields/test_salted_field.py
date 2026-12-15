"""Per-walker signed count sketches on a packed-cell field walk."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from dmipy_sim.fields.salted import bucket_sign
from dmipy_sim.fields.weighted import weight_digest
from dmipy_sim.replay.weighted_field import CODES, SEEDS, decode_weighted_field, descriptor
from tests.replay.test_weighted_field import ARRAYS, H, K, K_POSITION, L, MASK, N, assert_same_bits, cell, make_pack, run_walk


BUCKET_COLUMNS = (10, 0, 9, 1, 8, 2, 7, 3)
MOMENT_COLUMNS = (4, 5, 6)
SKETCH = dict(rule="salted-hash/1", G=len(BUCKET_COLUMNS), columns=BUCKET_COLUMNS)


@pytest.fixture(scope="module")
def vectors():
    return json.loads((Path(__file__).parents[1] / "data" / "salted_hash_1_vectors.json").read_text())


def test_salted_hash_reference_vectors(vectors):
    assert len(vectors["vectors"]) == 75
    for v in vectors["vectors"]:
        keys = np.array([[v["k0"], v["k1"]]], dtype=np.uint32)
        buckets, signs = bucket_sign(keys, np.array([v["i"]], dtype=np.uint32), v["G"])
        assert (buckets.item(), signs.item()) == (v["bucket"], v["sign"]), v


def reference_bucket_sign(key, source, G):
    """Independent scalar formula using Python integers and explicit wraparound."""
    modulus = 2**64

    def mix(x):
        x = (x + 0x9E3779B97F4A7C15) % modulus
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) % modulus
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) % modulus
        return x ^ (x >> 31)

    k0, k1 = map(int, key)
    domain = int.from_bytes(sha256(b"salted-hash/1").digest()[:8], "little")
    z = mix((k0 | (k1 << 32)) ^ domain ^ mix(source))
    return (z >> 32) % G, 1 if z & 1 else -1


def moment_weights(radii=None):
    matrix = np.zeros((3, len(BUCKET_COLUMNS) + len(MOMENT_COLUMNS)))
    if radii is not None:
        x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
        matrix[:, MOMENT_COLUMNS] = np.polynomial.legendre.legvander(x, 3)[:, 1:]
    return matrix


@pytest.fixture(scope="module")
def salted_walk():
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField

    geometry = cell()
    field = HollowCylinderField.of(geometry, read="exact")
    matrix = moment_weights(field.outer_radii)
    settings = dict(geometry=geometry, first_walker=17, walker_batch_size=19)
    walk, env = run_walk(**settings, field_weights=matrix, field_mask=MASK, field_sketch=SKETCH)
    return walk, env, matrix, settings


def test_salted_producer_matches_explicit_walker_matrices(salted_walk, record_property):
    walk, _, matrix, settings = salted_walk
    np.testing.assert_array_equal(walk.weighted_field_rows, np.flatnonzero(MASK))
    np.testing.assert_array_equal(walk.weighted_field_indices, np.flatnonzero(MASK) + settings["first_walker"])
    ordinary, _ = run_walk(**settings, field_weights=matrix, field_mask=MASK)
    for name in (*ARRAYS, "raw_boundary", "raw_compartment"):
        assert_same_bits(getattr(walk, name), getattr(ordinary, name), name)
    for name in ("offsets", "t", "label"):
        assert_same_bits(getattr(walk.comp_events, name), getattr(ordinary.comp_events, name), name)
    assert_same_bits(walk.weighted_field_coeffs[:, :, MOMENT_COLUMNS],
                     ordinary.weighted_field_coeffs[:, :, MOMENT_COLUMNS], "fixed moments")

    expected = []
    for row, key in zip(walk.weighted_field_rows, walk.weighted_field_keys):
        explicit = matrix.copy()
        for source in range(len(explicit)):
            bucket, sign = reference_bucket_sign(key, source, len(BUCKET_COLUMNS))
            explicit[source, BUCKET_COLUMNS[bucket]] = sign
        one, _ = run_walk(**settings, field_weights=explicit, field_mask=np.arange(N) == row)
        np.testing.assert_array_equal(one.weighted_field_keys, key[None, :])
        expected.append(one.weighted_field_coeffs[0][:, BUCKET_COLUMNS])
    actual = walk.weighted_field_coeffs[:, :, BUCKET_COLUMNS]
    expected = np.stack(expected)
    assert_same_bits(actual, expected, "salted coefficients")
    record_property("selected_walkers", len(actual))
    record_property("coefficients_compared", actual.size)
    record_property("max_absolute_error", float(np.max(np.abs(actual - expected))))
    record_property("max_relative_error", float(np.max(np.abs(actual - expected) / np.where(expected != 0, np.abs(expected), 1))))


def test_salted_buckets_decorrelate_across_walkers(salted_walk, record_property):
    _, _, matrix, settings = salted_walk
    dense, _ = run_walk(**settings, field_weights=matrix, field_selections=[dict(columns=list(range(11)), selector="all")],
                        field_sketch=SKETCH)
    assert len(dense.weighted_field_keys) == 40
    buckets, _ = bucket_sign(dense.weighted_field_keys, [0], SKETCH["G"])
    distinct = len(np.unique(buckets))
    assert distinct >= 3
    record_property("distinct_buckets", distinct)


def test_salted_pack_roundtrip(salted_walk, vectors, tmp_path):
    from dmipy_replay import read_rpk

    walk, env, matrix, _ = salted_walk
    path = tmp_path / "salted.rpk"
    make_pack(walk, env, expected_field_weights=matrix, out_path=str(path))
    pack = read_rpk(path)
    channel = descriptor(pack.meta)
    record = dict(spec=vectors["spec_G8_m123"], spec_sha256=vectors["spec_sha256_G8_m123"])
    assert walk.work["weighted_field"]["sketch"] == record
    assert walk.work["weighted_field"]["sha256"] == weight_digest(matrix[:, MOMENT_COLUMNS])
    for window, meta in enumerate(channel["windows"]):
        assert meta["weights"]["sketch"] == record
        assert meta["weights"]["sketch_columns"] == list(BUCKET_COLUMNS)
        assert meta["weights"]["sha256"] == walk.work["weighted_field"]["sha256"]
        prefix = "" if window == 0 else f"s{window}/"
        decoded = decode_weighted_field({CODES: pack.arrays[prefix + CODES], SEEDS: pack.arrays[SEEDS]}, channel,
                                        walker_index=walk.weighted_field_indices, expected_weights=matrix, window=window)
        assert np.all(np.abs(decoded - walk.weighted_field_coeffs[:, window]) <= .5 * np.asarray(channel["steps"]))
    wrong = matrix.copy()
    wrong[0, MOMENT_COLUMNS[0]] += 1
    with pytest.raises(ValueError, match="weighted_field_weights.*recorded digest"):
        decode_weighted_field({}, channel, walker_index=walk.weighted_field_indices, expected_weights=wrong)


def test_decode_refuses_salted_spec_digest_mismatch(salted_walk):
    walk, env, matrix, _ = salted_walk
    channel = deepcopy(descriptor(make_pack(walk, env).meta))
    channel["windows"][0]["weights"]["sketch"]["spec_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=r"weighted_field\.sketch\.spec_sha256"):
        decode_weighted_field({}, channel, walker_index=walk.weighted_field_indices, expected_weights=matrix)


def test_salted_nonzero_weight_column_is_refused():
    matrix = moment_weights()
    matrix[0, BUCKET_COLUMNS[0]] = 1.
    with pytest.raises(ValueError, match=r"field_sketch\.columns must be zero in field_weights"):
        run_walk(field_weights=matrix, field_mask=MASK, field_sketch=SKETCH)


def test_salted_columns_across_groups_are_refused():
    groups = [dict(columns=[0], selector="all"), dict(columns=list(range(1, 11)), selector="all")]
    with pytest.raises(ValueError, match=r"field_sketch\.columns must lie inside one field_selections group"):
        run_walk(field_weights=moment_weights(), field_selections=groups, field_sketch=SKETCH)


def test_salted_partition_overlap_is_refused():
    matrix = moment_weights()
    fixed_column = MOMENT_COLUMNS[0]
    matrix[:, fixed_column] = 1.
    # Each source has one unit bucket while the shared sketch column stays zero.
    partition = [fixed_column, BUCKET_COLUMNS[0]]
    with pytest.raises(ValueError, match=r"^field_partition overlaps field_sketch\.columns$"):
        run_walk(field_weights=matrix, field_mask=MASK, field_sketch=SKETCH, field_partition=partition)


def test_field_partition_refuses_source_without_unit_bucket():
    matrix = np.array([[1.], [1.], [0.]])
    with pytest.raises(ValueError, match=r"^field_partition requires exactly one unit-magnitude bucket per source$"):
        run_walk(field_weights=matrix, field_mask=MASK, field_partition=[0])


def test_unknown_salted_rule_is_refused():
    with pytest.raises(ValueError, match=r"field_sketch\.rule"):
        run_walk(field_weights=moment_weights(), field_mask=MASK, field_sketch=dict(SKETCH, rule="unknown"))


@pytest.mark.parametrize("G", [0, 65, 8., True])
def test_invalid_salted_bucket_count_is_refused(G):
    with pytest.raises(ValueError, match=r"field_sketch\.G"):
        run_walk(field_weights=moment_weights(), field_mask=MASK, field_sketch=dict(SKETCH, G=G))


@pytest.mark.parametrize("columns", [BUCKET_COLUMNS[:-1], (0,) * 8, (*BUCKET_COLUMNS[:-1], 11)])
def test_invalid_salted_columns_are_refused(columns):
    with pytest.raises(ValueError, match=r"field_sketch\.columns"):
        run_walk(field_weights=moment_weights(), field_mask=MASK, field_sketch=dict(SKETCH, columns=columns))


def test_public_walk_accepts_salted_group_with_fixed_moments():
    from dmipy_replay.phantom import Grid
    from dmipy_sim import walk
    from dmipy_sim.spec.seeding import StratifiedByVoxel
    from tests._envelope import walk_envelope

    spec = cell().spec
    draw = StratifiedByVoxel(Grid(shape=(2, 1, 1), voxel_size_m=(L / 2, L, L)),
                            {"extra": 4, "intra_exchanging": 2})
    selection = [dict(columns=list(MOMENT_COLUMNS), selector="all"),
                 dict(columns=list(BUCKET_COLUMNS), selector={"g-subset/1": [0, 2**64]})]
    with pytest.warns(UserWarning, match="do not start at spatial equilibrium"):
        result = walk(spec, T_max=4 * H, block_h=H, K=K_POSITION, block_order=0, K_c3=K,
                      field_read_interval=H, events_capacity=24, envelope=walk_envelope(of=spec),
                      seeding=draw, field_source_read="exact", field_weights=moment_weights(),
                      field_selections=selection, field_sketch=SKETCH, first_walker=17, require_gpu=False)
    fixed, sketch = result.weighted_groups
    np.testing.assert_array_equal(fixed["rows"], np.arange(result.n_walkers))
    np.testing.assert_array_equal(sketch["rows"], np.flatnonzero(result.start_voxel == 1))
    assert np.any(sketch["coeffs"] != 0)


# --- salted-hash/1 is unchanged -------------------------------------------------------------------------------------

def test_salted_hash_1_signed_buckets_follow_the_scalar_formula():
    from dmipy_sim.fields.salted import RULE, signed_buckets

    keys = np.random.default_rng(5).integers(0, 2**32, (33, 2), dtype=np.uint32)
    codes = signed_buckets(keys, 41, 8)
    np.testing.assert_array_equal(codes, signed_buckets(keys, 41, 8, RULE))
    for row, key in enumerate(keys):
        for source in range(41):
            bucket, sign = reference_bucket_sign(key, source, 8)
            assert codes[row, source] == (bucket + 1) * sign
    # Recorded at the commit before salted-hash/2 existed: the same keys, sources and G.
    assert sha256(signed_buckets(np.random.default_rng(5).integers(0, 2**32, (257, 2), dtype=np.uint32), 41, 8)
                  .tobytes()).hexdigest() == "da73c818a35a7d342bd97306e409c218128e405e047f0d59ce0e6a286e52b8df"


def salted_hash_1_digests():
    """Digests of a single-group salted-hash/1 walk with its pack and of a walk of the 13-column layout."""
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.fields.salted import g_channel_layout
    from tests.replay.test_weighted_field import array_digests

    def digest(a):
        return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

    out = {}
    geometry = cell()
    radii = HollowCylinderField.of(geometry, read="exact").outer_radii
    walk, env = run_walk(geometry=geometry, first_walker=17, walker_batch_size=19,
                         field_weights=moment_weights(radii), field_mask=MASK, field_sketch=SKETCH)
    out.update({f"single.{k}": v for k, v in array_digests(walk, make_pack(walk, env)).items()})
    out["single.weighted_field_coeffs"] = digest(walk.weighted_field_coeffs)
    W, selections, sketch = g_channel_layout(radii, [2 ** 63])
    walk, _ = run_walk(geometry=geometry, field_weights=W, field_selections=selections, field_sketch=sketch,
                       start_voxel=np.zeros(N, np.int32))
    out.update({f"layout.walk.{name}": digest(getattr(walk, name)) for name in ARRAYS})
    for i, group in enumerate(walk.weighted_groups):
        out[f"layout.group{i}.rows"] = digest(group["rows"])
        out[f"layout.group{i}.coeffs"] = digest(group["coeffs"])
    return out


def test_salted_hash_1_walks_match_recorded_bits():
    """Pin the historical salted-hash/1 tensors and the pack's added measured one-cell certificate tensors."""
    import jax
    import jaxlib
    from tests.recorded_bits import canary

    # Measuring one-cell fidelity added voxel_ijk and voxel_certificate. All earlier tensor digests still match.
    baseline = json.loads((Path(__file__).parents[1] / "data" / "salted_hash_1_walk_baseline.json").read_text())
    if [jax.__version__, jaxlib.__version__] != baseline["jax"] or canary() != baseline["canary"]:
        pytest.skip("salted-hash/1 baseline is recorded for one JAX build and CPU arithmetic family")
    assert salted_hash_1_digests() == baseline["digests"]


# --- salted-hash/2: the grouped rule --------------------------------------------------------------------------------

def reference_bucket_sign_2(key, source, G):
    """The salted-hash/2 scalar formula: the salted-hash/1 mix under the domain sha256('salted-hash/2')[:8]."""
    modulus = 2**64

    def mix(x):
        x = (x + 0x9E3779B97F4A7C15) % modulus
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) % modulus
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) % modulus
        return x ^ (x >> 31)

    k0, k1 = map(int, key)
    domain = int.from_bytes(sha256(b"salted-hash/2").digest()[:8], "little")
    z = mix((k0 | (k1 << 32)) ^ domain ^ mix(source))
    return (z >> 32) % G, 1 if z & 1 else -1


def test_salted_hash_2_reference_vectors():
    from dmipy_sim.fields.salted import RULE_GROUPED

    vectors = json.loads((Path(__file__).parents[1] / "data" / "salted_hash_2_vectors.json").read_text())
    assert int(vectors["D2"], 16) == int.from_bytes(sha256(b"salted-hash/2").digest()[:8], "little")
    assert len(vectors["vectors"]) == 100
    for v in vectors["vectors"]:
        keys = np.array([[v["k0"], v["k1"]]], dtype=np.uint32)
        buckets, signs = bucket_sign(keys, np.array([v["i"]], dtype=np.uint32), v["G"], RULE_GROUPED)
        assert (buckets.item(), signs.item()) == (v["bucket"], v["sign"]), v
        assert reference_bucket_sign_2((v["k0"], v["k1"]), v["i"], v["G"]) == (v["bucket"], v["sign"]), v


def test_salted_hash_2_is_its_own_domain():
    from dmipy_sim.fields.salted import RULE_GROUPED, signed_buckets

    keys = np.random.default_rng(11).integers(0, 2**32, (64, 2), dtype=np.uint32)
    one, two = signed_buckets(keys, 40, 4), signed_buckets(keys, 40, 4, RULE_GROUPED)
    assert np.mean(one != two) > 0.5
    with pytest.raises(ValueError, match=r"field_sketch\.rule"):
        signed_buckets(keys, 40, 4, "salted-hash/3")


def forty_cell():
    """A periodic cell of 40 sheathed cylinders on a 7 x 7 lattice, outer radii 1.3 to 2.0 um."""
    from dmipy_sim import Compartments, Pool
    from dmipy_sim.geometry import PackedMyelinatedCylinders
    from tests.replay.test_weighted_field import D

    rng = np.random.default_rng(7)
    spacing = 4.4e-6
    sites = rng.choice(49, 40, replace=False)
    centres = spacing * np.column_stack((sites % 7, sites // 7)).astype(float)
    outer = rng.uniform(1.3e-6, 2.0e-6, 40)
    return PackedMyelinatedCylinders(0.7 * outer, 0.7, centres, 7 * spacing, N_max=40, kappa_inner=0.,
                                     kappa_outer=np.zeros(40), seed_pools=("extra",),
                                     compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=0.), extra=Pool(D=D)))


N_GROUPED = 64


def make_grouped_walk():
    """Walk the 64-walker, two-window quartile fixture with all walkers selected for the sketch."""
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.fields.salted import g_channel_layout

    geometry = forty_cell()
    radii = HollowCylinderField.of(geometry, read="exact").outer_radii
    W, selections, sketch = g_channel_layout(radii, [2 ** 64], groups="quartile")
    settings = dict(geometry=geometry, n=N_GROUPED, raw_subset=N_GROUPED, start_voxel=np.zeros(N_GROUPED, np.int32))
    walk, env = run_walk(**settings, field_weights=W, field_selections=selections, field_sketch=sketch)
    return walk, env, W, selections, sketch, settings


@pytest.fixture(scope="module")
def grouped_walk():
    return make_grouped_walk()


def source_fields(walk):
    """Each source's own 12-component field at every walker's block ends (sources, walkers, block ends, 12), float64."""
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField

    basis, points = walk.field_basis, walk.raw_positions
    return np.stack([HollowCylinderField([c], basis.inner_radii[i:i+1], basis.outer_radii[i:i+1], L=basis.L)
                     .channels(points.reshape(-1, 3), dtype=np.float64).reshape(*points.shape[:2], 12)
                     for i, c in enumerate(basis.centers)])


def compact_modes(per_block_end):
    """The walk's trapezoid of block-end reads onto the K cosine modes of each window, in compact (Re, Im) form.

    (..., block ends, 12) -> (..., windows, 2, K): the direct quadrature of test_signed_and_legendre_against_direct_quadrature.
    """
    from dmipy_sim.replay.compression import block_table

    means = (per_block_end[..., :-1, :] + per_block_end[..., 1:, :]) / 2
    table = block_table(1., K, K - 1, 0)[:, :, 0]
    windows = []
    for w in range(means.shape[-2] // K):
        mode = np.einsum("...bc,bm->...mc", means[..., w * K:(w + 1) * K, :], table) * H / np.sqrt(K * H)
        mode[..., 1:, :] *= np.sqrt(2.)
        windows.append(np.stack((-2 * mode[..., 1], 2 * mode[..., 3]), axis=-2))
    return np.stack(windows, axis=-3)


def test_grouped_sketch_matches_the_closed_form(grouped_walk, x64, record_property):
    """Every column of the 21-column layout from the walk against an independent numpy recomputation: the quartile
    groups from the radii, the bucket and sign from the scalar formula, the per-source fields at the same saved
    positions, the same keys."""
    walk, _, W, _, _, _ = grouped_walk
    radii = walk.field_basis.outer_radii
    edges = np.quantile(radii, [0.25, 0.5, 0.75])
    q = np.searchsorted(edges, radii, side="left")                    # #(e_k < b_i), counted independently
    assert np.bincount(q, minlength=4).tolist() == [10, 10, 10, 10]
    per_source = source_fields(walk)                                   # (S, n, T + 1, 12)
    for group in walk.weighted_groups:
        rows, keys, columns = group["rows"], group["keys"], group["columns"]
        explicit = np.empty((len(rows), len(radii), len(columns)))
        for r, key in enumerate(keys):
            for c, col in enumerate(columns):
                if 1 <= col <= 16:
                    gq, j = divmod(col - 1, 4)
                    for i in range(len(radii)):
                        bucket, sign = reference_bucket_sign_2(key, i, 4)
                        explicit[r, i, c] = sign * (bucket == j) * (q[i] == gq)
                else:
                    explicit[r, :, c] = W[:, col]
        direct = np.einsum("srtc,rsk->rktc", per_source[:, rows], explicit)
        expected = compact_modes(direct).transpose(0, 2, 1, 3, 4)       # (rows, windows, columns, 2, K)
        actual = group["coeffs"]
        np.testing.assert_allclose(actual, expected, atol=np.max(np.abs(expected)) * 2**-13, rtol=0)
        record_property(f"columns_{columns[0]}_max_abs_error", float(np.max(np.abs(actual - expected))))
    assert walk.weighted_groups[1]["columns"] == list(range(1, 21))


def test_grouped_sketch_squares_estimate_each_groups_sum_of_squares(grouped_walk, x64, record_property):
    """Over walker keys, the sum of a group's four squared columns is an unbiased estimate of the group's per-source
    sum of squares (the cross terms carry independent random signs). 40000 keys; the stated tolerance is five
    standard errors of the mean over keys."""
    from dmipy_sim.fields.salted import RULE_GROUPED, signed_buckets

    walk, _, W, _, _, _ = grouped_walk
    f = compact_modes(source_fields(walk)[:, :1])[:, 0, 0, :, :2].reshape(len(W), -1)    # (S, 4): one walker's modes
    codes = signed_buckets(np.random.default_rng(1).integers(0, 2**32, (40000, 2), dtype=np.uint32), len(W), 4,
                           RULE_GROUPED)
    masks = W[:, 1:17:4]                                                                 # one column per group
    for gq in range(4):
        truth = np.sum(masks[:, gq:gq + 1] * f**2, axis=0)
        columns = [(np.sign(codes) * (np.abs(codes) == j + 1) * masks[:, gq]) @ f for j in range(4)]   # (keys, 4)
        estimate = sum(column ** 2 for column in columns)
        mean, se = estimate.mean(axis=0), estimate.std(axis=0, ddof=1) / np.sqrt(len(estimate))
        assert np.all(np.abs(mean - truth) <= 5 * se), (gq, mean, truth, se)
        record_property(f"group_{gq}_bias_in_se", float(np.max(np.abs(mean - truth) / se)))


def test_grouped_walk_keeps_ordinary_and_fixed_columns(grouped_walk):
    """The weights leave the ordinary walk's bits alone, and the dense P1 and P2..P5 columns of the grouped walk are
    the bits of the same matrix walked without a sketch."""
    walk, _, W, selections, _, settings = grouped_walk
    ordinary, _ = run_walk(**{k: v for k, v in settings.items() if k != "start_voxel"})
    for name in ARRAYS:
        assert_same_bits(getattr(walk, name), getattr(ordinary, name), name)
    unsketched, _ = run_walk(**settings, field_weights=W, field_selections=selections)
    for mine, theirs in zip(walk.weighted_groups, unsketched.weighted_groups):
        assert mine["columns"] == theirs["columns"]
        fixed = [c for c, col in enumerate(mine["columns"]) if not 1 <= col <= 16]
        assert_same_bits(mine["coeffs"][:, :, fixed], theirs["coeffs"][:, :, fixed], f"fixed columns {mine['columns']}")


def test_grouped_record_and_pack_roundtrip(grouped_walk, tmp_path):
    from dmipy_replay import read_rpk
    from dmipy_sim.fields.salted import LAYOUT_SPEC_SHA256_GROUPED
    from dmipy_sim.replay.weighted_field import plan_weighted_field
    from tests.replay.test_weighted_field import TEST_HOST

    walk, env, W, selections, sketch, _ = grouped_walk
    record = walk.work["weighted_field"]
    assert record["sketch"]["spec_sha256"] == LAYOUT_SPEC_SHA256_GROUPED
    assert record["sketch"]["edges"] == [float(e).hex() for e in sketch["edges"]]
    assert record["sketch"]["edges_sha256"] == sha256(np.asarray(sketch["edges"], "<f8").tobytes()).hexdigest()
    assert record["sha256"] == weight_digest(W)                    # the masks are weights: the digest covers them
    maxima = np.empty((1, W.shape[1], 2, K))
    for group in walk.weighted_groups:
        maxima[:, group["columns"]] = np.abs(group["coeffs"]).max(axis=(0, 1))
    plan = plan_weighted_field(maxima, TEST_HOST, seed=walk.seed, headroom=2)
    path = tmp_path / "grouped.rpk"
    make_pack(walk, env, weighted_field_plan=plan, out_path=str(path))
    pack = read_rpk(path)
    channel = descriptor(pack.meta)
    assert channel["weights"]["sketch"] == record["sketch"]
    for window in range(walk.n_windows):
        for g, group in enumerate(walk.weighted_groups):
            decoded = decode_weighted_field(pack.arrays, channel, expected_weights=W, group=g, window=window,
                                            expected_selections=selections)
            assert np.all(np.abs(decoded - group["coeffs"][:, window]) <= 0.5 * plan["steps"][group["columns"]])
    swapped = W.copy()
    swapped[:, [1, 5]] = swapped[:, [5, 1]]
    with pytest.raises(ValueError, match="weighted_field_weights.*recorded digest"):
        decode_weighted_field(pack.arrays, channel, expected_weights=swapped)
    tampered = deepcopy(channel)
    tampered["weights"]["sketch"]["edges"][0] = float(np.nextafter(sketch["edges"][0], 1)).hex()
    with pytest.raises(ValueError, match=r"weighted_field\.sketch\.edges_sha256"):
        decode_weighted_field(pack.arrays, tampered, expected_weights=W)


# --- salted-hash/2 refusals, each by its name ----------------------------------------------------------------------

def grouped_matrix(n=12, G=4):
    """A valid salted-hash/2 matrix: P1 in column 0, four blocks of G mask columns, sources in groups by index."""
    from dmipy_sim.fields.salted import quartile_edges

    radii = np.linspace(1e-6, 2e-6, n)
    edges = quartile_edges(radii)
    q = np.searchsorted(edges, radii, side="left")
    W = np.zeros((n, 1 + 4 * G))
    W[:, 0] = np.linspace(-1, 1, n)
    for gq in range(4):
        W[:, 1 + G * gq:1 + G * (gq + 1)] = (q == gq)[:, None]
    return W, dict(rule="salted-hash/2", G=G, columns=list(range(1, 1 + 4 * G)), edges=[float(e) for e in edges]), radii


def _refusals():
    def non_binary(W):
        W[0, 1:5] = 0.5

    def two_groups(W):
        W[0, 5:9] = 1.

    def no_group(W):
        W[0, 1:17] = 0.

    def unequal_block(W):
        W[0, 2] = 0.

    def placeholders(W):
        W[:, 1:17] = 0.

    return [(non_binary, "must carry 0/1 group masks"),
            (two_groups, r"must partition the sources .*0 in none, 1 in several"),
            (no_group, r"must partition the sources .*1 in none, 0 in several"),
            (unequal_block, "every column of a group's block must carry the same mask"),
            (placeholders, "zero placeholders")]


@pytest.mark.parametrize("plant,message", _refusals(), ids=["non-binary", "two-groups", "no-group", "unequal-block",
                                                            "zero-placeholders"])
def test_grouped_masks_are_refused_by_name(plant, message):
    from dmipy_sim.fields.salted import validate_sketch

    W, sketch, radii = grouped_matrix()
    assert validate_sketch(sketch, W, None, outer_radii=radii) == tuple(range(1, 17))
    plant(W)
    with pytest.raises(ValueError, match=r"salted-hash/2: .*" + message):
        validate_sketch(sketch, W, None)


@pytest.mark.parametrize("G", [3, 5])
def test_grouped_wrong_bucket_count_is_refused(G):
    from dmipy_sim.fields.salted import validate_sketch

    W, sketch, _ = grouped_matrix()
    with pytest.raises(ValueError, match=r"salted-hash/2: field_sketch\.G is the bucket count per group \(G_g\)"):
        validate_sketch(dict(sketch, G=G), W, None)


def test_grouped_edges_and_masks_are_bound_to_the_radii():
    from dmipy_sim.fields.salted import validate_sketch

    W, sketch, radii = grouped_matrix()
    with pytest.raises(ValueError, match=r"salted-hash/2: field_sketch\.edges requires"):
        validate_sketch(dict(sketch, edges=sketch["edges"][:2]), W, None)
    shifted = dict(sketch, edges=[float(np.nextafter(sketch["edges"][0], 1))] + sketch["edges"][1:])
    with pytest.raises(ValueError, match=r"salted-hash/2: field_sketch\.edges are not np\.quantile"):
        validate_sketch(shifted, W, None, outer_radii=radii)
    moved = W.copy()
    moved[:, [1, 5]] = moved[:, [5, 1]]
    moved[:, 2:5], moved[:, 6:9] = moved[:, [1]], moved[:, [5]]
    with pytest.raises(ValueError, match=r"salted-hash/2: the group masks disagree with outer-radius quartile"):
        validate_sketch(sketch, moved, None, outer_radii=radii)


@pytest.mark.parametrize("plant,message", _refusals()[:1] + _refusals()[4:], ids=["non-binary", "zero-placeholders"])
def test_walk_refuses_a_grouped_sketch_by_name(plant, message):
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.fields.salted import g_channel_layout

    geometry = cell()
    W, selections, sketch = g_channel_layout(HollowCylinderField.of(geometry, read="exact").outer_radii, [2 ** 63],
                                             groups="quartile")
    plant(W)
    with pytest.raises(ValueError, match=r"salted-hash/2: .*" + message):
        run_walk(geometry=geometry, field_weights=W, field_selections=selections, field_sketch=sketch,
                 start_voxel=np.zeros(N, np.int32))
