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
    with pytest.raises(ValueError, match=r"field_partition overlaps field_sketch\.columns"):
        run_walk(field_weights=moment_weights(), field_mask=MASK, field_sketch=SKETCH, field_partition=[BUCKET_COLUMNS[0]])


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
