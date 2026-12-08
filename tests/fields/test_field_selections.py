"""Column selections on a packed-cell field walk."""

import hashlib

import numpy as np
import pytest

from dmipy_sim.fields.selections import check_group_rows, check_selections, selection_groups, selections_digest
from tests.replay.test_weighted_field import ARRAYS, H, K, N, assert_same_bits, run_walk


THRESHOLDS = [2**63, 2**63]


def groups():
    return [dict(columns=[0], selector="all"),
            dict(columns=[3, 1, 2], selector={"g-subset/1": THRESHOLDS.copy()})]


def weights():
    return np.array([[.25, .6, -1., 0.], [1.5, -.8, 0., 1.], [-.5, .4, 1., 0.]])


@pytest.fixture(scope="module")
def walks():
    voxels = (np.arange(N) % 2).astype(np.int32)
    settings = dict(field_weights=weights(), start_voxel=voxels, walker_batch_size=19)
    multi, env = run_walk(**settings, field_selections=groups(), field_partition=[2, 3])
    dense, _ = run_walk(**settings, field_mask=np.ones(N, dtype=bool))
    sparse, _ = run_walk(**settings, field_voxel_thresholds=THRESHOLDS)
    ordinary, _ = run_walk(walker_batch_size=19)
    return multi, dense, sparse, ordinary, env


def test_all_column_matches_all_true_mask(walks):
    multi, dense, *_ = walks
    group = multi.weighted_groups[0]
    assert_same_bits(group["coeffs"], dense.weighted_field_coeffs[:, :, :1], "all column")
    assert group["columns"] == [0] and group["selector"] == "all" and group["dense"] is True
    np.testing.assert_array_equal(group["rows"], np.arange(N))
    np.testing.assert_array_equal(group["indices"], np.arange(N))
    check_group_rows(group, N)


def test_subset_columns_match_single_threshold_selection(walks):
    multi, _, sparse, *_ = walks
    group = multi.weighted_groups[1]
    assert group["columns"] == [3, 1, 2] and group["selector"] == {"g-subset/1": THRESHOLDS}
    assert group["dense"] is False
    assert N // 4 < len(group["rows"]) < 3 * N // 4
    assert_same_bits(group["rows"], sparse.weighted_field_rows, "subset rows")
    assert_same_bits(group["indices"], sparse.weighted_field_indices, "subset stable indices")
    assert_same_bits(group["keys"], sparse.weighted_groups[0]["keys"], "subset walker keys")
    assert_same_bits(group["coeffs"], sparse.weighted_field_coeffs[:, :, [3, 1, 2]], "subset columns")
    check_group_rows(group, N)


def test_ordinary_channels_match_all_runs(walks):
    multi, dense, sparse, ordinary, _ = walks
    for name in (*ARRAYS, "raw_boundary", "raw_compartment", "raw_bound", "bound_start"):
        expected = getattr(ordinary, name)
        for walk in (multi, dense, sparse):
            actual = getattr(walk, name)
            if expected is None:
                assert actual is None, name
            else:
                assert_same_bits(actual, expected, name)
    for name in ("comp_events", "bound_events"):
        expected = getattr(ordinary, name)
        for walk in (multi, dense, sparse):
            actual = getattr(walk, name)
            if expected is None:
                assert actual is None, name
            else:
                for part in ("offsets", "t", "label"):
                    assert_same_bits(getattr(actual, part), getattr(expected, part), f"{name}.{part}")


def test_missing_column_is_refused():
    selection = groups()
    selection[1]["columns"].remove(2)
    with pytest.raises(ValueError, match="field_selections: missing column 2"):
        run_walk(field_weights=weights(), field_selections=selection)


def test_overlapping_column_is_refused():
    selection = groups()
    selection[1]["columns"].append(0)
    with pytest.raises(ValueError, match="field_selections: overlapping column 0"):
        selection_groups(selection, 4, partition=None)


def test_unknown_selector_is_refused():
    selection = groups()
    selection[0]["selector"] = "unknown"
    with pytest.raises(ValueError, match="field_selections: unknown selector"):
        run_walk(field_weights=weights(), field_selections=selection)


def test_mask_inside_field_selections_is_refused():
    selection = groups()
    selection[0]["selector"] = {"mask": [True] * N}
    with pytest.raises(ValueError, match="field_selections selector: explicit masks"):
        run_walk(field_weights=weights(), field_selections=selection)


def test_partition_across_groups_is_refused():
    matrix = weights()
    matrix[:, 0] = matrix[:, 3]
    with pytest.raises(ValueError, match="field_partition must lie inside one field_selections group"):
        run_walk(field_weights=matrix, field_selections=groups(), field_partition=[0, 2])


@pytest.mark.parametrize("legacy", ["field_mask", "field_voxel_thresholds"])
def test_both_selection_apis_are_refused(legacy):
    value = np.ones(N, dtype=bool) if legacy == "field_mask" else THRESHOLDS
    with pytest.raises(ValueError, match="field_selections cannot be combined with field_mask or field_voxel_thresholds"):
        run_walk(field_weights=weights(), field_selections=groups(), **{legacy: value})


def test_dense_row_count_mismatch_is_refused(walks):
    group = walks[0].weighted_groups[0]
    with pytest.raises(ValueError, match="weighted_groups: dense row-count mismatch"):
        check_group_rows(dict(group, rows=group["rows"][:-1]), N)


def test_sparse_row_outside_ordinary_rows_is_refused(walks):
    group = walks[0].weighted_groups[1]
    rows = group["rows"].copy()
    rows[-1] = N
    with pytest.raises(ValueError, match="weighted_groups: rows are not an ordered subset of ordinary rows"):
        check_group_rows(dict(group, rows=rows), N)


@pytest.mark.parametrize("name", ["indices", "keys"])
def test_sparse_row_identity_mismatch_is_refused(walks, name):
    group = walks[0].weighted_groups[1]
    values = group[name].copy()
    values[0] = values[0] ^ 1
    with pytest.raises(ValueError, match="weighted_groups: row digest mismatch"):
        check_group_rows(dict(group, **{name: values}), N)


def test_selections_digest_mismatch_is_refused(walks):
    walk = walks[0]
    check_selections(walk.work["weighted_field"], walk.weighted_groups)
    with pytest.raises(ValueError, match="selections_digest: selection groups do not match"):
        check_selections(walk.work["weighted_field"], walk.weighted_groups[::-1])


def test_digest_matches_documented_byte_form():
    def little_endian(value, size):
        return value.to_bytes(size, "little")

    def column_bytes(columns):
        return b"".join(little_endian(value, 4) for value in (len(columns), *columns))

    def selector_bytes(kind):
        name = kind.encode("utf-8")
        return little_endian(len(name), 4) + name

    prefix = column_bytes([0]) + selector_bytes("all") + column_bytes([3, 1, 2]) + selector_bytes("g-subset/1")
    half = little_endian(0, 8) + little_endian(2**63, 8)
    full = little_endian(1, 8) + little_endian(0, 8)
    selection = groups()
    assert selections_digest(selection) == hashlib.sha256(prefix + half + half).hexdigest()
    selection[1]["selector"]["g-subset/1"][1] = 2**64
    assert selections_digest(selection) == hashlib.sha256(prefix + half + full).hexdigest()


def test_multigroup_pack_binds_column_layout(walks):
    from dmipy_sim.replay.weighted_field import descriptor, group_columns
    from tests.replay.test_weighted_field import field_plan, make_pack

    multi, dense, *_, env = walks
    pack = make_pack(multi, env, weighted_field_plan=field_plan(dense))
    channel = descriptor(pack.meta)
    check_selections(channel, multi.weighted_groups)
    assert group_columns(pack.meta) == {0: (0, True), 1: (1, False), 2: (1, False), 3: (1, False)}


def test_single_selection_keeps_fixed_step_codes(walks):
    from dmipy_sim.replay.weighted_field import CODES, KEYS, descriptor
    from tests.replay.test_weighted_field import field_plan, make_pack

    _, _, sparse, _, env = walks
    grouped, _ = run_walk(field_weights=weights(), start_voxel=sparse.start_voxel, walker_batch_size=19,
                          field_selections=[dict(columns=[3, 0, 1, 2], selector={"g-subset/1": THRESHOLDS})])
    plan = field_plan(sparse)
    original = make_pack(sparse, env, weighted_field_plan=plan)
    selected = make_pack(grouped, env, weighted_field_plan=plan)
    channel = descriptor(selected.meta)
    assert channel["steps_sha256"] == plan["steps_sha256"]
    for window in channel["windows"]:
        assert window["weights"]["selector"] == sparse.work["weighted_field"]["selector"]
        check_selections(window["weights"], grouped.weighted_groups)
    for name in (KEYS, CODES, f"s1/{CODES}"):
        assert_same_bits(selected.arrays[name], original.arrays[name], name)


def test_group_records_follow_take_window_join_and_save(walks, tmp_path):
    from dataclasses import replace

    from dmipy_sim.coefficient_walk import CoefficientWalk, join_walks

    walk = walks[0]
    left = walk.take(np.arange(19))
    right = replace(walk.take(np.arange(19, N)), first_walker=19)
    joined = join_walks([left, right])
    for expected, actual in zip(walk.weighted_groups, joined.weighted_groups):
        assert_same_bits(actual["coeffs"], expected["coeffs"], "joined coefficients")
        check_group_rows(actual, N)
    cut = joined.take([N - 1, 0, 1]).window(1)
    path = tmp_path / "group-walk.safetensors"
    cut.save(path)
    loaded = CoefficientWalk.load(path)
    check_selections(loaded.work["weighted_field"], loaded.weighted_groups)
    for expected, actual in zip(cut.weighted_groups, loaded.weighted_groups):
        check_group_rows(actual, 3)
        assert_same_bits(actual["coeffs"], expected["coeffs"], "saved coefficients")
    assert_same_bits(loaded.weighted_groups[0]["coeffs"], walk.weighted_groups[0]["coeffs"][[N - 1, 0, 1], 1:2],
                     "taken rows in window order")


def test_public_walk_accepts_field_selections():
    from dmipy_replay.phantom import Grid
    from dmipy_sim import walk
    from dmipy_sim.spec.seeding import StratifiedByVoxel
    from tests._envelope import walk_envelope
    from tests.replay.test_weighted_field import K_POSITION, L, cell

    spec = cell().spec
    draw = StratifiedByVoxel(Grid(shape=(2, 1, 1), voxel_size_m=(L / 2, L, L)),
                            {"extra": 4, "intra_exchanging": 2})
    selection = groups()
    selection[1]["selector"] = {"g-subset/1": [0, 2**64]}
    with pytest.warns(UserWarning, match="do not start at spatial equilibrium"):
        result = walk(spec, T_max=4 * H, block_h=H, K=K_POSITION, block_order=0, K_c3=K,
                      field_read_interval=H, events_capacity=24, envelope=walk_envelope(of=spec),
                      seeding=draw, field_source_read="exact", field_weights=weights(),
                      field_selections=selection, first_walker=17, require_gpu=False)
    dense, sparse = result.weighted_groups
    np.testing.assert_array_equal(dense["indices"], np.arange(result.n_walkers))
    np.testing.assert_array_equal(sparse["rows"], np.flatnonzero(result.start_voxel == 1))
    np.testing.assert_array_equal(sparse["indices"], sparse["rows"] + 17)
