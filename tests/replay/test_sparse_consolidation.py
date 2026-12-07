"""Sparse weighted rows through the producer's replay assembly entry points."""

from copy import deepcopy
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from tests.replay.test_weighted_field import H, K, N, TEST_HOST, assert_same_bits, caller_weights, cell, make_pack, run_walk


@lru_cache(maxsize=1)
def assembly_walks():
    """The same seeded sealed walk with ordinary, sparse and dense field storage."""
    settings = dict(geometry=cell(static=True), window_T=8 * H, raw_subset=0)
    ordinary, env = run_walk(**settings)
    weights = caller_weights(ordinary.field_basis.outer_radii)
    settings.update(field_weights=weights, field_partition=tuple(range(12)), start_voxel=np.zeros(N, np.int32))
    sparse, _ = run_walk(**settings, field_voxel_thresholds=[2**63])
    dense, _ = run_walk(**settings, field_voxel_thresholds=[2**64])
    return ordinary, sparse, dense, env, weights


@lru_cache(maxsize=1)
def assembly_plan():
    from dmipy_sim.replay.bank import mode_window_matrix
    from dmipy_sim.replay.weighted_field import plan_weighted_field

    dense = assembly_walks()[2]
    original = dense.weighted_field_coeffs[:, 0]
    projected = [np.einsum("jk,wcrk->wcrj", mode_window_matrix(8 * H, K, i * 4 * H, 4 * H, K), original)
                 for i in range(2)]
    maxima = np.max(np.abs([original, *projected]), axis=0)
    return plan_weighted_field(maxima, TEST_HOST, seed=dense.seed, a_max_source="pilot_max_abs_in_planned_windows")


def assembly_shards(which, **kw):
    """Two rounds with stable, disjoint ranges of the original walk's seed."""
    from dmipy_replay.phantom.grid import Grid

    ordinary, sparse, dense, env, _ = assembly_walks()
    walk = {"ordinary": ordinary, "sparse": sparse, "dense": dense}[which]
    um = 1e-6
    starts = np.asarray(ordinary.position_coeffs[:, 0, 0], np.float64) / um
    centre_x = round(float(np.median(starts[:, 0])))
    width_x = int(np.ceil(np.abs(starts[:, 0] - centre_x).max())) + 1
    _, ymin, zmin = np.floor(starts.min(axis=0)).astype(int) - 1
    _, ymax, zmax = np.ceil(starts.max(axis=0)).astype(int) + 1
    grid = Grid(shape=(2, 1, 1), voxel_size_m=(width_x * um, (ymax - ymin) * um, (zmax - zmin) * um),
                origin_m=((centre_x - width_x / 2) * um, (ymin + ymax) / 2 * um, (zmin + zmax) / 2 * um))
    halves = (np.arange(N // 2), np.arange(N // 2, N))
    if which != "ordinary":
        kw["weighted_field_plan"] = assembly_plan()
    shards = [make_pack(replace(walk.take(rows), first_walker=int(rows[0])), env,
                        fidelity="derived", voxel_grid=grid, **kw) for rows in halves]
    return grid, shards


def layout_array(root, column, name):
    from safetensors.numpy import load_file

    pieces = [load_file(root / part["file"])[name] for part in column["parts"]]
    return np.concatenate(pieces) if pieces else np.empty(column["shape"], dtype=column["dtype"])


@pytest.fixture(scope="module")
def layouts(tmp_path_factory):
    from dmipy_sim.replay.bank import merge_packs
    from dmipy_sim.replay.consolidate import Consolidator, prepare_block

    out = {}
    root = tmp_path_factory.mktemp("weighted-layouts")
    for kind in ("ordinary", "sparse", "dense"):
        grid, shards = assembly_shards(kind)
        packed = root / f"{kind}.rpk"
        merged = merge_packs(shards, id=kind, out_path=packed, overlap="recertify", device="numpy")
        path = root / kind
        con = Consolidator(path, grid=grid, cap_bytes=200)
        prepared = prepare_block(kind, merged, grid).save(str(root / f"{kind}.prepared"))
        con.append(prepared)
        con.checkpoint()
        con = Consolidator(path, grid=grid, cap_bytes=200)
        con.resume()
        manifest, index = con.finish(kind)
        out[kind] = (path, manifest, index)
    return out


def _layout_tensor(layout, column, name):
    path, manifest, _ = layout
    return layout_array(path, manifest[column][name], name)


def test_sparse_layout_keeps_every_selected_row(layouts):
    from dmipy_sim.replay.weighted_field import ROWS

    ordinary, sparse = layouts["ordinary"], layouts["sparse"]
    assert ordinary[2] == sparse[2]
    selected = assembly_walks()[1].weighted_field_indices
    meta = sparse[1]["meta"]["compression"]["channels"]["weighted_field"]["windows"][0]["weights"]
    assert meta == assembly_walks()[1].work["weighted_field"]
    for name in sparse[1]["sparse_columns"]:
        assert len(_layout_tensor(sparse, "sparse_columns", name)) == len(selected), name
    assert len(_layout_tensor(sparse, "sparse_columns", ROWS)) < sparse[2]["n_rows"]


def test_sparse_layout_keeps_selected_row_order_and_bytes(layouts):
    from dmipy_sim.replay.weighted_field import INDICES, ROWS

    dense, sparse = layouts["dense"], layouts["sparse"]
    rows = _layout_tensor(sparse, "sparse_columns", ROWS)
    assert np.all(np.diff(rows) > 0)
    dense_indices = _layout_tensor(dense, "sparse_columns", INDICES)
    assert np.any(np.diff(dense_indices) < 0)
    selected = assembly_walks()[1].weighted_field_indices
    np.testing.assert_array_equal(rows, np.flatnonzero(np.isin(dense_indices, selected)))
    for name in sparse[1]["sparse_columns"]:
        assert_same_bits(_layout_tensor(sparse, "sparse_columns", name),
                         _layout_tensor(dense, "sparse_columns", name)[rows], name)


def test_sparse_layout_keeps_original_walker_keys(layouts):
    from dmipy_sim.engine.physics import seed_keys, walker_keys
    from dmipy_sim.replay.weighted_field import INDICES, KEYS

    sparse = layouts["sparse"]
    walk = assembly_walks()[1]
    _, _, key = seed_keys(walk.seed)
    keys = np.asarray(walker_keys(key, walk.first_walker, walk.n_walkers))
    indices = _layout_tensor(sparse, "sparse_columns", INDICES)
    assert_same_bits(_layout_tensor(sparse, "sparse_columns", KEYS), keys[indices - walk.first_walker], KEYS)


def test_sparse_layout_ordinary_columns_are_byte_identical(layouts):
    ordinary, sparse = layouts["ordinary"], layouts["sparse"]
    assert ordinary[1]["columns"] == sparse[1]["columns"]
    for name, column in sparse[1]["columns"].items():
        for part in column["parts"]:
            assert (sparse[0] / part["file"]).read_bytes() == (ordinary[0] / part["file"]).read_bytes(), name


def test_sparse_layout_rebases_rows_after_an_empty_block(tmp_path):
    from dmipy_sim.replay.consolidate import Consolidator, prepare_block
    from dmipy_sim.replay.weighted_field import INDICES, ROWS

    grid, _ = assembly_shards("sparse")
    _, walk, _, env, _ = assembly_walks()
    ijk, inside = grid.bin(walk.position_coeffs[:, 0, 0])
    assert inside.all()
    first = np.flatnonzero((ijk[:, 0] == 0) & ~np.isin(np.arange(N), walk.weighted_field_rows))
    second = np.flatnonzero(ijk[:, 0] == 1)
    assert len(first)
    con = Consolidator(tmp_path, grid=grid)
    pack = make_pack(walk.take(first), env, fidelity="derived", voxel_grid=grid, weighted_field_plan=assembly_plan())
    prepared = prepare_block("empty", pack, grid).save(str(tmp_path / "empty.prepared"))
    con.append(prepared)
    con.checkpoint()
    con = Consolidator(tmp_path, grid=grid)
    con.resume()
    con.add("next", make_pack(walk.take(second), env, fidelity="derived", voxel_grid=grid,
                              weighted_field_plan=assembly_plan()))
    manifest, index = con.finish("sparse")
    selected = np.flatnonzero(np.isin(second, walk.weighted_field_rows))
    assert len(selected)
    layout = (tmp_path, manifest, index)
    np.testing.assert_array_equal(_layout_tensor(layout, "sparse_columns", ROWS), len(first) + selected)
    np.testing.assert_array_equal(_layout_tensor(layout, "sparse_columns", INDICES), second[selected])


@pytest.mark.parametrize("field", ["sha256", "selector"])
def test_sparse_assembly_refuses_mismatched_metadata(tmp_path, field):
    from dmipy_sim.replay.bank import merge_packs
    from dmipy_sim.replay.consolidate import Consolidator
    from dmipy_sim.replay.weighted_field import descriptors

    grid, (first, second) = assembly_shards("sparse")
    meta = deepcopy(second.meta)
    weights = descriptors(meta)[0]["weights"]
    if field == "sha256":
        weights[field] = "0" * 64
    else:
        weights[field]["thresholds"][0] += 1
    second = type(second)(second.arrays, meta)
    with pytest.raises(ValueError, match=rf"weighted_field\.weights\.{field}"):
        merge_packs([first, second], id="mismatch", overlap="recertify", device="numpy")
    con = Consolidator(tmp_path, grid=grid)
    con.add("first", first)
    with pytest.raises(ValueError, match=rf"weighted_field\.weights\.{field}"):
        con.add("second", second)
    assert con.n_rows == first.n_walkers


def test_sparse_assembly_refuses_one_ulp_step_mismatch(tmp_path):
    from hashlib import sha256

    from dmipy_sim.replay.bank import merge_packs
    from dmipy_sim.replay.consolidate import Consolidator
    from dmipy_sim.replay.weighted_field import descriptor

    grid, (first, second) = assembly_shards("sparse")
    meta = deepcopy(second.meta)
    channel = descriptor(meta)
    steps = np.asarray(channel["steps"], dtype="<f8")
    steps[0, 0, 0] = np.nextafter(steps[0, 0, 0], np.inf)
    channel.update(steps=steps.tolist(), steps_sha256=sha256(steps.tobytes()).hexdigest())
    second = type(second)(second.arrays, meta)
    with pytest.raises(ValueError, match=r"weighted_field\.steps_sha256"):
        merge_packs([first, second], id="mismatch", overlap="recertify", device="numpy")
    con = Consolidator(tmp_path, grid=grid)
    con.add("first", first)
    with pytest.raises(ValueError, match=r"weighted_field\.steps_sha256"):
        con.add("second", second)
    assert con.n_rows == first.n_walkers


def test_sparse_secondary_encoding_and_rewindow(tmp_path):
    from dmipy_replay import read_rpk
    from dmipy_replay.replay.codec import CODEC
    from dmipy_replay.replay.container import read_safetensors
    from dmipy_sim.replay.bank import merge_packs, mode_window_matrix, window_of_pack
    from dmipy_sim.replay.reencode import rewindow_pack
    from dmipy_sim.replay.weighted_field import INDICES, SHARED, decode_weighted_field, descriptor, is_weighted_tensor

    _, fixed = assembly_shards("sparse")
    _, sparse, _, env, W = assembly_walks()
    for i, plain in enumerate(fixed):
        path = tmp_path / f"secondary-{i}.rpk"
        start = i * (N // 2)
        make_pack(replace(sparse.take(np.arange(start, start + N // 2)), first_walker=start), env,
                  codec=CODEC, chunk_walkers=8, fidelity="derived", out_path=str(path), weighted_field_plan=assembly_plan())
        stored, _ = read_safetensors(path)
        assert "pos_x_b0z12_chunks" in stored
        restored = read_rpk(path)
        for name in plain.arrays:
            if is_weighted_tensor(name):
                assert_same_bits(restored.arrays[name], plain.arrays[name], name)

    merged = merge_packs(fixed, id="sparse", overlap="recertify", device="numpy")
    plan = descriptor(merged.meta)
    parent = plan["windows"][0]
    indices = merged.arrays[INDICES]
    original = decode_weighted_field(merged.arrays, plan, walker_index=indices, expected_weights=W)
    with pytest.raises(ValueError, match=r"weighted_field_plan.*new plan"):
        window_of_pack(merged, 0, 4 * H, path_K=K - 1)
    out_path = tmp_path / "rewindowed.rpk"
    rewindow_pack(merged, 4 * H, out_path=out_path)
    rewindowed = read_rpk(out_path)
    for name in SHARED:
        assert_same_bits(rewindowed.arrays[name], merged.arrays[name], name)
    child = descriptor(rewindowed.meta)
    assert child["steps_sha256"] == plan["steps_sha256"]
    assert child["steps"] == plan["steps"]
    assert child["bits"] == plan["bits"]
    for i, window in enumerate(child["windows"]):
        assert window["weights"] == parent["weights"]
        assert window["dither"]["window"] == i
        assert window["dither"]["generation"] == parent["dither"]["generation"] + 1
        arrays = rewindowed.window(i).arrays
        actual = decode_weighted_field(arrays, child, walker_index=indices, expected_weights=W, window=i)
        projection = mode_window_matrix(parent["T"], parent["K"], i * 4 * H, 4 * H, window["K"])
        expected = np.einsum("jk,wcrk->wcrj", projection, original)
        assert np.all(np.abs(actual - expected) <= .5 * np.asarray(child["steps"]))
