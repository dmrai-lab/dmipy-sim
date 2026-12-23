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
    labels = voxel_labels(ordinary, assembly_grid(ordinary))
    settings.update(field_weights=weights, field_partition=tuple(range(12)), start_voxel=labels)
    sparse, _ = run_walk(**settings, field_voxel_thresholds=[2**63] * 2)
    dense, _ = run_walk(**settings, field_voxel_thresholds=[2**64] * 2)
    return ordinary, sparse, dense, env, weights


def voxel_labels(walk, grid):
    ijk, inside = grid.bin(walk.position_coeffs[:, 0, 0])
    assert inside.all()
    return np.ravel_multi_index(ijk.T, grid.shape)


def walk_layout(walk, env):
    """The contact layout of the walk ``walk`` its shards share, fixed once on the walk itself."""
    from dmipy_sim.replay.bank import plan_contact_container

    return plan_contact_container(walk, n_walkers=walk.n_walkers, envelope=env)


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


def assembly_grid(ordinary):
    from dmipy_replay.phantom.grid import Grid

    um = 1e-6
    starts = np.asarray(ordinary.position_coeffs[:, 0, 0], np.float64) / um
    centre_x = round(float(np.median(starts[:, 0])))
    width_x = int(np.ceil(np.abs(starts[:, 0] - centre_x).max())) + 1
    _, ymin, zmin = np.floor(starts.min(axis=0)).astype(int) - 1
    _, ymax, zmax = np.ceil(starts.max(axis=0)).astype(int) + 1
    return Grid(shape=(2, 1, 1), voxel_size_m=(width_x * um, (ymax - ymin) * um, (zmax - zmin) * um),
                origin_m=((centre_x - width_x / 2) * um, (ymin + ymax) / 2 * um, (zmin + zmax) / 2 * um))


def assembly_shards(which, **kw):
    """Two rounds with stable, disjoint ranges of the original walk's seed."""
    ordinary, sparse, dense, env, _ = assembly_walks()
    walk = {"ordinary": ordinary, "sparse": sparse, "dense": dense}[which]
    grid = assembly_grid(ordinary)
    halves = (np.arange(N // 2), np.arange(N // 2, N))
    if which != "ordinary":
        kw["weighted_field_plan"] = assembly_plan()
    kw.setdefault("blt_container", walk_layout(walk, env))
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
    extra = {f"weighted_field_codes_escape_{kind}" for kind in ("index", "value")}
    assert set(sparse[1]["columns"]) == set(ordinary[1]["columns"]) | extra
    for name, column in ordinary[1]["columns"].items():
        assert column == sparse[1]["columns"][name]
        for part in column["parts"]:
            assert (sparse[0] / part["file"]).read_bytes() == (ordinary[0] / part["file"]).read_bytes(), name
    for name in extra:
        assert _layout_tensor(sparse, "columns", name).size == 0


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
    layout = walk_layout(walk, env)
    pack = make_pack(walk.take(first), env, fidelity="derived", voxel_grid=grid, weighted_field_plan=assembly_plan(),
                     blt_container=layout)
    prepared = prepare_block("empty", pack, grid).save(str(tmp_path / "empty.prepared"))
    con.append(prepared)
    con.checkpoint()
    con = Consolidator(tmp_path, grid=grid)
    con.resume()
    con.add("next", make_pack(walk.take(second), env, fidelity="derived", voxel_grid=grid,
                              weighted_field_plan=assembly_plan(), blt_container=layout))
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
    from tests._envelope import without_relaxivity
    rewindow_pack(merged, 4 * H, out_path=out_path, envelope=without_relaxivity(merged))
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


def grouped_grid(walk, n_cells):
    from dmipy_replay.phantom.grid import Grid

    starts = np.asarray(walk.position_coeffs[:, 0, 0], np.float64)
    unit = 1e-8
    lower = np.floor(starts.min(axis=0) / unit) - 1
    widths = np.ceil(starts.max(axis=0) / unit) + 1 - lower
    widths[0] = np.ceil(widths[0] / n_cells)
    return Grid(shape=(n_cells, 1, 1), voxel_size_m=widths * unit, origin_m=(lower + widths / 2) * unit)



def grouped_settings_on_grid(walk, settings, grid):
    from dmipy_sim.fields.selections import SUBSET

    selections = deepcopy(settings["field_selections"])
    for group in selections:
        selector = group["selector"]
        if isinstance(selector, dict):
            assert len(selector[SUBSET]) == 1
            selector[SUBSET] *= int(np.prod(grid.shape))
    return dict(settings, start_voxel=voxel_labels(walk, grid), field_selections=selections)


def grouped_shards(split, *, window_T=4 * H, voxel_grid=None):
    from tests.replay.test_weighted_field import grouped_fixture

    walk, env, _, plan, settings = grouped_fixture(window_T)
    if voxel_grid is not None:
        settings = grouped_settings_on_grid(walk, settings, voxel_grid)
    shards = []
    for a, b in ((0, split), (split, N)):
        shard_settings = dict(settings, first_walker=walk.first_walker + a, start_voxel=settings["start_voxel"][a:b])
        piece, _ = run_walk(n=b - a, **shard_settings)
        shards.append(make_pack(piece, env, weighted_field_plan=plan, blt_container=((None, 8),), voxel_grid=voxel_grid))
    return shards


@pytest.mark.parametrize("split", [1, 20, 39])
def test_grouped_shard_codes_and_sparse_rebase(split):
    from dmipy_sim.replay.bank import merge_packs
    from dmipy_sim.replay.weighted_field import descriptor, is_weighted_tensor
    from tests.replay.test_weighted_field import grouped_fixture

    walk, env, _, plan, _ = grouped_fixture()
    whole = make_pack(walk, env, weighted_field_plan=plan)
    merged = merge_packs(grouped_shards(split), id="joined", overlap="recertify", device="numpy")
    for name in whole.arrays:
        if is_weighted_tensor(name):
            assert_same_bits(merged.arrays[name], whole.arrays[name], name)
    assert descriptor(merged.meta)["ordinary_counter_runs"] == [[walk.seed, walk.first_walker, N]]


@pytest.mark.parametrize("field", ["group_layout", "selector", "selections_digest", "steps_sha256", "sketch.spec_sha256"])
def test_grouped_assembly_refuses_mismatched_metadata(tmp_path, field):
    from hashlib import sha256
    from dmipy_sim.replay.bank import merge_packs
    from dmipy_sim.replay.consolidate import Consolidator
    from dmipy_sim.replay.weighted_field import descriptor
    from tests.replay.test_weighted_field import grouped_fixture

    walk, *_ = grouped_fixture(8 * H)
    grid = grouped_grid(walk, 2)
    first, second = grouped_shards(20, window_T=8 * H, voxel_grid=grid)
    meta = deepcopy(second.meta)
    channel = descriptor(meta)
    if field == "group_layout":
        channel["groups"][1]["columns"].reverse()
    elif field == "selector":
        channel["groups"][1]["selector"]["g-subset/1"][0] += 1
    elif field == "selections_digest":
        channel[field] = "0" * 64
    elif field == "sketch.spec_sha256":
        channel["weights"]["sketch"]["spec_sha256"] = "0" * 64
    else:
        steps = np.asarray(channel["steps"], dtype="<f8")
        steps[0, 0, 0] = np.nextafter(steps[0, 0, 0], np.inf)
        channel.update(steps=steps.tolist(), steps_sha256=sha256(steps.tobytes()).hexdigest())
    second = type(second)(second.arrays, meta)
    with pytest.raises(ValueError, match=rf"weighted_field\.{field}"):
        merge_packs([first, second], id="mismatch", overlap="recertify", device="numpy")
    con = Consolidator(tmp_path, grid=grid)
    con.add("first", first)
    with pytest.raises(ValueError, match=rf"weighted_field\.{field}"):
        con.add("second", second)
    assert con.n_rows == first.n_walkers


def test_grouped_layout_sorts_dense_codes_with_ordinary_rows(tmp_path):
    from dmipy_replay.replay.features import WEIGHTED_FIELD_ESCAPES
    from dmipy_sim.replay.bank import merge_packs
    from dmipy_sim.replay.consolidate import Consolidator, prepare_block
    from dmipy_sim.replay.weighted_field import (counter_rows, decode_weighted_field, descriptor, escape_code_name,
                                                is_weighted_tensor)
    from tests.replay.test_weighted_field import grouped_fixture

    walk, env, matrix, plan, settings = grouped_fixture(8 * H)
    grid = grouped_grid(walk, 4)
    walk, _ = run_walk(**grouped_settings_on_grid(walk, settings, grid))
    ijk, inside = grid.bin(np.asarray(walk.position_coeffs[:, 0, 0]))
    assert inside.all()
    layout = walk_layout(walk, env)
    shards = []
    for parity in range(2):
        piece = walk.take(np.flatnonzero(ijk[:, 0] % 2 == parity))
        groups = []
        for group in piece.weighted_groups:
            coeffs = np.asarray(group["coeffs"]).copy()
            peaks = np.asarray(plan["pilot"]["a_max"])[group["columns"]]
            location = np.unravel_index(peaks.argmax(), peaks.shape)
            coeffs[(-1, 0, *location)] = 10 * peaks[location] * plan["pilot"]["headroom"]
            groups.append(dict(group, coeffs=coeffs))
        shards.append(make_pack(replace(piece, weighted_groups=groups), env, voxel_grid=grid,
                                weighted_field_plan=plan, blt_container=layout))
    path = tmp_path / "layout"
    con = Consolidator(path, grid=grid, cap_bytes=200)
    orders = []
    parts = {k: [] for k in shards[0].arrays if is_weighted_tensor(k) and escape_code_name(k) is None}
    offset = 0
    for i, pack in enumerate(shards):
        prepared = prepare_block(str(i), pack, grid)
        indices, _ = counter_rows(descriptor(pack.meta))
        ijk, inside = grid.bin(pack.r0)
        assert inside.all()
        pool = np.asarray(pack.arrays["comp_static"])
        order = np.lexsort((pool, np.ravel_multi_index(ijk.T, grid.shape)))
        orders.append(indices[order])
        selected = np.flatnonzero(np.isin(order, pack.arrays["weighted_field_g1_rows"]))
        sparse_order = np.searchsorted(pack.arrays["weighted_field_g1_rows"], order[selected])
        for k, values in parts.items():
            if k == "weighted_field_g1_rows":
                values.append(selected + offset)
            else:
                values.append(pack.arrays[k][order if k == "weighted_field_g0_codes" else sparse_order])
        offset += len(order)
        con.append(prepared.save(str(tmp_path / f"prepared-{i}")))
        con.checkpoint()
        con = Consolidator(path, grid=grid, cap_bytes=200)
        con.resume()
    manifest, index = con.finish("grouped")
    assert WEIGHTED_FIELD_ESCAPES in manifest["meta"]["requires"]
    assert set(manifest["sparse_columns"]) == set(parts) - {"weighted_field_g0_codes"}
    layout = (path, manifest, index)
    actual = {}
    for k, values in parts.items():
        table = "columns" if k == "weighted_field_g0_codes" else "sparse_columns"
        actual[k] = _layout_tensor(layout, table, k)
        assert_same_bits(actual[k], np.concatenate(values), k)
    for k in shards[0].arrays:
        if escape_code_name(k) is not None:
            actual[k] = _layout_tensor(layout, "columns", k)
            assert manifest["columns"][k]["per_row"] is False
    channel = descriptor(manifest["meta"])
    indices, _ = counter_rows(channel)
    np.testing.assert_array_equal(indices, np.concatenate(orders))
    merged = merge_packs(shards, id="joined", device="numpy")
    assert WEIGHTED_FIELD_ESCAPES in merged.meta["requires"]
    merged_channel = descriptor(merged.meta)
    for group in range(2):
        assert channel["windows"][0]["groups"][group]["escapes"] == 2
        assert merged_channel["windows"][0]["groups"][group]["escapes"] == 2
        actual_modes = decode_weighted_field(actual, channel, expected_weights=matrix, group=group)
        expected = np.concatenate([decode_weighted_field(pk.arrays, descriptor(pk.meta),
                                                        expected_weights=matrix, group=group) for pk in shards])
        assert_same_bits(decode_weighted_field(merged.arrays, merged_channel, expected_weights=matrix, group=group),
                         expected, "merged escape rows")
        stored_indices = indices if group == 0 else actual["weighted_field_g1_indices"]
        source_indices = np.concatenate([counter_rows(descriptor(pk.meta))[0] if group == 0 else
                                         pk.arrays["weighted_field_g1_indices"] for pk in shards])
        by_index = np.argsort(source_indices)
        np.testing.assert_array_equal(actual_modes, expected[by_index[np.searchsorted(source_indices[by_index], stored_indices)]])


def test_grouped_secondary_codec_rewindow_and_truncate(tmp_path):
    from dmipy_replay import read_rpk
    from dmipy_replay.replay.codec import CODEC
    from dmipy_replay.replay.container import read_safetensors
    from dmipy_sim.replay.bank import mode_window_matrix
    from dmipy_sim.replay.reencode import rewindow_pack, truncate_pack
    from dmipy_sim.replay.weighted_field import decode_weighted_field, descriptor, is_weighted_tensor
    from tests.replay.test_weighted_field import grouped_fixture

    walk, env, matrix, plan, _ = grouped_fixture(8 * H)
    parent = make_pack(walk, env, weighted_field_plan=plan)
    path = tmp_path / "secondary.rpk"
    make_pack(walk, env, weighted_field_plan=plan, out_path=str(path), codec=CODEC, chunk_walkers=8)
    assert "pos_x_b0z12_chunks" in read_safetensors(path)[0]
    stored = read_rpk(path)
    for name in parent.arrays:
        if is_weighted_tensor(name):
            assert_same_bits(stored.arrays[name], parent.arrays[name], name)
    from tests._envelope import without_relaxivity
    child = rewindow_pack(stored, 4 * H, out_path=tmp_path / "rewindowed.rpk", envelope=without_relaxivity(stored))
    rec = descriptor(child.meta)
    assert rec["steps"] == descriptor(parent.meta)["steps"]
    assert rec["groups"] == descriptor(parent.meta)["groups"]
    for i in range(2):
        projection = mode_window_matrix(8 * H, K, i * 4 * H, 4 * H, K)
        for group, layout in enumerate(rec["groups"]):
            original = decode_weighted_field(parent.arrays, descriptor(parent.meta), expected_weights=matrix, group=group)
            expected = np.einsum("jk,wcrk->wcrj", projection, original)
            actual = decode_weighted_field(child.arrays, rec, expected_weights=matrix, group=group, window=i)
            assert np.all(np.abs(actual - expected) <= .5 * np.asarray(rec["steps"])[layout["columns"]])
    truncated = truncate_pack(child, 1)
    assert descriptor(truncated.meta)["windows"] == rec["windows"][:1]
    for name in truncated.arrays:
        if is_weighted_tensor(name):
            assert_same_bits(truncated.arrays[name], child.arrays[name], name)


@pytest.mark.parametrize("with_escapes", [False, True])
def test_dense_shard_set_keeps_escape_sidecars_in_final_row_order(tmp_path, with_escapes):
    from dmipy_replay.replay.features import WEIGHTED_FIELD_ESCAPES
    from dmipy_sim.replay.consolidate import consolidate_shard_set, verify_shard_set
    from dmipy_sim.replay.container import save_pack
    from dmipy_sim.replay.weighted_field import descriptor
    from tests.replay.test_weighted_field import grouped_fixture

    walk, env, _, plan, _ = grouped_fixture(8 * H, dense=True)
    layout = walk_layout(walk, env)
    grid = grouped_grid(walk, 4)
    first, second = walk.take(np.arange(20)), walk.take(np.arange(20, N))
    if with_escapes:
        groups = list(second.weighted_groups)
        group = groups[1]
        data = np.asarray(group["coeffs"]).copy()
        column, component, mode = np.unravel_index(np.abs(data[5, 0]).argmax(), data[5, 0].shape)
        peak = np.asarray(plan["pilot"]["a_max"])[group["columns"][column], component, mode]
        data[5, 0, column, component, mode] = 10 * peak * plan["pilot"]["headroom"]
        groups[1] = dict(group, coeffs=data)
        second = replace(second, weighted_groups=groups)
    paths, packs = [], []
    for i, piece in enumerate((first, second)):
        pack = make_pack(piece, env, weighted_field_plan=plan, blt_container=layout)
        path = tmp_path / f"shard-{i}.rpk"
        save_pack(pack, path)
        paths.append(path)
        packs.append(pack)
    out = tmp_path / "layout"
    manifest, index = consolidate_shard_set(paths, out, grid=grid, id="dense")
    assert (WEIGHTED_FIELD_ESCAPES in manifest["meta"].get("requires", [])) is with_escapes
    record = descriptor(manifest["meta"])["windows"][0]["groups"][1]
    assert record["escapes"] == int(with_escapes)
    layout = (out, manifest, index)
    keys = _layout_tensor(layout, "columns", "weighted_field_g1_codes_escape_index")
    values = _layout_tensor(layout, "columns", "weighted_field_g1_codes_escape_value")
    assert len(keys) == len(values) == int(with_escapes)
    if with_escapes:
        sources = _layout_tensor(layout, "columns", "row_source")
        np.testing.assert_array_equal(sources[keys[:, 0]], [[1, 5]])
        assert_same_bits(values, packs[1].arrays["weighted_field_g1_codes_escape_value"], "dense layout escape values")
    else:
        positions, _ = consolidate_shard_set(paths, tmp_path / "positions", grid=grid, id="positions", channels=["pos_*"])
        assert WEIGHTED_FIELD_ESCAPES not in positions["meta"].get("requires", [])
    verify_shard_set(out)
