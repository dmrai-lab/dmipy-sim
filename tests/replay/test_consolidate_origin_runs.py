"""The writer's origin runs preserve source dither and field coding through voxel reordering."""
from hashlib import sha256
import json
from pathlib import Path
import runpy
from zipfile import ZipFile

import numpy as np
import pytest
from safetensors.numpy import load_file

from dmipy_sim.replay.consolidate import Consolidator, consolidate, consolidate_shard_set, prepare_block, verify_shard_set
from dmipy_sim.replay.host_dither import descriptor_dither

DATA = Path(__file__).resolve().parents[1] / "data" / "origin_runs"


@pytest.fixture(scope="module")
def maker():
    return runpy.run_path(str(DATA / "make_fixture.py"))


@pytest.fixture(scope="module")
def coded(maker, tmp_path_factory):
    work = tmp_path_factory.mktemp("origins")
    packs, paths = maker["build_shards"](work / "shards", "coded")
    out = work / "layout"
    grid = maker["grid_for"](packs[0])
    layout, _ = consolidate_shard_set(paths, out, grid=grid, id="coded", sub=(2, 2, 1), cap_bytes=2048)
    return packs, paths, layout, out, grid


def _column(out, record, name):
    return np.concatenate([load_file(str(out / p["file"]))[name] for p in record["parts"]])


def _rows(out, manifest):
    return _column(out, manifest["columns"]["row_source"], "row_source")


def _origin_runs(out, manifest):
    columnar = manifest["meta"]["columnar"]
    assert columnar["origin_runs"] == "origin_runs"
    runs = _column(out, manifest["columns"]["origin_runs"], "origin_runs")
    assert runs.dtype == np.uint64
    return columnar["origin_shards"], runs


def _splitmix64(x):
    mask = (1 << 64) - 1
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def _source_key(record, row):
    for seed, first, count in record["runs"]:
        if row < count:
            return seed, first + row
        row -= count
    raise AssertionError("source dither runs do not cover the shard row")


def _regenerate(record, row, channels, modes, window=0):
    """Regenerate the original stream from the wire descriptor using scalar wrapping arithmetic."""
    seed, walker = _source_key(record, row)
    if window:
        seed = _splitmix64(_splitmix64(seed) ^ _splitmix64(window))
    key = _splitmix64(seed)
    mask = (1 << 64) - 1
    return np.array([[(_splitmix64(key ^ (((walker * channels + c) * modes + k) & mask)) >> 11)
                      * 2.0**-53 - 0.5 for k in range(modes)] for c in range(channels)])


def _check_dither(packs, origins, runs, source_rows):
    expected = []
    for pack in packs:
        cm = pack.meta["compression"]
        pm = cm["channels"]["susc_field_basis"]
        expected.append([(
            descriptor_dither(cm["dither"], 0, pack.n_walkers, 3, cm["K"], window),
            descriptor_dither(pm["dither"], 0, pack.n_walkers, pm["n_ch"], pm["K"], window),
        ) for window in (0, 1)])

    end = 0
    for start, shard, first, count in runs.tolist():
        assert start == end and count > 0
        origin = origins[shard]
        field = origin["susc_field_basis"]
        for row in range(count):
            wanted_shard, wanted_row = source_rows[start + row]
            for window in (0, 1):
                pos, susc = expected[wanted_shard][window]
                np.testing.assert_array_equal(
                    _regenerate(origin["position_dither"], first + row, 3, pos.shape[2], window), pos[wanted_row])
                np.testing.assert_array_equal(
                    _regenerate(field["dither"], first + row, field["n_ch"], field["K"], window), susc[wanted_row])
        end += count
    assert end == len(source_rows)


def test_voxel_order_regenerates_source_dither_row_for_row(coded):
    packs, _, manifest, out, _ = coded
    rows = _rows(out, manifest)
    assert np.count_nonzero(np.diff(rows[:, 0])) > 2
    assert manifest["meta"]["compression"]["dither"]["origin_runs"] == "origin_runs"
    assert "runs" not in manifest["meta"]["compression"]["dither"]
    origins, runs = _origin_runs(out, manifest)
    _check_dither(packs, origins, runs, rows)


def test_each_origin_run_uses_its_source_link_declaration(coded):
    packs, _, manifest, out, _ = coded
    rows = _rows(out, manifest)
    origins, runs = _origin_runs(out, manifest)
    source = [p.meta["compression"]["channels"]["susc_field_basis"] for p in packs]
    assert source[0]["linked"] != source[1]["linked"]
    assert source[0]["n_ch"] != source[1]["n_ch"]
    assert manifest["meta"]["requires"] == ["host_dither/1", "linked_channels/1"]
    top = manifest["meta"]["compression"]["channels"]["susc_field_basis"]
    assert top["origin_runs"] == "origin_runs"
    assert "linked" not in top
    for start, shard, _, count in runs.tolist():
        links = origins[shard]["susc_field_basis"]["linked"]
        assert [links] * count == [source[s]["linked"] for s, _ in rows[start:start + count]]
    for pack, origin in zip(packs, origins, strict=True):
        pm = pack.meta["compression"]["channels"]["susc_field_basis"]
        assert origin["susc_field_basis"]["channels"] == pm["channels"]
        for name, record in origin["field_columns"].items():
            np.testing.assert_array_equal(_column(out, record, name), pack.arrays[name])
    assert verify_shard_set(out)["shards"] == 2


def test_origin_layout_uses_the_smaller_refocusing_limit(coded, tmp_path):
    from dmipy_replay.replay.container import read_safetensors
    from dmipy_sim.replay.container import write_rpk

    _, paths, _, _, grid = coded
    arrays, header = read_safetensors(paths[1])
    meta = json.loads(header["rpk"])
    pm = meta["compression"]["channels"]["susc_field_basis"]
    assert pm["max_refocus_pulses"] == 2
    pm["max_refocus_pulses"] = 1
    limited = tmp_path / "limited.rpk"
    write_rpk(limited, arrays, meta)

    manifest, _ = consolidate_shard_set([paths[0], limited], tmp_path / "layout", grid=grid, id="refocusing")
    meta = manifest["meta"]
    assert [s["susc_field_basis"]["max_refocus_pulses"] for s in meta["columnar"]["origin_shards"]] == [2, 1]
    assert meta["compression"]["channels"]["susc_field_basis"]["max_refocus_pulses"] == 1


def test_mixed_coded_and_plain_shards_are_refused_by_name(maker, tmp_path):
    from dataclasses import replace
    from tests.replay.test_host_dither import build, walk_of

    walk = walk_of("cell_walk")
    paths = [tmp_path / "dithered.rpk", tmp_path / "plain.rpk"]
    for path, rows, coded in zip(paths, np.array_split(np.arange(walk.n_walkers), 2), (True, False), strict=True):
        shard = replace(walk.take(rows), first_walker=walk.first_walker + int(rows[0]))
        pack = build(shard, "native8", host_dither=coded, blt_container=None, out_path=str(path))
        assert ("dither" in pack.meta["compression"]) == coded
    grid = maker["grid_for"](pack)

    # Dither only, so the linked-field declaration check cannot mask this refusal.
    match = r"the shards differ in host coding \(compression\.dither, susc_field_basis\.dither / linked\)"
    with pytest.raises(ValueError, match=match):
        consolidate_shard_set(paths, tmp_path / "layout", grid=grid, id="mixed-coding")


@pytest.mark.parametrize("coding", ["coded", "float"])
def test_multi_window_event_columns_preserve_each_windows_records(maker, tmp_path, coding):
    packs, paths = maker["build_shards"](tmp_path / "shards", coding)
    out = tmp_path / "layout"
    manifest, index = consolidate_shard_set(paths, out, grid=maker["grid_for"](packs[0]), id="events")
    columns = manifest["columns"]
    rows = _rows(out, manifest)
    assert manifest["meta"]["walk_params"]["windows"]["n"] == 2
    event_times = []
    for prefix in ("", "s1/"):
        stream = prefix + "comp_events"
        count = stream + "_count"
        offsets = [pack.arrays[stream + "_offsets"] for pack in packs]
        want_counts = [offsets[s][i + 1] - offsets[s][i] for s, i in rows]
        np.testing.assert_array_equal(_column(out, columns[count], count), want_counts)
        final_offsets = np.r_[0, np.cumsum(want_counts)]
        assert final_offsets[-1] > 0
        for voxel in index["rows"]:
            np.testing.assert_array_equal(voxel["events"][prefix + "comp"], final_offsets[voxel["sub"]])
        for name in (count, stream + "_t", stream + "_label"):
            assert all(Path(part["file"]).parent == Path("columns", prefix) for part in columns[name]["parts"])
        for suffix in ("_t", "_label"):
            name = stream + suffix
            column = columns[name]
            assert column["count"] == count
            records = [pack.arrays[name] for pack in packs]
            want = np.concatenate([records[s][offsets[s][i]:offsets[s][i + 1]] for s, i in rows])
            actual = _column(out, column, name)
            np.testing.assert_array_equal(actual, want)
            if suffix == "_t":
                event_times.append(actual)
    assert not np.array_equal(*event_times)
    assert verify_shard_set(out)["shards"] == len(packs)


@pytest.mark.parametrize("damage", ["missing", "unknown_target"])
def test_malformed_origin_link_declaration_is_refused_by_name(coded, tmp_path, damage):
    from dmipy_replay.replay.container import read_safetensors
    from dmipy_sim.replay.container import write_rpk

    _, paths, _, _, grid = coded
    arrays, header = read_safetensors(paths[1])
    meta = json.loads(header["rpk"])
    pm = meta["compression"]["channels"]["susc_field_basis"]
    if damage == "missing":
        del pm["linked"]
    else:
        pm["linked"][0]["channel"] = "not_a_field_channel"
    changed = tmp_path / "changed.rpk"
    write_rpk(str(changed), arrays, meta)
    with pytest.raises(ValueError, match=r"susc_field_basis\.linked"):
        consolidate_shard_set([paths[0], changed], tmp_path / "layout", grid=grid, id="malformed")


def _stream_grid(grid):
    from dmipy_replay.phantom import Grid

    step = np.asarray(grid.step_m)
    centre = np.asarray(grid.corner_m) + step * np.asarray(grid.shape) / 2
    # Streaming blocks bin stored starts directly. The shard-set grid wraps periodic starts first.
    return Grid(shape=grid.shape, voxel_size_m=tuple(2 * step),
                origin_m=tuple(centre - step * (np.asarray(grid.shape) - 1)))


def _stream_rows(out, manifest, packs):
    starts = np.stack([_column(out, manifest["columns"][f"pos_{ax}_ends"], f"pos_{ax}_ends")[:, 0] for ax in "xyz"], axis=1)
    original = {tuple(r): (shard, i) for shard, pack in enumerate(packs) for i, r in enumerate(pack.r0)}
    assert len(original) == sum(pack.n_walkers for pack in packs)
    return np.array([original[tuple(r)] for r in starts])


def test_prepared_block_and_resumed_streaming_layout_preserve_origin_runs(maker, tmp_path):
    from tests.replay.test_host_dither import dithered

    pack = dithered("lumen_walk", "native8")
    grid = _stream_grid(maker["grid_for"](pack))
    out = tmp_path / "stream"
    prepared = prepare_block("first", pack, grid).save(str(tmp_path / "prepared"))
    stream = Consolidator(out, grid=grid)
    stream.append(prepared)
    stream.checkpoint()
    stream.finish("stream")

    stream = Consolidator(out)
    stream.resume()
    manifest, _ = stream.finish("stream")
    origins, runs = _origin_runs(out, manifest)
    assert len(origins) == 1
    rows = _stream_rows(out, manifest, [pack])
    assert np.count_nonzero(np.diff(rows[:, 1]) != 1) > 2
    _check_dither([pack], origins, runs, rows)


def test_streaming_block_merged_from_round_shards_preserves_both_source_runs(maker, tmp_path):
    from dataclasses import replace
    from tests.replay.test_host_dither import build, walk_of

    walk = walk_of("lumen_walk")
    folder = tmp_path / "shards"
    folder.mkdir()
    packs = []
    for i, rows in enumerate(np.array_split(np.arange(walk.n_walkers), 2)):
        shard = replace(walk.take(rows), first_walker=walk.first_walker + int(rows[0]))
        packs.append(build(shard, "native8", host_dither=True, link_field=True, blt_container=None,
                           out_path=str(folder / f"block-0000.p1.extra.r{i}.rpk")))
    out = tmp_path / "layout"
    manifest, _ = consolidate(folder, out, blocks=[0], id="rounds", grid=_stream_grid(maker["grid_for"](packs[0])))
    origins, runs = _origin_runs(out, manifest)
    assert len(origins) == 1 and len(origins[0]["position_dither"]["runs"]) == 2
    split = packs[0].n_walkers
    assert all(not first < split < first + count for _, _, first, count in runs.tolist())
    _check_dither(packs, origins, runs, _stream_rows(out, manifest, packs))


def test_plain_layout_matches_base_bytes(maker, tmp_path):
    layout = maker["build_layout"](tmp_path, "plain")
    actual = maker["plain_layout_digests"](layout)
    assert actual == json.loads((DATA / "plain-layout-sha256.json").read_text())


def test_origin_layout_is_byte_identical_with_workers_and_resume(coded, maker, tmp_path):
    _, paths, _, serial, grid = coded
    out = tmp_path / "layout"
    expected = {p.relative_to(serial): p.read_bytes() for p in maker["layout_files"](serial)}
    for jobs in (2, 1):
        consolidate_shard_set(paths, out, grid=grid, id="coded", sub=(2, 2, 1), cap_bytes=2048, jobs=jobs)
        assert {p.relative_to(out): p.read_bytes() for p in maker["layout_files"](out)} == expected


def _committed_layout(tmp_path, coding):
    checksums = dict(line.split()[::-1] for line in (DATA / "SHA256SUMS").read_text().splitlines())
    archive = DATA / f"{coding}.zip"
    assert sha256(archive.read_bytes()).hexdigest() == checksums[archive.name]
    out = tmp_path / coding
    with ZipFile(archive) as pack:
        pack.extractall(out)
    return out, json.loads((out / "manifest.json").read_text())


def test_committed_coded_and_float_layouts_cover_the_same_walk(tmp_path):
    coded_out, coded_manifest = _committed_layout(tmp_path, "coded")
    float_out, float_manifest = _committed_layout(tmp_path, "float")
    assert verify_shard_set(coded_out)["rows"] == verify_shard_set(float_out)["rows"] == 64
    np.testing.assert_array_equal(_rows(coded_out, coded_manifest), _rows(float_out, float_manifest))
    origins, _ = _origin_runs(coded_out, coded_manifest)
    assert origins[0]["susc_field_basis"]["linked"] != origins[1]["susc_field_basis"]["linked"]
    assert "origin_runs" not in float_manifest["meta"]["columnar"]


@pytest.mark.parametrize("coding", ["coded", "float"])
def test_certificate_walker_coefficients_match_columnar_reader_bits(maker, tmp_path, coding):
    from dmipy_replay.replay.columnar import open_columnar
    from dmipy_replay.replay.host_dither import decode_positions
    from dmipy_sim.replay.bank import _walker_coeffs, _window_view, position_dither_of

    out, manifest = _committed_layout(tmp_path, coding)
    layout = open_columnar(str(out), allow_uncertified=True).view()
    shards, _ = maker["build_shards"](tmp_path / "shards", coding)
    assert len(shards) == 2 and layout.n_windows == 2
    assert all(shard.n_windows == layout.n_windows for shard in shards)
    bounds = np.cumsum([0, *(shard.n_walkers for shard in shards)])
    shard_ids, source_rows = _rows(out, manifest).T.astype(np.intp)
    order = bounds[shard_ids] + source_rows
    np.testing.assert_array_equal(np.sort(order), np.arange(bounds[-1]))
    assert not np.array_equal(order, np.arange(bounds[-1]))

    for window in range(layout.n_windows):
        pieces = [_window_view(shard, window, layout.n_windows) for shard in shards]
        arrays = [piece.arrays for piece in pieces]
        dithers = [position_dither_of(piece) for piece in pieces]
        # An interior chunk spans both shards and selects different local rows in each.
        spans = [(0, 3), (3, bounds[1] + 5), (bounds[1] + 5, bounds[-1])]
        actual = np.concatenate([_walker_coeffs(arrays, bounds, a, b, dithers) for a, b in spans])[order]
        expected = decode_positions(layout.window(window))
        assert actual.dtype == expected.dtype == np.float64
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes(), f"storage window {window}"
