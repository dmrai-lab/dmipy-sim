"""A shard set (one walk in several files) consolidated into one layout sorted by a caller's voxel grid
(:func:`~dmipy_sim.replay.consolidate.consolidate_shard_set`): three shards of one walk of a periodic cell of packed
cylinders with MT binding (an events stream, ``bound_events_*``) on a 2 x 2 grid, each shard covering every voxel. The
layout holds every walker once, in the order (voxel, sub-cell, shard, index); every stored byte of every kept tensor is
the shard's; a stop at any point and a call again leave the layout byte for byte as an uninterrupted call does; a
one-byte corruption is refused by name, in the layout and in a shard that changed between the passes."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_replay import read_rpk
from dmipy_replay.phantom import Grid
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.replay import consolidate as con
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_sim.replay.container import write_rpk
from tests._envelope import shard_containers, stated

R = 2e-6
L_CELL = 4.4 * R
GRID = Grid(shape=(2, 2, 1), voxel_size_m=(L_CELL / 2, L_CELL / 2, 2 * L_CELL), origin_m=(-L_CELL / 4, -L_CELL / 4, 0.0))
SUB = (2, 2, 1)
WALKERS = (200, 200, 160)                   # the shards' walker counts


def _cell():
    c = np.array([[0.0, 0.0], [2.2, 0.0], [0.0, 2.2], [2.2, 2.2]]) * R
    return d.PackedCylinders(np.array([R, 0.8 * R, R, 0.9 * R]), c, L_CELL)


@pytest.fixture(scope="module")
def shard_set(tmp_path_factory):
    """Three shards of one walk (seeds 11, 12, 13), the later ones in the first's containers: their paths."""
    tmp = tmp_path_factory.mktemp("shard_set")
    geo, paths, packs = _cell(), [], []
    for i, (n, seed) in enumerate(zip(WALKERS, (11, 12, 13))):
        w = _walk_geometry(n, 2e-9, geo, 2e-3, 5e-5, seed=seed, require_gpu=False, K=8, kappa_MT=4e-5, dwell_time=1e-3,
                           equilibrate_binding="off")
        path = str(tmp / f"shard-{i}.rpk")
        packs.append(build_replay_pack(w, id=f"t/shard-{i}", license="x", citation="x", out_path=path, **stated(of=w),
                                       **shard_containers(packs[:1])))
        paths.append(path)
    return paths


@pytest.fixture(scope="module")
def layout(shard_set, tmp_path_factory):
    out = str(tmp_path_factory.mktemp("layout") / "set")
    manifest, index = con.consolidate_shard_set(shard_set, out, grid=GRID, id="t/set", sub=SUB, cap_bytes=600)
    return out, manifest, index


def _files(out):
    """Every file of a layout but its state, ``{relative path: bytes}``."""
    got = {}
    for root, _, files in os.walk(out):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), out)
            if not rel.startswith("state" + os.sep):
                got[rel] = open(os.path.join(root, f), "rb").read()
    return got


def _column(out, manifest, name):
    return con._read_column(out, manifest["columns"][name])


def _expected_order(paths):
    """``(shard, index)`` of every walker in the order the layout states, computed here from the starts alone."""
    keys = []
    for s, p in enumerate(paths):
        pk = read_rpk(p)
        r = np.asarray(pk.r0, np.float64)
        ijk, inside = GRID.bin(r)
        assert inside.all()
        u = (r - np.asarray(GRID.corner_m)) / np.asarray(GRID.step_m)
        fine = np.clip(np.floor(u * SUB).astype(np.int64), ijk * SUB, ijk * SUB + np.asarray(SUB) - 1) - ijk * SUB
        sub_key = fine[:, 0] + 2 * fine[:, 1]                            # the Z-order of a 2 x 2 refinement
        vox = np.ravel_multi_index(tuple(ijk.T), GRID.shape)
        keys += [(int(v), int(k), s, i) for i, (v, k) in enumerate(zip(vox, sub_key))]
    return [(s, i) for _, _, s, i in sorted(keys)]


def test_every_walker_is_one_row_in_the_order_of_voxel_sub_cell_shard_index(shard_set, layout):
    out, manifest, index = layout
    rs = _column(out, manifest, con.ROW_SOURCE)
    assert rs.dtype == np.uint32 and rs.shape == (sum(WALKERS), 2) == (index["n_rows"], 2)
    assert [tuple(int(x) for x in r) for r in rs] == _expected_order(shard_set)
    np.testing.assert_array_equal(_column(out, manifest, "band_block"), rs[:, 0])
    # the index: every voxel's range, its sub-cells' ranges inside it, the voxels' rows the rows of that voxel
    assert [r["start"] for r in index["rows"]][0] == 0 and index["rows"][-1]["end"] == index["n_rows"]
    for a, b in zip(index["rows"][:-1], index["rows"][1:]):
        assert a["end"] == b["start"]
    for r in index["rows"]:
        assert r["sub"][0] == r["start"] and r["sub"][-1] == r["end"] and r["end"] > r["start"]     # every shard covers every voxel
    assert manifest["meta"]["walk_params"]["n_walkers"] == sum(WALKERS) and manifest["meta"]["columnar"]["sub"] == list(SUB)


def test_every_stored_byte_is_the_shards(shard_set, layout):
    out, manifest, index = layout
    rs = _column(out, manifest, con.ROW_SOURCE).astype(np.int64)
    shards = [read_rpk(p).arrays for p in shard_set]
    assert sorted(manifest["shards"][0]["tensors"]) == sorted(shards[0])            # every tensor kept and digested
    kept = 0
    for name, col in manifest["columns"].items():
        if not col["per_row"] or name in ("band_block", con.ROW_SOURCE) or name.endswith(con.EVENT_COUNT_SUFFIX):
            continue
        data = _column(out, manifest, name)
        for s, a in enumerate(shards):
            rows = np.flatnonzero(rs[:, 0] == s)
            got = data[rows[np.argsort(rs[rows, 1])]]
            assert got.dtype == np.asarray(a[name]).dtype and got.tobytes() == np.ascontiguousarray(a[name]).tobytes(), name
        kept += 1
    assert kept >= 10
    for name in ("pos_band_scale", "blt_band_scale"):                               # one slab per shard
        table = _column(out, manifest, name)
        for s, a in enumerate(shards):
            assert table[s:s + 1].tobytes() == np.asarray(a[name]).tobytes()
    # the events stream, rebuilt per shard from the counts and the records in the final order
    cnt = _column(out, manifest, "bound" + con.EVENT_COUNT_SUFFIX).astype(np.int64)
    off = np.r_[0, np.cumsum(cnt)]
    t, lab = _column(out, manifest, "bound_events_t"), _column(out, manifest, "bound_events_label")
    assert cnt.sum() > 0
    for s, a in enumerate(shards):
        o = np.asarray(a["bound_events_offsets"])
        rows = np.flatnonzero(rs[:, 0] == s); rows = rows[np.argsort(rs[rows, 1])]
        np.testing.assert_array_equal(np.r_[0, np.cumsum(cnt[rows])], o)
        idx = np.concatenate([np.arange(off[r], off[r + 1]) for r in rows])
        assert t[idx].tobytes() == np.asarray(a["bound_events_t"]).tobytes()
        assert lab[idx].tobytes() == np.asarray(a["bound_events_label"]).tobytes()
    # the manifest's digests are the shards' own, and the layout alone reproduces them
    for s, a in enumerate(shards):
        for k, v in a.items():
            assert manifest["shards"][s]["tensors"][k] == con._sha(np.asarray(v)), k
        assert manifest["shards"][s]["sha256"] == con._file_sha(shard_set[s])
    got = con.verify_shard_set(out)
    assert got["rows"] == sum(WALKERS) and got["shards"] == 3 and got["tensors"] == 3 * len(shards[0])


def test_parts_are_cut_at_voxel_edges_within_the_cap(layout):
    out, manifest, index = layout
    edges = {r["start"] for r in index["rows"]} | {index["n_rows"]}
    sizes = {r["end"] - r["start"] for r in index["rows"]}
    split = 0
    for name, col in manifest["columns"].items():
        if not col["per_row"]:
            continue
        rowbytes = int(np.prod(col["shape"][1:], dtype=np.int64)) * np.dtype(col["dtype"]).itemsize
        assert col["parts"][0]["rows"][0] == 0 and col["parts"][-1]["rows"][1] == index["n_rows"]
        for p, q in zip(col["parts"][:-1], col["parts"][1:]):
            assert p["rows"][1] == q["rows"][0]
        for p in col["parts"]:
            a, b = p["rows"]
            assert a in edges and b in edges and p["nbytes"] == (b - a) * rowbytes
            assert p["nbytes"] <= 600 or (b - a) in sizes                              # beyond the cap: one voxel alone
            assert os.path.getsize(os.path.join(out, p["file"])) == 8 + con.HEADER_PAD + p["nbytes"]
        split += len(col["parts"]) > 1
    assert split >= 3


class _Stop(Exception):
    pass


def _stopping_at(monkeypatch, k):
    """Every row write counted; the ``k``-th writes half its rows and stops the call (a torn write)."""
    calls = {"n": 0}
    real = con.PartedColumn.pwrite

    def pwrite(self, row, rows):
        calls["n"] += 1
        if calls["n"] == k:
            real(self, row, np.asarray(rows)[: max(1, len(rows) // 2)])
            raise _Stop(f"stopped at write {k}")
        real(self, row, rows)
    monkeypatch.setattr(con.PartedColumn, "pwrite", pwrite)
    return calls


def test_a_call_again_after_a_stop_is_byte_identical(shard_set, layout, tmp_path, monkeypatch):
    out, manifest, index = layout
    want = _files(out)
    calls = _stopping_at(monkeypatch, 0)
    con.consolidate_shard_set(shard_set, str(tmp_path / "count"), grid=GRID, id="t/set", sub=SUB, cap_bytes=600)
    total = calls["n"]
    target = str(tmp_path / "again")
    stops, mid_reorder = 0, 0
    while True:                     # every call stops at its own (total / 3)-th write, beyond one shard's, until one completes
        monkeypatch.undo(); _stopping_at(monkeypatch, max(1, total // 3))
        try:
            con.consolidate_shard_set(shard_set, target, grid=GRID, id="t/set", sub=SUB, cap_bytes=600)
            break
        except _Stop:
            stops += 1
            mid_reorder += any(f.endswith(".journal.ok") for f in os.listdir(os.path.join(target, "state", "pass3")))
        assert stops < 10
    assert stops >= 3 and mid_reorder >= 1                     # stopped in pass 2 and in the reorder of a voxel
    got = _files(target)
    assert sorted(got) == sorted(want)
    for rel in want:
        assert got[rel] == want[rel], rel
    with pytest.raises(ValueError, match="begun with other sub"):
        con.consolidate_shard_set(shard_set, target, grid=GRID, id="t/set", sub=(4, 4, 1), cap_bytes=600)


def test_a_one_byte_corruption_of_the_layout_is_refused_by_name(layout, tmp_path):
    out, manifest, index = layout
    bad = str(tmp_path / "bad")
    shutil.copytree(out, bad)
    col = manifest["columns"]["pos_x_ends"]
    part = col["parts"][0]
    rs = _column(out, manifest, con.ROW_SOURCE)
    shard = int(rs[part["rows"][0], 0])
    path = os.path.join(bad, part["file"])
    with open(path, "r+b") as fh:                                       # one byte of the part's first row
        fh.seek(part["data_offset"]); b = fh.read(1); fh.seek(part["data_offset"]); fh.write(bytes([b[0] ^ 0x01]))
    with pytest.raises(ValueError, match=rf"column pos_x_ends: the rows of shard {shard} \(shard-{shard}\.rpk\)"):
        con.verify_shard_set(bad)
    shutil.rmtree(bad); shutil.copytree(out, bad)
    ev = manifest["columns"]["bound_events_t"]["parts"][0]
    with open(os.path.join(bad, ev["file"]), "r+b") as fh:              # one byte of an event record
        at = ev["data_offset"] + ev["nbytes"] - 1
        fh.seek(at); b = fh.read(1); fh.seek(at); fh.write(bytes([b[0] ^ 0x80]))
    with pytest.raises(ValueError, match=r"column bound_events_t: the rows of shard \d"):
        con.verify_shard_set(bad)


def test_a_shard_changed_between_the_passes_is_refused_by_name(shard_set, tmp_path, monkeypatch):
    paths = []
    for p in shard_set:
        paths.append(str(tmp_path / os.path.basename(p))); shutil.copy(p, paths[-1])
    _stopping_at(monkeypatch, 1)                                        # pass 1 recorded, pass 2 stopped at its first write
    with pytest.raises(_Stop):
        con.consolidate_shard_set(paths, str(tmp_path / "out"), grid=GRID, id="t/set", sub=SUB)
    monkeypatch.undo()
    with open(paths[1], "r+b") as fh:                                   # one byte of shard 1's last tensor
        fh.seek(-1, 2); b = fh.read(1); fh.seek(-1, 2); fh.write(bytes([b[0] ^ 0x01]))
    with pytest.raises(ValueError, match=r"shard 1 \(shard-1\.rpk\): its sha256 .* is not the .* pass 1 read"):
        con.consolidate_shard_set(paths, str(tmp_path / "out"), grid=GRID, id="t/set", sub=SUB)


def test_the_channels_moved_are_the_callers(shard_set, tmp_path):
    """A tensor of no per-row, scale or events structure is refused by name unless the caller's channels leave it out;
    then it is listed and nothing of it is in the layout."""
    paths = []
    for i, p in enumerate(shard_set):
        pk = read_rpk(p)
        arrays = dict(pk.arrays, opaque_stream=np.arange(7 + i, dtype=np.uint8))
        paths.append(str(tmp_path / f"o-{i}.rpk")); write_rpk(paths[-1], arrays, pk.meta)
    with pytest.raises(ValueError, match="tensor 'opaque_stream' .* is neither walker-leading"):
        con.consolidate_shard_set(paths, str(tmp_path / "refused"), grid=GRID, id="t/o", sub=SUB)
    names = [k for k in read_rpk(shard_set[0]).arrays]
    man, _ = con.consolidate_shard_set(paths, str(tmp_path / "out"), grid=GRID, id="t/o", sub=SUB, channels=names)
    assert man["meta"]["columnar"]["left_out"] == ["opaque_stream"]
    assert "opaque_stream" not in man["columns"] and "opaque_stream" not in man["shards"][0]["tensors"]
    assert con.verify_shard_set(str(tmp_path / "out"))["rows"] == sum(WALKERS)
    assert json.dumps(man["shards"][0]["tensors"], sort_keys=True) == json.dumps(
        {k: con._sha(np.asarray(v)) for k, v in read_rpk(shard_set[0]).arrays.items()}, sort_keys=True)
