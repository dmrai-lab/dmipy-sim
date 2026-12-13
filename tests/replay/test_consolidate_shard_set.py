"""A shard set (one walk in several files) consolidated into one layout sorted by a caller's voxel grid
(:func:`~dmipy_sim.replay.consolidate.consolidate_shard_set`): three shards of one walk of a periodic cell of packed
cylinders with MT binding (an events stream, ``bound_events_*``) on a 2 x 2 grid, each shard covering every voxel. The
layout holds every walker once, in the order (voxel, sub-cell, shard, index); every stored byte of every kept tensor is
the shard's; a stop at any point and a call again leave the layout byte for byte as an uninterrupted call does; a
one-byte corruption is refused by name, in the layout and in a shard that changed between the passes. The layout's
fidelity is the largest per-shard one or the caller's statement; dmipy-replay's columnar reader opens it; pass 2 in
worker processes writes the same bytes; a process killed in pass 2 is finished by a call again, byte for byte."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_replay import read_rpk
from dmipy_replay.phantom import Grid
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.replay import consolidate as con
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_sim.replay.container import write_rpk
from tests._arithmetic import ARITHMETIC_SETTINGS, run_under
from tests._envelope import shard_containers, stated
from tests.data.replay_fidelity.make_fixture import write_consolidation_inputs

R = 2e-6
L_CELL = 4.4 * R
GRID = Grid(shape=(2, 2, 1), voxel_size_m=(L_CELL / 2, L_CELL / 2, 2 * L_CELL), origin_m=(-L_CELL / 4, -L_CELL / 4, 0.0))
SUB = (2, 2, 1)
WALKERS = (200, 200, 160)                   # the shards' walker counts


@pytest.fixture(scope="module")
def consolidation_inputs(tmp_path_factory):
    inputs = tmp_path_factory.mktemp("arithmetic") / "inputs"
    write_consolidation_inputs(inputs)
    return inputs


@pytest.mark.parametrize("setting", ["default", *sorted(ARITHMETIC_SETTINGS)])
def test_consolidated_bytes_do_not_depend_on_the_cpu_arithmetic(tmp_path, consolidation_inputs, setting):
    data = Path(__file__).resolve().parents[1] / "data" / "replay_fidelity"
    digest = run_under(setting, data / "make_fixture.py", "consolidated", tmp_path / "layout",
                       "--inputs", consolidation_inputs)
    assert digest == (data / "consolidated.sha256").read_text().split()[0], setting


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
    packs = [read_rpk(p) for p in shard_set]
    shards = [p.arrays for p in packs]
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
        shard = manifest["shards"][s]
        certificate = shard["voxel_certificate"]
        assert certificate["fidelity"] == packs[s].fidelity["per_voxel"]
        assert set(certificate["tables"]) == {"voxel_ijk", "voxel_certificate"}
        assert not certificate["tables"].keys() & manifest["columns"].keys()
        for k, table in certificate["tables"].items():
            np.testing.assert_array_equal(con._read_column(out, table), a[k])
        for k, v in a.items():
            assert shard["tensors"][k] == con._sha(np.asarray(v)), k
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


def _shard_fidelity(paths, key):
    return max(float(read_rpk(p).meta["fidelity"][key]) for p in paths)


def test_the_default_fidelity_is_the_largest_per_shard(shard_set, layout):
    out, manifest, index = layout
    fid = manifest["meta"]["fidelity"]
    assert fid["source"] == "largest_per_shard" and "combined" not in fid
    assert fid["err_max"] == _shard_fidelity(shard_set, "err_max") and fid["floor_max"] == _shard_fidelity(shard_set, "floor_max")
    assert fid["per_voxel"]["grid"] == GRID.to_meta()
    assert fid["per_voxel"]["n_v"] == [r["end"] - r["start"] for r in index["rows"]]


def test_the_default_fidelity_writes_no_per_voxel_floor_and_says_why(layout):
    """The default measures no voxel: ``per_voxel.floor_median`` is not written and ``fidelity.absent`` names it."""
    out, manifest, index = layout
    fid = manifest["meta"]["fidelity"]
    assert "floor_median" not in fid["per_voxel"]
    assert fid["absent"] == [con.ABSENT_FLOOR_MEDIAN]
    assert fid["absent"][0]["key"] == "per_voxel.floor_median" and "understate" in fid["absent"][0]["reason"]


def _stated():
    return {"err_max": 1.5e-3, "floor_max": 4.0e-3, "measured_by": "the union, whole and per voxel",
            "per_voxel": {"grid": GRID.to_meta(), "floor_median": 9.0e-3, "floor_p95": 1.2e-2}}


def test_a_stated_fidelity_replaces_the_default(shard_set, layout, tmp_path):
    out, manifest, index = layout
    man, _ = con.consolidate_shard_set(shard_set, str(tmp_path / "stated"), grid=GRID, id="t/set", sub=SUB, cap_bytes=600,
                                       fidelity=_stated())
    assert man["meta"]["fidelity"] == dict(_stated(), source="stated")             # whole: nothing of the default kept
    want, got = _files(out), _files(str(tmp_path / "stated"))
    assert sorted(got) == sorted(want) and all(got[k] == want[k] for k in want if k != "manifest.json")
    for bad, match in (({k: v for k, v in _stated().items() if k != "per_voxel"}, "has no per_voxel.floor_median"),
                       (dict(_stated(), err_max=None), "has no err_max"),
                       (dict(_stated(), per_voxel=dict(_stated()["per_voxel"], grid=dict(GRID.to_meta(), shape=[1, 1, 1]))),
                        "per_voxel.grid .* is not the layout's grid"),
                       (dict(_stated(), source="largest_per_shard"), "recorded with source 'stated'")):
        with pytest.raises(ValueError, match=match):
            con.consolidate_shard_set(shard_set, str(tmp_path / "bad"), grid=GRID, id="t/set", sub=SUB, cap_bytes=600,
                                      fidelity=bad)
    assert not os.path.exists(tmp_path / "bad" / "state" / "pass1" / "s00000.json")       # refused before any work


def test_the_public_columnar_reader_opens_the_layout(shard_set, layout, tmp_path):
    """dmipy-replay's ``open_columnar`` reads the layout as written: one voxel's view holds that voxel's rows, their
    positions (starts and decoded bands) the shards' own walkers'. What it does not read yet (part 2): the events streams
    (``<c>_events_count`` per row and the records, ``count`` / ``offsets_dtype`` on the record columns, ``events`` in the
    index rows -- a view carries the records of every voxel and no offsets) and index rows without ``pool``."""
    from dmipy_replay.replay.columnar import open_columnar
    from dmipy_replay.replay.compression import read_position_coeffs
    _, _, index = layout
    out = str(tmp_path / "stated")         # a stated fidelity: the reader learns the default's absent floor in part 2
    manifest, _ = con.consolidate_shard_set(shard_set, out, grid=GRID, id="t/set", sub=SUB, cap_bytes=600,
                                            fidelity=_stated())
    shards = [read_rpk(p) for p in shard_set]
    cp = open_columnar(out)
    assert cp.n_rows == sum(WALKERS) and cp.grid.to_meta() == GRID.to_meta()
    assert cp.floor == _stated()["per_voxel"]["floor_median"]
    for r in index["rows"]:
        v = cp.view(voxels=[tuple(r["ijk"])])
        rs = v.arrays[con.ROW_SOURCE].astype(np.int64)
        assert v.n_walkers == r["end"] - r["start"] and (rs[:, 0] == v.arrays["band_block"]).all()
        assert [tuple(x) for x in rs] == [tuple(x) for x in _column(out, manifest, con.ROW_SOURCE)[r["start"]:r["end"]]]
        np.testing.assert_array_equal(v.r0, np.stack([shards[s].r0[i] for s, i in rs]))
        got = read_position_coeffs(v.arrays, dtype=np.float64)
        want = np.stack([read_position_coeffs(shards[s].arrays, dtype=np.float64)[i] for s, i in rs])
        assert got.tobytes() == want.tobytes()


def test_pass_2_in_three_workers_writes_the_same_files(shard_set, layout, tmp_path):
    out, manifest, index = layout
    con.consolidate_shard_set(shard_set, str(tmp_path / "jobs3"), grid=GRID, id="t/set", sub=SUB, cap_bytes=600, jobs=3)
    want, got = _files(out), _files(str(tmp_path / "jobs3"))
    assert sorted(got) == sorted(want)
    for rel in want:
        assert got[rel] == want[rel], rel
    assert sorted(os.listdir(tmp_path / "jobs3" / "state" / "pass2")) == sorted(os.listdir(os.path.join(out, "state", "pass2")))


_KILLED_CHILD = r"""
import os, sys, time
os.environ["JAX_PLATFORMS"] = "cpu"
root, out, ready, shards = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.path.insert(0, root)
import numpy as np
from tests.replay import test_consolidate_shard_set as T
con = T.con
real = con.PartedColumn.pwrite

def pwrite(self, row, rows):                    # in shard 1's pass 2: half a write on disk, then wait to be killed
    if os.path.exists(os.path.join(out, "state", "pass2", "s00000.json")) and len(rows) > 1:
        real(self, row, np.asarray(rows)[: len(rows) // 2])
        open(ready, "w").close()
        time.sleep(600)
    real(self, row, rows)

con.PartedColumn.pwrite = pwrite
con.consolidate_shard_set(shards, out, grid=T.GRID, id="t/set", sub=T.SUB, cap_bytes=600)
"""


def test_a_process_killed_in_pass_2_is_finished_byte_identical(shard_set, layout, tmp_path):
    """A real SIGKILL: a child process stopped mid-write in pass 2 (half a write of shard 1 on disk), then the same call
    in this process finishes the layout byte for byte as the uninterrupted one."""
    out, manifest, index = layout
    target, ready = str(tmp_path / "killed"), str(tmp_path / "ready")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    child = subprocess.Popen([sys.executable, "-c", _KILLED_CHILD, root, target, ready, *shard_set], cwd=root,
                             env=dict(os.environ, JAX_PLATFORMS="cpu"))
    try:
        t0 = time.monotonic()
        while not os.path.exists(ready):
            assert child.poll() is None, f"the child ended ({child.returncode}) before it reached pass 2"
            assert time.monotonic() - t0 < 300, "the child did not reach pass 2"
            time.sleep(0.05)
        os.kill(child.pid, signal.SIGKILL)
        assert child.wait(timeout=60) == -signal.SIGKILL
    finally:
        if child.poll() is None:
            child.kill(); child.wait()
    p2 = os.path.join(target, "state", "pass2")
    assert os.path.exists(os.path.join(p2, "s00000.json")) and not os.path.exists(os.path.join(p2, "s00001.json"))
    assert not os.path.exists(os.path.join(target, "manifest.json"))
    con.consolidate_shard_set(shard_set, target, grid=GRID, id="t/set", sub=SUB, cap_bytes=600)
    want, got = _files(out), _files(target)
    assert sorted(got) == sorted(want)
    for rel in want:
        assert got[rel] == want[rel], rel


# ---------------------------------------------------------------------------------------- the rows' metadata columns
#: The metadata-column prefix as the replay pack spec declares it (RPK.md 12.2), written out literally: the tests below
#: classify a row's names by it, never by the code under test.
SPEC_PREFIX = "rpk_meta:"


def _sha256(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _with_metadata_columns(layout, shard_set, dest):
    """A copy of the layout whose shards are of the header-columns format as custody sees one: each source shard (under
    ``dest / "shards"``, by its row's ``file``) also stores ``rpk_meta:`` tensors, and its manifest row records that file's
    sha256 and lists each of those columns (name, sha256) beside its consolidated tensors. ``(layout dir, shard dir,
    manifest, the number of metadata columns listed)``."""
    out, _, _ = layout
    obj, shard_dir = dest / "object", dest / "shards"
    shutil.copytree(out, obj)
    shard_dir.mkdir()
    man = json.loads((obj / "manifest.json").read_text())
    n = 0
    for i, (row, path) in enumerate(zip(man["shards"], shard_set)):
        pk = read_rpk(path)
        columns = {f"{SPEC_PREFIX}start_pools:pools": np.arange(3 + i, dtype="<i8"),
                   f"{SPEC_PREFIX}substrate:walls:0:surface:instances:centers": np.linspace(0.0, 1.0, 6 + i)}
        source = shard_dir / row["file"]
        write_rpk(str(source), dict(pk.arrays, **columns), pk.meta)
        row["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        row["tensors"].update({k: _sha256(v) for k, v in columns.items()})
        n += len(columns)
    (obj / "manifest.json").write_text(json.dumps(man))
    return obj, shard_dir, man, n


def test_custody_with_the_source_shards_present_verifies_every_listed_metadata_column(layout, shard_set, tmp_path, capsys):
    """The source shards present: every listed ``rpk_meta:`` column is held to its shard, and their number is stated; none
    is stated as unchecked. The layout's own custody is unchanged (the same tensors checked)."""
    obj, shard_dir, _, n = _with_metadata_columns(layout, shard_set, tmp_path)
    capsys.readouterr()
    got = con.verify_shard_set(str(obj), shard_dir=shard_dir)
    lines = capsys.readouterr().out.splitlines()
    assert f"rpk_meta columns: verified ({n})" in lines and n == 2 * len(shard_set)
    assert not [x for x in lines if "not checked" in x]
    assert got == con.verify_shard_set(layout[0])


def test_custody_without_the_source_shards_states_the_metadata_columns_recorded_not_checked(layout, shard_set, tmp_path,
                                                                                             capsys):
    """The source shards absent: the listed ``rpk_meta:`` columns cannot be held, so custody prints
    ``rpk_meta columns: recorded, not checked (<n>)`` with their number. Never skipped silently."""
    obj, _, _, n = _with_metadata_columns(layout, shard_set, tmp_path)
    capsys.readouterr()
    con.verify_shard_set(str(obj))
    lines = capsys.readouterr().out.splitlines()
    assert f"rpk_meta columns: recorded, not checked ({n})" in lines and n > 0
    assert not [x for x in lines if "verified" in x]


def test_a_rows_altered_metadata_column_sha256_is_refused_by_name_with_the_source_shard_present(layout, shard_set, tmp_path):
    """A row whose ``rpk_meta:`` column states another sha256 than its source shard stores: refused by name, the column and
    the shard; a row that leaves out a column its shard stores: refused by name."""
    obj, shard_dir, man, _ = _with_metadata_columns(layout, shard_set, tmp_path / "altered")
    man["shards"][1]["tensors"][f"{SPEC_PREFIX}start_pools:pools"] = "0" * 64
    (obj / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match=r"^rpk_meta_column_mismatch: column rpk_meta:start_pools:pools: shard 1 \(shard-1\.rpk\)"):
        con.verify_shard_set(str(obj), shard_dir=shard_dir)
    obj, shard_dir, man, _ = _with_metadata_columns(layout, shard_set, tmp_path / "omitted")
    del man["shards"][2]["tensors"][f"{SPEC_PREFIX}substrate:walls:0:surface:instances:centers"]
    (obj / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match=r"^rpk_meta_columns_not_the_shards: shard 2 \(shard-2\.rpk\): .*instances:centers"):
        con.verify_shard_set(str(obj), shard_dir=shard_dir)


def test_a_consolidated_column_whose_name_starts_rpk_is_not_a_metadata_column(layout, shard_set, tmp_path, capsys):
    """The prefix is the spec's, exactly (``rpk_meta:``), never a guess: a per-row column renamed ``rpk_meta_pos_x_ends``
    (it starts ``rpk`` and even ``rpk_meta``, not ``rpk_meta:``) is a consolidated tensor, held to its rows' digest like any
    other, and the metadata columns verified are the same number."""
    obj, shard_dir, man, n = _with_metadata_columns(layout, shard_set, tmp_path)
    new = "rpk_meta_pos_x_ends"
    assert new.startswith("rpk") and not new.startswith(SPEC_PREFIX)
    man["columns"][new] = man["columns"].pop("pos_x_ends")
    for row in man["shards"]:
        row["tensors"][new] = row["tensors"].pop("pos_x_ends")
    (obj / "manifest.json").write_text(json.dumps(man))
    capsys.readouterr()
    got = con.verify_shard_set(str(obj), shard_dir=shard_dir)
    assert f"rpk_meta columns: verified ({n})" in capsys.readouterr().out.splitlines()
    assert got == con.verify_shard_set(layout[0])
    assert con.RPK_META_PREFIX == SPEC_PREFIX and not con.is_metadata_column(new)
