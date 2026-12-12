"""The one-shot consolidation of format-0.8 shards (:func:`~dmipy_sim.replay.consolidate.consolidate_shard_set`): a manifest
row lists every metadata column (``rpk_meta:``) its source shard's FILE stores, with its sha256 (RPK.md 12.1), beside the
consolidated tensors; custody then holds them to the source shards or states them unchecked. A shard of an earlier
format stores none, and its row is unchanged.

The 0.8 shards are real writer-made files, committed under ``tests/data/header_columns_shards/`` with their sha256 and the
script that made them (``make_shards.py``): ``plain/``, three shards of one walk whose contact sums (metadata columns) differ
between shards; ``coded/``, two dithered, field-linked shards, which the conversion opens through its own origin-codec
route. That route takes the reader's restore of the metadata columns as an argument (``read_container=``) and imports no
reader: without one it refuses a coded 0.8 shard by name; with one it consolidates the set. The restore is exercised here
with a stand-in built in this module from the fixture files themselves (:func:`stand_in_read_container`), so it runs with
any reader, and with the reader's own ``read_pack_container`` where the installed reader has it. Opening a PLAIN 0.8 shard
goes through the reader's ``read_rpk``, which needs a reader that restores metadata columns
(``dmipy_replay.replay.header_columns``); where the installed reader has none, the tests that consolidate one are skipped
with that reason, stated."""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import re
import runpy
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from dmipy_sim.replay import consolidate as con

DATA = Path(__file__).resolve().parents[1] / "data" / "header_columns_shards"
PLAIN = sorted((DATA / "plain").glob("shard-*.rpk"))
CODED = sorted((DATA / "coded").glob("shard-*.rpk"))
SUB = (2, 2, 1)

#: why a test that opens a 0.8 shard does not run: the reader it needs, by what it must provide
COLUMNS_READER = ("needs a dmipy-replay whose container restores format-0.8 metadata columns "
                  "(dmipy_replay.replay.header_columns), a release after 0.3.4: the reader this suite's CI pins has none")


@pytest.fixture(scope="module")
def columns_reader():
    if importlib.util.find_spec("dmipy_replay.replay.header_columns") is None:
        pytest.skip(COLUMNS_READER)


def stand_in_read_container(path):
    """A stand-in for the reader's ``read_pack_container``, built here from the fixture files alone: every header field
    that is a column reference (``{tensor, sha256, shape, dtype}``) is replaced by its column's value, the column's
    sha256, dtype and shape checked, the column popped from the arrays; an unreferenced ``rpk_meta:`` column refused."""
    from safetensors import safe_open

    with safe_open(os.fspath(path), framework="numpy") as f:
        meta = json.loads(f.metadata()["rpk"])
        arrays = {k: f.get_tensor(k) for k in f.keys()}
    dtypes = {"F64": "<f8", "I64": "<i8", "U64": "<u8", "U8": "u1"}

    def restore(node):
        items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
        for key, ref in list(items):
            if isinstance(ref, dict) and set(ref) == {"tensor", "sha256", "shape", "dtype"}:
                t = arrays.pop(ref["tensor"])
                assert hashlib.sha256(t).hexdigest() == ref["sha256"] and list(t.shape) == ref["shape"], ref["tensor"]
                assert t.dtype == np.dtype(dtypes[ref["dtype"]]), ref["tensor"]
                node[key] = json.loads(t.tobytes().decode("utf-8")) if ref["dtype"] == "U8" else t.tolist()
            else:
                restore(ref)

    restore(meta)
    left = [k for k in arrays if k.startswith("rpk_meta:")]
    assert not left, left
    return arrays, meta


def _reader_read_container():
    if importlib.util.find_spec("dmipy_replay.replay.header_columns") is None:
        pytest.skip(COLUMNS_READER)
    from dmipy_replay.replay.header_columns import read_pack_container
    return read_pack_container


#: the restores the origin-codec route is exercised with: the stand-in (any reader) and the reader's own (skipped,
#: named, where the installed reader has none)
RESTORES = {"stand_in": lambda: stand_in_read_container, "reader": _reader_read_container}


def _raw(path):
    """``(header, {name: sha256 of the stored bytes})`` of a safetensors file, parsed here from its bytes alone: the
    8-byte little-endian header length, the JSON header, each tensor's ``data_offsets`` into the buffer after it."""
    blob = Path(path).read_bytes()
    n = struct.unpack("<Q", blob[:8])[0]
    header = json.loads(blob[8:8 + n])
    meta = header.pop("__metadata__", {})
    body = blob[8 + n:]
    return meta, {k: hashlib.sha256(body[v["data_offsets"][0]:v["data_offsets"][1]]).hexdigest() for k, v in header.items()}


def _raw_metadata_columns(path):
    return {k: v for k, v in _raw(path)[1].items() if k.startswith("rpk_meta:")}


def _plain_grid():
    from dmipy_replay.phantom import Grid
    m = runpy.run_path(str(DATA / "make_shards.py"))
    L = m["L_CELL"]
    return Grid(shape=(2, 2, 1), voxel_size_m=(L / 2, L / 2, 2 * L), origin_m=(-L / 4, -L / 4, 0.0))


def _consolidate(paths, out, grid, **kw):
    return con.consolidate_shard_set(paths, str(out), grid=grid, id="fixture/set", sub=SUB, cap_bytes=2048, **kw)


@pytest.fixture(scope="module")
def plain_layout(columns_reader, tmp_path_factory):
    out = tmp_path_factory.mktemp("plain") / "set"
    manifest, _ = _consolidate(PLAIN, out, _plain_grid())
    return out, manifest


# --------------------------------------------------------------------------------------------- the fixtures themselves
def test_the_fixture_shards_are_the_makers_and_store_metadata_columns():
    sums = dict(line.split()[::-1] for line in (DATA / "SHA256SUMS").read_text().splitlines())
    assert sorted(sums) == sorted(str(p.relative_to(DATA)) for p in PLAIN + CODED) and len(PLAIN) == 3 and len(CODED) == 2
    for p in PLAIN + CODED:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sums[str(p.relative_to(DATA))], p
        meta, _ = _raw(p)
        assert json.loads(meta["rpk"])["rpk_schema_version"] == "0.8", p
        assert _raw_metadata_columns(p), p
    # the plain shards' contact sums are each shard's own: the same column names, other payloads
    cols = [_raw_metadata_columns(p) for p in PLAIN]
    assert cols[0].keys() == cols[1].keys() == cols[2].keys()
    differ = [k for k in cols[0] if len({c[k] for c in cols}) == len(cols)]
    assert any(k.startswith("rpk_meta:fidelity:surface_quantisation_sums:") for k in differ), differ


def _strings(node):
    if isinstance(node, dict):
        for k, v in node.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)
    elif isinstance(node, str):
        yield node


#: what a fixture's text must not hold: a host path, a home directory, a URL, an issue or ticket reference
PRIVATE_TEXT = (r"(^|[\s\"'(=])(/|~/|\.\./)[A-Za-z]", r"/(home|Users|srv|mnt|tmp|scratch)/", r"[A-Za-z]:\\", r"://", r"#\d+",
                r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
#: the identity every fixture states: neutral values, never a build's, a dataset's or a recipe's
NEUTRAL_IDS = re.compile(r"^(fixture/header-columns-shard-\d|origin-runs-shard-\d)$")


def test_no_fixture_shard_carries_private_provenance():
    """Every committed 0.8 shard, its DECODED header and every metadata column's payload (a JSON array, or numbers),
    holds no host path, URL or ticket reference, and states only the neutral identity: a regenerated fixture that picked up
    a build's provenance fails here."""
    from safetensors import safe_open

    for p in PLAIN + CODED:
        with safe_open(str(p), framework="numpy") as f:
            meta = json.loads(f.metadata()["rpk"])
            texts = [f.metadata()["rpk"], *f.keys()]
            for k in f.keys():
                if k.startswith("rpk_meta:"):
                    t = f.get_tensor(k)
                    payload = json.loads(t.tobytes().decode("utf-8")) if t.dtype == np.uint8 else t.tolist()
                    texts += list(_strings(payload)) + [json.dumps(payload)]
        texts += list(_strings(meta))
        for text in texts:
            for rx in PRIVATE_TEXT:
                assert not re.search(rx, text), (p.name, rx, text[:80])
        assert NEUTRAL_IDS.match(meta["id"]), meta["id"]
        assert (meta["license"], meta["citation"]) == ("CC0-1.0", "synthetic test fixture")
        assert set(meta["provenance"]) == {"code", "walk"} and meta["provenance"]["code"] == {"version": "fixture", "commit": "fixture"}
        assert meta["substrate"]["provenance"]["source"] == "analytic" and meta["substrate"]["id"].startswith("analytic/")


def _coded_grid():
    """The coded set's four start voxels, from its RAW header (no restore needed for the domain)."""
    from types import SimpleNamespace

    meta = json.loads(_raw(CODED[0])[0]["rpk"])
    return runpy.run_path(str(DATA.parent / "origin_runs" / "make_fixture.py"))["grid_for"](SimpleNamespace(meta=meta))


@pytest.mark.parametrize("entry", [con.consolidate_shard_set, con.consolidate, con.append])
def test_read_container_is_keyword_only_with_no_reader_by_default(entry):
    """Every public entry on the path to the origin route takes the restore as a KEYWORD-ONLY argument whose default is
    no reader at all (``None``): a positional restore is not accepted, and nothing parses a column by default."""
    param = inspect.signature(entry).parameters["read_container"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY and param.default is None


def test_a_coded_shard_without_a_read_container_is_refused_by_name_before_any_tensor_reaches_the_pack(monkeypatch, tmp_path):
    """Without ``read_container`` the origin-codec route refuses a 0.8 shard by name, naming the shard, before a pack is
    built from the file's tensors (no ``rpk_meta:`` tensor is ever classified as a channel, and the shard is never read
    raw); the whole conversion of the coded set stops on the same refusal, writing no manifest."""
    import dmipy_replay

    built = []

    class _NoPack:
        def __init__(self, arrays, *a, **k):
            built.append(sorted(arrays))

    monkeypatch.setattr(dmipy_replay, "ReplayPack", _NoPack)
    for path in CODED:
        with pytest.raises(ValueError, match=r"^rpk_meta_reader_absent: shard .*" + re.escape(path.name)) as err:
            con._read_shard(path)
        assert "rpk_meta:" in str(err.value) and "read_container" in str(err.value)
    assert built == []
    monkeypatch.undo()

    out = tmp_path / "set"
    with pytest.raises(ValueError, match=r"^rpk_meta_reader_absent: shard .*" + re.escape(CODED[0].name)):
        _consolidate(CODED, out, _coded_grid())
    assert not (out / "manifest.json").exists()


def test_a_restore_that_leaves_a_metadata_column_is_refused_by_name():
    def leaves_one(path):
        arrays, meta = stand_in_read_container(path)
        return {**arrays, "rpk_meta:left:behind": np.zeros(1)}, meta

    with pytest.raises(ValueError, match=r"^rpk_meta_not_restored: shard .*rpk_meta:left:behind"):
        con._read_shard(CODED[0], read_container=leaves_one)


def test_the_stand_in_restores_what_the_reader_restores():
    """The stand-in is held to the reader's own restore where the installed reader has one (skipped, named, otherwise)."""
    read = _reader_read_container()
    for path in CODED + PLAIN:
        a, m = stand_in_read_container(path)
        b, n = read(str(path))
        assert m == n and a.keys() == b.keys(), path.name
        for k in a:                                                    # a voxel certificate holds NaN rows
            assert a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes(), (path.name, k)


@pytest.mark.parametrize("restore", sorted(RESTORES))
def test_the_origin_codec_route_lists_its_shards_metadata_columns(restore, tmp_path, capsys):
    """The dithered, field-linked shards go through the conversion's own origin-codec route with ``read_container``:
    their columns are restored into the header the pack reads (none reaches the layout), listed in their rows from the
    file, and verified."""
    read_container = RESTORES[restore]()
    out = tmp_path / "set"
    manifest, _ = _consolidate(CODED, out, _coded_grid(), read_container=read_container)
    assert "origin_runs" in manifest["meta"]["columnar"]
    assert not any(k.startswith("rpk_meta:") for k in manifest["columns"])
    for row, path in zip(manifest["shards"], CODED):
        assert {k: v for k, v in row["tensors"].items() if k.startswith("rpk_meta:")} == _raw_metadata_columns(path)
    n = sum(len(_raw_metadata_columns(p)) for p in CODED)
    assert n == 18
    con.verify_shard_set(str(out), shard_dir=str(DATA / "coded"))
    assert con.RPK_META_VERIFIED.format(n=n) in capsys.readouterr().out.splitlines()


# --------------------------------------------------------------------------------------------- the rows of 0.8 shards
def test_one_shot_metadata_digests_match_each_source_shard(plain_layout):
    """Every row lists exactly the metadata columns of ITS OWN shard file, each with that file's sha256 of the stored
    bytes (read here independently, from the safetensors bytes), and its other tensors are the consolidated ones."""
    from dmipy_replay import read_rpk

    out, manifest = plain_layout
    rows = manifest["shards"]
    assert [r["file"] for r in rows] == [p.name for p in PLAIN]
    for row, path in zip(rows, PLAIN):
        listed = {k: v for k, v in row["tensors"].items() if k.startswith("rpk_meta:")}
        assert listed == _raw_metadata_columns(path), path.name
        assert sorted(k for k in row["tensors"] if k not in listed) == sorted(read_rpk(str(path)).arrays)
    # the columns differ between shards and each row holds its own: no row is another shard's
    a, b = ({k: v for k, v in r["tensors"].items() if k.startswith("rpk_meta:")} for r in rows[:2])
    assert a.keys() == b.keys() and a != b
    assert not any(k.startswith("rpk_meta:") for k in manifest["columns"])                      # never a layout column


def test_custody_verifies_every_metadata_column_with_the_source_shards_present(plain_layout, capsys):
    out, manifest = plain_layout
    n = sum(len(_raw_metadata_columns(p)) for p in PLAIN)
    assert n == 33
    con.verify_shard_set(str(out), shard_dir=str(DATA / "plain"))
    lines = capsys.readouterr().out.splitlines()
    assert con.RPK_META_VERIFIED.format(n=n) in lines and not any(l.startswith("rpk_meta columns: recorded") for l in lines)


def test_custody_without_the_source_shards_states_every_metadata_column_recorded_not_checked(plain_layout, capsys):
    out, manifest = plain_layout
    n = sum(len(_raw_metadata_columns(p)) for p in PLAIN)
    con.verify_shard_set(str(out))
    assert capsys.readouterr().out.splitlines() == [con.RPK_META_NOT_CHECKED.format(n=n)]


def _files(out):
    return {str(p.relative_to(out)): p.read_bytes() for p in Path(out).rglob("*")
            if p.is_file() and "state" not in p.relative_to(out).parts}


def test_a_pass_2_record_of_earlier_code_is_completed_from_the_file(plain_layout, tmp_path):
    """A set resumed on a pass-2 record written before the columns were recorded (no ``metadata_columns`` key) lists them
    from the file, held to the sha256 pass 1 read: the layout is byte for byte an uninterrupted call's; a file changed
    since is refused by name."""
    out, manifest = plain_layout
    again = tmp_path / "set"
    shutil.copytree(out, again)
    for rec in (again / "state" / "pass2").glob("s*.json"):
        r = json.loads(rec.read_text())
        assert r.pop("metadata_columns")
        rec.write_text(json.dumps(r))
    os.remove(again / "manifest.json")
    got, _ = _consolidate(PLAIN, again, _plain_grid())
    assert got == manifest and _files(again) == _files(out)
    # the same older record, but shard 1's file is not the one pass 1 read
    changed = tmp_path / "changed"
    changed.mkdir()
    paths = [changed / p.name for p in PLAIN]
    for p, q in zip(PLAIN, paths):
        shutil.copy(p, q)
    with open(paths[1], "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(ValueError, match="pass 1 read"):
        con._row_tensors(manifest["shards"][1] | {"place": 1}, {"tensors": {}}, str(paths[1]))


# --------------------------------------------------------------------------------------------- shards of an earlier format
@pytest.fixture(scope="module")
def earlier_layout(tmp_path_factory):
    """The plain set's three shards as this repository's writer saves them, inline (format 0.7), consolidated."""
    from dmipy_sim.replay.container import save_pack

    tmp = tmp_path_factory.mktemp("earlier")
    paths = []
    for i, pk in enumerate(runpy.run_path(str(DATA / "make_shards.py"))["build_packs"]()):
        paths.append(tmp / f"shard-{i}.rpk")
        save_pack(pk, str(paths[i]))
    out = tmp / "set"
    manifest, _ = _consolidate(paths, out, _plain_grid())
    return paths, out, manifest


def test_a_shard_of_an_earlier_format_lists_no_metadata_column_and_its_row_is_unchanged(earlier_layout, capsys):
    """Shards that store no metadata column: every row's tensors are exactly the shard's stored tensors (the consolidated
    ones, as before), none named ``rpk_meta:``, the pass-2 record states an EMPTY map (not an absent one), and custody
    verifies 0 columns with the shards present."""
    paths, out, manifest = earlier_layout
    for row, path in zip(manifest["shards"], paths):
        meta, stored = _raw(path)
        assert json.loads(meta["rpk"]).get("rpk_schema_version") != "0.8"
        assert not any(k.startswith("rpk_meta:") for k in row["tensors"])
        assert row["tensors"] == stored, path.name                     # every tensor of the shard, its stored bytes' sha256
        rec = json.loads((out / "state" / "pass2" / f"s{row['place']:05d}.json").read_text())
        assert rec["metadata_columns"] == {}
    con.verify_shard_set(str(out), shard_dir=str(paths[0].parent))
    assert capsys.readouterr().out.splitlines() == [con.RPK_META_VERIFIED.format(n=0)]
