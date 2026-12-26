"""The shards of one dataset consolidated into the columnar layout of :mod:`dmipy_replay.replay.columnar` (dmipy-sim#290), in
one streaming pass: every shard is fetched, split into its columns and appended to the open part of each column,
then deleted; a part that reaches ``cap_bytes`` is closed and uploaded while the pass goes on, so the machine that
consolidates never holds more than the open parts. Rows are ordered by (block, voxel, pool), so the row index is
exact after every shard and no shard is read twice; nothing is requantised. The pass checkpoints after every
shard and resumes from the checkpoint. A later pass of a block (a top-up, a repair) is APPENDED: its rows after
the existing ones, its (voxel, pool) ranges beside the old ones in the index, the weights of both renormalised
to the union as a recertifying merge does (:func:`~dmipy_sim.replay.bank.union_weights`), the old rows patched
in the weights part they sit in, and a repaired pool's certificate row the union's count with the new pass's
floor.

The voxel grid is the recipe's, not a shard's: a shard that carries no per-voxel certificate (one a walker wrote,
which measures no floor) is certified here on the recipe's grid (``--manifest``, else the repository's
``manifest.json``; ``grid=`` from Python): its walkers binned by start voxel and pool, the split-half floor of each
(voxel, pool) read from its coefficients (:func:`~dmipy_sim.replay.bank.voxel_certificate`). The shards of the
layout read the field at the intervals of their own rounds; the layout records the coarsest and its term
(:func:`~dmipy_sim.replay.bank.charge_field_read`).

    python -m dmipy_sim.replay.consolidate --repo OWNER/NAME --shards blocks/disco --out DIR --upload disco
    python -m dmipy_sim.replay.consolidate --shards DIR_OF_SHARDS --manifest manifest.json --out DIR --blocks 0-3 --id NAME
    python -m dmipy_sim.replay.consolidate --repo OWNER/NAME --out DIR --upload disco --append DIR_OF_SHARDS --pass 3
    consolidate(shards, out_dir, blocks=..., grid=...)          # from Python, a directory of shards, nothing uploaded

A SHARD SET -- the shards of one walk, each covering any part of the domain -- is consolidated into one layout by
:func:`consolidate_shard_set`: its rows sorted by a caller's voxel grid, then by the Z-order of a finer refinement of each
voxel, then by (shard, index), with a ``row_source`` column (shard place, walker index), the sha256 of every kept tensor
of every shard in the manifest (:func:`verify_shard_set` recomputes them from the layout alone), parts cut at voxel edges
within a byte cap, and its work recorded per shard and per voxel so that a call again after a stop finishes it byte for
byte. It moves the tensors the caller names, by their structure (walker-leading, scale table, events stream) alone.

The layout: ``manifest.json`` (the merged meta as :func:`~dmipy_sim.replay.bank.merge_packs` writes it, plus
``columnar`` -- the band and mode groups, the per-band variance tables the read predicates use -- and the column
table: every column a list of parts ``{file, rows, data_offset, nbytes}``), ``index.json`` (the row range of every
(voxel, pool)), ``columns/<name>.p<NNN>.safetensors`` (a part is a safetensors file whose header is written with a
fixed padding and completed at close) and the small tables as one file each.

The optional ``sparse_columns`` table uses the same part format with offsets on each group's selected row axis.
Each group's rows tensor maps that axis to the ordinary layout rows. The original seed, walker index and
key follow the selected row order. Every window stores the selected rows' codes using the shared step table in the
weighted channel descriptor. Shard sets store selected columns in the main column table with
sparse_axis naming their rows tensor. The schema name is under meta.columnar.sparse_rows.
Each block gives half-open offsets under index.rows[*].sparse. Its rows tensor stores
the walker index within that block. Escape keys address the corresponding code axis.

Both layouts name the ``origin_runs`` tensor in ``meta.columnar.origin_runs`` for host-coded layouts. Its uint64
rows are ``[row_start, shard, shard_row_start, count]``, ordered by and covering all consolidated rows. Each
run advances consecutively in its shard's original rows and stays inside one source dither run of each channel.
The zero-based shard number indexes ``meta.columnar.origin_shards``. Each entry gives ``n_walkers``,
``position_dither`` (the original descriptor or null), ``susc_field_basis`` (the original field descriptor or
null), and ``field_columns`` (part records for the original field tensors, in shard row order).
Field codes and scales use the source tensor names, including the ``s{window}/`` prefix in later windows.
A reader looks up the shard row in each dither descriptor's original ``runs`` triples ``[seed, first_walker, count]``
and adds the offset within that source run to ``first_walker``. The seed already includes the channel label.
Later windows hash it with the window index. The index is ``(walker * n_ch + channel) * K + mode`` on the
original stored channel and mode axes. Decode as ``(q - u) step`` with the SplitMix64 stream and step rule in
:mod:`dmipy_sim.replay.host_dither`. Position ends keep their stored values.

The top-level ``compression.dither`` references ``origin_runs`` in place of its original ``runs``, and
``compression.channels.susc_field_basis.origin_runs`` points to the same table for the field codec.
Each origin's field descriptor supplies its own ``linked`` list, possibly empty. Expand a linked channel
from its decoded source and use the effective source weight for the one dither attenuation. Source field
columns preserve each shard's original quantisation and channel order, including when another shard stores a
channel that this shard links. ``meta.requires`` names the features the reader must implement.
Position codes remain in the ordinary ``pos_{x,y,z}_b*`` columns, alongside ``pos_{x,y,z}_ends``.
The ordinary ``band_block`` column selects the row's step slab in ``pos_band_scale``. Field parts carry
``susc_path_dct`` or its range tensors and ``susc_path_scale``, interpreted under that origin's field codec.
"""
from __future__ import annotations
import argparse
import json
import logging
import os
import queue
import struct
import sys
import threading
import time

import numpy as np

from ..math.portable import ordered_sum
from . import host_dither
from .weighted_field import (
    check_identity, code_records, counter_rows, counter_runs, descriptor, escape_code_name, identity, is_weighted_rows, is_weighted_tensor,
    join_counter_runs, ordinary_tensors, sparse_axes, state_escape_requirement, weighted_tensors,
)

BAND_GROUPS = (16, 32, 64, 128, 192, 256)                  # cumulative band counts of the position groups (the first at 16 bit)
PATH_GROUPS = (8, 16, 32)                                  # cumulative mode counts of the field path groups
POOL_KEY = "comp_static"
ORIGIN_RUNS = "origin_runs"
HEADER_PAD = 256
ST_DTYPE = {"float16": "F16", "float32": "F32", "float64": "F64", "int8": "I8", "int16": "I16", "int32": "I32", "int64": "I64", "uint8": "U8", "uint16": "U16", "uint32": "U32", "uint64": "U64", "bool": "BOOL"}
log = logging.getLogger("dmipy_sim.replay.consolidate")


def shard_name(block, P):
    """``block-NNNN`` for the whole block, ``block-NNNN.pK`` for pass K of it (``P`` carries ``pass``, None for the whole block)."""
    return f"block-{block:04d}" + (f".p{P['pass']}" if P.get("pass") is not None else "")


def parse_shard(f):
    """``(block, pass)`` of a shard or claim path (``.../block-0012.p1.rpk``, ``.../block-0012.host.json``);
    ``pass`` None for the whole block."""
    rest = f.split("block-")[1]; block = int(rest[:4]); tag = rest[4:].split(".")
    p = tag[1] if len(tag) > 1 else ""
    return block, (int(p[1:]) if p.startswith("p") and p[1:].isdigit() else None)


def manifest_grid(man):
    """The voxel grid a manifest states (``grid``: ``shape``, ``voxel_size_m``, ``origin_m``), attached to the substrate."""
    from dmipy_replay.phantom.grid import Grid
    G = man["grid"]
    return Grid(shape=tuple(G["shape"]), voxel_size_m=tuple(G["voxel_size_m"]), origin_m=tuple(G["origin_m"]))


def band_groups_of(K, container):
    """The stored band groups of a pack of ``K`` bands: with the banded ``container`` (the pack's own ranges, which
    :func:`~dmipy_sim.replay.compression.band_curve` or any explicit container wrote) one group per range, each a
    stored tensor kept whole; without one (the float coefficients) the groups are :data:`BAND_GROUPS` alone. The
    last group ends at ``K``."""
    if container:
        groups = sorted({min(int(r["bands"][1]), K) for r in container})
    else:
        groups = [g for g in BAND_GROUPS if g < K]
    if not groups or groups[-1] != K:
        groups.append(K)
    return tuple(groups)


def path_groups_of(K_path, container=None):
    """The stored mode groups of a path channel of ``K_path`` modes: one per range of its container, else the
    single-depth tensor split at :data:`PATH_GROUPS`."""
    if container:
        return tuple(sorted({min(int(r["modes"][1]), K_path) for r in container}))
    return tuple([g for g in PATH_GROUPS if g < K_path] + [K_path])


class Part:
    """One open safetensors file of one column: rows appended, the header (padded to a fixed size) completed at close."""

    def __init__(self, path, name, dtype, row_shape, rows=0):
        self.path, self.name, self.dtype, self.row_shape = path, name, np.dtype(dtype), tuple(int(x) for x in row_shape)
        self.rowbytes = int(np.prod(self.row_shape, dtype=np.int64)) * self.dtype.itemsize
        self.rows = rows
        if rows == 0:
            self.fh = open(path, "wb"); self.fh.write(self._header(0))
        else:                                              # a resume: the file cut back to the checkpoint's rows
            self.fh = open(path, "r+b"); self.fh.truncate(8 + HEADER_PAD + rows * self.rowbytes); self.fh.seek(0, 2)

    def _header(self, rows):
        h = json.dumps({self.name: {"dtype": ST_DTYPE[self.dtype.name], "shape": [rows, *self.row_shape], "data_offsets": [0, rows * self.rowbytes]}}).encode()
        assert len(h) <= HEADER_PAD
        return struct.pack("<Q", HEADER_PAD) + h + b" " * (HEADER_PAD - len(h))

    @property
    def nbytes(self):
        return self.rows * self.rowbytes

    def append(self, arr):
        arr = np.ascontiguousarray(arr, dtype=self.dtype)
        assert arr.shape[1:] == self.row_shape, (arr.shape, self.row_shape)
        self.fh.write(arr.tobytes()); self.rows += int(arr.shape[0])

    def flush(self):
        self.fh.flush(); os.fsync(self.fh.fileno())

    def close(self):
        self.fh.seek(0); self.fh.write(self._header(self.rows)); self.flush(); self.fh.close()


class Column:
    """A per-row column in capped parts: ``append`` rows, ``close_part`` when the open part is full."""

    def __init__(self, name, dtype, row_shape, out_dir, cap_bytes, on_close):
        self.name, self.dtype, self.row_shape, self.out_dir, self.cap, self.on_close = name, np.dtype(dtype), tuple(row_shape), out_dir, cap_bytes, on_close
        self.parts = []                                    # closed: {file, rows: [start, end], data_offset, nbytes}
        self.cur = None; self.row = 0; self.start = 0

    def _path(self, i):
        return os.path.join(self.out_dir, "columns", f"{self.name}.p{i:03d}.safetensors")

    def append(self, arr):
        if self.cur is None:
            self.cur = Part(self._path(len(self.parts)), self.name, self.dtype, self.row_shape); self.start = self.row
        self.cur.append(arr); self.row += int(arr.shape[0])
        if self.cur.nbytes >= self.cap:
            self.close_part()

    def close_part(self):
        if self.cur is None or self.cur.rows == 0:
            return
        self.cur.close()
        rec = {"file": os.path.relpath(self.cur.path, self.out_dir), "rows": [self.start, self.row],
               "data_offset": 8 + HEADER_PAD, "nbytes": self.cur.nbytes}
        self.parts.append(rec); self.on_close(self.cur.path, rec); self.cur = None

    def state(self):
        return {"parts": self.parts, "row": self.row, "open": None if self.cur is None else {"start": self.start, "rows": self.cur.rows}}

    def restore(self, st, uploaded):
        self.parts, self.row = list(st["parts"]), int(st["row"])
        if st["open"] is not None:
            self.start = int(st["open"]["start"]); rows = int(st["open"]["rows"]); path = self._path(len(self.parts))
            rec = {"file": os.path.relpath(path, self.out_dir), "rows": [self.start, self.start + rows], "data_offset": 8 + HEADER_PAD,
                   "nbytes": rows * int(np.prod(self.row_shape, dtype=np.int64)) * self.dtype.itemsize}
            if not os.path.exists(path):                       # closed and uploaded by a finish that ended after its close
                if rec["file"] not in uploaded:
                    raise FileNotFoundError(f"{path}: the open part is gone and not on the hub's upload list")
                self.parts.append(rec); return
            self.cur = Part(path, self.name, self.dtype, self.row_shape, rows=rows)

    def manifest(self, n_rows):
        return {"dtype": self.dtype.name, "shape": [n_rows, *self.row_shape], "per_row": True, "parts": self.parts}


class Uploader:
    """Closed parts uploaded to the hub in the background, several per commit, at most ``depth`` waiting (the
    writer blocks beyond that, which bounds the disk), each deleted after its commit; a failed commit is retried
    with backoff. Without a ``prefix`` nothing is uploaded and nothing deleted."""

    def __init__(self, repo, prefix, depth=6, batch=6):
        self.repo, self.prefix, self.batch = repo, prefix, batch
        self.enabled = prefix is not None
        self.q = queue.Queue(maxsize=depth); self.done = []; self.failed = None; self.lock = threading.Lock()
        if self.enabled:
            from huggingface_hub import HfApi
            self.api = HfApi(); self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()

    def put(self, path, rel):
        if self.enabled:
            self.q.put((path, rel))

    def _commit(self, items):
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=f"{self.prefix}/{rel}", path_or_fileobj=path) for path, rel in items]
        mb = sum(os.path.getsize(p) for p, _ in items) / 1e6
        for attempt in range(8):
            try:
                t0 = time.time()
                self.api.create_commit(repo_id=self.repo, repo_type="dataset", operations=ops, commit_message=f"consolidate: {', '.join(r for _, r in items)}")
                log.info("uploaded %d files (%.0f MB, %.0f s): %s", len(items), mb, time.time() - t0, ", ".join(r for _, r in items))
                for path, rel in items:
                    os.remove(path)
                    with self.lock:
                        self.done.append(rel)
                return True
            except Exception as e:
                log.warning("commit of %d files failed (%s): retry %d", len(items), e, attempt + 1); time.sleep(min(600, 15 * 2 ** attempt))
        self.failed = items[0][1]; log.error("commit of %s gave up", self.failed)
        return False

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            items = [item]; t0 = time.time()
            while len(items) < self.batch and time.time() - t0 < 30:
                try:
                    nxt = self.q.get(timeout=5)
                except queue.Empty:
                    continue
                if nxt is None:
                    self._commit(items); return
                items.append(nxt)
            if not self._commit(items):
                return

    def finish(self):
        if self.enabled:
            self.q.put(None); self.thread.join()

    def hub_files(self):
        """The layout's files on the hub (a finish that ended after uploading kept no local record of them)."""
        if not self.enabled:
            return set()
        p = self.prefix + "/"
        return {f[len(p):] for f in self.api.list_repo_files(self.repo, repo_type="dataset") if f.startswith(p)}


class Shards:
    """Where the shards are: a directory of ``.rpk`` files, or a prefix of the hub's repository; ``name in shards``
    tests presence, ``fetch(name, scratch)`` gives a local path (a hub shard is downloaded and then deleted)."""

    def __init__(self, where, repo=None):
        self.remote = not os.path.isdir(where); self.uri = where; self.repo = repo
        if self.remote:
            from huggingface_hub import HfApi
            listed = {f.split("/")[-1] for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(where + "/")}
        else:
            listed = set(os.listdir(where))
        self.names = {f for f in listed if f.endswith(".rpk")}
        self.summaries = {f for f in listed if f.endswith(".walk.json")}      # a dealt shard's summary, ``block-NNNN[.pK].s<idx>.walk.json``

    def read_json(self, name):
        """The parsed JSON file ``name`` of the shards' location."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            return json.load(open(self.fetch(name, tmp)))

    def __contains__(self, name):
        return name in self.names

    def fetch(self, name, scratch):
        if not self.remote:
            return os.path.join(self.uri, name)
        from huggingface_hub import hf_hub_download
        for attempt in range(8):
            try:
                return hf_hub_download(self.repo, f"{self.uri}/{name}", repo_type="dataset", local_dir=scratch)
            except Exception as e:
                log.warning("fetch of %s failed (%s): retry %d", name, e, attempt + 1); time.sleep(min(600, 15 * 2 ** attempt))
        raise IOError(f"cannot fetch {name}")


def _no_grid(name):
    return ValueError(f"shard {name} carries no per-voxel certificate (fidelity.per_voxel) and no voxel grid is given: the grid is "
                      "the recipe's (consolidate(grid=...), --manifest), or the shards are packed with voxel_grid=")


def certify_voxels(name, pk, grid):
    """``pk.meta`` of a shard on the recipe's ``grid``. A measured partition must agree with the recipe.

    A shard with a cell-wide certificate is measured on the recipe's partition when it supplies one.
    A shard with only a pooled declaration needs the recipe's grid. The walker-leading
    ``voxel_ijk``, when present, is checked against the binning of its starts.
    """
    from .bank import _agree, is_cell_grid, spatial_voxel_summary, voxel_certificate
    from dmipy_replay.phantom.grid import Grid
    meta = pk.meta; pv = spatial_voxel_summary(meta)
    if pv is not None:
        if grid is None or _agree(Grid.from_meta(pv["grid"]).to_meta(), grid.to_meta()):
            return meta
        if not is_cell_grid(pv["grid"], meta["substrate"]["domain"]):
            raise ValueError(f"shard {name}: its per-voxel grid {pv['grid']!r} is not the recipe's {grid.to_meta()!r}")
    if grid is None:
        raise _no_grid(name)
    stated = pk.arrays.get("voxel_ijk") if pv is None else None
    arrays, pv = voxel_certificate(pk, grid)
    if stated is not None and np.asarray(stated).shape == (int(meta["walk_params"]["n_walkers"]), 3):
        ijk, _ = grid.bin(pk.r0)
        elsewhere = int((np.asarray(stated, np.int64) != ijk).any(axis=1).sum())
        if elsewhere:                  # a seed on a voxel face, binned into the neighbour once its start is stored
            log.warning("%s: %d of %d walkers start in another voxel than the one they were seeded for", name, elsewhere, len(ijk))
        pv["binned_off_stratum"] = elsewhere
    pk.arrays = {**pk.arrays, **arrays}
    meta = json.loads(json.dumps(meta)); meta["fidelity"] = dict(meta.get("fidelity") or {}, per_voxel=pv); pk.meta = meta
    return meta


def columns_of(k, x, band_groups, path_groups):
    """The layout's columns of rows ``x`` of tensor ``k``: the float positions as their two ends and their
    ``band_groups``, the float field modes as their ``path_groups``, any other tensor as itself."""
    if k in ("pos_x", "pos_y", "pos_z"):
        lo, out = 0, {f"{k}_ends": x[:, :2]}
        for g, hi in enumerate(band_groups):
            out[f"{k}_b{g}"] = x[:, 2 + lo:2 + hi]; lo = hi
        return out
    if k == "susc_path_dct":
        lo, out = 0, {}
        for g, hi in enumerate(path_groups):
            out[f"susc_path_m{g}"] = x[:, :, lo:hi]; lo = hi
        return out
    return {k: x}


def _canonical(x):
    return json.dumps(x, sort_keys=True)


def _field_descriptor(meta):
    pm = (meta["compression"].get("channels") or {}).get("susc_field_basis")
    return pm if pm and "K" in pm else None


def _field_tensor(name):
    key = name.rsplit("/", 1)[-1]
    return key.startswith("susc_path_dct") or key == "susc_path_scale"


def _origin_field_coeffs(arrays, pm, a, b):
    """Decoded field modes on the common channel axis used by the layout's variance table."""
    from dmipy_replay.replay.field import CHANNEL_NAMES

    coeffs, names = host_dither.decode_field(arrays, pm, rows=(a, b))
    if list(names) == list(CHANNEL_NAMES):
        return coeffs
    full = np.zeros((len(coeffs), len(CHANNEL_NAMES), coeffs.shape[2]), dtype=coeffs.dtype)
    full[:, [CHANNEL_NAMES.index(name) for name in names]] = coeffs
    return full


def _source_tensors(pk):
    # A reader may attach derived keys for its own decode. The layout stores only the source codes and descriptors.
    return {k: v for k, v in pk.arrays.items()
            if k.rsplit("/", 1)[-1] not in ("pos_dither_key", "susc_path_dither_key")}


def _origin_of(meta):
    comp, pm = meta["compression"], _field_descriptor(meta)
    needs = meta.get("requires")
    if (comp.get("dither") is None and (pm is None or ("linked" not in pm and pm.get("dither") is None))
            and host_dither.FEATURE_LINKED_CHANNELS not in (needs or ())):
        return None
    return dict(n_walkers=int(meta["walk_params"]["n_walkers"]), position_dither=comp.get("dither"),
                susc_field_basis=pm, requires=needs)


def _restore_metadata_columns(path, arrays, read_container):
    """``(arrays, meta)`` of a shard of the header-columns format (0.8: tensors named :data:`RPK_META_PREFIX`), its
    metadata columns restored into the header by the caller's ``read_container`` (``path -> (arrays, meta)``; the reader's
    container read, ``dmipy_replay.replay.header_columns.read_pack_container``, which checks each column's reference,
    descriptor and sha256). This module parses no column itself: without a ``read_container`` the shard is refused by
    name (``rpk_meta_reader_absent:``), never read raw, and a restore that leaves an ``rpk_meta:`` tensor among the
    arrays is refused too (``rpk_meta_not_restored:``), so none reaches the layout's channel classification."""
    columns = sorted(k for k in arrays if is_metadata_column(k))
    if read_container is None:
        raise ValueError(f"rpk_meta_reader_absent: shard {os.fspath(path)} stores {len(columns)} metadata columns "
                         f"({RPK_META_PREFIX}..., e.g. {columns[0]!r}) and takes the origin-codec route, which needs them "
                         "restored into its header: pass read_container= (the reader's "
                         "dmipy_replay.replay.header_columns.read_pack_container)")
    arrays, meta = read_container(os.fspath(path))
    left = sorted(k for k in arrays if is_metadata_column(k))
    if left:
        raise ValueError(f"rpk_meta_not_restored: shard {os.fspath(path)}: read_container returned {len(left)} metadata "
                         f"columns among its arrays (e.g. {left[0]!r}); a restore moves every one into the header")
    return arrays, meta


def _read_shard(path, *, read_container=None):
    """Open source storage for assembly, including codecs the installed replay route cannot yet serve.

    The origin codecs' route builds the pack from the file's tensors itself, so a shard of the header-columns format has
    its metadata columns restored first by the caller's ``read_container`` (:func:`_restore_metadata_columns`): the header
    the pack reads is the logical one and no ``rpk_meta:`` tensor reaches the layout's columns. Without one such a shard
    is refused by name (``rpk_meta_reader_absent:``). A shard of an earlier format reads as before, and on the reader's
    route the reader restores the columns itself. The columns' digests reach the shard's manifest row from the file
    (:func:`_stored_metadata_columns`), on either route."""
    from dmipy_replay import ReplayPack, read_rpk
    from dmipy_replay.replay.container import read_safetensors

    arrays, header = read_safetensors(path)
    meta = json.loads(header.get("rpk") or header.get("json") or "{}")
    if "compression" not in meta or _origin_of(meta) is None:
        return read_rpk(path)
    if any(is_metadata_column(k) for k in arrays):
        arrays, meta = _restore_metadata_columns(path, arrays, read_container)
    if descriptor(meta) is not None:
        from dmipy_replay.replay.weighted_field import check_escape_requirement

        check_escape_requirement(meta, arrays)
    pk = ReplayPack(arrays, meta, source=os.fspath(path))
    pk.susceptibility_field
    return pk


def _origin_dither(origin, field):
    if field:
        pm = origin["susc_field_basis"]
        return None if pm is None else pm.get("dither")
    return origin["position_dither"]


def _check_origin(origin, where):
    pm = origin["susc_field_basis"]
    if host_dither.FEATURE_LINKED_CHANNELS in (origin.get("requires") or ()) and (pm is None or "linked" not in pm):
        raise ValueError(f"{where}: linked_channels/1 requires a susc_field_basis.linked declaration")
    if pm is not None and "linked" in pm:
        if not isinstance(pm["linked"], list):
            raise ValueError(f"{where}: susc_field_basis.linked must be a list (empty when all channels are stored)")
        channels = set(pm["channels"])
        targets = set()
        try:
            pairs = host_dither.declared_pairs(pm)
        except (AttributeError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"{where}: malformed susc_field_basis.linked: {pm['linked']!r}") from exc
        for target, source, _ in pairs:
            if target in channels or target in targets or source not in channels or target in pm.get("zero_components", ()):
                raise ValueError(f"{where}: susc_field_basis.linked has an invalid target {target!r} or source {source!r}")
            targets.add(target)
    for field in (False, True):
        record = _origin_dither(origin, field)
        if record is not None:
            host_dither.join_records([record], [origin["n_walkers"]])


def _check_origins(origins, where):
    pms = [None if o is None else o["susc_field_basis"] for o in origins]
    if any(pm and pm.get("linked") for pm in pms) and any(pm is None or "linked" not in pm for pm in pms):
        raise ValueError(f"{where}: susc_field_basis.linked is missing from a shard of a linked layout; state an empty list for a shard with no links")
    if any(o is None for o in origins) and any(o is not None for o in origins):
        raise ValueError(f"{where}: the shards differ in host coding (compression.dither, susc_field_basis.dither / linked)")


def _validate_dither_runs(origins):
    sizes = [o["n_walkers"] for o in origins]
    for field in (False, True):
        host_dither.join_records([_origin_dither(o, field) for o in origins], sizes)


def _origin_runs(origins, order):
    """The uint64 origin table for a permutation of the sources concatenated in shard order."""
    sizes = [o["n_walkers"] for o in origins]
    first = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    if len(order) == 0:
        return np.empty((0, 4), dtype=np.uint64)
    edges = [first[1:]]
    for offset, origin in zip(first, origins):
        for field in (False, True):
            dither = _origin_dither(origin, field)
            if dither is not None:
                edges.append(offset + np.cumsum([int(r[2]) for r in dither["runs"]], dtype=np.int64))
    source_run = np.searchsorted(np.unique(np.concatenate(edges)), order, side="right")
    starts = np.flatnonzero(np.r_[True, (np.diff(order) != 1) | (np.diff(source_run) != 0)])
    source = order[starts]
    shard = np.searchsorted(first[1:], source, side="right")
    return np.column_stack((starts, shard, source - first[shard], np.diff(np.r_[starts, len(order)]))).astype(np.uint64)


def _write_origin_field(out_dir, shard, tensors):
    """Write the shard-local field tensors unchanged and return their range records."""
    from dmipy_replay.replay.container import parse_header, write_safetensors

    if not tensors:
        return {}
    rel = f"shards/s{shard:05d}/field.safetensors"
    path = os.path.join(out_dir, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_safetensors(path, tensors)
    with open(path, "rb") as file:
        os.fsync(file.fileno())
        prefix = file.read(8)
        size, header = parse_header(prefix + file.read(int.from_bytes(prefix, "little")))
    columns = {}
    for name, array in tensors.items():
        per_row = not _is_scale_table(name)
        a, b = header[name]["data_offsets"]
        columns[name] = dict(dtype=array.dtype.name, shape=list(array.shape), per_row=per_row,
                             parts=[dict(file=rel, rows=[0, len(array)] if per_row else None,
                                         data_offset=8 + size + a, nbytes=b - a)])
    return columns


def _state_origins(meta, origins):
    """Declare the origin table, original field codecs and required features in the layout header."""
    comp = meta["compression"]
    meta["columnar"]["origin_runs"] = ORIGIN_RUNS
    meta["columnar"]["origin_shards"] = [{k: v for k, v in o.items() if k != "requires"} for o in origins]
    needs = [o["requires"] for o in origins]
    features = []
    for o in origins:
        native_comp = {"dither": o["position_dither"], "channels": {"susc_field_basis": o["susc_field_basis"]}}
        features.extend(host_dither.required_features({"compression": native_comp}))
    # Even explicitly empty link sets use the origin field read when this layout is used.
    host_dither.state_requires(meta, [*needs, features or [host_dither.FEATURE_LINKED_CHANNELS]])
    if comp.get("dither") is not None:
        comp["dither"] = {k: v for k, v in comp["dither"].items() if k != "runs"}
        comp["dither"]["origin_runs"] = ORIGIN_RUNS
    pm = _field_descriptor(meta)
    if pm is not None:
        comp["channels"]["susc_field_basis"] = {k: v for k, v in pm.items() if k in
                                                ("channel", "K", "T", "sampling", "band", "read", "read_interval")}
        comp["channels"]["susc_field_basis"]["origin_runs"] = ORIGIN_RUNS
        comp["channels"]["susc_field_basis"]["max_refocus_pulses"] = min(
            o["susc_field_basis"]["max_refocus_pulses"] for o in origins)


class PreparedBlock:
    """One shard's share of the layout, all :meth:`Consolidator.append` needs and nothing the layout accumulates: the
    shard's identity and certified meta, the grid its rows are sorted on, its band and mode sums, its scale tables
    and band blocks, its (voxel, pool) row ranges, its certificate rows and its columns in (voxel, pool) order. Made
    by :func:`prepare_block` from a pack, whose columns are gathered from the pack as :meth:`chunks` reads them, or by
    :meth:`load` from what :meth:`save` wrote, whose columns are read from the saved files a range of rows at a time:
    the two append to the same bytes."""

    RECORD = "block.pkl"

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def chunks(self):
        """The shard's columns in row order, ``(column, rows)``, a range of rows at a time: the ranges a pass over the
        pack's tensors reads (:data:`~dmipy_sim.replay.compression.SLICE_BYTES` of each tensor's rows)."""
        if self.directory is None:
            for k, rows, _ in self.groups:
                v = self.tensors[k]
                axis = self.sparse_axes.get(k)
                order = self.order if axis is None else self.sparse_orders[axis]
                if is_weighted_rows(k) or escape_code_name(k) is not None:
                    for a in range(0, len(v), rows):
                        yield k, v[a:a + rows]
                    continue
                for a in range(0, len(order), rows):
                    yield from columns_of(k, np.asarray(v[order[a:a + rows]]), self.band_groups, self.path_groups).items()
            return
        mm = {c: np.load(os.path.join(self.directory, "columns", f"{c}.npy"), mmap_mode="r") for c, _, _ in self.columns}
        for k, rows, cols in self.groups:
            for a in range(0, self.column_rows(k), rows):
                for c in cols:
                    yield c, mm[c][a:a + rows]

    def column_rows(self, name):
        """The number of entries on the column's walker or selected row axis."""
        escape_counts = getattr(self, "escape_counts", {})
        if name in escape_counts:
            return escape_counts[name]
        axis = self.sparse_axes.get(name)
        return self.n if axis is None else self.sparse_counts[axis]

    def save(self, path):
        """The block written under ``path`` (its record and one ``.npy`` file per column), atomically: the directory
        appears complete or not at all. Returns the saved block, read back with :meth:`load`."""
        import pickle
        import shutil
        part = path + ".part"
        shutil.rmtree(part, ignore_errors=True); os.makedirs(os.path.join(part, "columns"))
        fh, dts = {}, {c: np.dtype(dt) for c, dt, _ in self.columns}
        for c, dt, shape in self.columns:
            file = os.path.join(part, "columns", f"{c}.npy")
            os.makedirs(os.path.dirname(file), exist_ok=True)
            fh[c] = open(file, "wb")
            np.lib.format.write_array_header_1_0(fh[c], {"descr": np.lib.format.dtype_to_descr(dts[c]), "fortran_order": False,
                                                         "shape": (self.column_rows(c), *shape)})
        for c, x in self.chunks():
            fh[c].write(np.ascontiguousarray(x, dtype=dts[c]).tobytes())
        for f in fh.values():
            f.flush(); os.fsync(f.fileno()); f.close()
        if self.field_tensors:
            from dmipy_replay.replay.container import write_safetensors
            write_safetensors(os.path.join(part, "field.safetensors"), self.field_tensors)
        record = {k: v for k, v in self.__dict__.items() if k not in ("tensors", "order", "sparse_orders", "directory")}
        record.pop("field_tensors", None)
        record["has_origin_field"] = bool(self.field_tensors)
        with open(os.path.join(part, self.RECORD), "wb") as f:
            pickle.dump(record, f, protocol=pickle.HIGHEST_PROTOCOL); f.flush(); os.fsync(f.fileno())
        if os.path.exists(path):
            shutil.rmtree(path)
        os.replace(part, path)
        return PreparedBlock.load(path)

    @classmethod
    def load(cls, path):
        """The block :meth:`save` wrote under ``path``."""
        import pickle
        with open(os.path.join(path, cls.RECORD), "rb") as f:
            record = pickle.load(f)
        field_tensors = {}
        if record.pop("has_origin_field", False):
            from dmipy_replay.replay.container import read_safetensors
            field_tensors, _ = read_safetensors(os.path.join(path, "field.safetensors"))
        return cls(**record, tensors=None, order=None, directory=path, field_tensors=field_tensors)


def shard_identity(pk, grid=None):
    """What every shard of one layout shares: its walk (backend, block and window table), codec, substrate, envelope, the
    grid it is certified on (its own per-voxel certificate's, else the recipe's ``grid``; None when neither) and the
    names of its tensors."""
    from .bank import _codec_signature, _spec_identity, _walk_identity, _envelope_identity, spatial_voxel_summary, walk_backend
    meta = pk.meta
    comp = _codec_signature(meta["compression"])
    coded = _origin_of(meta) is not None
    if coded and _field_descriptor(meta) is not None:
        pm = comp["channels"]["susc_field_basis"]
        comp["channels"]["susc_field_basis"] = {k: pm[k] for k in ("K", "T", "sampling") if k in pm}
    ident = dict(walk_backend=walk_backend(meta), walk_params=_walk_identity(meta["walk_params"]), compression=comp,
                 substrate=_spec_identity(meta.get("substrate")), replay_envelope=_envelope_identity(meta.get("replay_envelope")),
                 grid=(spatial_voxel_summary(meta) or {}).get("grid") or (None if grid is None else grid.to_meta()),
                 names=sorted(k for k in _source_tensors(pk) if k not in ("band_block", "voxel_ijk", "voxel_certificate")
                              and not (coded and _field_tensor(k))))
    weighted = identity(meta)
    if weighted is not None:
        ident["weighted_field"] = weighted
    return ident


def prepare_block(name, pk, grid=None, layout_grid=None):
    """Shard ``pk`` (named ``name``) prepared for :meth:`Consolidator.append`: certified on the recipe's ``grid`` when
    it carries no per-voxel certificate (:func:`certify_voxels`), its walkers binned by start on ``layout_grid`` (a
    grid's meta: the layout's; None: the shard's own) and ordered by (voxel, pool), its band and mode variances summed
    over the walkers and maximised over its populated voxels, a walker range at a time. Everything here is the
    shard's own: shards prepare independently and in any order, and append in the layout's."""
    from .bank import field_read_record, _MEASURED_CHANNEL_KEYS
    from .compression import SLICE_BYTES, slice_walkers
    from dmipy_replay.replay.compression import walker_rows
    from dmipy_replay.phantom.grid import Grid
    meta = pk.meta; n = int(meta["walk_params"]["n_walkers"])
    origin = _origin_of(meta)
    if origin is not None:
        _check_origin(origin, name)
    meta = certify_voxels(name, pk, grid)
    ident = shard_identity(pk, grid)
    layout_grid = ident["grid"] if layout_grid is None else layout_grid
    band_groups = band_groups_of(int(meta["compression"]["K"]), meta["compression"].get("container") or [])
    pm = (meta["compression"].get("channels") or {}).get("susc_field_basis")
    path_groups = path_groups_of(int(pm["K"]), None if origin is not None else pm.get("container")) if pm else ()
    bins = Grid.from_meta(layout_grid)
    ijk, inside = bins.bin(pk.r0)
    if not inside.all():
        raise ValueError(f"{name}: {int((~inside).sum())} walkers start outside the certificate grid")
    pool = np.asarray(pk.arrays[POOL_KEY]).astype(np.int64) if POOL_KEY in pk.arrays else np.zeros(n, np.int64)
    vox = np.ravel_multi_index(ijk.T, bins.shape)
    order = np.lexsort((pool, vox)); vox, pool = vox[order], pool[order]
    weighted = weighted_tensors(pk.arrays, meta, n)
    channel = descriptor(meta)
    axes = sparse_axes(channel)
    sparse_orders = {}
    if axes or channel is not None:
        inverse = np.empty(n, np.int64)
        inverse[order] = np.arange(n)
        for axis in set(axes.values()):
            selected = inverse[np.asarray(weighted[axis])]
            sparse_orders[axis] = np.argsort(selected)
            weighted[axis] = selected[sparse_orders[axis]]
    escape_counts = {}
    if channel is not None:
        sparse_inverse = {axis: np.argsort(selection) for axis, selection in sparse_orders.items()}
        for codes, record in code_records(channel):
            if "escapes" not in record:
                continue
            index_name, value_name = f"{codes}_escape_index", f"{codes}_escape_value"
            keys = np.asarray(weighted[index_name]).copy()
            axis = axes.get(codes)
            keys[:, 0] = (inverse if axis is None else sparse_inverse[axis])[keys[:, 0]]
            escape_order = np.lexsort(keys.T[::-1])
            weighted[index_name] = keys[escape_order]
            weighted[value_name] = weighted[value_name][escape_order]
            escape_counts[index_name] = escape_counts[value_name] = len(keys)
    ordinary_runs = None
    if channel is not None and "ordinary_counter_runs" in channel:
        indices, seeds = counter_rows(channel)
        ordinary_runs = counter_runs(indices[order], seeds[order])
    # the band and mode variances the read predicates use: the walker sum, the worst populated voxel, read a walker
    # range at a time
    vs = np.flatnonzero(np.r_[True, vox[1:] != vox[:-1]]); counts = np.diff(np.r_[vs, n])
    cell = np.empty(n, np.int64); cell[order] = np.repeat(np.arange(len(vs)), counts)    # each walker's voxel
    band_sq, per_vox = None, None
    source = _source_tensors(pk)
    ordinary = ordinary_tensors(source)
    step = slice_walkers(ordinary)
    for a in range(0, n, step):
        b = min(a + step, n)
        C = host_dither.read_positions(ordinary, meta["compression"].get("dither"), window=0, rows=(a, b))
        C2 = C[:, 2:, :] ** 2
        band_sq = C2.sum(axis=0) if band_sq is None else band_sq + C2.sum(axis=0)
        o = np.argsort(cell[a:a + step], kind="stable"); c_ = cell[a:a + step][o]
        first = np.flatnonzero(np.r_[True, c_[1:] != c_[:-1]])
        if per_vox is None:
            per_vox = np.zeros((len(vs),) + C2.shape[1:])
        per_vox[c_[first]] += np.add.reduceat(C2[o], first, axis=0)
        del C2
    del cell
    per_vox /= counts[:, None, None]
    band_max = np.max(per_vox[counts >= 100], axis=0) if (counts >= 100).any() else None
    del per_vox
    from dmipy_replay.replay.field import has_susc_path
    path_sq = None
    if has_susc_path(pk.arrays):
        from dmipy_replay.replay.field import susc_path_coeffs
        for a in range(0, n, step):
            b = min(a + step, n)
            C = (susc_path_coeffs(walker_rows(ordinary, a, b), pm)[0] if origin is None
                 else _origin_field_coeffs(ordinary, pm, a, b))
            s_ = (np.asarray(C, np.float64) ** 2).sum(axis=0)
            path_sq = s_ if path_sq is None else path_sq + s_
    # the scale tables with their block axis; every row's block within the shard
    field_tensors = {k: v for k, v in source.items() if origin is not None and _field_tensor(k)}
    for k in field_tensors.copy():
        if k.rsplit("/", 1)[-1] == "susc_path_scale":
            block_key = k.removesuffix("susc_path_scale") + "band_block"
            if block_key in source:
                field_tensors[block_key] = source[block_key]
    scale_keys = [k for k in source if _is_scale_table(k) and k not in field_tensors]
    table = lambda k: (np.asarray(pk.arrays[k])[None] if (k.split("/")[-1] == "susc_path_scale" and np.asarray(pk.arrays[k]).ndim == 2) else np.asarray(pk.arrays[k]))
    scales = {k: table(k) for k in scale_keys}
    nb = int(scales[scale_keys[0]].shape[0]) if scale_keys else 0
    blk = (np.asarray(pk.arrays["band_block"], np.int64) if "band_block" in pk.arrays else np.zeros(n, np.int64))[order]
    # the per-row columns, gathered in the row order a range of rows at a time
    tensors = {k: v for k, v in ordinary.items()
               if k not in ("voxel_ijk", "voxel_certificate", "band_block") and k not in scale_keys and k not in field_tensors}
    if origin is not None and ORIGIN_RUNS in tensors:
        raise ValueError(f"{name}: tensor {ORIGIN_RUNS!r} has the name of a table the layout derives")
    for k, v in tensors.items():
        if np.shape(v)[:1] != (n,):
            raise ValueError(f"{name}: array {k!r} is not walker-leading")
    groups, columns = [], []
    tensors.update(weighted)
    for k, v in tensors.items():
        probe = columns_of(k, np.asarray(v[:1]), band_groups, path_groups)
        rowbytes = int(np.prod(v.shape[1:])) * v.dtype.itemsize
        groups.append((k, max(1, int(SLICE_BYTES // max(1, rowbytes))), list(probe)))
        columns += [(c, x.dtype.str, tuple(x.shape[1:])) for c, x in probe.items()]
    key = vox * 8 + pool
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]); ends = np.r_[starts[1:], n]
    ranges = [(int(vox[s]), int(pool[s]), int(s), int(e)) for s, e in zip(starts, ends)]
    seed = meta["walk_params"]["seed"]; read = field_read_record(meta)
    return PreparedBlock(
        name=name, n=n, ident=ident, meta=meta, layout_grid=layout_grid, band_groups=band_groups, path_groups=path_groups,
        band_sq=band_sq, band_max=band_max, path_sq=path_sq, scales=scales, n_blocks=nb, band_block=blk, ranges=ranges,
        cert=(np.asarray(pk.arrays["voxel_ijk"], np.int64), np.asarray(pk.arrays["voxel_certificate"], np.float64),
              [int(p) for p in meta["fidelity"]["per_voxel"]["pools"]]),
        fid=dict(meta.get("fidelity") or {}),
        chan={c: {k: m.get(k) for k in _MEASURED_CHANNEL_KEYS} for c, m in (meta["compression"].get("channels") or {}).items() if isinstance(m, dict)},
        seed=[int(x) for x in seed] if isinstance(seed, (list, tuple)) else int(seed), read=read,
        prov=dict(id=meta.get("id"), n_walkers=n, shard=name, rounds=(meta.get("provenance") or {}).get("shards"),
                  **({} if read is None else dict(field_read_interval=read["interval"]))),
        groups=groups, columns=columns, tensors=tensors, order=order, directory=None,
        sparse_axes=axes, sparse_counts={k: len(v) for k, v in sparse_orders.items()}, sparse_orders=sparse_orders,
        escape_counts=escape_counts,
        ordinary_counter_runs=ordinary_runs, origin=origin,
        origin_runs=None if origin is None else _origin_runs([origin], order), field_tensors=field_tensors)


class Consolidator:
    """The streaming pass: ``add(name, pack)`` per shard in block order -- or each shard prepared apart
    (:func:`prepare_block`, in any order and any process) and ``append``-ed in block order -- ``checkpoint`` after
    each, ``finish(id)`` at the end (the tables, the index, the manifest); ``resume`` picks a checkpoint up."""

    def __init__(self, out_dir, cap_bytes=1e9, uploader=None, scratch=None, grid=None):
        self.out, self.cap = out_dir, cap_bytes
        self.recipe_grid = grid                           # the recipe's voxel grid: certifies a shard that carries none
        self.up = uploader or Uploader(None, None)
        self.scratch = scratch or os.path.join(out_dir, "scratch")
        os.makedirs(os.path.join(out_dir, "columns"), exist_ok=True); os.makedirs(self.scratch, exist_ok=True)
        self.columns = {}; self.scales = {}; self.certs = []; self.index = []; self.done = []
        self.n_rows = 0; self.n_blocks = 0
        self.meta0 = None; self.ident0 = None; self.fid = []; self.chan = []; self.reads = []; self.seeds = []; self.prov = []
        self.acc = {"band_sq": None, "band_n": 0, "band_max": None, "path_sq": None, "path_n": 0}
        self.grid = None; self.strays = 0; self.band_groups = None; self.path_groups = ()
        self.repaired = None
        self.counter_channels = []
        self.origins = []

    # ---- a shard
    def add(self, name, pk):
        """Shard ``pk`` appended: prepared on the layout's grid (:func:`prepare_block`) and appended (:meth:`append`)."""
        if self.done:
            _check_origins([*self.origins, _origin_of(pk.meta)], name)
        self._refuse_other(name, pk.meta, shard_identity(pk, self.recipe_grid))
        self.append(prepare_block(name, pk, self.recipe_grid, None if self.ident0 is None else self.ident0["grid"]))

    def _refuse_other(self, name, meta, ident):
        """Refused when shard ``name``'s :func:`shard_identity` differs from the layout's first, naming the key."""
        from .bank import _agree, refuse_mixed_walk_backend, walk_backend
        if self.meta0 is None:
            return
        refuse_mixed_walk_backend(walk_backend(self.meta0), walk_backend(meta), first=self.done[0], shard=name)
        check_identity(self.ident0.get("weighted_field"), ident.get("weighted_field"), where=f"shard {name}")
        for k, v in ident.items():
            if k == "walk_backend":
                continue  # verified on the held headers, including when resuming older state
            if not _agree(v, self.ident0[k]):
                where = k
                if isinstance(v, dict) and isinstance(self.ident0[k], dict):      # name the key that differs
                    diff = sorted(set(v) ^ set(self.ident0[k]) | {j for j in set(v) & set(self.ident0[k])
                                                                   if not _agree(v[j], self.ident0[k][j])})
                    where = ", ".join(f"{k}.{j}" for j in diff) or k
                raise ValueError(f"shard {name} differs in {where}: {self.ident0[k]!r} vs {v!r}; the shards of one "
                                 "layout are one walk's, on one block and one window table")

    def append(self, block):
        """A :class:`PreparedBlock` appended after the rows so far: refused unless it is the same walk, codec,
        substrate, envelope, grid and tensors as the first; its band and mode sums added, its scale tables and band
        blocks after the earlier ones, its columns and (voxel, pool) row ranges after the earlier rows."""
        from dmipy_replay.phantom.grid import Grid
        name, ident, n = block.name, block.ident, block.n
        origin = getattr(block, "origin", None)
        if self.done:
            _check_origins([*self.origins, origin], name)
        # the walk first (its block and window table name the refusal), then the codec, the substrate, the grid (the
        # shard's own, else the recipe's)
        if self.meta0 is not None:
            self._refuse_other(name, block.meta, ident)
            if _canonical(block.layout_grid) != _canonical(self.ident0["grid"]):
                raise ValueError(f"shard {name} was prepared on the grid {block.layout_grid!r}, the layout's is {self.ident0['grid']!r}")
            if (tuple(block.band_groups), tuple(block.path_groups)) != (tuple(self.band_groups), tuple(self.path_groups)):
                raise ValueError(f"shard {name}: band groups {block.band_groups} and path groups {block.path_groups} differ from "
                                 f"the layout's {self.band_groups} and {self.path_groups}")
        else:
            self.meta0, self.ident0 = json.loads(json.dumps(block.meta)), ident
            self.grid = Grid.from_meta(ident["grid"])
            self.band_groups, self.path_groups = tuple(block.band_groups), tuple(block.path_groups)
        self.acc["band_sq"] = block.band_sq if self.acc["band_sq"] is None else self.acc["band_sq"] + block.band_sq
        self.acc["band_n"] += n
        if block.band_max is not None:
            self.acc["band_max"] = block.band_max if self.acc["band_max"] is None else np.maximum(self.acc["band_max"], block.band_max)
        if block.path_sq is not None:
            self.acc["path_sq"] = block.path_sq if self.acc["path_sq"] is None else self.acc["path_sq"] + block.path_sq
            self.acc["path_n"] += n
        for k, t in block.scales.items():
            self.scales.setdefault(k, []).append(t)
        blk = block.band_block + self.n_blocks
        self.n_blocks += block.n_blocks
        names = sorted(["band_block", *(c for c, _, _ in block.columns if escape_code_name(c) is None)])
        previous_names = sorted(c for c in self.columns if escape_code_name(c) is None)
        if self.columns and names != previous_names:
            raise ValueError(f"{name}: columns {names} differ from the first shard's {previous_names}")
        if origin is not None:
            place = len(self.done)
            runs = block.origin_runs.copy()
            runs[:, 0] += self.n_rows
            runs[:, 1] = place
            field_columns = _write_origin_field(self.out, place, block.field_tensors)
            for rel in {p["file"] for c in field_columns.values() for p in c["parts"]}:
                # Checkpointed source fields can be fetched on resume like the ordinary column parts.
                self.up.put(os.path.join(self.out, rel), rel)
            _atomic_npz(os.path.join(self.scratch, f"origin-{place:05d}.npz"), runs=runs)
            origin = dict(origin, field_columns=field_columns)
        for c, dt, shape in [("band_block", np.dtype(np.uint16).str, ()), *block.columns]:
            if c not in self.columns:
                os.makedirs(os.path.join(self.out, "columns", os.path.dirname(c)), exist_ok=True)
                cap = float("inf") if escape_code_name(c) is not None else self.cap
                self.columns[c] = Column(c, np.dtype(dt), shape, self.out, cap, lambda p, rec: self.up.put(p, rec["file"]))
        escape_offsets = {c: self.columns[codes].row for c in getattr(block, "escape_counts", {})
                          if c.endswith("_escape_index") and (codes := escape_code_name(c)) is not None}
        self.columns["band_block"].append(blk.astype(np.uint16))
        for c, x in block.chunks():
            if c in escape_offsets:
                x = x.copy()
                x[:, 0] += escape_offsets[c]
            self.columns[c].append(x + self.n_rows if is_weighted_rows(c) else x)
        self.index += [(v, p, self.n_rows + s, self.n_rows + e) for v, p, s, e in block.ranges]
        self.n_rows += n
        self.certs.append(block.cert)
        self.fid.append(block.fid)
        self.chan.append(block.chan)
        self.seeds.append(block.seed)
        self.reads.append(block.read)
        self.prov.append(block.prov)
        self.done.append(name)
        self.origins.append(origin)
        if block.ordinary_counter_runs is not None:
            self.counter_channels.append(dict(ordinary_counter_runs=block.ordinary_counter_runs))

    # ---- checkpoint and resume
    def checkpoint(self):
        for c in self.columns.values():
            if c.cur is not None:
                c.cur.flush()
        st = dict(done=self.done, n_rows=self.n_rows, n_blocks=self.n_blocks, columns={k: c.state() for k, c in self.columns.items()},
                  column_defs={k: [c.dtype.name, list(c.row_shape)] for k, c in self.columns.items()},
                  index=self.index, seeds=self.seeds, prov=self.prov, fid=self.fid, chan=self.chan, reads=self.reads, meta0=self.meta0, ident0=self.ident0,
                  uploaded=list(self.up.done), band_groups=list(self.band_groups), path_groups=list(self.path_groups),
                  repaired=self.repaired, counter_channels=self.counter_channels)
        if any(o is not None for o in self.origins):
            st["origins"] = self.origins
        np.savez(os.path.join(self.out, "state.npz"), **{k: (np.asarray(v) if v is not None else np.zeros(0)) for k, v in self.acc.items()},
                 **{f"scale__{k}__{i}": a for k, arrs in self.scales.items() for i, a in enumerate(arrs)},
                 **{f"cert__{i}__ijk": c[0] for i, c in enumerate(self.certs)}, **{f"cert__{i}__cert": c[1] for i, c in enumerate(self.certs)},
                 **{f"cert__{i}__pools": np.asarray(c[2]) for i, c in enumerate(self.certs)})
        tmp = os.path.join(self.out, "state.json.tmp")
        json.dump(st, open(tmp, "w")); os.replace(tmp, os.path.join(self.out, "state.json"))

    def resume(self):
        from dmipy_replay.phantom.grid import Grid
        st = json.load(open(os.path.join(self.out, "state.json"))); z = np.load(os.path.join(self.out, "state.npz"))
        self.done, self.n_rows, self.n_blocks = st["done"], st["n_rows"], st["n_blocks"]
        self.index = [tuple(r) for r in st["index"]]; self.seeds, self.prov, self.fid, self.chan, self.reads = st["seeds"], st["prov"], st["fid"], st["chan"], st["reads"]
        self.meta0, self.ident0 = st["meta0"], st["ident0"]; self.grid = Grid.from_meta(self.ident0["grid"])
        self.counter_channels = st.get("counter_channels", [])
        self.origins = st.get("origins", [None] * len(self.done))
        if self.recipe_grid is None:                          # a pass appended to a layout is certified on the layout's grid
            self.recipe_grid = self.grid
        self.band_groups, self.path_groups = tuple(st["band_groups"]), tuple(st["path_groups"]); self.repaired = st.get("repaired")
        on_hub = set(st["uploaded"]) | self.up.hub_files()
        for k, (dt, shape) in st["column_defs"].items():
            cap = float("inf") if escape_code_name(k) is not None else self.cap
            c = Column(k, dt, shape, self.out, cap, lambda p, rec: self.up.put(p, rec["file"])); c.restore(st["columns"][k], on_hub); self.columns[k] = c
            for rec in c.parts:
                if rec["file"] not in on_hub and os.path.exists(os.path.join(self.out, rec["file"])):
                    self.up.put(os.path.join(self.out, rec["file"]), rec["file"])
        for origin in self.origins:
            if origin is not None:
                files = {p["file"] for c in origin["field_columns"].values() for p in c["parts"]}
                for rel in files - on_hub:
                    self.up.put(os.path.join(self.out, rel), rel)
        self.up.done = list(on_hub)
        for k in self.acc:
            a = z[k]; self.acc[k] = (int(a) if k.endswith("_n") else (None if a.size == 0 else a))
        for f in z.files:
            if f.startswith("scale__"):
                _, k, i = f.split("__"); self.scales.setdefault(k, {})[int(i)] = z[f]
        self.scales = {k: [v[i] for i in sorted(v)] for k, v in self.scales.items()}
        n_c = len({f.split("__")[1] for f in z.files if f.startswith("cert__")})
        self.certs = [(z[f"cert__{i}__ijk"], z[f"cert__{i}__cert"], [int(p) for p in z[f"cert__{i}__pools"]]) for i in range(n_c)]
        log.info("resumed after %d shards, %d rows", len(self.done), self.n_rows)

    # ---- the end
    def finish(self, id):
        from safetensors.numpy import save_file
        from .bank import bound_cell_floor, charge_field_read, is_cell_grid, per_voxel_summary
        if self.origins and self.origins[0] is not None:
            _validate_dither_runs(self.origins)
        for c in self.columns.values():
            c.close_part()
        tables = {k: np.concatenate(v) for k, v in self.scales.items()}
        pools = sorted(set().union(*[set(p) for _, _, p in self.certs]))

        def aligned(c_, own):
            out = np.full((c_.shape[0], len(pools), 3), np.nan); out[:, :, 0] = 0.0
            for j_, p_ in enumerate(own):
                out[:, pools.index(p_)] = c_[:, j_]
            return out
        ijk = np.concatenate([c[0] for c in self.certs]); cert = np.concatenate([aligned(c[1], c[2]) for c in self.certs])
        keys_all = np.ravel_multi_index(tuple(ijk.T), tuple(self.grid.shape))
        from .bank import held_voxels
        held = held_voxels(cert)
        rep = self.repaired
        if rep:                                                # a repaired voxel's row is the repair's
            first = sum(len(c_[0]) for c_ in self.certs[:rep["first_shard"]])
            held &= ~((np.arange(len(ijk)) < first) & np.isin(keys_all, np.asarray(rep["voxels"])))
        key = keys_all[held]
        uk, cnt = np.unique(key, return_counts=True)
        if (cnt > 1).any():
            raise ValueError(f"two shards certify voxel {np.unravel_index(uk[cnt > 1][0], self.grid.shape)}")
        order, strays = {}, 0
        for r_, (i_, c_, h_) in enumerate(zip(map(tuple, ijk), cert, held)):
            if i_ not in order or h_:
                if i_ in order and cert[order[i_]][:, 0].sum() > 0:
                    strays += 1
                order[i_] = r_
            elif c_[:, 0].sum() > 0:
                strays += 1
        self.strays = strays
        rows = np.array(sorted(order.values()))
        tables["voxel_ijk"] = ijk[rows].astype(np.int32); c = cert[rows].copy()
        if rep:                                                # a pool the repair did not walk keeps the earlier row's entry;
            first = sum(len(c_[0]) for c_ in self.certs[:rep["first_shard"]])      # a pool it walked counts the union
            keys_kept = keys_all[rows]; old_of = {}
            for r_ in np.flatnonzero((np.arange(len(ijk)) < first) & (cert[:, :, 0].sum(1) > 0) & np.isin(keys_all, np.asarray(rep["voxels"]))):
                old_of[int(keys_all[r_])] = r_
            for j_, kk in enumerate(keys_kept):
                if int(kk) in old_of and rows[j_] >= first:
                    old = cert[old_of[int(kk)]]; empty = c[j_][:, 0] == 0
                    c[j_][empty] = old[empty]; c[j_][~empty, 0] += old[~empty, 0]
        tables["voxel_certificate"] = c.astype(np.float32)
        fid = dict(self.fid[0])
        for k, agg in (("err_max", max), ("floor_max", max), ("noise_floor", max), ("err_surface", max), ("floor_surface", max)):
            vals = [f.get(k) for f in self.fid]
            if all(v is not None for v in vals):
                fid[k] = float(agg(vals))
        if all("within_2x_floor" in f for f in self.fid):
            fid["within_2x_floor"] = bool(all(f["within_2x_floor"] for f in self.fid))
        _certify_contact(fid, self.fid, where=f"the consolidation of {len(self.fid)} shards")
        fid.pop("per_family", None)
        fid["per_voxel"] = per_voxel_summary(self.ident0["grid"], pools, c, shards=len(self.done), recertified=bool(rep))
        if is_cell_grid(self.ident0["grid"], self.meta0["substrate"]["domain"]):
            bound_cell_floor(fid["per_voxel"], fid["floor_max"])
        comp_meta = json.loads(json.dumps(self.meta0["compression"]))
        for c_, m in (comp_meta.get("channels") or {}).items():
            if isinstance(m, dict):
                for k in ("trace_residual",):
                    vals = [ch.get(c_, {}).get(k) for ch in self.chan]
                    if all(v is not None for v in vals):
                        m[k] = float(max(vals))
        if self.origins and self.origins[0] is not None:
            comp_meta["precision_tiers"] = dict(walkers_shuffled=False)
        elif comp_meta.get("walker_preserving"):
            from .bank import _precision_tiers
            shapes = {k: np.broadcast_to(np.zeros((), c_.dtype), (c_.row, *c_.row_shape)) for k, c_ in self.columns.items()}
            shapes.update(tables)
            comp_meta["precision_tiers"] = _precision_tiers(shapes, self.n_rows, fid.get("floor_max"), False)
        meta = dict(self.meta0)
        meta.update(id=id, compression=comp_meta, fidelity=fid, walk_params=dict(self.meta0["walk_params"], n_walkers=self.n_rows, seed=self.seeds),
                    provenance=dict(self.meta0.get("provenance") or {}, shards=self.prov))
        channel = descriptor(meta)
        if self.counter_channels:
            channel["ordinary_counter_runs"] = join_counter_runs(self.counter_channels)
        if channel is not None:
            for name, record in code_records(channel):
                index = self.columns.get(f"{name}_escape_index")
                if index is not None:
                    record["escapes"] = index.row
        axes = sparse_axes(channel)
        charge_field_read(meta, self.reads)                    # the blocks' rounds read the field at their own intervals: the layout states the coarsest
        meta["columnar"] = {"band_groups": list(self.band_groups), "path_groups": list(self.path_groups), "sorted_by": ["block", "voxel", "pool"],
                            "band_variance": (self.acc["band_sq"] / self.acc["band_n"]).T.tolist(),
                            "band_variance_max": (None if self.acc["band_max"] is None else self.acc["band_max"].T.tolist()),
                            "path_mode_variance": (None if self.acc["path_sq"] is None else (self.acc["path_sq"] / self.acc["path_n"]).tolist()),
                            "stray_certificate_rows": self.strays,
                            "repair": (None if not rep else dict(voxels=len(rep["voxels"]), shards=len(self.done) - rep["first_shard"]))}
        columns = {k: c_.manifest(c_.row) for k, c_ in self.columns.items() if k not in axes}
        for name, column in self.columns.items():
            if escape_code_name(name) is None:
                continue
            if column.row:
                columns[name]["per_row"] = False
                columns[name]["parts"] = [dict(part, rows=None) for part in column.parts]
            else:
                tables[name] = np.empty((0, *column.row_shape), column.dtype)
        for k, v in tables.items():
            rel = f"columns/{k}.safetensors"; f = os.path.join(self.out, rel)
            os.makedirs(os.path.dirname(f), exist_ok=True)
            save_file({k: v}, f)
            with open(f, "rb") as fh:
                hn = struct.unpack("<Q", fh.read(8))[0]
            columns[k] = {"dtype": v.dtype.name, "shape": list(v.shape), "per_row": False,
                          "parts": [{"file": rel, "rows": None, "data_offset": 8 + hn, "nbytes": int(v.nbytes)}]}
            self.up.put(f, rel)
        if self.origins and self.origins[0] is not None:
            _state_origins(meta, self.origins)
            pieces = []
            for place in range(len(self.origins)):
                with np.load(os.path.join(self.scratch, f"origin-{place:05d}.npz")) as z:
                    pieces.append(z["runs"])
            _save_table(self.out, ORIGIN_RUNS, np.concatenate(pieces), columns)
            rel = columns[ORIGIN_RUNS]["parts"][0]["file"]
            self.up.put(os.path.join(self.out, rel), rel)
        state_escape_requirement(meta, columns, shape_of=lambda column: column["shape"])
        index = {"grid": self.ident0["grid"], "n_rows": int(self.n_rows), "band_groups": list(self.band_groups), "path_groups": list(self.path_groups),
                 "rows": [{"ijk": [int(x) for x in np.unravel_index(v, self.grid.shape)], "pool": p, "start": s, "end": e} for v, p, s, e in self.index]}
        from dmipy_replay.replay.replay import declared_susceptibility_field
        declared_susceptibility_field(meta, has_field=bool(self.path_groups))   # the layout holds the equivalence
        manifest = {"meta": meta, "columns": columns}
        if axes:
            manifest["sparse_columns"] = {k: c_.manifest(c_.row) for k, c_ in self.columns.items() if k in axes}
        json.dump(index, open(os.path.join(self.out, "index.json"), "w"))
        json.dump(manifest, open(os.path.join(self.out, "manifest.json"), "w"))
        self.up.put(os.path.join(self.out, "index.json"), "index.json"); self.up.put(os.path.join(self.out, "manifest.json"), "manifest.json")
        self.up.finish()
        if self.up.failed:
            raise IOError(f"upload of {self.up.failed} failed; resume")
        log.info("done: %d rows, %d index rows, %d columns, %d parts", self.n_rows, len(self.index), len(columns), sum(len(c_["parts"]) for c_ in columns.values()))
        return manifest, index


def _shard_names(b, shards, pass_):
    """The shard files of block ``b``, in the order they are merged: its pass file when the pass wrote one, else the
    whole block's single file; else the pass's shards -- the round shards (``block-NNNN.pK.<pool>.r<r>.rpk``, sorted
    by (pool, round)) and the dealt shards -- else the same of the whole block. A dealt shard is the ``.rpk`` files
    named in the ``files`` of each ``block-NNNN[.pK].s<idx>.walk.json`` summary present, sorted by (idx, pool, round)
    (``block-NNNN[.pK].s<idx>.<pool>.r<r>.rpk``); a shard without a summary (a walk that failed) contributes
    nothing. Empty when the block has none."""
    import re
    for P in ({"pass": pass_}, {}):
        one = shard_name(b, P) + ".rpk"
        if one in shards:
            return [one]
        stem = re.escape(shard_name(b, P))
        rounds = re.compile(stem + r"\.(?P<pool>[^.]+)\.r(?P<r>\d+)\.rpk")
        summary = re.compile(stem + r"\.s(?P<idx>\d+)\.walk\.json")
        member = re.compile(stem + r"\.s(?P<idx>\d+)\.(?P<pool>[^.]+)\.r(?P<r>\d+)\.rpk")
        by_round = [((m["pool"], int(m["r"])), n) for n in shards.names if (m := rounds.fullmatch(n))]
        by_deal = []
        for sname in shards.summaries:
            if not summary.fullmatch(sname):
                continue
            for f in shards.read_json(sname)["files"]:
                n = os.path.basename(f)
                if n.endswith(".rpk") and (m := member.fullmatch(n)):
                    by_deal.append(((int(m["idx"]), m["pool"], int(m["r"])), n))
        found = [n for _, n in sorted(by_round)] + [n for _, n in sorted(set(by_deal))]
        if found:
            return found
    return []


def _block_name(b, names, pass_):
    """The name a block's rows are recorded under: its single shard's, else the block's own (the pass file's when
    the round shards are the pass's)."""
    if len(names) == 1:
        return names[0]
    return shard_name(b, {"pass": pass_} if f".p{pass_}." in names[0] else {}) + ".rpk"


def _fetch_block(b, names, sh, scratch, pass_, *, read_container=None):
    """``(pack, paths)`` of block ``b``: its one shard, or its shards merged into the block's pack (held in memory;
    the fetched files are the caller's to delete)."""
    paths = [sh.fetch(n, scratch) for n in names]
    if len(paths) == 1:
        return _read_shard(paths[0], read_container=read_container), paths
    from .bank import merge_packs
    packs = [_read_shard(path, read_container=read_container) for path in paths]
    return merge_packs(packs, id=_block_name(b, names, pass_), overlap="recertify"), paths


def consolidate(shards, out_dir, *, blocks, id, pass_=1, repo=None, upload=None, cap_bytes=1e9, resume=False, grid=None,
                read_container=None):
    """The shards of ``blocks`` (their indices; ``block-NNNN.p<pass>.rpk`` where it exists, else the whole block,
    else the block's round shards merged into the block's pack) from ``shards`` (a directory, or a prefix of
    ``repo``) into the layout under ``out_dir``, published under ``upload`` on ``repo`` when given. ``grid`` is the
    recipe's voxel grid (:func:`manifest_grid`): the per-voxel certificate of every shard that
    carries none is measured on it. ``read_container`` (keyword only, no default reader) restores a format-0.8
    shard's metadata columns on the origin codecs' route: a callable ``path -> (arrays, meta)``, which a caller passes
    as dmipy-replay's ``dmipy_replay.replay.header_columns.read_pack_container``. Without it such a shard is refused
    by name (``rpk_meta_reader_absent:``); an earlier format never calls it. Returns ``(manifest, index)``."""
    sh = Shards(shards, repo); up = Uploader(repo, upload)
    con = Consolidator(out_dir, cap_bytes, up, grid=grid)
    if resume:
        con.resume()
    names_of = {b: _shard_names(b, sh, pass_) for b in blocks}
    missing = [b for b in blocks if not names_of[b]]
    if missing:
        raise FileNotFoundError(f"{len(missing)} blocks have no shard (e.g. {missing[:5]})")
    t0 = time.time()
    for i, b in enumerate(blocks):
        names = names_of[b]; name = _block_name(b, names, pass_)
        if name in con.done:
            continue
        t1 = time.time(); pk, paths = _fetch_block(b, names, sh, con.scratch, pass_, read_container=read_container)
        con.add(name, pk); del pk
        if sh.remote:
            for path in paths:
                os.remove(path)
        con.checkpoint()
        log.info("block %4d %s: %d rows total, %.1f s (%.0f s elapsed, %d/%d shards)", b, name, con.n_rows, time.time() - t1, time.time() - t0, i + 1, len(blocks))
        if up.failed:
            raise IOError(f"upload of {up.failed} failed; resume")
    return con.finish(id)


def append(shards_dir, out_dir, *, id, pass_, repo=None, upload=None, cap_bytes=1e9, read_container=None):
    """A later pass of some blocks (``block-NNNN.p<pass>.rpk`` in ``shards_dir``, or the block's round shards
    ``block-NNNN.p<pass>.<pool>.r<r>.rpk``, merged) appended to the layout under
    ``out_dir`` (its checkpoint resumed): the union weights on both sides, the old rows patched in their weights
    part, the repaired pools' certificate rows the union's. ``read_container`` (keyword only, no default reader)
    restores a format-0.8 shard's metadata columns on the origin codecs' route: a callable ``path -> (arrays, meta)``,
    which a caller passes as dmipy-replay's ``dmipy_replay.replay.header_columns.read_pack_container``. Without it such
    a shard is refused by name (``rpk_meta_reader_absent:``); an earlier format never calls it. Returns
    ``(manifest, index)``."""
    up = Uploader(repo, upload); con = Consolidator(out_dir, cap_bytes, up); con.resume()
    n_before = len(con.done); boundary = con.n_rows
    old_ranges = {}
    for v, p, s, e in con.index:
        old_ranges.setdefault((v, p), []).append((s, e))
    sh = Shards(shards_dir)
    blocks = sorted({b for b, p in map(parse_shard, sh.names) if p == pass_})
    union = {}; repaired = set()
    for b in blocks:
        names = _shard_names(b, sh, pass_); name = _block_name(b, names, pass_)
        pk, _ = _fetch_block(b, names, sh, con.scratch, pass_, read_container=read_container); n = pk.n_walkers
        ijk, _ = con.grid.bin(pk.r0); vox = np.ravel_multi_index(ijk.T, con.grid.shape)
        pool = np.asarray(pk.arrays[POOL_KEY]).astype(np.int64) if POOL_KEY in pk.arrays else np.zeros(n, np.int64)
        w = np.asarray(pk.arrays["spin_weights"], np.float64).copy()
        for key in set(zip(vox.tolist(), pool.tolist())):
            sel = (vox == key[0]) & (pool == key[1]); n_new = int(sel.sum()); n_old = sum(e - s for s, e in old_ranges.get(key, []))
            f_new = float(w[sel].sum())
            union[key] = dict(n_old=n_old, n_new=n_new, f_new=f_new)
            if n_old:                                          # the union's weight is set once the old fraction is read (below)
                continue
            w[sel] = f_new / n_new
        pk.arrays["spin_weights"] = w.astype(np.float32)
        repaired |= {int(k) for k in np.unique(vox)}
        con._pending = getattr(con, "_pending", []) + [(name, pk)]
    # the old fractions, read from the weights parts once, then every new row's weight set to the union's
    man_old = _manifest_of(con, repo, upload)
    old_w = _read_weights(con, man_old, [(s, e) for k in union for (s, e) in old_ranges.get(k, [])], repo, upload)
    for key, u in union.items():
        if u["n_old"]:
            u["f_old"] = float(sum(old_w[(s, e)].sum() for s, e in old_ranges[key]))
    both = [(key, u) for key, u in union.items() if u["n_old"]]               # two censuses of one (voxel, pool) must agree
    from .bank import refuse_disagreeing_censuses
    refuse_disagreeing_censuses(np.repeat(np.arange(len(both)), 2), np.tile([0, 1], len(both)),
                                [f for _, u in both for f in (u["f_old"], u["f_new"])],
                                [n for _, u in both for n in (u["n_old"], u["n_new"])],
                                where=lambda c: f"voxel {both[c][0][0]}, pool {both[c][0][1]} (shard 0 the old rows, 1 the new pass)")
    for key, u in union.items():
        if u["n_old"]:
            u["f_union"] = 0.5 * (u["f_old"] + u["f_new"])       # the mean of the two censuses, as union_weights
            u["w_union"] = u["f_union"] / (u["n_old"] + u["n_new"])
    for name, pk in con._pending:
        ijk, _ = con.grid.bin(pk.r0); vox = np.ravel_multi_index(ijk.T, con.grid.shape)
        pool = np.asarray(pk.arrays[POOL_KEY]).astype(np.int64) if POOL_KEY in pk.arrays else np.zeros(pk.n_walkers, np.int64)
        w = np.asarray(pk.arrays["spin_weights"], np.float64).copy()
        for key, u in union.items():
            if u["n_old"]:
                w[(vox == key[0]) & (pool == key[1])] = u["w_union"]
        pk.arrays["spin_weights"] = w.astype(np.float32)
        con.add(name, pk); con.checkpoint()
        log.info("append %s: %d rows (%d total)", name, pk.n_walkers, con.n_rows)
    con.repaired = dict(first_shard=n_before, voxels=sorted(repaired))
    manifest, index = con.finish(id)
    # the old rows' weights, patched in the parts they sit in
    parts = manifest["columns"]["spin_weights"]["parts"]; touched = {}
    for key, u in union.items():
        if not u["n_old"]:
            continue
        for s, e in old_ranges[key]:
            for p in parts:
                ps, pe = p["rows"]; lo, hi = max(s, ps), min(e, pe)
                if lo < hi:
                    touched.setdefault(p["file"], []).append((lo - ps, hi - ps, u["w_union"]))
    for rel, edits in touched.items():
        path = _local_part(con, rel, repo, upload)
        off = next(p["data_offset"] for p in parts if p["file"] == rel)
        with open(path, "r+b") as fh:
            for lo, hi, w_union in edits:
                fh.seek(off + 4 * lo); fh.write(np.full(hi - lo, w_union, np.float32).tobytes())
        if upload:
            from huggingface_hub import HfApi
            HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"{upload}/{rel}", repo_id=repo, repo_type="dataset",
                                commit_message=f"append: the union weights of {len(edits)} old row ranges in {rel}")
        log.info("patched %d old row ranges in %s", len(edits), rel)
    return manifest, index


def _manifest_of(con, repo, upload):
    p = os.path.join(con.out, "manifest.json")
    if os.path.exists(p):
        return json.load(open(p))
    import requests
    from huggingface_hub import hf_hub_url, get_token
    tok = get_token()
    return json.loads(requests.get(hf_hub_url(repo, f"{upload}/manifest.json", repo_type="dataset"), headers={"Authorization": f"Bearer {tok}"} if tok else {}).text)


def _local_part(con, rel, repo, upload):
    p = os.path.join(con.out, rel)
    if os.path.exists(p):
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, f"{upload}/{rel}", repo_type="dataset", local_dir=os.path.join(con.out, "patch"))


def _read_weights(con, manifest, ranges, repo, upload):
    parts = manifest["columns"]["spin_weights"]["parts"]; out = {}
    for s, e in ranges:
        vals = []
        for p in parts:
            ps, pe = p["rows"]; lo, hi = max(s, ps), min(e, pe)
            if lo < hi:
                with open(_local_part(con, p["file"], repo, upload), "rb") as fh:
                    fh.seek(p["data_offset"] + 4 * (lo - ps)); vals.append(np.frombuffer(fh.read(4 * (hi - lo)), np.float32))
        out[(s, e)] = np.concatenate(vals) if vals else np.zeros(0, np.float32)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# a shard set: the shards of ONE walk, each covering any part of the domain, consolidated into one layout whose rows
# are sorted by a caller's voxel grid, then by a finer order within each voxel, then by (shard, index)
# ---------------------------------------------------------------------------------------------------------------------

SHARD_SET_FORMAT = "shard_set/1"
ROW_SOURCE = "row_source"                  #: (n, 2) uint32 per row: the shard's place in the set, the walker's index in it
EVENT_COUNT_SUFFIX = "_events_count"       #: (n,) uint32 per row: a walker's records in the events stream ``<c>_events_*``
_DERIVED = ("band_block", ROW_SOURCE)      # per-row columns the writer derives (with one ``<c>_events_count`` per stream)


def _sha(x):
    """sha256 of an array's bytes as stored, C order."""
    import hashlib
    return hashlib.sha256(memoryview(np.ascontiguousarray(x).reshape(-1)).cast("B")).hexdigest()


def _file_sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, sort_keys=True); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    tmp = f"{path}.tmp.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _sub_of(sub):
    """``sub`` as three powers of two (one int: that refinement on x and y, none on z)."""
    s = (int(sub), int(sub), 1) if np.ndim(sub) == 0 else tuple(int(x) for x in sub)
    if len(s) != 3 or any(x < 1 or x & (x - 1) for x in s):
        raise ValueError(f"sub={sub!r}: three powers of two, the refinement of a voxel per axis")
    return s


def _morton(cells, bits):
    """The Z-order key of integer cells ``(n, 3)``, axis ``a`` refined by ``2 ** bits[a]``: the bits interleaved from the
    lowest, x before y before z at each level, an axis that has run out of bits skipped."""
    key = np.zeros(len(cells), np.int64); at = 0
    for b in range(max(bits)):
        for a in range(3):
            if b < bits[a]:
                key |= ((cells[:, a].astype(np.int64) >> b) & 1) << at; at += 1
    return key


def wrapped_starts(r0, domain):
    """The starts ``r0`` wrapped into the domain's box on its periodic axes (``domain``: a spec's ``box_min``, ``box_max``
    and per-axis ``boundary``); the other axes as they are."""
    r = np.array(r0, np.float64).reshape(-1, 3)
    lo, hi = np.asarray(domain["box_min"], np.float64), np.asarray(domain["box_max"], np.float64)
    for a, kind in enumerate(domain.get("boundary") or ()):
        if kind == "periodic":
            r[:, a] = lo[a] + np.mod(r[:, a] - lo[a], hi[a] - lo[a])
    return r


def start_cells(r0, domain, grid, sub):
    """``(voxel, sub_key, clamped)`` of the starts ``r0``: ``voxel`` the flat index on ``grid`` of the start wrapped on the
    domain's periodic axes (:func:`wrapped_starts`, then :meth:`Grid.bin`), ``-1`` for a start in no voxel; ``sub_key`` the
    Z-order key (:func:`_morton`) of its cell on the ``sub`` refinement of its voxel; ``clamped`` the count of starts whose
    fine cell rounds into a neighbouring voxel and is held at the voxel's edge (the voxel is :meth:`Grid.bin`'s, always)."""
    s = np.asarray(_sub_of(sub), np.int64)
    r = wrapped_starts(r0, domain)
    ijk, inside = grid.bin(r)
    vox = np.where(inside, np.ravel_multi_index(tuple(np.where(inside[:, None], ijk, 0).T), tuple(grid.shape)), -1)
    u = (r - np.asarray(grid.corner_m, np.float64)) / np.asarray(grid.step_m, np.float64)
    fine = np.floor(u * s).astype(np.int64)
    held = np.clip(fine, ijk * s, ijk * s + s - 1)
    clamped = int(np.sum(inside & (held != fine).any(axis=1)))
    key = _morton(held - ijk * s, [int(x).bit_length() - 1 for x in s])
    return vox.astype(np.int64), np.where(inside, key, 0), clamped


class ShardSetPlan:
    """Where every walker of a shard set goes, from the shards' cells alone (``add`` per shard in the set's order, then
    ``close``). Two row orders over the same voxel ranges:

    * the STAGE order (voxel, shard, index): each shard's rows of a voxel one contiguous run, written a shard at a time;
    * the FINAL order (voxel, sub_key, shard, index): the layout's, reached from the stage order one voxel at a time.

    ``stage_row`` / ``final_row`` ``(N,)`` are the rows of source walker ``first[s] + i``; ``final_source`` the source walker
    of each final row; ``voxel_start`` ``(G + 1,)``; ``sub_start`` ``(G, S + 1)`` the rows of each sub-cell from its voxel's
    first, ``S`` the sub-cells of a voxel."""

    def __init__(self, n_voxels, n_sub):
        self.G, self.S = int(n_voxels), int(n_sub)
        self._vox, self._key, self.n = [], [], []

    def add(self, voxel, sub_key, place=None):
        voxel = np.asarray(voxel, np.int64)
        if voxel.size and (voxel.min() < 0 or voxel.max() >= self.G):
            raise ValueError(f"shard {len(self.n) if place is None else place}: {int(np.sum((voxel < 0) | (voxel >= self.G)))} "
                             "walkers start in no voxel of the grid (the starts are wrapped on the domain's periodic axes)")
        self._vox.append(voxel); self._key.append(np.asarray(sub_key, np.int64)); self.n.append(len(voxel))

    def close(self):
        vox, key = np.concatenate(self._vox), np.concatenate(self._key)
        self.N = len(vox); self.first = np.r_[0, np.cumsum(self.n)].astype(np.int64)
        stage_source = np.argsort(vox, kind="stable")                    # the source order is (shard, index): stable keeps it
        self.final_source = np.argsort(vox * self.S + key, kind="stable")
        self.stage_row = np.empty(self.N, np.int64); self.stage_row[stage_source] = np.arange(self.N)
        self.final_row = np.empty(self.N, np.int64); self.final_row[self.final_source] = np.arange(self.N)
        self.voxel_start = np.r_[0, np.cumsum(np.bincount(vox, minlength=self.G))].astype(np.int64)
        cnt = np.bincount(vox * self.S + key, minlength=self.G * self.S).reshape(self.G, self.S)
        self.sub_start = np.concatenate([np.zeros((self.G, 1), np.int64), np.cumsum(cnt, 1)], 1)
        del self._vox, self._key
        return self

    def stage_to_final(self, v):
        """``perm`` of voxel ``v``: final row ``a + j`` holds stage row ``a + perm[j]`` (``a`` the voxel's first row)."""
        a, b = int(self.voxel_start[v]), int(self.voxel_start[v + 1])
        return self.stage_row[self.final_source[a:b]] - a


def part_cuts(voxel_start, rowbytes, cap_bytes):
    """The voxel ranges ``[(v0, v1), ...]`` of a column's parts: consecutive voxels while the part stays within
    ``cap_bytes`` (a voxel larger than the cap is a part of its own), so no voxel's rows lie in two files."""
    G, cuts, v0 = len(voxel_start) - 1, [], 0
    for v in range(1, G + 1):
        if v == G or (voxel_start[v + 1] - voxel_start[v0]) * rowbytes > cap_bytes:
            cuts.append((v0, v)); v0 = v
    return cuts


def _blank_safetensors(path, name, dtype, shape):
    """A safetensors file of one tensor at its full length (its header padded to :data:`HEADER_PAD`, the data zero),
    made only when no file of that length is there."""
    nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    size = 8 + HEADER_PAD + nbytes
    if os.path.exists(path) and os.path.getsize(path) == size:
        return
    h = json.dumps({name: {"dtype": ST_DTYPE[np.dtype(dtype).name], "shape": [int(x) for x in shape], "data_offsets": [0, nbytes]}}).encode()
    if len(h) > HEADER_PAD:
        raise ValueError(f"column {name!r}: its header is {len(h)} bytes, beyond the {HEADER_PAD} a part reserves")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", HEADER_PAD) + h + b" " * (HEADER_PAD - len(h))); fh.truncate(size)


def _pwrite_all(fd, buf, off):
    b = memoryview(buf).cast("B"); done = 0
    while done < len(b):
        done += os.pwrite(fd, b[done:], off + done)


def _pread_all(fd, nbytes, off, what):
    buf = bytearray(nbytes); mv = memoryview(buf); done = 0
    while done < nbytes:
        k = os.preadv(fd, [mv[done:]], off + done)
        if k == 0:
            raise IOError(f"{what}: short read at byte {off + done}")
        done += k
    return buf


class PartedColumn:
    """A per-row column in parts cut at voxel edges (:func:`part_cuts`), each a safetensors file of the rows it holds,
    created at its full length and read and written by row position. ``pwrite(row, rows)`` / ``pread(row, n)`` of rows
    within one voxel stay within one part; a write is idempotent, so a pass started again writes the same bytes."""

    def __init__(self, out, name, dtype, row_shape, voxel_start, cap_bytes, create=False):
        self.out, self.name, self.dtype, self.row_shape = out, name, np.dtype(dtype), tuple(int(x) for x in row_shape)
        self.rowbytes = int(np.prod(self.row_shape, dtype=np.int64)) * self.dtype.itemsize
        self.parts, self._fd = [], {}
        for i, (v0, v1) in enumerate(part_cuts(voxel_start, self.rowbytes, cap_bytes)):
            r0, r1 = int(voxel_start[v0]), int(voxel_start[v1])
            self.parts.append({"file": f"columns/{name}.p{i:03d}.safetensors", "rows": [r0, r1], "data_offset": 8 + HEADER_PAD,
                               "nbytes": (r1 - r0) * self.rowbytes})
        self.starts = np.array([p["rows"][0] for p in self.parts], np.int64)
        if create:
            for p in self.parts:
                _blank_safetensors(os.path.join(out, p["file"]), name, self.dtype, (p["rows"][1] - p["rows"][0], *self.row_shape))

    def _at(self, row, n):
        i = int(np.searchsorted(self.starts, row, side="right")) - 1
        lo, hi = self.parts[i]["rows"]
        if not (lo <= row and row + n <= hi):
            raise ValueError(f"column {self.name}: rows [{row}, {row + n}) cross the part of rows [{lo}, {hi})")
        if i not in self._fd:
            self._fd[i] = os.open(os.path.join(self.out, self.parts[i]["file"]), os.O_RDWR)
        return self._fd[i], 8 + HEADER_PAD + (int(row) - lo) * self.rowbytes

    def pwrite(self, row, rows):
        rows = np.ascontiguousarray(rows, self.dtype)
        if rows.shape[1:] != self.row_shape:
            raise ValueError(f"column {self.name}: rows of shape {rows.shape[1:]}, the column's {self.row_shape}")
        fd, off = self._at(int(row), len(rows))
        _pwrite_all(fd, rows, off)

    def pread(self, row, n):
        fd, off = self._at(int(row), int(n))
        return np.frombuffer(_pread_all(fd, int(n) * self.rowbytes, off, self.name), self.dtype).reshape((int(n),) + self.row_shape)

    def read_all(self):
        return np.concatenate([self.pread(p["rows"][0], p["rows"][1] - p["rows"][0]) for p in self.parts]) if self.parts else \
            np.zeros((0, *self.row_shape), self.dtype)

    def fsync(self):
        for fd in self._fd.values():
            os.fsync(fd)

    def close(self):
        for fd in self._fd.values():
            os.close(fd)
        self._fd = {}

    def manifest(self, n_rows):
        return {"dtype": self.dtype.name, "shape": [int(n_rows), *self.row_shape], "per_row": True, "parts": self.parts}


class FlatColumn:
    """A column that is not per-row (an events stream's records, in the final row order) as one safetensors file of ``n``
    items, created at its full length and written by item position."""

    def __init__(self, out, name, dtype, n, row_shape=(), create=False):
        self.out, self.name, self.dtype, self.n, self.row_shape = out, name, np.dtype(dtype), int(n), tuple(row_shape)
        self.rowbytes = int(np.prod(self.row_shape, dtype=np.int64)) * self.dtype.itemsize
        self.rel = f"columns/{name}.safetensors"; self.path = os.path.join(out, self.rel); self._fd = None
        self.nbytes = self.n * self.rowbytes
        if create:
            _blank_safetensors(self.path, name, self.dtype, (self.n, *self.row_shape))

    def _open(self):
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDWR)
        return self._fd

    def pwrite(self, at, items):
        _pwrite_all(self._open(), np.ascontiguousarray(items, self.dtype), 8 + HEADER_PAD + int(at) * self.rowbytes)

    def read_all(self):
        return np.frombuffer(_pread_all(self._open(), self.nbytes, 8 + HEADER_PAD, self.name), self.dtype).reshape((self.n, *self.row_shape))

    def fsync(self):
        if self._fd is not None:
            os.fsync(self._fd)

    def close(self):
        if self._fd is not None:
            os.close(self._fd); self._fd = None

    def manifest(self, **extra):
        return {"dtype": self.dtype.name, "shape": [self.n, *self.row_shape], "per_row": False, **extra,
                "parts": [{"file": self.rel, "rows": None, "data_offset": 8 + HEADER_PAD, "nbytes": self.nbytes}]}


def _is_scale_table(k):
    return k.endswith("_band_scale") or k.split("/")[-1] == "susc_path_scale"


def _scale_slab(k, v):
    """A shard's scale table with its block axis (a single-depth field scale ``(n_c3, M)`` gains one)."""
    v = np.asarray(v)
    return v[None] if (k.split("/")[-1] == "susc_path_scale" and v.ndim == 2) else v


def _events_streams(names):
    """``{stream: [record tensors]}`` of the events streams ``<c>_events_offsets`` among ``names``."""
    out = {}
    for k in names:
        if k.endswith("_events_offsets"):
            c = k[: -len("_events_offsets")]
            out[c] = sorted(j for j in names if j.startswith(c + "_events_") and j != k)
    return out


def _channel_kinds(name, tensors, n, moved, *, axes=None):
    """Every tensor of a shard (``{name: (dtype, shape)}``, ``n`` walkers) as what the layout does with it: ``row`` (a
    per-row column), ``scale`` (a scale table, one slab per shard), ``events`` (an events stream: offsets and records),
    ``certificate`` (a shard's measured voxel table), or ``left`` (outside ``moved``). Other tensors are refused by name."""
    import fnmatch
    names = sorted(tensors)
    axes = {} if axes is None else axes
    take = (lambda k: True) if moved is None else (lambda k: any(fnmatch.fnmatchcase(k, p) for p in moved))
    take_weighted = any(take(k) for k in names if is_weighted_tensor(k))
    streams = {c: recs for c, recs in _events_streams(names).items() if take(c + "_events_offsets")}
    in_stream = {f"{c}_events_offsets" for c in streams} | {r for recs in streams.values() for r in recs}
    kinds = {}
    for k in names:
        dt, shape = tensors[k]
        code = escape_code_name(k)
        if code is not None:
            kinds[k] = "escape" if take_weighted else "left"
        elif k in axes:
            kinds[k] = "sparse" if take_weighted else "left"
        elif not take(k) and k not in in_stream and not (is_weighted_tensor(k) and take_weighted):
            kinds[k] = "left"
        elif k in in_stream:
            kinds[k] = "events"
        elif _is_scale_table(k):
            kinds[k] = "scale"
        elif "voxel_certificate" in tensors and k in ("voxel_ijk", "voxel_certificate"):
            kinds[k] = "certificate"
        elif list(shape[:1]) == [n]:
            kinds[k] = "row"
        else:
            raise ValueError(f"shard {name}: tensor {k!r} {list(shape)} is neither walker-leading, a scale table nor an events "
                             f"stream; name the channels to move (channels=) to leave it out")
    for c, recs in streams.items():
        if list(tensors[f"{c}_events_offsets"][1]) != [n + 1]:
            raise ValueError(f"shard {name}: {c}_events_offsets is {tensors[f'{c}_events_offsets'][1]}, not ({n + 1},)")
    return kinds, streams


class _State:
    """The shard set's state directory: one record per shard of each pass and per voxel of the reorder, each written whole
    (atomically) after the work it records, so a pass started again skips what is recorded and redoes what is not."""

    def __init__(self, root):
        self.root = root
        for d in ("pass1", "pass2", "pass3"):
            os.makedirs(os.path.join(root, d), exist_ok=True)

    def path(self, *parts):
        return os.path.join(self.root, *parts)


def _pass1(state, place, path, grid, sub, moved, *, read_container):
    """Shard ``place`` (file ``path``) read for the plan: its file's sha256, its identity, its tensors' kinds, dtypes and
    shapes, the cell of every start, the events counts of every stream."""
    from .bank import walk_backend

    rec_json = state.path("pass1", f"s{place:05d}.json")
    if os.path.exists(rec_json):
        rec = json.load(open(rec_json))
        ident = json.loads(rec["identity"])
        if "walk_backend" not in ident:
            ident["walk_backend"] = walk_backend(_read_shard(path, read_container=read_container).meta)
            rec["identity"] = _canonical(ident)
        return rec
    sha = _file_sha(path)
    pk = _read_shard(path, read_container=read_container)
    origin = _origin_of(pk.meta)
    n = int(pk.meta["walk_params"]["n_walkers"])
    tensors = {k: (str(np.asarray(v).dtype), list(np.shape(v))) for k, v in _source_tensors(pk).items()}
    kinds, streams = _channel_kinds(os.path.basename(path), tensors, n, moved, axes=sparse_axes(descriptor(pk.meta)))
    if origin is not None:
        _check_origin(origin, path)
        for k in kinds:
            if _field_tensor(k):
                if kinds[k] == "left":
                    raise ValueError(f"{path}: channels= omits {k!r}, a tensor of the origin's field codec")
                kinds[k] = "origin_field"
            if origin["position_dither"] is not None and k.rsplit("/", 1)[-1].startswith("pos_") and kinds[k] == "left":
                raise ValueError(f"{path}: channels= omits {k!r}, a tensor of the origin's dithered positions")
    vox, key, clamped = start_cells(pk.r0, pk.meta["substrate"]["domain"], grid, sub)
    ident = {k: v for k, v in shard_identity(pk).items() if k not in ("grid", "names")}
    counts = {c: np.diff(np.asarray(pk.arrays[f"{c}_events_offsets"], np.int64)).astype(np.int64) for c in streams}
    seed = pk.meta["walk_params"].get("seed")
    rec = dict(place=place, file=os.path.basename(path), sha256=sha, bytes=os.path.getsize(path), n_walkers=n, id=pk.meta.get("id"),
               seed=seed, identity=_canonical(ident), kinds=kinds, streams=streams,
               tensors={k: [dt, shape[1:] if kinds[k] == "row" else shape] for k, (dt, shape) in tensors.items()},
               clamped=clamped, fidelity={k: (pk.meta.get("fidelity") or {}).get(k) for k in ("err_max", "floor_max")},
               contact=_contact_record(pk.meta.get("fidelity") or {}))
    if (channel := descriptor(pk.meta)) is not None:
        rec["weighted_field"] = channel
    if "certificate" in kinds.values():
        rec["voxel_fidelity"] = pk.fidelity["per_voxel"]
    if origin is not None:
        rec["origin"] = origin
    _atomic_npz(state.path("pass1", f"s{place:05d}.npz"), voxel=vox, key=key, **{f"events/{c}": v for c, v in counts.items()})
    _atomic_json(rec_json, rec)
    del pk
    return rec


def _layout_of(recs, grid, sub, state):
    """The plan and the column table of the set from pass 1's records: refused unless every shard is the first's walk
    (identity), holds the first's tensors with the first's kinds, dtypes and row shapes, and starts in a voxel."""
    from .bank import refuse_mixed_walk_backend

    def layout_kinds(record):
        kinds = record["kinds"]
        voxel_tables = {"voxel_ijk", "voxel_certificate"} if "voxel_certificate" in kinds else set()
        return {k: kind for k, kind in kinds.items() if k not in voxel_tables and kind not in ("origin_field", "escape")}

    r0 = recs[0]
    first_kinds = layout_kinds(r0)
    for r in recs[1:]:
        if r["identity"] != r0["identity"]:
            a, b = json.loads(r0["identity"]), json.loads(r["identity"])
            refuse_mixed_walk_backend(a["walk_backend"], b["walk_backend"], first=r0["file"], shard=r["file"])
            where = ", ".join(k for k in a if _canonical(a.get(k)) != _canonical(b.get(k))) or "identity"
            raise ValueError(f"shard {r['place']} ({r['file']}) differs from shard 0 in {where}: the shards of one set are one walk's")
        kinds = layout_kinds(r)
        if kinds != first_kinds:
            diff = sorted(set(kinds.items()) ^ set(first_kinds.items()))
            raise ValueError(f"shard {r['place']} ({r['file']}) holds other tensors than shard 0: {diff[:4]}")
        for k, kind in first_kinds.items():
            if kind == "sparse" and (r["tensors"][k][0], r["tensors"][k][1][1:]) != (r0["tensors"][k][0], r0["tensors"][k][1][1:]):
                raise ValueError(f"shard {r['place']}: sparse tensor {k!r} has a different dtype or row shape")
            if kind in ("row", "scale") and r["tensors"][k] != r0["tensors"][k]:
                raise ValueError(f"shard {r['place']} ({r['file']}): tensor {k!r} is {r['tensors'][k]}, shard 0's {r0['tensors'][k]}")
            if kind == "events" and r["tensors"][k][0] != r0["tensors"][k][0]:
                raise ValueError(f"shard {r['place']} ({r['file']}): tensor {k!r} is {r['tensors'][k][0]}, shard 0's {r0['tensors'][k][0]}")
    s = _sub_of(sub)
    plan = ShardSetPlan(int(np.prod(grid.shape)), int(np.prod(s)))
    counts = {c: [] for c in r0["streams"]}
    for r in recs:
        with np.load(state.path("pass1", f"s{r['place']:05d}.npz")) as z:
            plan.add(z["voxel"], z["key"], place=r["place"])
            for c in counts:
                counts[c].append(z[f"events/{c}"])
    plan.close()
    events = {}
    for c, parts in counts.items():
        cnt = np.concatenate(parts).astype(np.int64)
        events[c] = dict(counts=cnt, final_off=np.r_[0, np.cumsum(cnt[plan.final_source])].astype(np.int64))
    spec = {"band_block": ("uint16", []), ROW_SOURCE: ("uint32", [2])}
    spec.update({c + EVENT_COUNT_SUFFIX: ("uint32", []) for c in r0["streams"]})
    for k, kind in sorted(r0["kinds"].items()):
        if kind == "row":
            if k in spec or (r0.get("origin") is not None and k == ORIGIN_RUNS):
                raise ValueError(f"shard 0: tensor {k!r} has the name of a column the layout derives")
            spec[k] = tuple(r0["tensors"][k])
    flat = {r: (r0["tensors"][r][0], r0["tensors"][r][1][1:]) for recs_ in r0["streams"].values() for r in recs_}
    return plan, events, spec, flat


def _open_columns(out_dir, voxel_start, n_events, spec, flat, cap_bytes, create=False):
    """The layout's columns: the per-row ``spec`` in parts on ``voxel_start``, the events records ``flat`` of stream ``c``
    as ``n_events[c]`` items each."""
    cols = {k: PartedColumn(out_dir, k, dt, shape, voxel_start, cap_bytes, create=create) for k, (dt, shape) in spec.items()}
    streams = {}
    for c, recs in _stream_of(flat).items():
        for r in recs:
            streams[r] = FlatColumn(out_dir, r, flat[r][0], int(n_events[c]), flat[r][1], create=create)
    return cols, streams


def _stream_of(flat):
    out = {}
    for r in sorted(flat):
        out.setdefault(r.rsplit("_events_", 1)[0], []).append(r)
    return out


def _shard_job(plan, events, s):
    """What pass 2 needs of the plan for shard ``s`` alone (so a worker holds its shard's rows, not the set's): the STAGE
    row of each of its walkers, and per events stream their counts and the FINAL place of each walker's first record."""
    src = np.arange(plan.first[s], plan.first[s + 1])
    return dict(rows=plan.stage_row[src],
                events={c: (e["counts"][src], e["final_off"][plan.final_row[src]]) for c, e in events.items()})


def _pass2(state, rec, path, job, cols, streams, scale_names, out_dir, *, read_container):
    """Shard ``rec['place']``'s tensors written into the layout at their STAGE rows (its events at their FINAL place),
    bytes as stored (``job``: :func:`_shard_job`); refused when the file is not the one pass 1 read. Records the sha256 of
    every kept tensor, the shard's scale slabs and its band and mode sums. Shards write disjoint bytes, so any number of
    shards may run this at once (``jobs=``)."""
    s = rec["place"]
    done = state.path("pass2", f"s{s:05d}.json")
    if os.path.exists(done):
        return json.load(open(done))
    got = _file_sha(path)
    if got != rec["sha256"]:
        raise ValueError(f"shard {s} ({rec['file']}): its sha256 {got[:16]}... is not the {rec['sha256'][:16]}... pass 1 read; "
                         "the set's shards changed while it was being written")
    # the shard's metadata columns as its file stores them (none for a shard of an earlier format): its manifest row lists
    # them beside the consolidated tensors (RPK.md 12.1), read raw here, never through the reader's restored header
    metadata_columns = _stored_metadata_columns(path)
    pk = _read_shard(path, read_container=read_container)
    arrays = _source_tensors(pk)
    rows = job["rows"]; n = len(rows)
    order = np.argsort(rows, kind="stable"); rows_o = rows[order]
    cut = np.flatnonzero(np.r_[True, np.diff(rows_o) != 1, True])            # the runs of consecutive rows: one per voxel
    digests = {}

    def put(name, arr):
        data = np.ascontiguousarray(np.asarray(arr)[order])
        for a, b in zip(cut[:-1], cut[1:]):
            cols[name].pwrite(int(rows_o[a]), data[a:b])

    put("band_block", np.full(n, s, np.uint16))
    put(ROW_SOURCE, np.stack([np.full(n, s, np.uint32), np.arange(n, dtype=np.uint32)], 1))
    for c, recs in rec["streams"].items():
        off = np.asarray(arrays[f"{c}_events_offsets"], np.int64); cnt = np.diff(off)
        want_cnt, first_at = job["events"][c]
        if not np.array_equal(cnt, want_cnt):
            raise ValueError(f"shard {s} ({rec['file']}): the counts of {c}_events_offsets are not pass 1's")
        put(c + EVENT_COUNT_SUFFIX, cnt.astype(np.uint32))
        digests[f"{c}_events_offsets"] = _sha(arrays[f"{c}_events_offsets"])
        dest = np.repeat(first_at - off[:-1], cnt) + np.arange(int(off[-1]))
        runs = np.flatnonzero(np.r_[True, np.diff(dest) != 1, True])
        for r in recs:
            a_ = np.asarray(arrays[r]); digests[r] = _sha(a_)
            for a, b in zip(runs[:-1], runs[1:]):
                streams[r].pwrite(int(dest[a]), a_[a:b])
    slabs = {}
    for k in scale_names:
        slab = _scale_slab(k, arrays[k])
        if slab.shape[0] != 1:
            raise ValueError(f"shard {s} ({rec['file']}): {k} holds {slab.shape[0]} blocks; a shard of a set holds one")
        slabs[k] = slab; digests[k] = _sha(arrays[k])
    for k, kind in rec["kinds"].items():
        if kind == "certificate":
            slabs[k] = np.asarray(arrays[k]); digests[k] = _sha(arrays[k])
        if kind == "row":
            put(k, arrays[k]); digests[k] = _sha(arrays[k])
    weighted = shard_weighted_tables(pk.meta, arrays, rec["kinds"])
    digests.update({k: _sha(v) for k, v in weighted.items()})
    sums = _variance_sums({k: v for k, v in arrays.items() if rec["kinds"][k] != "left"}, pk.meta)
    _atomic_npz(state.path("pass2", f"s{s:05d}.npz"), **{"slab/" + k: v for k, v in slabs.items()},
                **{k: v for k, v in sums.items() if v is not None},
                **{rec["kinds"][k] + "/" + k: v for k, v in weighted.items()})
    for c in list(cols.values()) + list(streams.values()):
        c.fsync()
    out = dict(place=s, tensors=digests, metadata_columns=metadata_columns)
    if rec.get("origin") is not None:
        field = {k: arrays[k] for k, kind in rec["kinds"].items() if kind == "origin_field"}
        digests.update({k: _sha(v) for k, v in field.items()})
        out["field_columns"] = _write_origin_field(out_dir, s, field)
    _atomic_json(done, out)
    return out


# pass 2 in worker processes: each opens the columns once (spawned, never forked: the parent may hold JAX's threads)
_WORKER = {}


def _pass2_init(state_root, out_dir, voxel_start, n_events, spec, flat, cap_bytes, scale_names):
    cols, streams = _open_columns(out_dir, voxel_start, n_events, spec, flat, cap_bytes)
    _WORKER.update(state=_State(state_root), cols=cols, streams=streams, scale_names=scale_names, out_dir=out_dir)


def _pass2_task(rec, path, job, read_container):
    w = _WORKER
    try:
        return _pass2(w["state"], rec, path, job, w["cols"], w["streams"], w["scale_names"], w["out_dir"],
                      read_container=read_container)
    finally:
        for c in list(w["cols"].values()) + list(w["streams"].values()):
            c.close()                                                  # fsynced by _pass2; a shard's fds released after it


def _row_tensors(rec, done, path):
    """A manifest row's ``tensors`` (RPK.md 12.1: the sha256 of each tensor of the shard): the consolidated tensors pass 2
    digested (``done["tensors"]``) and the shard file's metadata columns (``done["metadata_columns"]``, read raw from the
    file by :func:`_stored_metadata_columns`; empty for a shard of an earlier format, which adds no key). A pass-2 record
    written before the columns were recorded has no ``metadata_columns`` at all (an empty map is recorded as ``{}``): the
    columns are then read from the file, held first to the sha256 pass 1 read, so a resumed set lists them without
    writing any row again. Refused by name (``columnar_shard_not_the_set:``) when a name is both."""
    columns = done.get("metadata_columns")
    if columns is None:
        got = _file_sha(path)
        if got != rec["sha256"]:
            raise ValueError(f"shard {rec['place']} ({rec['file']}): its sha256 {got[:16]}... is not the {rec['sha256'][:16]}... "
                             "pass 1 read; the set's shards changed while it was being written")
        columns = _stored_metadata_columns(path)
    both = sorted(set(columns) & set(done["tensors"]))
    if both:
        raise ValueError(f"columnar_shard_not_the_set: shard {rec['place']} ({rec['file']}): {both[:4]} named as a consolidated "
                         "tensor and a metadata column")
    return {**done["tensors"], **columns}


def _pass2_all(state, recs, shards, plan, events, cols, streams, scale_names, *, jobs, init, read_container):
    """Pass 2 over every shard: in this process (``jobs=1``) or in ``jobs`` spawned workers, a shard per task, the
    records then read back here. The bytes written and the records left are the same either way: each shard writes its
    own rows, its own events places and its own records."""
    todo = [r["place"] for r in recs if not os.path.exists(state.path("pass2", f"s{r['place']:05d}.json"))]
    if jobs > 1 and len(todo) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(todo)), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_pass2_init, initargs=init) as ex:
            for f in [ex.submit(_pass2_task, recs[i], shards[i], _shard_job(plan, events, i), read_container) for i in todo]:
                f.result()
    return [_pass2(state, r, p, _shard_job(plan, events, r["place"]), cols, streams, scale_names, init[1],
                   read_container=read_container)
            for r, p in zip(recs, shards)]


#: The entry of the default fidelity's ``absent`` list: the per-voxel floor it does not write, and why.
ABSENT_FLOOR_MEDIAN = {
    "key": "per_voxel.floor_median",
    "reason": "the default measures no voxel, and a voxel holds fewer walkers than a shard, so its floor is larger than "
              "any shard's and a shard figure would understate it"}


def _fidelity_of(recs, grid, n_v, stated):
    """The layout's ``fidelity``: ``stated`` (the caller's statement over the union, recorded with ``source: "stated"``),
    else the largest ``err_max`` / ``floor_max`` over the shards (``source: "largest_per_shard"``) with the per-voxel
    block's ``grid`` and ``n_v``. The default measures no voxel, so it writes no ``per_voxel.floor_median`` and lists
    it under ``absent`` with the reason (``ABSENT_FLOOR_MEDIAN``)."""
    gm = json.loads(json.dumps(grid.to_meta()))
    if stated is not None:
        fid = json.loads(json.dumps(dict(stated)))
        missing = [k for k in ("err_max", "floor_max") if fid.get(k) is None]
        pv = fid.get("per_voxel")
        if not isinstance(pv, dict) or pv.get("floor_median") is None:
            missing.append("per_voxel.floor_median")
        elif _canonical(pv.get("grid")) != _canonical(gm):
            raise ValueError(f"fidelity=: per_voxel.grid {pv.get('grid')!r} is not the layout's grid {gm!r}")
        if missing:
            raise ValueError(f"fidelity=: the stated fidelity has no {', '.join(missing)}; it replaces the default whole")
        if fid.get("source", "stated") != "stated":
            raise ValueError(f"fidelity=: source {fid['source']!r}; a stated fidelity is recorded with source 'stated'")
        fid["source"] = "stated"
        return fid
    fid = {}
    for k in ("err_max", "floor_max"):
        vals = [r["fidelity"].get(k) for r in recs]
        if all(v is not None for v in vals):
            fid[k] = float(max(vals))
    fid["source"] = "largest_per_shard"
    fid["per_voxel"] = dict(grid=gm, n_v=[int(x) for x in n_v])
    fid["absent"] = [dict(ABSENT_FLOOR_MEDIAN)]
    return fid


#: The certificate keys of a shard's contact tier that the assembly reads (:func:`_certify_contact`).
_CONTACT_KEYS = ("surface_quantisation_sums", "contact_layout", "err_surface_truncation", "err_surface_quadrature")


def _contact_record(fid):
    """The contact keys of a shard's certificate ``fid`` (:data:`_CONTACT_KEYS`, per window under ``windows`` for a
    shard of several storage windows) that :func:`_certify_contact` reads; ``None`` when the shard records no sums."""
    if fid.get("windows"):
        wins = [{k: w_[k] for k in _CONTACT_KEYS if k in w_} for w_ in fid["windows"]]
        return None if any("surface_quantisation_sums" not in w_ for w_ in wins) else dict(windows=wins)
    if "surface_quantisation_sums" not in fid:
        return None
    return {k: fid[k] for k in _CONTACT_KEYS if k in fid}


def _certify_contact(fid, fids, *, where, windows_key="windows"):
    """The layout's contact quantisation certified from the shards' recorded per-block sums
    (:func:`bank.certify_contact_assembly`, the shards' own weights: a layout keeps them), held to ``budget x
    min(F_measured, F_planned)``; window by window for shards of several storage windows (the union's window records
    under ``windows_key``), the windows' errors added (:func:`bank.combine_window_fidelity`'s rule)."""
    from .bank import certify_contact_assembly
    if all(f.get("windows") for f in fids):
        if len({len(f["windows"]) for f in fids}) != 1:
            raise ValueError(f"{where}: the shards hold different numbers of storage windows")
        windows = []
        for i in range(len(fids[0]["windows"])):
            per = [f["windows"][i] for f in fids]
            union = dict(per[0])
            if all(p.get("floor_surface") is not None for p in per):          # the recorded floor: the largest shard's
                union["floor_surface"] = float(max(float(p["floor_surface"]) for p in per))
            windows.append(certify_contact_assembly(union, per, where=f"{where}, window {i}"))
        fid[windows_key] = windows
        if all(w_.get("err_surface_quantisation") is not None for w_ in windows):
            fid["err_surface_quantisation"] = float(sum(float(w_["err_surface_quantisation"]) for w_ in windows))
        return fid
    return certify_contact_assembly(fid, fids, where=where)


def _variance_sums(arrays, meta):
    """The sums over a shard's walkers of its squared position bands ``(K, 3)`` and field modes, from its moved tensors
    ``arrays``, read a walker range at a time."""
    from .compression import slice_walkers
    from dmipy_replay.replay.compression import walker_rows
    from dmipy_replay.replay.field import has_susc_path

    arrays = ordinary_tensors(arrays)
    n = int(meta["walk_params"]["n_walkers"]); step = slice_walkers(arrays)
    band_sq = path_sq = None
    origin = _origin_of(meta)
    for a in range(0, n, step):
        b = min(a + step, n)
        C = host_dither.read_positions(arrays, meta["compression"].get("dither"), window=0, rows=(a, b))
        bands = C[:, 2:, :]
        C2 = ordered_sum(bands * bands)
        band_sq = C2 if band_sq is None else band_sq + C2
    if has_susc_path(arrays):
        from dmipy_replay.replay.field import susc_path_coeffs
        pm = meta["compression"]["channels"]["susc_field_basis"]
        for a in range(0, n, step):
            b = min(a + step, n)
            C = (susc_path_coeffs(walker_rows(arrays, a, b), pm)[0] if origin is None
                 else _origin_field_coeffs(arrays, pm, a, b))
            C = np.asarray(C, np.float64)
            x = ordered_sum(C * C)
            path_sq = x if path_sq is None else path_sq + x
    return dict(band_sq=band_sq, path_sq=path_sq)


def _pass3(state, v, plan, cols):
    """Voxel ``v``'s rows brought from the stage order to the final order, in place, through a journal: the reordered rows
    of every column written whole and fsynced before any row is replaced, so a reorder stopped at any point is finished
    from its journal."""
    done = state.path("pass3", f"v{v:06d}.done")
    if os.path.exists(done):
        return
    a, b = int(plan.voxel_start[v]), int(plan.voxel_start[v + 1])
    perm = plan.stage_to_final(v)
    if b > a and not np.array_equal(perm, np.arange(b - a)):
        names = sorted(cols)
        journal, ok = state.path("pass3", f"v{v:06d}.journal"), state.path("pass3", f"v{v:06d}.journal.ok")
        if not os.path.exists(ok):                     # the rows are still in the stage order
            with open(journal, "wb") as fh:
                for k in names:
                    fh.write(np.ascontiguousarray(cols[k].pread(a, b - a)[perm]).tobytes())
                fh.flush(); os.fsync(fh.fileno())
            _atomic_json(ok, dict(voxel=v, rows=[a, b], bytes=os.path.getsize(journal)))
        with open(journal, "rb") as fh:                # the journal is whole: the rows replaced from it (again, if begun)
            for k in names:
                c = cols[k]
                c.pwrite(a, np.frombuffer(fh.read((b - a) * c.rowbytes), c.dtype).reshape((b - a,) + c.row_shape))
        for k in names:
            cols[k].fsync()
        _atomic_json(done, dict(voxel=v, rows=[a, b]))
        os.remove(journal); os.remove(ok)
        return
    _atomic_json(done, dict(voxel=v, rows=[a, b]))


def _save_table(out_dir, name, arr, columns, *, directory="columns", **extra):
    from safetensors.numpy import save_file
    rel = f"{directory}/{name}.safetensors"; f = os.path.join(out_dir, rel)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    save_file({name: np.ascontiguousarray(arr)}, f + ".tmp"); os.replace(f + ".tmp", f)
    with open(f, "rb") as fh:
        hn = struct.unpack("<Q", fh.read(8))[0]
    columns[name] = {"dtype": arr.dtype.name, "shape": list(arr.shape), "per_row": False, **extra,
                     "parts": [{"file": rel, "rows": None, "data_offset": 8 + hn, "nbytes": int(arr.nbytes)}]}


SPARSE_ROW_FORM = "block-local/1"
SPARSE_ROW_FEATURE = "weighted_field_block_local/1"


def shard_weighted_tables(meta, arrays, kinds):
    """Validate the source code axes before retaining sparse rows and exact values."""
    if not {"sparse", "escape"}.intersection(kinds.values()):
        return {}
    weighted = weighted_tensors(arrays, meta, int(meta["walk_params"]["n_walkers"]))
    return {name: weighted[name] for name, kind in kinds.items() if kind in ("sparse", "escape")}


def shard_escape_tables(meta, arrays, kinds):
    """Validated original exact values retained by a shard layout."""
    return {name: value for name, value in shard_weighted_tables(meta, arrays, kinds).items()
            if kinds[name] == "escape"}


def write_sparse_columns(out_dir, meta, columns, specs, source, final_rows, voxel_start, cap_bytes):
    """Write block-local selected axes, retaining at most one shard's wide code tensor during each scatter."""
    axes = sparse_axes(descriptor(meta))
    offsets, code_rows = {}, {}
    for axis in sorted(set(axes.values()).intersection(specs)):
        rows = [final[source(place, axis)] for place, final in enumerate(final_rows)]
        global_rows = np.concatenate(rows)
        order = np.argsort(global_rows)
        inverse = np.argsort(order)
        cuts = np.r_[0, np.cumsum([len(part) for part in rows])]
        destinations = [inverse[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        code_rows[axis] = destinations
        global_rows = global_rows[order]
        edges = np.searchsorted(global_rows, voxel_start)
        offsets[axis] = edges
        for name, rows_name in axes.items():
            if rows_name != axis:
                continue
            dtype, shape = specs[name]
            col = PartedColumn(out_dir, name, dtype, shape[1:], edges, cap_bytes, create=True)
            try:
                if name == axis:
                    local = global_rows - np.repeat(voxel_start[:-1], np.diff(edges))
                    for part in col.parts:
                        lo, hi = part["rows"]
                        if lo < hi:
                            col.pwrite(lo, local[lo:hi])
                else:
                    for place, dest in enumerate(destinations):
                        if len(dest):
                            _scatter_selected(col, dest, source(place, name))
                col.fsync()
            finally:
                col.close()
            columns[name] = dict(col.manifest(len(global_rows)), per_row=False, sparse_axis=axis)
    if offsets:
        meta["columnar"]["sparse_rows"] = SPARSE_ROW_FORM
        meta["requires"] = list(dict.fromkeys([*meta.get("requires", []), SPARSE_ROW_FEATURE]))
    return offsets, code_rows


def _scatter_selected(column, destinations, data):
    """Write one shard in contiguous runs that stay inside a part."""
    order = np.argsort(destinations)
    rows = destinations[order]
    parts = np.searchsorted(column.starts, rows, side="right")
    cuts = np.r_[0, np.flatnonzero((np.diff(rows) != 1) | (np.diff(parts) != 0)) + 1, len(rows)]
    for a, b in zip(cuts[:-1], cuts[1:]):
        column.pwrite(rows[a], data[order[a:b]])


def sparse_sources(columns, index, n_shards, read_column, source_rows, hold, *, hold_selected=None):
    """Verify sparse columns and recover each selected code row's original shard and ordinal."""
    sources = {}
    for axis in sorted({c["sparse_axis"] for c in columns.values() if "sparse_axis" in c}):
        rows = read_column(axis)
        global_rows = np.empty(len(rows), dtype=np.int64)
        end = 0
        for block in index["rows"]:
            lo, hi = block["sparse"][axis]
            local = rows[lo:hi]
            if (lo != end or not lo <= hi <= len(rows) or np.any(local < 0)
                    or np.any(local >= block["end"] - block["start"]) or np.any(local[1:] <= local[:-1])):
                raise ValueError(f"columnar_sparse_offsets: {axis}, block {block['ijk']}")
            global_rows[lo:hi] = local + block["start"]
            end = hi
        if end != len(rows):
            raise ValueError(f"columnar_sparse_offsets: {axis} does not cover its selected rows")
        source = source_rows(global_rows)
        order = np.lexsort((source[:, 1], source[:, 0]))
        by_place = np.searchsorted(source[order, 0], np.arange(n_shards + 1))
        ordinal = np.arange(len(rows)) - np.repeat(by_place[:-1], np.diff(by_place))
        ranked = source.copy()
        ranked[order, 1] = ordinal
        sources[axis] = ranked
        for name, col in columns.items():
            if col.get("sparse_axis") != axis:
                continue
            if name != axis and hold_selected is not None:
                hold_selected(name, order, by_place[1:])
                continue
            data = source[:, 1].astype(rows.dtype) if name == axis else read_column(name)
            for place, (lo, hi) in enumerate(zip(by_place[:-1], by_place[1:])):
                hold(name, place, data[order[lo:hi]])
    return sources


def write_layout_escapes(out_dir, meta, columns, pieces, *, sparse_offsets=None):
    """Write sidecars as tables indexed by the layout's final code row.

    Each item of pieces is the sidecars in one shard's original code order and
    the array mapping that shard's row indices to final rows.
    """
    parts: dict[str, list[np.ndarray]] = {}
    for tables, final_rows in pieces:
        for name, data in tables.items():
            value = data
            if name.endswith("_escape_index"):
                value = data.copy()
                code = escape_code_name(name)
                rows = final_rows[code] if isinstance(final_rows, dict) else final_rows
                value[:, 0] = rows[value[:, 0]]
            parts.setdefault(name, []).append(value)
    channel = descriptor(meta)
    if channel is None:
        return
    for codes, record in code_records(channel):
        index_name, value_name = f"{codes}_escape_index", f"{codes}_escape_value"
        if index_name not in parts:
            continue
        keys = np.concatenate(parts[index_name])
        values = np.concatenate(parts[value_name])
        order = np.lexsort(keys.T[::-1])
        _save_table(out_dir, index_name, keys[order], columns)
        _save_table(out_dir, value_name, values[order], columns)
        record["escapes"] = len(keys)
        axis = columns[codes].get("sparse_axis")
        if axis is not None and sparse_offsets is not None:
            sparse_offsets[index_name] = np.searchsorted(keys[order, 0], sparse_offsets[axis])
    state_escape_requirement(meta, columns, shape_of=lambda column: column["shape"], recompute=True)


def verify_layout_escapes(columns, shards, read_column, source_rows, hold, selected_sources=None):
    """Hold each sidecar's bytes against its shard's digest in original code order."""
    tensors = {name for name in columns if escape_code_name(name) is not None}
    expected = {name for shard in shards for name in shard["tensors"] if escape_code_name(name) is not None}
    if tensors != expected:
        raise ValueError("weighted_field_escape_tensors_missing: columnar sidecars disagree with shard custody")
    for name in sorted(tensors):
        if not name.endswith("_escape_index"):
            continue
        value_name = name.removesuffix("_index") + "_value"
        keys, values = read_column(name), read_column(value_name)
        if np.any(keys[:, 0] < 0):
            raise ValueError("weighted_field_escape_unused: a key is outside the column's rows")
        axis = columns[escape_code_name(name)].get("sparse_axis")
        sources = source_rows(keys[:, 0]) if axis is None else selected_sources[axis][keys[:, 0]]
        order = np.lexsort((keys[:, 3], keys[:, 2], keys[:, 1], sources[:, 1], sources[:, 0]))
        local = keys[order].copy()
        local[:, 0] = sources[order, 1]
        sorted_values = values[order]
        cuts = np.searchsorted(sources[order, 0], np.arange(len(shards) + 1))
        for place, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:])):
            shard = shards[place]
            if start != stop or name in shard["tensors"] or value_name in shard["tensors"]:
                hold(name, place, local[start:stop])
                hold(value_name, place, sorted_values[start:stop])


def consolidate_shard_set(shards, out_dir, *, grid, id, sub=(4, 4, 1), cap_bytes=1e9, channels=None, state_dir=None,
                          fidelity=None, jobs=1, read_container=None):
    """The shard set ``shards`` (paths of ``.rpk`` packs of ONE walk, in the set's order: a shard's place is its position)
    consolidated into one columnar layout under ``out_dir``. Returns ``(manifest, index)``.

    **Rows.** Every walker of every shard is one row, sorted by the voxel of its start on ``grid`` (the start wrapped on the
    domain's periodic axes, then :meth:`Grid.bin`; a start in no voxel is refused), then by the Z-order of its cell on the
    ``sub`` refinement of that voxel (three powers of two, one per axis; :func:`start_cells`), then by (shard, index). The
    per-row column :data:`ROW_SOURCE` ``(n, 2)`` uint32 is each row's (shard place, walker index), ``band_block`` its
    shard's place (the row of the shard's slab in every scale table).

    **Columns.** Every tensor of a shard whose name matches a pattern of ``channels`` (``fnmatch``; ``None``: every
    tensor) is moved, by its structure alone: a walker-leading tensor becomes a per-row column, its rows' bytes as the
    shard stores them; a scale table (``*_band_scale``, ``susc_path_scale``) a table of one slab per shard; an events
    stream ``<c>_events_offsets`` (with its records ``<c>_events_*``) the per-row ``<c>_events_count`` and its records in
    the final row order. A measured voxel table is retained per shard with its own grid and pool labels, separate from
    the layout's columns and fidelity. A tensor outside ``channels`` is left out and listed (``columnar.left_out``); a moved tensor of
    no such structure is refused by name. A weighted code column retains its exact-value sidecars, with their
    indices mapped to final code rows. Nothing is decoded or requantised.

    **Parts.** A per-row column is cut into parts at voxel edges, each within ``cap_bytes`` unless one voxel is larger
    (:func:`part_cuts`): no voxel's rows lie in two files.

    **Custody.** The manifest lists every shard (place, file, sha256, bytes, walkers, id, seed) with the sha256 of every
    tensor of it the layout keeps, the bytes as stored; :func:`verify_shard_set` recomputes them from the layout alone.
    A shard of the header-columns format (0.8) also has every metadata column its FILE stores (:data:`RPK_META_PREFIX`,
    read raw, whatever ``channels=`` moves) listed in its row with its sha256 (RPK.md 12.1); they are not the layout's,
    and :func:`verify_shard_set` holds them to the source shards when given their directory, else states them unchecked.
    A shard of an earlier format stores none, and its row is unchanged.
    A 0.8 shard of an origin codec (dithered or field-linked) is opened by the conversion itself from the file's
    tensors, so its metadata columns are restored first by ``read_container`` (keyword only, no default reader): a callable
    ``path -> (arrays, meta)``, which a caller passes as dmipy-replay's
    ``dmipy_replay.replay.header_columns.read_pack_container``. Without it such a shard is refused by name
    (``rpk_meta_reader_absent:``), never read raw; an earlier format never calls it. ``jobs`` > 1 sends it to spawned
    workers, so it is a picklable (module-level) function.

    **Resumable.** The work is recorded under ``state_dir`` (default ``<out_dir>/state``): per shard (pass 1: the starts'
    cells, the events counts and the file's sha256; pass 2: the shard's rows written in the stage order, its digests) and
    per voxel (pass 3: the stage order to the final order through a journal). A call on the same arguments after a stop at
    any point skips what is recorded and leaves the layout byte for byte as an uninterrupted call does; a shard whose file
    changed after pass 1 read it is refused by name, as are other arguments than the state was begun with.

    **Fidelity.** The manifest's ``fidelity`` is the largest ``err_max`` / ``floor_max`` over the shards (``source:
    "largest_per_shard"``; no ``per_voxel.floor_median``, listed under ``fidelity.absent`` with its reason: the default
    measures no voxel), unless ``fidelity=`` states one for the union (a mapping with ``err_max``, ``floor_max`` and ``per_voxel``
    holding ``floor_median`` and the layout's ``grid``), which replaces it whole and is recorded with ``source:
    "stated"``. The default also CERTIFIES the contact container's quantisation from the shards' recorded per-block sums
    (``surface_quantisation_sums``, :func:`bank.certify_contact_assembly` with the shards' own weights, which the layout
    keeps): ``err_surface_quantisation``, ``err_surface``, ``contact_layout`` and ``contact_budget``, per window under
    ``contact_windows`` for shards of several storage windows (their errors added at the top level), and refuses a set
    over ``budget x min(F_measured, F_planned)`` by name (``contact_quantisation_over_budget``) after pass 1, before
    any rows are moved.

    **Jobs.** ``jobs`` > 1 runs pass 2 in that many spawned worker processes, a shard per task; the layout is byte for
    byte the ``jobs=1`` one (each shard writes its own rows and records)."""
    shards = [os.fspath(p) for p in shards]
    if not shards:
        raise ValueError("an empty shard set")
    s3 = _sub_of(sub)
    moved = None if channels is None else [str(c) for c in channels]
    jobs = int(jobs)
    if jobs < 1:
        raise ValueError(f"jobs={jobs}: at least one")
    if fidelity is not None:
        _fidelity_of((), grid, (), fidelity)                          # a stated fidelity refused before any work, not after
    state = _State(state_dir or os.path.join(out_dir, "state"))
    os.makedirs(os.path.join(out_dir, "columns"), exist_ok=True)
    args = dict(files=[os.path.basename(p) for p in shards], grid=grid.to_meta(), sub=list(s3), cap_bytes=float(cap_bytes), channels=moved, id=id,
                fidelity=None if fidelity is None else json.loads(json.dumps(dict(fidelity))))
    a_path = state.path("arguments.json")
    if os.path.exists(a_path):
        before = json.load(open(a_path))
        if _canonical(before) != _canonical(json.loads(json.dumps(args))):
            diff = sorted(k for k in args if _canonical(before.get(k)) != _canonical(json.loads(json.dumps(args[k]))))
            raise ValueError(f"the state under {state.root} was begun with other {', '.join(diff)}; a set is resumed on its own arguments")
    else:
        _atomic_json(a_path, args)
    # pass 1: per shard, the cells of its starts
    recs = [_pass1(state, i, p, grid, s3, moved, read_container=read_container) for i, p in enumerate(shards)]
    origins = [r.get("origin") for r in recs]
    _check_origins(origins, "the shard set")
    if origins[0] is not None:
        _validate_dither_runs(origins)
    log.info("shard set: pass 1 of %d shards", len(recs))
    contact = {}
    if fidelity is None and all(r.get("contact") is not None for r in recs):
        # the layout's contact term certified from the shards' sums before any row is moved
        _certify_contact(contact, [r["contact"] for r in recs], where=f"the shard set of {len(recs)} shards",
                         windows_key="contact_windows")
    plan, events, spec, flat = _layout_of(recs, grid, s3, state)
    n_events = {c: int(e["final_off"][-1]) for c, e in events.items()}
    cols, streams = _open_columns(out_dir, plan.voxel_start, n_events, spec, flat, cap_bytes, create=True)
    scale_names = sorted(k for k, kind in recs[0]["kinds"].items() if kind == "scale")
    try:
        # pass 2: per shard, its rows at their stage place (pass 3 begins only once every shard is recorded)
        init = (state.root, out_dir, plan.voxel_start, n_events, spec, flat, cap_bytes, scale_names)
        p2 = _pass2_all(state, recs, shards, plan, events, cols, streams, scale_names, jobs=jobs, init=init,
                        read_container=read_container)
        log.info("shard set: pass 2, %d rows", plan.N)
        # pass 3: per voxel, the stage order to the final order
        for v in range(plan.G):
            _pass3(state, v, plan, cols)
        log.info("shard set: pass 3, %d voxels", plan.G)
        columns = {k: c.manifest(plan.N) for k, c in cols.items()}
        for r, c in streams.items():
            stream = r.rsplit("_events_", 1)[0]
            columns[r] = c.manifest(count=stream + EVENT_COUNT_SUFFIX, offsets_dtype=recs[0]["tensors"][stream + "_events_offsets"][0])
    finally:
        for c in list(cols.values()) + list(streams.values()):
            c.close()
    # the tables, the sums
    band_sq = path_sq = None
    slabs = {k: [] for k in scale_names}
    voxel_tables = {}
    for r in recs:
        place = r["place"]
        with np.load(state.path("pass2", f"s{place:05d}.npz")) as z:
            if "voxel_fidelity" in r:
                tables = {}
                for k, kind in r["kinds"].items():
                    if kind == "certificate":
                        _save_table(out_dir, k, z["slab/" + k], tables, directory=f"shards/s{place:05d}")
                voxel_tables[place] = dict(fidelity=r["voxel_fidelity"], tables=tables)
            for k in slabs:
                slabs[k].append(z["slab/" + k])
            if "band_sq" in z.files:
                band_sq = z["band_sq"] if band_sq is None else band_sq + z["band_sq"]
            if "path_sq" in z.files:
                path_sq = z["path_sq"] if path_sq is None else path_sq + z["path_sq"]
    for k, v in slabs.items():                 # slab_axis: the shard's table gained the block axis (a single-depth field scale)
        _save_table(out_dir, k, np.concatenate(v), columns, slab_axis=len(recs[0]["tensors"][k][1]) < v[0].ndim)
    # the meta: the first shard's, the set's walkers, seeds and fidelity bound
    meta = json.loads(json.dumps(_read_shard(shards[0], read_container=read_container).meta))
    N = int(plan.N)
    meta["id"] = id
    meta["walk_params"] = dict(meta["walk_params"], n_walkers=N, seed=[r["seed"] for r in recs])
    fid = _fidelity_of(recs, grid, np.diff(plan.voxel_start), fidelity)
    fid.update(contact)
    meta["fidelity"] = fid
    meta.setdefault("compression", {})["precision_tiers"] = dict(walkers_shuffled=False)
    K = int(meta["compression"]["K"])
    pm = (meta["compression"].get("channels") or {}).get("susc_field_basis")
    band_groups = list(band_groups_of(K, meta["compression"].get("container") or []))
    path_groups = list(path_groups_of(int(pm["K"]), None if origins[0] is not None else pm.get("container"))) if pm else []
    order = ["voxel", "sub-cell (Z-order of the sub refinement of the voxel)", "shard", "index in shard"]
    meta["columnar"] = {"format": SHARD_SET_FORMAT, "band_groups": band_groups, "path_groups": path_groups, "sorted_by": order,
                        "sub": list(s3), "sub_cells_clamped": int(sum(r["clamped"] for r in recs)), "part_cap_bytes": float(cap_bytes),
                        "band_variance": None if band_sq is None else (band_sq / max(N, 1)).T.tolist(),
                        "path_mode_variance": None if path_sq is None else (path_sq / max(N, 1)).tolist(),
                        "left_out": sorted({k for r in recs for k, kind in r["kinds"].items() if kind == "left"})}
    if origins[0] is not None:
        origins = [dict(o, field_columns=p["field_columns"]) for o, p in zip(origins, p2)]
        _state_origins(meta, origins)
        _save_table(out_dir, ORIGIN_RUNS, _origin_runs(origins, plan.final_source), columns)
    channel = descriptor(meta)
    sparse_offsets = {}
    if channel is not None and not any(is_weighted_tensor(k) and kind == "left" for k, kind in recs[0]["kinds"].items()):
        final_rows = [plan.final_row[a:b] for a, b in zip(plan.first[:-1], plan.first[1:])]
        channels = [record["weighted_field"] if "weighted_field" in record
                    else descriptor(_read_shard(path, read_container=read_container).meta)
                    for record, path in zip(recs, shards)]
        specs = {name: recs[0]["tensors"][name] for name, kind in recs[0]["kinds"].items() if kind == "sparse"}

        def selected_tensor(place, name):
            with np.load(state.path("pass2", f"s{place:05d}.npz")) as stored:
                return stored["sparse/" + name]

        def escape_pieces():
            axes = sparse_axes(channel)
            for place, record in enumerate(recs):
                with np.load(state.path("pass2", f"s{place:05d}.npz")) as stored:
                    tables = {name: stored["escape/" + name] for name, kind in record["kinds"].items()
                              if kind == "escape"}
                yield tables, {code: selected[axes[code]][place] if code in axes else final_rows[place]
                               for code, _ in code_records(channel)}

        if "ordinary_counter_runs" in channel:
            indices, seeds = (np.concatenate(part) for part in zip(*(counter_rows(c) for c in channels)))
            channel["ordinary_counter_runs"] = counter_runs(indices[plan.final_source], seeds[plan.final_source])
        sparse_offsets, selected = write_sparse_columns(out_dir, meta, columns, specs, selected_tensor,
                                                        final_rows, plan.voxel_start, cap_bytes)
        write_layout_escapes(out_dir, meta, columns, escape_pieces(), sparse_offsets=sparse_offsets)
    elif channel is not None:
        meta["compression"]["channels"].pop("weighted_field")
        state_escape_requirement(meta, columns, shape_of=lambda column: column["shape"], recompute=True)
    shard_rows = [dict(place=r["place"], file=r["file"], sha256=r["sha256"], bytes=r["bytes"], n_walkers=r["n_walkers"], id=r["id"],
                       seed=r["seed"], tensors=_row_tensors(r, p, path)) for r, p, path in zip(recs, p2, shards)]
    for row in shard_rows:
        if row["place"] in voxel_tables:
            row["voxel_certificate"] = voxel_tables[row["place"]]
    manifest = {"format": SHARD_SET_FORMAT, "meta": meta, "columns": columns, "shards": shard_rows}
    rows = []
    for v in range(plan.G):
        a = int(plan.voxel_start[v])
        r = {"ijk": [int(x) for x in np.unravel_index(v, tuple(grid.shape))], "start": a, "end": int(plan.voxel_start[v + 1]),
             "sub": [a + int(x) for x in plan.sub_start[v]]}
        if events:
            r["events"] = {c: [int(e["final_off"][x]) for x in r["sub"]] for c, e in events.items()}
        if sparse_offsets:
            r["sparse"] = {axis: edges[v:v + 2].tolist() for axis, edges in sparse_offsets.items()}
        rows.append(r)
    index = {"format": SHARD_SET_FORMAT, "grid": grid.to_meta(), "n_rows": N, "sub": list(s3), "band_groups": band_groups,
             "path_groups": path_groups, "rows": rows}
    _atomic_json(os.path.join(out_dir, "index.json"), index)
    _atomic_json(os.path.join(out_dir, "manifest.json"), manifest)
    log.info("shard set: %d rows of %d shards, %d columns, %d parts", N, len(recs), len(columns), sum(len(c["parts"]) for c in columns.values()))
    return json.load(open(os.path.join(out_dir, "manifest.json"))), json.load(open(os.path.join(out_dir, "index.json")))


def _read_column(out_dir, col):
    """A column of a layout read whole from its parts (each part's header held to the column's dtype and shape)."""
    out = []
    for p in col["parts"]:
        with open(os.path.join(out_dir, p["file"]), "rb") as fh:
            fh.seek(p["data_offset"]); buf = fh.read(p["nbytes"])
        if len(buf) != p["nbytes"]:
            raise ValueError(f"part {p['file']}: {len(buf)} bytes, the manifest's {p['nbytes']}")
        out.append(np.frombuffer(buf, np.dtype(col["dtype"])))
    return np.concatenate(out).reshape(col["shape"]) if out else np.zeros(col["shape"], np.dtype(col["dtype"]))


#: The replay pack format's metadata-column prefix (RPK.md 12.2): a shard of format 0.8 stores each metadata array it moves out
#: of its header as a tensor whose name starts with it, and a manifest row lists those tensors with its consolidated ones.
#: Exact: a name that merely starts with ``rpk`` (or ``rpk_meta`` without the colon) is not a metadata column.
RPK_META_PREFIX = "rpk_meta:"
#: the line custody prints for the metadata columns the rows record whose source shard it could not read
RPK_META_NOT_CHECKED = "rpk_meta columns: recorded, not checked ({n})"
#: the line custody prints for the metadata columns it held to their source shard
RPK_META_VERIFIED = "rpk_meta columns: verified ({n})"


def is_metadata_column(name):
    """Whether tensor ``name`` is a metadata column: it starts with :data:`RPK_META_PREFIX`, exactly."""
    return name.startswith(RPK_META_PREFIX)


def _stored_metadata_columns(path):
    """``{name: sha256}`` of the metadata columns stored in the pack file at ``path``, read raw (the bytes as stored)."""
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as f:
        names = f.keys()                                    # the safetensors handle's tensor names
        return {k: _sha(f.get_tensor(k)) for k in names if is_metadata_column(k)}


def hold_metadata_columns(shards, shard_dir):
    """The metadata columns (:func:`is_metadata_column`) each manifest row of ``shards`` lists. A row whose source shard is
    present (``shard_dir`` / its ``file``) is held to it: the file is the row's (sha256), it stores exactly the columns the
    row lists, each with the row's sha256; refused by name otherwise (``rpk_meta_source_not_the_shard:``,
    ``rpk_meta_columns_not_the_shards:``, ``rpk_meta_column_mismatch:``). The columns of the rows whose shard is absent (every
    row when ``shard_dir`` is None) are counted and stated, never skipped silently: :data:`RPK_META_NOT_CHECKED` is printed
    with their number, :data:`RPK_META_VERIFIED` with the number held. Returns ``(verified, not checked)``."""
    verified = unchecked = 0
    for place, row in enumerate(shards):
        listed = {k: v for k, v in row["tensors"].items() if is_metadata_column(k)}
        path = None if shard_dir is None else os.path.join(os.fspath(shard_dir), row["file"])
        if path is None or not os.path.isfile(path):
            unchecked += len(listed)
            continue
        where = f"shard {place} ({row['file']})"
        if _file_sha(path) != row["sha256"]:
            raise ValueError(f"rpk_meta_source_not_the_shard: {where}: the file at {path} is not the shard the row records (sha256)")
        stored = _stored_metadata_columns(path)
        if stored.keys() != listed.keys():
            raise ValueError(f"rpk_meta_columns_not_the_shards: {where}: listed only {sorted(listed.keys() - stored.keys())[:4]}, "
                             f"stored only {sorted(stored.keys() - listed.keys())[:4]}")
        for name, sha in listed.items():
            if stored[name] != sha:
                raise ValueError(f"rpk_meta_column_mismatch: column {name}: {where} stores another tensor than its row's sha256")
        verified += len(listed)
    if shard_dir is not None:
        print(RPK_META_VERIFIED.format(n=verified))
    if shard_dir is None or unchecked:
        print(RPK_META_NOT_CHECKED.format(n=unchecked))
    return verified, unchecked


def verify_shard_set(out_dir, *, shard_dir=None):
    """The layout under ``out_dir`` held to its manifest's custody: from the layout alone, :data:`ROW_SOURCE` is a
    permutation of every (shard, index) the manifest lists and every shard's rows of each column -- gathered through it in
    the shard's index order, its events streams rebuilt from the counts and records, its scale slabs -- hash to the sha256
    the manifest states for that shard's tensor. A measured voxel table is checked against its shard's digest.
    A row's metadata columns (:data:`RPK_META_PREFIX`) are not the layout's: a column's digest is looked up among the row's
    other tensors only; they are held after, to the source shards under ``shard_dir`` (:func:`hold_metadata_columns`), or
    stated as not checked.
    Refused by name (the column and the shard place) on the first mismatch;
    returns ``{"rows", "shards", "tensors"}`` checked."""
    man = json.load(open(os.path.join(out_dir, "manifest.json")))
    if man.get("format") != SHARD_SET_FORMAT:
        raise ValueError(f"{out_dir}: format {man.get('format')!r}, not {SHARD_SET_FORMAT!r}")
    cols, shards = man["columns"], man["shards"]
    first = np.r_[0, np.cumsum([s["n_walkers"] for s in shards])].astype(np.int64)
    rs = _read_column(out_dir, cols[ROW_SOURCE]).astype(np.int64)
    if len(rs) != first[-1] or (rs[:, 0] >= len(shards)).any() or (rs[:, 1] >= np.asarray([s["n_walkers"] for s in shards])[np.minimum(rs[:, 0], len(shards) - 1)]).any():
        raise ValueError(f"{ROW_SOURCE}: names rows outside the manifest's shards")
    src = first[rs[:, 0]] + rs[:, 1]
    if not np.array_equal(np.sort(src), np.arange(first[-1])):
        raise ValueError(f"{ROW_SOURCE}: a walker is held twice or not at all")
    row_of = np.empty(len(src), np.int64); row_of[src] = np.arange(len(src))
    bb = _read_column(out_dir, cols["band_block"])
    if not np.array_equal(bb.astype(np.int64), rs[:, 0]):
        raise ValueError("band_block: not each row's shard place")
    checked = 0

    def hold(name, place, x):
        nonlocal checked
        # a metadata column's name never stands for the layout's rows: excluded explicitly
        want = None if is_metadata_column(name) else shards[place]["tensors"].get(name)
        if want is None:
            raise ValueError(f"column {name}: shard {place} ({shards[place]['file']}) states no digest of it")
        if _sha(x) != want:
            raise ValueError(f"column {name}: the rows of shard {place} ({shards[place]['file']}) are not the shard's tensor (sha256)")
        checked += 1

    counts = {k[: -len(EVENT_COUNT_SUFFIX)]: _read_column(out_dir, c).astype(np.int64) for k, c in cols.items()
              if c.get("per_row") and k.endswith(EVENT_COUNT_SUFFIX)}
    columnar = man["meta"]["columnar"]
    if "origin_runs" in columnar:
        origins = columnar["origin_shards"]
        runs = _read_column(out_dir, cols[ORIGIN_RUNS])
        if [o["n_walkers"] for o in origins] != [s["n_walkers"] for s in shards]:
            raise ValueError(f"{ORIGIN_RUNS}: origin shard counts disagree with the manifest")
        if runs.dtype != np.uint64 or not np.array_equal(runs, _origin_runs(origins, src)):
            raise ValueError(f"{ORIGIN_RUNS}: the origin runs do not match {ROW_SOURCE}")
        _check_origins(origins, ORIGIN_RUNS)
        for place, origin in enumerate(origins):
            _check_origin(origin, f"shard {place}")
            tables = origin["field_columns"]
            if tables.keys() != {k for k in shards[place]["tensors"] if not is_metadata_column(k) and _field_tensor(k)}:
                raise ValueError(f"shard {place}: origin field columns disagree with the manifest's tensor digests")
            for k, table in tables.items():
                hold(k, place, _read_column(out_dir, table))
    def read_column(name):
        return _read_column(out_dir, cols[name])

    selected = sparse_sources(cols, json.load(open(os.path.join(out_dir, "index.json"))), len(shards),
                              read_column, lambda rows: rs[rows], hold)
    verify_layout_escapes(cols, shards, read_column, lambda rows: rs[rows], hold, selected)
    for k, c in cols.items():
        if k in _DERIVED or k == columnar.get("origin_runs") or k.endswith(EVENT_COUNT_SUFFIX) or escape_code_name(k) is not None or "sparse_axis" in c:
            continue
        if c.get("per_row"):
            data = _read_column(out_dir, c)
            for p in range(len(shards)):
                hold(k, p, data[row_of[first[p]:first[p + 1]]])
        elif "count" not in c:                                                  # a scale table: one slab per shard
            data = _read_column(out_dir, c)
            for p in range(len(shards)):
                hold(k, p, data[p] if c.get("slab_axis") else data[p:p + 1])
    for p, shard in enumerate(shards):
        certificate = shard.get("voxel_certificate")
        tables = {} if certificate is None else certificate["tables"]
        expected = {"voxel_ijk", "voxel_certificate"}.intersection(shard["tensors"]).difference(cols)
        if tables.keys() != expected:
            raise ValueError(f"shard {p} ({shard['file']}): retained voxel tables disagree with the manifest's tensor digests")
        for k, table in tables.items():
            hold(k, p, _read_column(out_dir, table))
    for c_name, cnt in counts.items():
        off_final = np.r_[0, np.cumsum(cnt)]
        of = {k: c for k, c in cols.items() if c.get("count") == c_name + EVENT_COUNT_SUFFIX}
        recs = {k: _read_column(out_dir, c) for k, c in of.items()}
        off_dtype = np.dtype(next(iter(of.values()))["offsets_dtype"]) if of else np.dtype(np.int64)
        for p in range(len(shards)):
            rows = row_of[first[p]:first[p + 1]]
            cs = cnt[rows]; o = np.r_[0, np.cumsum(cs)].astype(off_dtype)
            hold(f"{c_name}_events_offsets", p, o)
            idx = np.repeat(off_final[rows] - o[:-1], cs) + np.arange(int(o[-1]))
            for k, data in recs.items():
                hold(k, p, data[idx])
    hold_metadata_columns(shards, shard_dir)
    return dict(rows=int(first[-1]), shards=len(shards), tensors=checked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None, help="the dataset repository (owner/name) the shards and the layout live on")
    ap.add_argument("--shards", default=None, help="a directory of shards, or a prefix of the repository (e.g. blocks/disco)")
    ap.add_argument("--out", required=True); ap.add_argument("--upload", default=None, help="the prefix the layout is published under")
    ap.add_argument("--blocks", default=None, help="'a-b' or a comma list of block indices (default: 0..n-blocks-1)"); ap.add_argument("--n-blocks", type=int, default=None)
    ap.add_argument("--pass", dest="pass_", type=int, default=1); ap.add_argument("--part-bytes", type=float, default=1e9)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--id", required=True)
    ap.add_argument("--manifest", default=None, help="the recipe's manifest.json (its voxel grid certifies the shards that carry none); "
                    "default with --repo: the repository's")
    ap.add_argument("--append", default=None, help="a directory of a later pass's shards to append to the layout under --out")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(a.out, "consolidate.log"))])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if a.append:
        append(a.append, a.out, id=a.id, pass_=a.pass_, repo=a.repo, upload=a.upload, cap_bytes=a.part_bytes); return
    grid = None
    if a.manifest or a.repo:
        path = a.manifest
        if path is None:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(a.repo, "manifest.json", repo_type="dataset")
        grid = manifest_grid(json.load(open(path)))
    if a.blocks is None:
        blocks = list(range(a.n_blocks))
    elif "-" in a.blocks:
        lo, hi = a.blocks.split("-"); blocks = list(range(int(lo), int(hi) + 1))
    else:
        blocks = [int(x) for x in a.blocks.split(",")]
    consolidate(a.shards, a.out, blocks=blocks, id=a.id, pass_=a.pass_, repo=a.repo, upload=a.upload, cap_bytes=a.part_bytes, resume=a.resume,
                grid=grid)


if __name__ == "__main__":
    main()
