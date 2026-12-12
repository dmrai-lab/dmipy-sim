"""Make the format-0.8 source shards of the one-shot consolidation tests (``tests/replay/test_consolidate_metadata_columns.py``).

Two shard sets, each written by the shard writer's own write of the header-columns format.

``plain/``: three shards of ONE walk of a neutral synthetic substrate (a periodic cell of four packed cylinders, MT binding on, so the
shards carry a contact channel and an events stream), each walked at its own seed and built by this repository's writer
(:func:`dmipy_sim.replay.bank.build_replay_pack`, the later shards in the first's containers), then WRITTEN by the shard
writer's own write of the header-columns format: ``<package>.weight_column.write_within_budget``, which moves the selected
metadata arrays out of the header into ``rpk_meta:`` tensors (its ``header_columns.split``) and holds the header to its
budget. The moved arrays are the substrate's wall instances (the same in every shard) and the contact certificate's
per-block sums (``fidelity.surface_quantisation_sums``: a shard's own walkers', so their payloads DIFFER between shards).

``coded/``: the two dithered, field-linked shards of ``tests/data/origin_runs/make_fixture.py`` (its ``build_shards(...,
"coded")``, from the committed cell walk), each file read back raw (its tensors as stored, its header inline) and written
again by the same write: the source codec the one-shot conversion opens outside the reader's replay route. The moved arrays
are the cell's wall instances and its susceptibility source.

Nothing here is copied from a real pack or recipe: the id, licence, citation and code provenance are set to neutral values,
so a shard's bytes do not depend on the commit that made it, and the run record is off.

Usage, from the root of this repository's checkout with its test dependencies and the header-columns reader installed::

    python tests/data/header_columns_shards/make_shards.py --writer-checkout PATH --writer-package NAME --work EMPTY_DIR [--out DIR]

``--writer-checkout`` is the checkout of the shard writer and ``--writer-package`` its import name. ``--out`` defaults to
this directory. ``SHA256SUMS`` is written beside the shards; two runs on one machine write the same bytes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

R = 2e-6
L_CELL = 4.4 * R
WALKERS = (48, 48, 40)
SEEDS = (11, 12, 13)
PLAIN = tuple(f"plain/shard-{i}.rpk" for i in range(len(WALKERS)))
CODED = ("coded/shard-0.rpk", "coded/shard-1.rpk")
#: the neutral values every shard states in place of a build's identity
NEUTRAL = dict(license="CC0-1.0", citation="synthetic test fixture")
NEUTRAL_CODE = {"version": "fixture", "commit": "fixture"}


def cell():
    import numpy as np
    import dmipy_sim as d

    centers = np.array([[0.0, 0.0], [2.2, 0.0], [0.0, 2.2], [2.2, 2.2]]) * R
    return d.PackedCylinders(np.array([R, 0.8 * R, R, 0.9 * R]), centers, L_CELL)


def build_packs():
    """The three shards as this repository's writer builds them (in memory, the header inline)."""
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.replay.bank import build_replay_pack
    from tests._envelope import shard_containers, stated

    geo, packs = cell(), []
    for i, (n, seed) in enumerate(zip(WALKERS, SEEDS)):
        w = _walk_geometry(n, 2e-9, geo, 2e-3, 5e-5, seed=seed, require_gpu=False, K=8, kappa_MT=4e-5, dwell_time=1e-3,
                           equilibrate_binding="off")
        packs.append(build_replay_pack(w, id=f"fixture/header-columns-shard-{i}", **NEUTRAL, **stated(of=w),
                                       **shard_containers(packs[:1])))
    return packs


def coded_sources(work):
    """``[(arrays, meta)]`` of the origin-runs maker's coded shards, each read raw from the file it wrote."""
    import json
    import runpy
    from dmipy_replay.replay.container import read_safetensors

    _, paths = runpy.run_path(str(HERE.parent / "origin_runs" / "make_fixture.py"))["build_shards"](work, "coded")
    out = []
    for path in paths:
        arrays, header = read_safetensors(str(path))
        out.append((arrays, json.loads(header["rpk"])))
    return out


def neutral_meta(meta):
    meta = copy.deepcopy(meta)
    meta.update(NEUTRAL)
    meta["provenance"] = dict(meta["provenance"], code=dict(NEUTRAL_CODE))
    meta["provenance"].pop("run", None)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--writer-checkout", required=True, help="the shard writer's checkout")
    ap.add_argument("--writer-package", required=True, help="the shard writer's import name")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--work", required=True, help="an empty scratch directory for the coded set's inline shards")
    a = ap.parse_args(argv)
    os.environ["DMIPY_SIM_RUN_DIR"] = ""                             # no run record of the build on this machine
    sys.path[:0] = [str(Path(a.writer_checkout).resolve()), str(ROOT)]
    wc = importlib.import_module(f"{a.writer_package}.weight_column")
    out = Path(a.out)
    sources = [({k: v for k, v in pk.arrays.items() if v is not None}, pk.meta) for pk in build_packs()]
    sources += coded_sources(Path(a.work))
    sums = []
    for name, (arrays, meta) in zip(PLAIN + CODED, sources):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        columns = wc.write_within_budget(out / name, arrays, neutral_meta(meta), wc.SHARD_HEADER_BUDGET)
        if not columns:
            raise SystemExit(f"{name}: the shard writer moved no metadata column")
        sums.append(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    (out / "SHA256SUMS").write_text("".join(sums))
    print("".join(sums), end="")


if __name__ == "__main__":
    main()
