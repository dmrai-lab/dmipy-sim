"""Build the fidelity test packs from the checked-in coefficient walk.

Run from the simulator checkout with its test dependencies installed:
`python tests/data/replay_fidelity/make_fixture.py MODE OUTPUT`.
The `gridded` mode writes the reference bytes with only build identity removed; `gridded-measured` the same pack
with the measured certificate (`fidelity="measured"`, read on the walk's raw subset).
Run that mode with the reference revision's simulator on PYTHONPATH to regenerate
the reference digest. The `whole-cell` mode writes a normal pack for reader tests.
The `consolidation-inputs INPUTS` mode writes two shards and their grid. The
`consolidated OUTPUT --inputs INPUTS` mode hashes their assembled layout.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path

WALK_PATH = Path(__file__).resolve().parents[1] / "host_dither" / "cell_walk.safetensors"
WALK_SHA256 = "061895e5525e4e743ab080b5f29262a79e5f02913407fb151973bda4b4a5b899"


def load_walk():
    from dmipy_sim.coefficient_walk import CoefficientWalk

    assert sha256(WALK_PATH.read_bytes()).hexdigest() == WALK_SHA256
    return CoefficientWalk.load(str(WALK_PATH))


def build_pack(walk, **kwargs):
    from dmipy_sim.replay.bank import build_replay_pack
    from tests._envelope import walk_envelope

    return build_replay_pack(walk, id="fixture/replay-fidelity", license="CC0-1.0", citation="test fixture",
                             envelope=walk_envelope(of=walk.spec), **kwargs)


def cell_grid(walk, shape):
    import numpy as np
    from dmipy_replay.phantom import Grid

    lo = np.asarray(walk.spec.domain.box_min)
    hi = np.asarray(walk.spec.domain.box_max)
    sizes = (hi - lo) / shape
    return Grid(shape=shape, voxel_size_m=sizes, origin_m=lo + sizes / 2)


def write_without_code(path, pack):
    from dmipy_sim.replay.container import write_rpk

    provenance = {k: v for k, v in pack.meta["provenance"].items() if k != "code"}
    meta = dict(pack.meta, provenance=provenance)
    write_rpk(path, {k: v for k, v in pack.arrays.items() if v is not None}, meta)


def write_gridded(path, fidelity="derived"):
    walk = load_walk()
    pack = build_pack(walk, voxel_grid=cell_grid(walk, (2, 2, 1)), fidelity=fidelity)
    write_without_code(path, pack)


def write_consolidation_inputs(path):
    """Make two shards from disjoint rows of the verified walk, with one contact plan."""
    from dataclasses import replace

    import numpy as np
    from dmipy_sim.replay.bank import plan_contact_container
    from tests._envelope import walk_envelope

    path.mkdir()
    walk = load_walk().window(0)
    grid = cell_grid(walk, (4, 4, 1))
    envelope = walk_envelope(of=walk.spec)
    layout = plan_contact_container(walk, n_walkers=walk.n_walkers, envelope=envelope, K=3, blt_temporal_K=3)
    for i, rows in enumerate(np.array_split(np.arange(walk.n_walkers), 2)):
        shard = replace(walk.take(rows), first_walker=walk.first_walker + int(rows[0]))
        pack = build_pack(shard, voxel_grid=grid, K=3, blt_container=layout, blt_temporal_K=3,
                          position_container=((3, 16),), field_container=16)
        write_without_code(path / f"shard-{i}.rpk", pack)
    (path / "grid.json").write_text(json.dumps(grid.to_meta()))


def consolidated_digest(inputs, out):
    """Digest every published layout file, with paths framed and resumable scratch excluded."""
    from dmipy_replay.phantom import Grid
    from dmipy_sim.replay.consolidate import consolidate_shard_set, verify_shard_set

    grid = Grid.from_meta(json.loads((inputs / "grid.json").read_text()))
    paths = sorted(inputs.glob("shard-*.rpk"))
    assert len(paths) == 2
    manifest, _ = consolidate_shard_set(paths, out, grid=grid, id="fixture/consolidated", sub=(2, 2, 1),
                                        state_dir=out.with_name(out.name + "-state"))
    fid = manifest["meta"]["fidelity"]
    budget = fid["contact_budget"]
    assert 0 < fid["err_surface_quantisation"] <= budget["limit"]
    assert budget["F_planned"] > 0 and budget["F_measured"] > 0
    assert budget["limit"] == budget["budget"] * min(budget["F_measured"], budget["F_planned"])
    verify_shard_set(out)
    digest = sha256()
    for file in sorted(p for p in out.rglob("*") if p.is_file()):
        digest.update(file.relative_to(out).as_posix().encode() + b"\0")
        digest.update(sha256(file.read_bytes()).digest())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gridded", "gridded-measured", "whole-cell", "consolidation-inputs", "consolidated"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.mode == "gridded":
        write_gridded(args.output)
    elif args.mode == "gridded-measured":
        write_gridded(args.output, fidelity="measured")
    elif args.mode == "whole-cell":
        build_pack(load_walk(), out_path=str(args.output))
    elif args.mode == "consolidation-inputs":
        write_consolidation_inputs(args.output)
    else:
        if args.inputs is None:
            parser.error("consolidated requires --inputs")
        print(consolidated_digest(args.inputs, args.output))
    if args.output.is_file():
        print(sha256(args.output.read_bytes()).hexdigest(), args.output.name)
