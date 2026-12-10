"""Build the fidelity test packs from the checked-in coefficient walk.

Run from the simulator checkout with its test dependencies installed:
`python tests/data/replay_fidelity/make_fixture.py MODE OUTPUT`.
The `gridded` mode writes the reference bytes with only build identity removed; `gridded-measured` the same pack
with the measured certificate (`fidelity="measured"`, read on the walk's raw subset).
Run that mode with the reference revision's simulator on PYTHONPATH to regenerate
the reference digest. The `whole-cell` mode writes a normal pack for reader tests.
"""
import argparse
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


def write_gridded(path, fidelity="derived"):
    import numpy as np
    from dmipy_replay.phantom import Grid
    from dmipy_sim.replay.container import write_rpk

    walk = load_walk()
    lo = np.asarray(walk.spec.domain.box_min)
    hi = np.asarray(walk.spec.domain.box_max)
    shape = (2, 2, 1)
    sizes = (hi - lo) / shape
    grid = Grid(shape=shape, voxel_size_m=sizes, origin_m=lo + sizes / 2)
    pack = build_pack(walk, voxel_grid=grid, fidelity=fidelity)
    provenance = {k: v for k, v in pack.meta["provenance"].items() if k != "code"}
    meta = dict(pack.meta, provenance=provenance)
    write_rpk(path, {k: v for k, v in pack.arrays.items() if v is not None}, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gridded", "gridded-measured", "whole-cell"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "gridded":
        write_gridded(args.output)
    elif args.mode == "gridded-measured":
        write_gridded(args.output, fidelity="measured")
    else:
        build_pack(load_walk(), out_path=str(args.output))
    print(sha256(args.output.read_bytes()).hexdigest(), args.output.name)
