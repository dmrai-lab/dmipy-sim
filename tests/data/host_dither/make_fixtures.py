"""Make the host-dither test fixtures (``tests/replay/test_host_dither.py``).

Two walks of a periodic cell of four myelinated cylinders along z, with the closed-form field read in the walk
(``HollowCylinderField``, the twelve field channels), saved with ``CoefficientWalk.save``:

- ``cell_walk.safetensors``: 64 walkers seeded in the extra-axonal pool and the exchanging lumens (the stock cell of
  ``tests/replay/test_weighted_field.py``). Every walker reads the field outside every sheath, so the three linked
  pairs hold to float32 rounding.
- ``sheath_walk.safetensors``: 64 walkers seeded in the extra-axonal pool and the sheaths (myelin water diffusing at a
  tenth of D). The sheath walkers read the field inside a sheath, where the linked identity does not hold.
- ``lumen_walk.safetensors``: 64 walkers seeded in the extra-axonal pool and the lumens of the sheathed axons. A lumen
  reads its own sheath's uniform anisotropic field on ``aniso_G_xx`` and ``aniso_G_yy`` alike and nothing on ``iso_P``,
  so those two pairs break at the constant mode alone; ``aniso_G_xy`` holds.

``baseline`` mode writes ``baseline.json``: the sha256 of every array and of the compression record (without its
precision tiers) of the packs the writer builds from the two walks. Run it on the reference writer with the current
compression metadata and without host dither; the test checks that disabling host dither writes those bytes.

``reader OUT_DIR`` writes the packs a reader of the host dither and the linked channels opens, each by the writer's
own path (``build_replay_pack(out_path=)``) from the committed walks, with their sha256 in ``OUT_DIR/SHA256SUMS``:
``READER_PACKS`` below.

usage: ``python tests/data/host_dither/make_fixtures.py walks [NAME ...]|baseline|reader OUT_DIR``
"""
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

#: The builds the baseline records, by name: the build_replay_pack keywords beside the walk and its envelope.
BUILDS = {
    "derived": {},
    "ranges": dict(position_container=((3, 12),), field_container=((2, 10), (4, 16))),
    "native8": dict(position_container=((3, 8),), field_container=8),
}
WALKS = ("cell_walk", "sheath_walk")
#: The reader's packs: name -> (walk, build, host_dither, link_field).
READER_PACKS = {
    "cell_dither_linked": ("cell_walk", "derived", True, True),      # three pairs linked, both channels dithered
    "cell_dither_6ch": ("cell_walk", "derived", True, False),        # the same walk, six channels stored, dithered
    "cell_plain": ("cell_walk", "derived", False, False),            # the same walk as the base writer stores it
    "lumen_dither_linked": ("lumen_walk", "derived", True, True),    # aniso_G_xy linked, xx / yy refused and stored
    "cell_dither_linked_native8": ("cell_walk", "native8", True, True),   # single-depth 8-bit field, int8 codes
}


def sheath_cell():
    """The cell of ``tests/replay/test_weighted_field.py`` with its sheaths holding diffusing myelin water, seeded."""
    from dmipy_sim import Compartments, Pool
    from dmipy_sim.geometry import PackedMyelinatedCylinders
    from tests.replay.test_weighted_field import CENTRES, D, L, OUTER, RATIO

    return PackedMyelinatedCylinders(OUTER * RATIO, RATIO, CENTRES, L, N_max=4, kappa_inner=0., kappa_outer=np.zeros(4),
                                     compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=D / 10), extra=Pool(D=D)),
                                     split_lumens=True, seed_pools=("extra", "myelin"))


def lumen_cell():
    """The cell of ``tests/replay/test_weighted_field.py`` with the sheathed axons' lumens seeded and dry sheaths."""
    from dmipy_sim import Compartments, Pool
    from dmipy_sim.geometry import PackedMyelinatedCylinders
    from tests.replay.test_weighted_field import CENTRES, D, L, OUTER, RATIO

    return PackedMyelinatedCylinders(OUTER * RATIO, RATIO, CENTRES, L, N_max=4, kappa_inner=0., kappa_outer=np.zeros(4),
                                     compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=0.), extra=Pool(D=D)),
                                     split_lumens=True, seed_pools=("extra", "intra_sealed"))


def make_walks(names=None):
    from tests.replay.test_weighted_field import run_walk

    for name, geometry in (("cell_walk", None), ("sheath_walk", sheath_cell()), ("lumen_walk", lumen_cell())):
        if names and name not in names:
            continue
        walk, _ = run_walk(geometry=geometry, n=64)
        walk.save(str(HERE / f"{name}.safetensors"))
        print(name, sha256((HERE / f"{name}.safetensors").read_bytes()).hexdigest())


def envelope_of(walk):
    from tests._envelope import walk_envelope

    return walk_envelope(of=walk.spec)


def pack_digests(pack):
    """``{array name: sha256}`` of a pack's arrays (dtype, shape and bytes) and the sha256 of its compression record
    without the precision tiers (a reading of the certificate's floor, not of the coding)."""
    out = {}
    for k, v in sorted(pack.arrays.items()):
        a = np.ascontiguousarray(np.asarray(v))
        out[k] = sha256(f"{a.dtype.str}|{a.shape}|".encode() + a.tobytes()).hexdigest()
    comp = {k: v for k, v in pack.meta["compression"].items() if k != "precision_tiers"}
    out["meta.compression"] = sha256(json.dumps(comp, sort_keys=True, default=str).encode()).hexdigest()
    return out


def build(walk, name, **kw):
    from dmipy_sim.replay.bank import build_replay_pack

    return build_replay_pack(walk, id="host-dither-fixture", license="CC0-1.0", citation="test fixture",
                             envelope=envelope_of(walk), **BUILDS[name], **kw)


def make_baseline():
    import dmipy_sim
    from dmipy_sim.coefficient_walk import CoefficientWalk

    out = dict(dmipy_sim=str(Path(dmipy_sim.__file__).parent), packs={})
    for w in WALKS:
        walk = CoefficientWalk.load(str(HERE / f"{w}.safetensors"))
        for b in BUILDS:
            out["packs"][f"{w}/{b}"] = pack_digests(build(walk, b))
    del out["dmipy_sim"]
    (HERE / "baseline.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("baseline from", dmipy_sim.__file__)


def make_reader(out_dir):
    from dmipy_sim.coefficient_walk import CoefficientWalk

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, (w, b, dither, link) in READER_PACKS.items():
        walk = CoefficientWalk.load(str(HERE / f"{w}.safetensors"))
        path = out / f"{name}.rpk"
        build(walk, b, host_dither=dither, link_field=link, out_path=str(path))
        sums.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("\n".join(sums))


if __name__ == "__main__":
    if sys.argv[1] == "walks":
        make_walks(sys.argv[2:])
    elif sys.argv[1] == "reader":
        make_reader(sys.argv[2])
    else:
        {"baseline": make_baseline}[sys.argv[1]]()
