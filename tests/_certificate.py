"""The opt-in a test passes to dmipy-replay's readers for a pack it built itself.

dmipy-replay 0.3 refuses a pack whose header states no per-voxel certificate (``columnar_fidelity_absent``) unless the
reader is given ``allow_uncertified=True``; most packs a test builds state none. ``OPT_IN`` is that keyword for a reader
that takes it and nothing for one that does not (dmipy-replay 0.2), so ``read_rpk(path, **OPT_IN)`` reads the same pack
on both."""
from dmipy_replay import read_rpk

from dmipy_sim.replay.container import _certificate_kw

OPT_IN = _certificate_kw(read_rpk, True)
