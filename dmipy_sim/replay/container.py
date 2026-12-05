"""The ``.rpk`` container on the producer's side (RPK.md 12): :func:`write_rpk` writes a pack's tensors and metadata,
:func:`save_pack` writes a pack, :func:`read_pack` reads one back. The file is dmipy-replay's safetensors container
(:func:`dmipy_replay.replay.container.write_safetensors`), the metadata under the ``"rpk"`` header key."""
import inspect
import json

from dmipy_replay.replay.container import write_safetensors

__all__ = ["write_rpk", "save_pack", "read_pack"]


def write_rpk(path, arrays, metadata):
    """Write a replay pack: ``arrays`` (name -> ndarray, or a list of ndarrays stored as their concatenation along the
    first axis, as a merge stores its shards' tensors) as safetensors tensors, ``metadata`` (a dict) serialised to JSON
    under the ``"rpk"`` header key: byte for byte what ``safetensors.numpy.save_file`` writes for the contiguous arrays,
    streamed into a sibling file that replaces ``path`` once complete, so a pack mapped from ``path`` keeps reading the
    file it was mapped from (:func:`~dmipy_replay.replay.container.write_safetensors`)."""
    write_safetensors(path, arrays, {"rpk": json.dumps(dict(metadata))})


def save_pack(pack, path):
    """Write ``pack`` (a :class:`~dmipy_replay.replay.replay.ReplayPack`) to a ``.rpk`` file at ``path`` and make the file
    the pack's source; returns ``path``."""
    write_rpk(path, {k: v for k, v in pack.arrays.items() if v is not None}, pack.meta)
    pack.source = str(path)
    return path


def read_pack(path, *, allow_uncertified=False):
    """Read the local ``.rpk`` file at ``path`` with dmipy-replay's :func:`~dmipy_replay.read_rpk`.

    dmipy-replay 0.3 refuses a pack whose header states no per-voxel certificate (``meta.fidelity.per_voxel`` with
    its floor and grid; ``ValueError: columnar_fidelity_absent``) unless the reader is given
    ``allow_uncertified=True``. Most packs this library writes state none -- a walk's pack, a shard, a merge of such
    shards -- so dmipy-sim opts in where it reads back a pack it has just built itself, and leaves the default,
    strict, where it reads a pack its caller supplied. ``allow_uncertified`` is passed on only to a reader that
    takes it: dmipy-replay 0.2 has no such check and no such keyword, and there the pack is read as before,
    whatever ``allow_uncertified`` says."""
    from dmipy_replay import read_rpk
    return read_rpk(path, **_certificate_kw(read_rpk, allow_uncertified))


def _certificate_kw(reader, allow_uncertified):
    """``{"allow_uncertified": ...}`` for a ``reader`` (:func:`~dmipy_replay.read_rpk`,
    :meth:`~dmipy_replay.ReplayPack.load`, ...) that checks a pack's certificate, ``{}`` for one that does not
    (dmipy-replay 0.2)."""
    return {"allow_uncertified": bool(allow_uncertified)} if "allow_uncertified" in inspect.signature(reader).parameters else {}
