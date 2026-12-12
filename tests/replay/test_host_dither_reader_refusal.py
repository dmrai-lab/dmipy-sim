"""A pack whose header states a feature its reader does not implement is refused by name on the read path.

The writer states ``meta["requires"]`` for a dithered pack (``host_dither/1``) and for a linked one
(``linked_channels/1``) -- see ``dmipy_sim/replay/host_dither.py``. A reader past its feature gate refuses such a
pack when its header is opened, with ``feature_not_supported`` naming the feature, instead of reading it wrong (a
dithered code read without subtracting the dither, a linked channel dropped, both give a plausible number, not an
error). A pack with neither feature states no ``requires`` and opens as before.

The walks are ``tests/data/host_dither/`` (``make_fixtures.py`` beside them; their sha256 checked here).
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data" / "host_dither"
WALK_SHA256 = {
    "cell_walk": "061895e5525e4e743ab080b5f29262a79e5f02913407fb151973bda4b4a5b899",
}


def _fixtures():
    import sys
    sys.path.insert(0, str(DATA))
    import make_fixtures
    return make_fixtures


@lru_cache(maxsize=None)
def walk_of(name="cell_walk"):
    from dmipy_sim.coefficient_walk import CoefficientWalk

    path = DATA / f"{name}.safetensors"
    assert sha256(path.read_bytes()).hexdigest() == WALK_SHA256[name], f"{path} is not the committed fixture"
    return CoefficientWalk.load(str(path))


def _written(name, **kw):
    """A pack built by this repository's writer and written to ``name`` through its normal assembly path."""
    return _fixtures().build(walk_of(), "derived", out_path=name, **kw)


def _assert_refused_by_name(path, features, monkeypatch):
    from dmipy_replay import read_rpk
    from dmipy_replay.replay import features as reader_features

    monkeypatch.setattr(reader_features, "SUPPORTED_FEATURES", reader_features.SUPPORTED_FEATURES.difference(features))
    with pytest.raises(ValueError) as exc:
        read_rpk(str(path))
    refusal = exc.value
    assert getattr(refusal, "name", "") == "feature_not_supported", str(refusal)
    assert getattr(refusal, "features", ()) == tuple(features), str(refusal)
    for feature in features:
        assert feature in str(refusal)


def test_reader_refuses_a_dithered_pack_by_name(tmp_path, monkeypatch):
    """A dithered pack's header requires ``host_dither/1``; the reader refuses it with ``feature_not_supported``."""
    from dmipy_sim.replay.host_dither import FEATURE_HOST_DITHER

    pack = _written(str(tmp_path / "dithered.rpk"), host_dither=True)
    assert pack.meta["requires"] == [FEATURE_HOST_DITHER]
    _assert_refused_by_name(tmp_path / "dithered.rpk", [FEATURE_HOST_DITHER], monkeypatch)


def test_reader_refuses_a_linked_pack_by_name(tmp_path, monkeypatch):
    """A linked pack's header requires ``linked_channels/1``; the reader refuses it with ``feature_not_supported``."""
    from dmipy_sim.replay.host_dither import FEATURE_LINKED_CHANNELS

    pack = _written(str(tmp_path / "linked.rpk"), link_field=True)
    assert pack.meta["requires"] == [FEATURE_LINKED_CHANNELS]
    _assert_refused_by_name(tmp_path / "linked.rpk", [FEATURE_LINKED_CHANNELS], monkeypatch)


def test_reader_refuses_a_dithered_and_linked_pack_naming_both(tmp_path, monkeypatch):
    """A pack with both features lists both; the refusal names each."""
    from dmipy_sim.replay.host_dither import FEATURE_HOST_DITHER, FEATURE_LINKED_CHANNELS

    pack = _written(str(tmp_path / "both.rpk"), host_dither=True, link_field=True)
    assert pack.meta["requires"] == [FEATURE_HOST_DITHER, FEATURE_LINKED_CHANNELS]
    _assert_refused_by_name(tmp_path / "both.rpk", [FEATURE_HOST_DITHER, FEATURE_LINKED_CHANNELS], monkeypatch)


def test_reader_opens_a_pack_with_neither_feature(tmp_path):
    """A plain writer-made pack opens under the strict reader."""
    from dmipy_replay import read_rpk

    pack = _written(str(tmp_path / "plain.rpk"))
    assert "requires" not in pack.meta
    opened = read_rpk(str(tmp_path / "plain.rpk"))
    assert opened.meta["id"] == pack.meta["id"]
    assert set(opened.arrays.keys()) == {k for k, v in pack.arrays.items() if v is not None}
