"""Field-unit seconds in the versioned field-walk certificate."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay import read_rpk
from dmipy_sim.coefficient_walk import CoefficientWalk
from dmipy_sim.replay.container import write_rpk
from tests.data.field_roundoff.make_fixture import fixture_pack, fixture_walk


@pytest.fixture
def x64_walk(x64):
    return fixture_walk()


def test_versioned_field_roundoff_is_written_and_required(x64_walk, tmp_path):
    path = tmp_path / "field.rpk"
    fixture_pack(x64_walk, str(path))
    pack = read_rpk(str(path))
    block = pack.meta["walk_params"]["block"]
    assert block["precision"] == "float64"
    assert block["field_roundoff_version"] == 1
    term = pack.fidelity["terms"]["field_roundoff"]
    assert term["n_walkers"] == pack.n_walkers
    row = term["per_voxel"]["0"]
    assert row["n_walkers"] == pack.n_walkers
    for family in ("iso", "aniso"):
        assert 0 < row[f"{family}_mean"] < row[f"{family}_max"]

    missing = deepcopy(pack.meta)
    del missing["fidelity"]["terms"]["field_roundoff"]
    invalid = tmp_path / "invalid.rpk"
    with pytest.raises(ValueError, match="field_roundoff_missing"):
        write_rpk(invalid, pack.arrays, missing)
    assert not invalid.exists()
    with pytest.raises(ValueError, match="field_roundoff_missing"):
        fixture_pack(replace(x64_walk, field_roundoff=None))

    del missing["walk_params"]["block"]["field_roundoff_version"]
    legacy = tmp_path / "legacy.rpk"
    write_rpk(legacy, pack.arrays, missing)
    assert read_rpk(str(legacy)).fidelity == missing["fidelity"]


def test_x64_roundoff_uses_the_walks_squared_increments(x64_walk, tmp_path):
    walked = x64_walk
    n = walked.n_blocks * walked.reads_per_block
    u = np.finfo(np.float64).eps / 2
    gamma = lambda k: k * u / (1 - k * u)
    per_channel = gamma(n + 4) * np.sqrt(n * walked.qv_field / (1 - gamma(n + 11)))
    names = walked.field_basis.channel_names
    expected = np.stack([per_channel[..., [name.startswith(prefix) for name in names]].max(axis=-1)
                         for prefix in ("iso_", "aniso_")], axis=-1)
    np.testing.assert_allclose(walked.field_roundoff, expected, rtol=2e-7, atol=0)
    path = tmp_path / "field.walk"
    walked.save(path)
    restored = CoefficientWalk.load(path)
    np.testing.assert_array_equal(restored.field_roundoff, walked.field_roundoff)
    selected = restored.take([2, 0, 1])
    pack = fixture_pack(selected)
    row = pack.fidelity["terms"]["field_roundoff"]["per_voxel"]["0"]
    for i, family in enumerate(("iso", "aniso")):
        values = walked.field_roundoff[[2, 0, 1], 0, i]
        assert row[f"{family}_mean"] == pytest.approx(values.mean(), rel=1e-12, abs=0)
        assert row[f"{family}_max"] == values.max()


def test_reader_opens_writer_made_field_roundoff_fixture():
    path = Path(__file__).parents[1] / "data" / "field_roundoff" / "field_roundoff.rpk"
    expected, _ = path.with_suffix(".sha256").read_text().split()
    assert sha256(path.read_bytes()).hexdigest() == expected
    pack = read_rpk(str(path))
    assert pack.meta["walk_params"]["block"]["field_roundoff_version"] == 1
    row = pack.fidelity["terms"]["field_roundoff"]["per_voxel"]["0"]
    assert 0 < row["iso_mean"] < row["iso_max"]
    assert 0 < row["aniso_mean"] < row["aniso_max"]
