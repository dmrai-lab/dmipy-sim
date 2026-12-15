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
    assert block["field_roundoff_version"] == 2
    term = pack.fidelity["terms"]["field_roundoff"]
    assert term["version"] == 2 and term["backend"] == "jax"
    assert set(term["components"]) == {"read", "projection", "accumulation"}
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


def test_x64_roundoff_is_the_version_2_total_of_the_three_components(x64_walk, tmp_path):
    from dmipy_sim.engine.field_roundoff import _accumulation_bound_channels, field_roundoff_v2
    walked = x64_walk
    n = walked.n_blocks * walked.reads_per_block
    u = np.finfo(np.float64).eps / 2
    gamma = lambda k: k * u / (1 - k * u)
    per_channel = gamma(n + 4) * np.sqrt(n * walked.qv_field / (1 - gamma(n + 11)))
    names = walked.field_basis.channel_names
    acc = np.stack([per_channel[..., [name.startswith(prefix) for name in names]].max(axis=-1)
                    for prefix in ("iso_", "aniso_")], axis=-1)
    # version 2: the stored bound is the accumulation component plus the read and projection components
    expected = field_roundoff_v2(walked.qv_field, n, names, walked.field_roundoff_model, counted_wall_band=False)
    np.testing.assert_array_equal(walked.field_roundoff, expected)
    assert np.all(walked.field_roundoff > acc)          # read and projection add to version 1's bound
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
    assert pack.meta["walk_params"]["block"]["field_roundoff_version"] == 2
    term = pack.fidelity["terms"]["field_roundoff"]
    assert term["version"] == 2 and set(term["components"]) == {"read", "projection", "accumulation"}
    assert len(term["l1_M"]["0"]) == pack.meta["compression"]["channels"]["susc_field_basis"]["K"]
    row = term["per_voxel"]["0"]
    assert 0 < row["iso_mean"] < row["iso_max"]
    assert 0 < row["aniso_mean"] < row["aniso_max"]


def _rows(bounds, labels, weights=None, **kw):
    from dmipy_sim.replay.field_roundoff import field_roundoff_term
    return field_roundoff_term(bounds, labels, weights, **kw)


def test_term_mean_is_the_weighted_mean_the_replay_signal_uses():
    rng = np.random.default_rng(0)
    bounds = rng.uniform(1e-12, 1e-9, (12, 2))
    labels = np.array([0] * 7 + [3] * 5)
    weights = rng.uniform(0.1, 2.0, 12).astype(np.float32).astype(np.float64)
    term = _rows(bounds, labels, weights)
    assert term["weights"] == "spin_weights"
    for voxel in (0, 3):
        rows = labels == voxel
        row = term["per_voxel"][str(voxel)]
        assert row["weight_sum"] == pytest.approx(weights[rows].sum(), rel=1e-12)
        for i, family in enumerate(("iso", "aniso")):
            exact = (weights[rows] * bounds[rows, i]).sum() / weights[rows].sum()
            assert exact <= row[f"{family}_mean"] <= exact * (1 + 1e-12)          # an upper enclosure of the weighted mean
            assert row[f"{family}_mean"] <= row[f"{family}_max"]
            assert abs(row[f"{family}_mean"] - bounds[rows, i].mean()) > 1e-3 * exact    # not the unweighted mean


def test_uniform_weights_make_weighted_and_unweighted_means_coincide():
    rng = np.random.default_rng(1)
    bounds, labels = rng.uniform(1e-12, 1e-9, (10, 2)), np.array([1] * 6 + [2] * 4)
    plain, scaled = _rows(bounds, labels), _rows(bounds, labels, np.full(10, 0.25))
    assert plain["weights"] == "uniform"
    for voxel in ("1", "2"):
        for key in ("iso_mean", "aniso_mean", "iso_max", "aniso_max"):
            assert scaled["per_voxel"][voxel][key] == pytest.approx(plain["per_voxel"][voxel][key], rel=1e-12, abs=0)


def test_pack_term_uses_the_stored_spin_weights(x64_walk):
    weights = np.linspace(0.5, 2.0, x64_walk.n_walkers)
    pack = fixture_pack(replace(x64_walk, weights=weights))
    stored = pack.arrays["spin_weights"].astype(np.float64)
    term = pack.fidelity["terms"]["field_roundoff"]
    assert term["weights"] == "spin_weights"
    row = term["per_voxel"]["0"]
    assert row["weight_sum"] == pytest.approx(stored.sum(), rel=1e-12)
    for i, family in enumerate(("iso", "aniso")):
        exact = (stored * x64_walk.field_roundoff[:, 0, i]).sum() / stored.sum()
        assert exact <= row[f"{family}_mean"] <= exact * (1 + 1e-12)


def test_shard_pooling_is_weighted_and_a_reweighted_merge_is_bounded_by_the_maximum():
    from dmipy_sim.replay.field_roundoff import combine_roundoff
    a = _rows(np.array([[1.0, 1.0], [3.0, 3.0]]), np.zeros(2, np.int64), np.array([1.0, 1.0]))
    b = _rows(np.array([[5.0, 5.0], [9.0, 9.0]]), np.zeros(2, np.int64), np.array([3.0, 1.0]))
    pooled = combine_roundoff([a, b], windows=False)["per_voxel"]["0"]
    assert pooled["iso_mean"] == pytest.approx((1 + 3 + 15 + 9) / 6, rel=1e-12)
    assert pooled["weight_sum"] == pytest.approx(6.0)
    reweighted = combine_roundoff([a, b], windows=False, renormalised=True)
    assert reweighted["weights"] == "union_renormalised"
    assert reweighted["per_voxel"]["0"]["iso_mean"] == reweighted["per_voxel"]["0"]["iso_max"] == 9.0


def test_whole_cell_pack_has_one_voxel_whatever_the_walk_was_labelled_by(x64_walk):
    n = x64_walk.n_walkers
    labelled = replace(x64_walk, start_voxel=np.arange(n) % 3)
    term = fixture_pack(labelled).fidelity["terms"]["field_roundoff"]
    assert list(term["per_voxel"]) == ["0"] and term["per_voxel"]["0"]["n_walkers"] == n


def test_gridded_pack_term_is_by_the_grids_voxels_and_refuses_foreign_labels(x64_walk):
    from dmipy_replay.phantom.grid import Grid
    from dmipy_sim.replay.bank import build_replay_pack
    # two voxels along x spanning the starts (walkers start in unwrapped periodic images, beyond the cell's box)
    grid = Grid(shape=(2, 1, 1), voxel_size_m=(6e-6, 14e-6, 8.8e-6), origin_m=(-3e-6, 0.0, 0.0), attach="substrate")
    ijk, inside = grid.bin(x64_walk.position_coeffs[:, 0, 0, :])
    assert inside.all()
    labels = np.ravel_multi_index(ijk.T, grid.shape)
    kw = dict(id="gridded", license="CC0-1.0", citation="test", K=4, susc_path_K=4, position_container=None,
              field_container=None, device="numpy", voxel_grid=grid)
    term = build_replay_pack(replace(x64_walk, start_voxel=labels), **kw).fidelity["terms"]["field_roundoff"]
    for voxel in np.unique(labels):
        assert term["per_voxel"][str(voxel)]["n_walkers"] == int((labels == voxel).sum())
    with pytest.raises(ValueError, match="start_voxel labels are not the C-order voxels"):
        build_replay_pack(replace(x64_walk, start_voxel=(labels + 1) % 2), **kw)


def test_weighted_columns_are_serialised_per_voxel_over_their_active_walkers():
    bounds = np.array([[1.0, 2.0]] * 4) * 1e-12
    columns = np.zeros((4, 2, 2))
    columns[:, 0] = [[1, 1], [2, 2], [3, 3], [4, 4]]
    columns[2:, 1] = [[7, 7], [9, 9]]
    active = np.array([[1, 0], [1, 0], [1, 1], [1, 1]], bool)
    term = _rows(bounds, np.array([0, 0, 1, 1]), columns=columns, active=active)
    assert "columns" not in {c for c in term["per_voxel"]["0"] if c == "1"}
    assert set(term["per_voxel"]["0"]["columns"]) == {"0"}
    assert set(term["per_voxel"]["1"]["columns"]) == {"0", "1"}
    assert term["per_voxel"]["1"]["columns"]["1"]["iso_max"] == 9.0
    assert term["per_voxel"]["1"]["columns"]["1"]["n_walkers"] == 2
    with pytest.raises(ValueError, match="column bounds"):
        _rows(bounds, np.array([0, 0, 1, 1]), columns=-columns, active=active)


def test_pooled_absent_reasons_do_not_depend_on_shard_order():
    """Two shards stating different reasons for an absent column pool to the same bytes in either order (a merge's
    identity must not depend on shard order); a reason already pooled is not duplicated."""
    import json
    from dmipy_sim.replay.field_roundoff import _pool_columns
    a = {"c3": {"absent": "hybrid read has no absolute-term block"}}
    b = {"c3": {"absent": "backend reported no column bound"}}
    ab = _pool_columns([a, b], False)
    ba = _pool_columns([b, a], False)
    assert json.dumps(ab, sort_keys=True) == json.dumps(ba, sort_keys=True)
    assert ab["c3"]["absent"] == "backend reported no column bound; hybrid read has no absolute-term block"
    again = _pool_columns([ab, a], False)
    assert again == ab
    one = _pool_columns([a, a], False)
    assert one["c3"]["absent"] == "hybrid read has no absolute-term block"
