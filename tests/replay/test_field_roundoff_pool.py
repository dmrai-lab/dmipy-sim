"""The composition rule of the field roundoff record under a merge (``replay.field_roundoff.combine_roundoff``).

Synthetic version 2 records, so every value is known: the shards differ in their walkers (counts, bounds), in their read
cadence (the count of the block-moment stage and ``n_terms``) and, in the refusal tests, in one model constant at a
time. The pooled per-voxel mean is recomputed here independently as the count-weighted (or weight-sum-weighted) mean
of the shards' means. The stage counts and mode norms take maxima, and every model constant must agree."""
from copy import deepcopy

import numpy as np
import pytest

from dmipy_sim.replay.field_roundoff import combine_roundoff

FAMILIES = ("iso", "aniso")
CHANNELS = ("iso_local", "aniso_G_xx")


def _model(block_moments_n, n_terms, l1=(0.5, 0.25)):
    """One shard's pack-level record, as ``field_roundoff_model`` writes it, at the given read cadence."""
    return dict(
        version=2, backend="jax",
        components=dict(
            read=dict(rho={c: 1e-4 for c in CHANNELS}, source="closed_form", basis="sup_over_substrate"),
            projection=dict(c_P=3e-7, delta_M=1e-7, u_p=6e-8, form="sup", F={c: 2.0 for c in CHANNELS}),
            accumulation=dict(u_a=2.0 ** -24, n_terms=n_terms, form="cpu_gamma_sqrtNQ", stages=[
                dict(name="block_moments", n=block_moments_n, precision="float32", absolute_sum="from Q", c_j=[3, 4, 5, 6]),
                dict(name="ring_projection", n=64, precision="float32", absolute_sum="table x moments"),
                dict(name="window_accumulator", n=1, precision="float32", absolute_sum="rings")])),
        l1_M={"0": list(l1)})


def _row(count, iso, aniso, weight_sum=None):
    """One voxel's row: the means ``iso`` / ``aniso`` and a maximum 50 % above them."""
    return dict(n_walkers=count, weight_sum=float(count if weight_sum is None else weight_sum),
                iso_mean=iso, iso_max=1.5 * iso, aniso_mean=aniso, aniso_max=1.5 * aniso)


def _record(model, rows, weights="uniform"):
    return dict(model, n_walkers=sum(r["n_walkers"] for r in rows.values()), weights=weights, per_voxel=rows)


#: three shards of unequal walker counts and of three read cadences (the block-moment stage sums 1, 2 and 4 intervals)
COUNTS, ISO, ANISO, CADENCE = (10, 30, 60), (3e-6, 9e-6, 1e-6), (2e-6, 1e-6, 8e-6), (1, 2, 4)


def _shards(counts=COUNTS):
    return [_record(_model(n, 8 * n + 1), {"0": _row(c, i, a), "1": _row(2 * c, a, i)})
            for c, i, a, n in zip(counts, ISO, ANISO, CADENCE)]


def _count_weighted(values, counts):
    return float(np.average(values, weights=counts))


def test_shards_with_different_accumulation_values_pool_to_the_count_weighted_mean():
    shards = _shards()
    pooled = combine_roundoff(shards, windows=False)
    for voxel, (a_values, b_values, factor) in {"0": (ISO, ANISO, 1), "1": (ANISO, ISO, 2)}.items():
        counts = [factor * c for c in COUNTS]
        row = pooled["per_voxel"][voxel]
        assert row["n_walkers"] == sum(counts) and row["weight_sum"] == pytest.approx(sum(counts))
        for family, values in (("iso", a_values), ("aniso", b_values)):
            expected = _count_weighted(values, counts)
            # enclosed from above: at least the exact weighted mean, within rounding of it, at most the maximum
            assert expected * (1 - 1e-15) <= row[f"{family}_mean"] <= expected * (1 + 1e-12)
            assert row[f"{family}_mean"] <= row[f"{family}_max"]
            assert row[f"{family}_max"] == 1.5 * max(values)
            # neither the unweighted mean nor the minimum nor the maximum is the rule
            assert abs(row[f"{family}_mean"] - float(np.mean(values))) > 1e-2 * expected
            assert row[f"{family}_mean"] > min(values)
    assert pooled["n_walkers"] == sum(COUNTS) * 3 and pooled["weights"] == "uniform"


def test_the_pooled_model_states_the_coarsest_read_and_the_largest_stage_count():
    shards = _shards()
    shards[2]["l1_M"]["0"][0] = 0.6
    pooled = combine_roundoff(shards, windows=False)
    acc = pooled["components"]["accumulation"]
    assert acc["n_terms"] == 9                                       # the coarsest read's, as the read term is charged at it
    assert [s["n"] for s in acc["stages"]] == [4, 64, 1]            # the longest block-moment chain bounds every shard's
    assert acc["stages"][0]["c_j"] == [3, 4, 5, 6] and acc["u_a"] == 2.0 ** -24
    assert pooled["l1_M"] == {"0": [0.6, 0.25]}
    # the order of the shards does not change the record
    assert combine_roundoff(shards[::-1], windows=False) == pooled


def test_spin_weights_pool_by_their_sums_not_by_counts():
    """The replay's mean is under the spin weights, so the union's mean is weighted by their sums."""
    weight_sums = (4.0, 90.0)
    shards = [_record(_model(n, 8 * n + 1), {"0": _row(c, i, a, weight_sum=w)}, weights="spin_weights")
              for c, i, a, n, w in zip((10, 30), ISO, ANISO, (1, 2), weight_sums)]
    row = combine_roundoff(shards, windows=False)["per_voxel"]["0"]
    expected = _count_weighted(ISO[:2], weight_sums)
    assert expected * (1 - 1e-15) <= row["iso_mean"] <= expected * (1 + 1e-12)
    assert abs(row["iso_mean"] - _count_weighted(ISO[:2], (10, 30))) > 1e-2 * expected
    assert row["n_walkers"] == 40 and row["weight_sum"] == pytest.approx(94.0)


def test_windows_pool_per_window_and_then_add():
    """Each window's shards are pooled by their own counts; the windows' pooled bounds then add (never one pooled sum)."""
    per_window = []
    for w in range(2):
        scale = 1.0 if w == 0 else 7.0
        l1 = (0.5, 0.25) if w == 0 else (0.4, 0.3)
        per_window.append(combine_roundoff([_record(_model(n, 8 * n + 1, l1), {"0": _row(c, scale * i, scale * a)})
                                            for c, i, a, n in zip(COUNTS, ISO, ANISO, CADENCE)], windows=False))
    pooled = combine_roundoff(per_window, windows=True)
    assert pooled["l1_M"] == {"0": [0.5, 0.3], "1": [0.5, 0.3]}
    total = pooled["per_voxel"]["0"]
    expected = sum(scale * _count_weighted(ISO, COUNTS) for scale in (1.0, 7.0))
    assert expected * (1 - 1e-12) <= total["iso_mean"] <= expected * (1 + 1e-9)
    assert total["iso_max"] >= 1.5 * (max(ISO) + 7.0 * max(ISO)) * (1 - 1e-12)
    assert total["n_walkers"] == sum(COUNTS)


def test_a_merge_that_replaces_the_weights_pools_to_the_maximum():
    pooled = combine_roundoff(_shards(), windows=False, renormalised=True)
    row = pooled["per_voxel"]["0"]
    assert row["iso_mean"] == row["iso_max"] == 1.5 * max(ISO) and row["aniso_mean"] == row["aniso_max"]
    assert row["weight_sum"] == pytest.approx(sum(COUNTS))
    assert pooled["weights"] == "union_renormalised"


@pytest.mark.parametrize("renormalised", [False, True], ids=["weighted", "renormalised"])
def test_a_shard_that_states_no_census_is_refused_by_name(renormalised):
    shards = _shards()
    del shards[1]["per_voxel"]["0"]["weight_sum"]
    with pytest.raises(ValueError, match=r"^merge_roundoff_counts_missing: shard 1 voxel 0 has no weight_sum$"):
        combine_roundoff(shards, windows=False, renormalised=renormalised)


def test_a_window_that_states_no_walker_count_is_refused_by_name():
    first = combine_roundoff(_shards(), windows=False)
    second = deepcopy(first)
    del second["per_voxel"]["1"]["n_walkers"]
    with pytest.raises(ValueError, match=r"^merge_roundoff_counts_missing: window 1 voxel 1 has no n_walkers$"):
        combine_roundoff([first, second], windows=True)


def test_a_weighted_column_that_states_no_census_is_refused_by_name():
    shards = _shards()
    shards[0]["per_voxel"]["1"]["columns"] = {"2": {"absent": "bound unavailable"}}
    column = _row(2, 1e-6, 2e-6)
    column["weight_sum"] = None
    shards[2]["per_voxel"]["1"]["columns"] = {"2": column}
    with pytest.raises(ValueError, match=r"^merge_roundoff_counts_missing: shard 2 voxel 1 column 2 has no weight_sum$"):
        combine_roundoff(shards, windows=False)


def _mutations():
    def at(path, value):
        def apply(record):
            node = record
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
        return apply

    def drop_stage(record):
        record["components"]["accumulation"]["stages"].pop()

    def drop_stages(record):
        del record["components"]["accumulation"]["stages"]

    acc = ("components", "accumulation")
    return {
        "u_a": at(acc + ("u_a",), 2.0 ** -53),
        "form": at(acc + ("form",), "other"),
        "stage_precision": at(acc + ("stages", 0, "precision"), "float64"),
        "stage_definition": at(acc + ("stages", 0, "absolute_sum"), "another sum"),
        "stage_moment_chain": at(acc + ("stages", 0, "c_j"), [3, 4, 5, 7]),
        "ring_stage_count": at(acc + ("stages", 1, "n"), 32),
        "window_stage_count": at(acc + ("stages", 2, "n"), 2),
        "missing_stage": drop_stage,
        "missing_stages": drop_stages,
        "read_model": at(("components", "read", "rho", "iso_local"), 2e-4),
        "read_basis": at(("components", "read", "basis"), "sup_over_substrate_plus_counted_wall_band"),
        "projection": at(("components", "projection", "c_P"), 6e-7),
        "backend": at(("backend",), "cuda"),
    }


@pytest.mark.parametrize("name", sorted(_mutations()))
def test_a_model_constant_that_differs_is_refused_not_composed(name):
    """Pool walker bounds, mode norms and cadence counts only when the model constants agree."""
    shards = _shards()
    _mutations()[name](shards[2])
    with pytest.raises(ValueError, match="field_roundoff_model_incomplete"):
        combine_roundoff(shards, windows=False)


def test_the_shards_at_one_cadence_and_the_unmutated_records_pool():
    """The refusal tests' control: the same records unmutated pool."""
    assert combine_roundoff(_shards(), windows=False)["components"]["accumulation"]["stages"][0]["n"] == 4


def test_shards_pool_l1_by_mode_at_equal_read_counts():
    shards = _shards()
    other = deepcopy(shards[0])
    other["l1_M"] = {"0": [0.4, 0.26]}
    pooled = combine_roundoff([shards[0], other], windows=False)
    assert pooled["l1_M"] == {"0": [0.5, 0.26]}
    assert combine_roundoff([other, shards[0]], windows=False) == pooled


def test_shards_with_incompatible_l1_mode_counts_are_refused():
    shards = _shards()
    other = deepcopy(shards[0])
    other["l1_M"] = {"0": [0.5]}
    with pytest.raises(ValueError, match="field_roundoff_model_incomplete: l1_M mode counts disagree"):
        combine_roundoff([shards[0], other], windows=False)
