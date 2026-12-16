"""The field read of shards that read it at different intervals (dmipy-sim#755): a pool's read snaps to a whole number
of its own rounds per block, so the shards of one block carry different ``walk_params.field_read_interval``. The merge
treats the interval as the producer's pool join does: not an identity key, the merged pack states the COARSEST and the
term charged at it on the merged read series (the shards' ``walk_params.qv.field_increments``, walker-weighted), and
each shard's own interval stays in the provenance record."""
from copy import deepcopy

import numpy as np
import pytest

from dmipy_sim.engine.accumulate import field_read_term
from dmipy_sim.replay.bank import merge_packs
from dmipy_sim import walk
from tests.conftest import READ_BLOCK as BLOCK
from tests.test_field_read_interval import _float_pack
from tests._envelope import walk_envelope


@pytest.fixture(scope="module")
def shards(read_walks, read_coarse, tmp_path_factory):
    """A walk that reads the field every round and one that reads it once per block, as packs carrying no per-voxel
    certificate."""
    tmp = tmp_path_factory.mktemp("readmerge")
    fine, coarse = read_walks[1], read_coarse
    assert fine.field_read_interval < coarse.field_read_interval == pytest.approx(BLOCK)
    return [_float_pack(w, id=f"t/read-{name}", license="x", citation="x", K=4, susc_path_K=4, device="numpy",
                        out_path=str(tmp / f"{name}.rpk")) for name, w in (("fine", fine), ("coarse", coarse))]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_the_merged_pack_states_the_coarsest_read_and_its_term(shards, order):
    fine, coarse = shards
    m = merge_packs([shards[i] for i in order], id="t/merged", overlap="recertify")
    cr = coarse.meta
    assert m.meta["walk_params"]["field_read_interval"] == cr["walk_params"]["field_read_interval"] == pytest.approx(BLOCK)
    env, env_c = m.meta["replay_envelope"]["field_read"], cr["replay_envelope"]["field_read"]
    assert {k: v for k, v in env.items() if k != "read_limit_B0_chi_T"} == {k: v for k, v in env_c.items() if k != "read_limit_B0_chi_T"}
    pm, pc = (x.meta["compression"]["channels"]["susc_field_basis"] for x in (m, coarse))
    assert pm["read"] == pc["read"] and pm["read_interval"] == pc["read_interval"]
    terms = m.meta["fidelity"]["terms"]
    n = np.asarray([shards[i].n_walkers for i in order], np.float64)
    qv = (n[:, None] * np.asarray([shards[i].meta["walk_params"]["qv"]["field_increments"] for i in order])).sum(0) / n.sum()
    np.testing.assert_allclose(m.meta["walk_params"]["qv"]["field_increments"], qv, rtol=1e-12)
    at = cr["replay_envelope"]["field_read"]["term_at"]
    consts = np.max([pc["read"]["constants"], fine.meta["compression"]["channels"]["susc_field_basis"]["read"]["constants"]], axis=0)
    expect = field_read_term(cr["walk_params"]["field_read_interval"], qv, at["B0"], at["chi"], consts)
    assert terms["field_read"] == pytest.approx(expect) and terms["field_read"] > fine.meta["fidelity"]["terms"]["field_read"]
    from dmipy_sim.engine.accumulate import field_read_limit_B0_chi
    assert env["read_limit_B0_chi_T"] == pytest.approx(field_read_limit_B0_chi(cr["walk_params"]["field_read_interval"], qv, at["floor"], consts))
    bounds = terms["field_roundoff"]
    assert bounds["n_walkers"] == m.n_walkers
    merged = bounds["per_voxel"]["0"]
    source = [s.fidelity["terms"]["field_roundoff"]["per_voxel"]["0"] for s in shards]
    for family in ("iso", "aniso"):
        mean, maximum = f"{family}_mean", f"{family}_max"
        # The recertifying merge replaces the shards' weights by the union's, which the shards' means cannot be
        # re-weighted to: the pooled mean is the maximum, a bound under any weights, and the record says so.
        assert merged[maximum] == max(row[maximum] for row in source)
        assert merged[mean] == merged[maximum]
    assert bounds["weights"] == "union_renormalised"
    assert merged["n_walkers"] == m.n_walkers
    t = terms
    assert m.meta["fidelity"]["err_max"] >= t["truncation"] + sum(t["quadrature"].values()) + t["field_read"] + t["rounding"] - 1e-15
    own = [s["field_read_interval"] for s in m.meta["provenance"]["shards"]]       # each shard's own read stays on record
    assert own == [shards[i].meta["walk_params"]["field_read_interval"] for i in order]
    assert m.n_walkers == fine.n_walkers + coarse.n_walkers


def test_the_shards_are_not_changed_by_the_merge(shards):
    fine, coarse = shards
    before = (fine.meta["fidelity"]["terms"]["field_read"], fine.meta["walk_params"]["field_read_interval"],
              dict(fine.meta["replay_envelope"]["field_read"]))
    merge_packs([fine, coarse], id="t/merged")
    assert (fine.meta["fidelity"]["terms"]["field_read"], fine.meta["walk_params"]["field_read_interval"],
            dict(fine.meta["replay_envelope"]["field_read"])) == before


def test_a_different_block_is_still_refused(read_spec, shards):
    """Only the read is a pool's own: shards walked on another block are not one walk."""
    other = walk(read_spec, 60, 8e-4, 2 * BLOCK, seed=5, n_probe=2000, require_gpu=False, adaptive_steps=True, K=4,
                      field_cutoff_max_m=25e-6, field_read_interval=2 * BLOCK, envelope=walk_envelope(of=read_spec))
    pk = _float_pack(other, id="t/other", license="x", citation="x", K=4, susc_path_K=4, device="numpy")
    with pytest.raises(ValueError, match="the shards differ in walk_params"):
        merge_packs([shards[1], pk], id="t/refused")


def test_merge_refuses_mixed_walk_backends(shards):
    cpu, _ = shards
    meta = deepcopy(cpu.meta)
    assert cpu.meta["provenance"]["walk"]["backend"] == "jax"
    meta["id"] = "t/read-card"
    meta["walk_params"]["first_walker"] += cpu.n_walkers
    meta["provenance"]["walk"]["backend"] = "cuda"
    card = type(cpu)(cpu.arrays, meta)
    with pytest.raises(ValueError, match=r"merge_mixed_walk_backend:.*read-fine.*jax.*read-card.*cuda"):
        merge_packs([cpu, card], id="t/refused", overlap="recertify")


def test_merge_names_the_pack_and_voxel_with_a_missing_roundoff_census(shards):
    fine, coarse = shards
    meta = deepcopy(coarse.meta)
    del meta["fidelity"]["terms"]["field_roundoff"]["per_voxel"]["0"]["weight_sum"]
    malformed = type(coarse)(coarse.arrays, meta)
    with pytest.raises(ValueError, match=r"^merge_roundoff_counts_missing: shard 1 \('t/read-coarse'\) voxel 0 has no weight_sum$"):
        merge_packs([fine, malformed], id="t/refused", overlap="recertify")


def test_shards_that_do_not_all_read_the_field_are_refused(shards):
    from dmipy_sim.replay.bank import charge_field_read, field_read_record
    rec = field_read_record(shards[0].meta)
    assert rec is not None and field_read_record({"walk_params": {}}) is None
    with pytest.raises(ValueError, match="some of the shards read the field"):
        charge_field_read(dict(shards[0].meta), [rec, None])
