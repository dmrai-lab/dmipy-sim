"""The contact channel's container is fixed for the WALK, not chosen per shard (``replay/bank.py``).

A pilot chooses the layout once (:func:`plan_contact_container`); every shard encodes with it and records, per battery
row, the weighted sums of its walkers' change of the surface reading; a shard refuses only a gross misfit; the assembly
(a merge, a consolidation) certifies ``err_surface_quantisation`` from the summed sums and holds it to the budget times
the union's measured ``floor_surface``. A standalone pack (``blt_container="derived"``) still selects its own layout,
against the contact tier's own floor.
"""
from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.replay.bank import (ContactLayout, build_replay_pack, contact_quantisation_stats, merge_packs,
                                   plan_contact_container)
from tests._envelope import stated

D0 = 2e-9
N = 400


@lru_cache(maxsize=None)
def cylinder_walk(seed, n=N):
    return _walk_geometry(n, D0, d.Cylinder(2e-6, (0, 0, 1)), 0.01, 5e-4, seed=seed, require_gpu=False)


def settings(walk):
    return stated(G_max=3.0, of=walk)


def halves_grid(walk, q=0.5):
    """A 2 x 1 x 1 grid that cuts the walk's starts at their ``q`` quantile in ``x``: two disjoint voxel blocks."""
    from dmipy_replay.phantom.grid import Grid

    starts = np.asarray(walk.position_coeffs[:, 0, 0], np.float64)
    lo, hi = starts.min(axis=0) - 1e-7, starts.max(axis=0) + 1e-7
    cut = float(np.quantile(starts[:, 0], q))
    sx = max(cut - lo[0], hi[0] - cut)
    return Grid(shape=(2, 1, 1), voxel_size_m=(sx, hi[1] - lo[1], hi[2] - lo[2]),
                origin_m=(cut - sx / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2))         # the centre of voxel (0, 0, 0)


def blocks(walk, q=0.5):
    grid = halves_grid(walk, q)
    ijk, inside = grid.bin(np.asarray(walk.position_coeffs[:, 0, 0]))
    assert inside.all()
    return grid, [walk.take(np.flatnonzero(ijk[:, 0] == i)) for i in range(2)]


@lru_cache(maxsize=None)
def planned():
    """A pilot of the walk (its own seed) fixes the layout for a walk of ``N`` walkers."""
    pilot = cylinder_walk(9, 200)
    return plan_contact_container(pilot, n_walkers=N, K=8, blt_temporal_K=8, **settings(pilot))


def build(walk, *, id="t/shard", **kw):
    kw.setdefault("blt_container", planned())
    return build_replay_pack(walk, id=id, K=8, blt_temporal_K=8, license="x", citation="x", device="numpy",
                             position_container=((4, 16), (None, 8)), **settings(walk), **kw)


def contact_container(pack):
    return pack.meta["compression"]["channels"]["boundary_local_time"]["container"]


# ------------------------------------------------------------------------------------- the walk's layout, merged
def test_two_shards_of_one_walk_share_the_pilots_layout_and_merge_and_consolidate(tmp_path):
    """The shards of one walk encode with the layout the pilot fixed: one container, so they merge and consolidate, and the
    union's certified contact quantisation is the summed sums' and within the budget of its measured floor."""
    from dmipy_sim.replay.consolidate import Consolidator

    layout = planned()
    grid, pieces = blocks(cylinder_walk(0))
    shards = [build(piece, id=f"t/block{i}", voxel_grid=grid) for i, piece in enumerate(pieces)]
    for pk in shards:
        assert contact_container(pk) == layout.ranges
        assert pk.meta["fidelity"]["contact_layout"]["rule"] == "walk"
        assert pk.meta["fidelity"]["contact_layout"]["ranges"] == layout.ranges
    merged = merge_packs(shards, id="t/merged")
    fid = merged.meta["fidelity"]
    assert contact_container(merged) == layout.ranges
    sums = [pk.meta["fidelity"]["surface_quantisation_sums"] for pk in shards]
    by_hand = np.abs(np.sum([s["weighted_sum"] for s in sums], axis=0) / sum(s["weight"] for s in sums)).max()
    assert fid["err_surface_quantisation"] == pytest.approx(by_hand, rel=1e-5)
    assert fid["surface_quantisation_weights"] == "exact"
    assert fid["err_surface_quantisation"] <= layout.budget * fid["floor_surface"]
    from dmipy_replay.phantom.grid import Grid

    con = Consolidator(tmp_path / "layout", grid=Grid.from_meta(shards[0].meta["fidelity"]["per_voxel"]["grid"]))
    for i, pk in enumerate(shards):
        con.add(str(i), pk)
    manifest, _ = con.finish("t/layout")
    cfid = manifest["meta"]["fidelity"]
    assert cfid["err_surface_quantisation"] == pytest.approx(by_hand, rel=1e-5)
    assert cfid["contact_layout"]["ranges"] == layout.ranges


def test_a_layout_is_fixed_ranges_and_a_planned_floor():
    layout = planned()
    assert isinstance(layout, ContactLayout) and layout.K == 8 and layout.floor > 0
    assert layout.ranges[0]["bands"][0] == 0 and layout.ranges[-1]["bands"][1] == 8
    assert ContactLayout.from_meta(json.loads(json.dumps(layout.to_meta()))) == layout
    rec = layout.record
    assert rec["criterion"] == pytest.approx(abs(rec["mean"]) + 3 * rec["se"])
    assert rec["criterion"] <= layout.budget * layout.floor
    with pytest.raises(ValueError, match="exactly one"):
        plan_contact_container(cylinder_walk(9, 200), K=8, **settings(cylinder_walk(9, 200)))
    with pytest.raises(ValueError, match="without a gap"):
        ContactLayout([{"bands": [0, 4], "bits": 8}], floor=1e-3, K=8)


def test_a_standalone_pack_still_derives_its_own_layout():
    pk = build(cylinder_walk(0), blt_container="derived")
    assert pk.meta["fidelity"]["contact_layout"] == {"rule": "derived", "budget": 0.1}
    fid = pk.meta["fidelity"]
    assert fid["err_surface_quantisation"] <= 0.1 * fid["floor_surface"]


# ----------------------------------------------------------------------------- the shard's check: gross misfit only
def test_a_shard_refuses_a_gross_misfit_of_the_walks_layout_by_name():
    """Three bits under a relaxivity of 1e-3 m/s bias the mean change of 1,500 walkers' surface reading by 4.4 of their
    standard errors (measured: 1.72e-3 against se 3.9e-4): beyond budget x the PLANNED floor + 4 se, refused by name
    with the numbers. Held to the shard's OWN floor (0.1 x 6.1e-3) instead, the same shard would pass."""
    walk = cylinder_walk(0, 1500)
    coarse = ContactLayout([{"bands": [0, 8], "bits": 3}], floor=1e-5, K=8)
    with pytest.raises(ValueError, match=r"contact_quantisation_gross_misfit: shard 't/shard' changes the surface reading"):
        build_replay_pack(walk, id="t/shard", K=8, blt_temporal_K=8, license="x", citation="x", device="numpy",
                          blt_container=coarse, **stated(dict(rho2_list=[1e-3]), G_max=3.0, of=walk))


def test_a_noisy_shard_over_the_budget_alone_is_stored():
    """A shard whose mean change is over budget x the planned floor but within four of its standard errors is noise,
    not a misfit: it is stored, and the union decides."""
    layout = ContactLayout([{"bands": [0, 8], "bits": 6}], floor=1e-4, K=8)
    pk = build(cylinder_walk(0).take(np.arange(100)), blt_container=layout)
    m, se = contact_quantisation_stats(pk.meta["fidelity"]["surface_quantisation_sums"])
    assert np.abs(m).max() > layout.budget * layout.floor
    assert np.all(np.abs(m) <= layout.budget * layout.floor + 4 * se)


# ------------------------------------------------------------------------------------- the assembly's certificate
def doctored(pk, means, weight):
    """``pk`` with its recorded contact sums replaced: every row's mean change ``means`` (by row index; 0 elsewhere)
    over ``weight``, at one fixed standard error."""
    meta = json.loads(json.dumps(pk.meta))
    s = meta["fidelity"]["surface_quantisation_sums"]
    rows = len(s["rows"])
    mean = np.zeros(rows); mean[:len(means)] = means
    s.update(weighted_sum=list(mean * weight), weight=float(weight), weight_sq=float(weight),
             weighted_sq_sum=list(mean * weight), weighted_sq_sq_sum=list(mean ** 2 * weight + 1e-12))
    return type(pk)(pk.arrays, meta)


@lru_cache(maxsize=None)
def block_shards():
    """Two voxel blocks of one walk, of 100 and 300 walkers, on the walk's layout."""
    grid, pieces = blocks(cylinder_walk(0), q=0.25)
    return tuple(build(piece, id=f"t/block{i}", voxel_grid=grid) for i, piece in enumerate(pieces))


def test_noisy_shards_each_over_budget_merge_into_a_pack_within_it():
    """Two shards whose mean changes are each over budget x the union's floor, of opposite signs and weights 1 : 3: the
    union's mean (their summed sums over their summed weights) is zero, within the budget: ACCEPTED. An assembly from
    the UNWEIGHTED shard means would read (a - a/3) / 2 = a/3, a third over the budget, and refuse it."""
    a_pk, b_pk = block_shards()
    floor = merge_packs([a_pk, b_pk], id="t/ref").meta["fidelity"]["floor_surface"]
    a = 4.0 * 0.1 * floor                                   # each shard alone is four budgets over
    rows = len(a_pk.meta["fidelity"]["surface_quantisation_sums"]["rows"])
    j = rows - 1                                            # the largest relaxivity, the last gate
    means_a, means_b = np.zeros(rows), np.zeros(rows)
    means_a[j], means_b[j] = a, -a / 3.0
    assert (a_pk.n_walkers, b_pk.n_walkers) == (100, 300)                 # unit weights: the weights are the counts
    shards = [doctored(a_pk, means_a, 100.0), doctored(b_pk, means_b, 300.0)]
    for pk in shards:
        m, _ = contact_quantisation_stats(pk.meta["fidelity"]["surface_quantisation_sums"])
        assert np.abs(m).max() > 0.1 * floor
    merged = merge_packs(shards, id="t/noisy")
    assert merged.meta["fidelity"]["err_surface_quantisation"] <= 1e-12 + 0.1 * merged.meta["fidelity"]["floor_surface"]


def test_a_coherent_bias_over_the_budget_is_refused_at_assembly():
    a_pk, b_pk = block_shards()
    floor = merge_packs([a_pk, b_pk], id="t/ref").meta["fidelity"]["floor_surface"]
    rows = len(a_pk.meta["fidelity"]["surface_quantisation_sums"]["rows"])
    bias = np.zeros(rows); bias[-1] = 1.5 * 0.1 * floor        # the same sign and size in both shards
    shards = [doctored(a_pk, bias, 100.0), doctored(b_pk, bias, 300.0)]
    with pytest.raises(ValueError, match=r"contact_quantisation_over_budget: the merge of 2 shards changes the surface reading"):
        merge_packs(shards, id="t/coherent")


def test_shards_of_different_layouts_are_refused():
    a_pk, b_pk = block_shards()
    meta = json.loads(json.dumps(b_pk.meta))
    meta["fidelity"]["contact_layout"]["ranges"] = [{"bands": [0, 8], "bits": 16}]
    with pytest.raises(ValueError, match="different contact layouts"):
        merge_packs([a_pk, type(b_pk)(b_pk.arrays, meta)], id="t/two")


# ------------------------------------------------------------------------------------------ a b = 0 envelope
def test_a_zero_gradient_envelope_derives_a_contact_layout_against_the_contact_floor():
    """Under a b = 0 acquisition the position channel's floor is exactly 0 (every walker's signal is 1); the contact
    tier's layout is held to its own surface floor and the pack is stored within its budget."""
    import jax.numpy as jnp
    from dmipy_replay.acquisition.scanner_sequence import ScannerSequence
    from dmipy_replay.spec.tissue import Tissue
    from dmipy_sim.replay.compression import acquisition_envelope

    R, rho = 10e-6, 20e-6
    seq = ScannerSequence(G=jnp.zeros((1, 200, 3), jnp.float32), dt=float((R / 12) ** 2 / (6 * D0)))
    walk = _walk_geometry(600, D0, d.Sphere(radius=R, surface_relaxivity_t2=rho), float(seq.dt) * 199, seed=0, require_gpu=False)
    pk = build_replay_pack(walk, id="t/b0", license="x", citation="x", device="numpy",
                           envelope=acquisition_envelope(seq, band_hz=float(walk.K) / (2.0 * float(walk.T_window)), rho2_max=rho))
    fid = pk.meta["fidelity"]
    assert fid["floor_max"] >= fid["floor_surface"] > 0.0
    assert fid["err_surface_quantisation"] <= 0.1 * fid["floor_surface"]
    assert 0.0 < float(pk.replay(seq, tissue=Tissue(rho2=rho))[0]) < 1.0
