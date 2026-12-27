"""The contact channel's container is fixed for the WALK, not chosen per shard (``replay/bank.py``).

A pilot chooses the layout once (:func:`plan_contact_container`); every shard encodes with it and records, per (voxel,
pool) block and battery row, the weighted sums of its walkers' change of the surface reading and of the stored reading
itself; a shard refuses only a gross misfit; the assembly (a merge, a consolidation, a shard set) scales each block's
sums by the merge's factor for its walkers, adds them, and holds the union's ``err_surface_quantisation`` to
``budget x min(F_measured, F_planned)``: ``F_measured`` the plug-in standard error of the union's weighted mean surface
reading, ``F_planned`` the floor the layout was planned for. A standalone pack (``blt_container="derived"``) still
selects its own layout, against the contact tier's own floor. A re-encoding that carries no layout and no sums (a
continuation, a rewindowed pack) is refused under a positive relaxivity.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import dmipy_replay.replay.compression as rc
import dmipy_sim as d
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.replay import compression as cx
from dmipy_sim.replay.bank import (ContactLayout, _surface_gates, build_replay_pack, contact_quantisation_stats,
                                   contact_signal_se, merge_packs, plan_contact_container)
from tests._arithmetic import ARITHMETIC_SETTINGS, run_under
from tests._envelope import stated

DATA = Path(__file__).resolve().parents[1] / "data" / "replay_fidelity"
D0 = 2e-9
N = 400


@lru_cache(maxsize=None)
def cylinder_walk(seed, n=N):
    return _walk_geometry(n, D0, d.Cylinder(2e-6, (0, 0, 1)), 0.01, 5e-4, seed=seed, require_gpu=False)


def settings(walk):
    return stated(G_max=3.0, of=walk)


def halves_grid(*walks, q=0.5):
    """A 2 x 1 x 1 grid around the starts of ``walks`` that cuts them at the first walk's ``q`` quantile in ``x``."""
    from dmipy_replay.phantom.grid import Grid

    starts = np.concatenate([np.asarray(w.position_coeffs[:, 0, 0], np.float64) for w in walks])
    lo, hi = starts.min(axis=0) - 1e-7, starts.max(axis=0) + 1e-7
    cut = float(np.quantile(np.asarray(walks[0].position_coeffs[:, 0, 0], np.float64)[:, 0], q))
    sx = max(cut - lo[0], hi[0] - cut)
    return Grid(shape=(2, 1, 1), voxel_size_m=(sx, hi[1] - lo[1], hi[2] - lo[2]),
                origin_m=(cut - sx / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2))         # the centre of voxel (0, 0, 0)


def blocks(walk, q=0.5):
    grid = halves_grid(walk, q=q)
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


def readings(pack, walk=None):
    """Per walker and battery row of the pack's contact record: the stored surface reading ``s`` and, given the walk the
    pack was built from, the change ``x`` of it against the walk's float bands -- recomputed here, outside the writer."""
    meta = pack.meta["compression"]["channels"]["boundary_local_time"]
    rows = pack.meta["fidelity"]["surface_quantisation_sums"]["rows"]
    h = float(pack.dt)
    gates = [None] + _surface_gates(int(pack.n_t))
    D = float(pack.meta["walk_params"]["diffusivity"])
    read = lambda a, m, row: np.exp(np.asarray(rc.surface_logweight_bridge(a, m, row["rho2"] / D, gates[row["gate"]], h), np.float64))
    s = np.stack([read(pack.arrays, meta, row) for row in rows], axis=1)
    if walk is None:
        return s, None
    n, Kb = walk.n_walkers, int(meta["K"])
    exact, meta_x = cx.encode_boundary_bands(np.zeros(n, np.float32), np.asarray(walk.boundary_endpoint[:, 0], np.float32),
                                             np.asarray(walk.boundary_bands, np.float64)[:, 0, :Kb], T=float(walk.T),
                                             dtype=np.float64, container=None)
    s_x = np.stack([read(exact, meta_x, row) for row in rows], axis=1)
    return s, s - s_x


def weights_of(pack):
    return np.asarray(pack.arrays["spin_weights"], np.float64) if "spin_weights" in pack.arrays else np.ones(pack.n_walkers)


def plug_in_se(s, w):
    """``max over rows of sqrt(sum w^2 (s - s_bar)^2) / sum w``, by hand."""
    s_bar = (w @ s) / w.sum()
    return float(np.max(np.sqrt(((w ** 2)[:, None] * (s - s_bar) ** 2).sum(axis=0)) / w.sum()))


# ------------------------------------------------------------------------------------- the walk's layout, merged
def test_two_shards_of_one_walk_share_the_pilots_layout_and_merge_and_consolidate(tmp_path):
    """The shards of one walk encode with the layout the pilot fixed: one container, so they merge and consolidate, and the
    union's certified contact quantisation is the summed block sums' and within budget x min(F_measured, F_planned)."""
    from dmipy_sim.replay.consolidate import Consolidator

    layout = planned()
    grid, pieces = blocks(cylinder_walk(0))
    shards = [build(piece, id=f"t/block{i}", voxel_grid=grid) for i, piece in enumerate(pieces)]
    for pk in shards:
        assert contact_container(pk) == layout.ranges
        assert pk.meta["fidelity"]["contact_layout"]["rule"] == "walk"
        assert pk.meta["fidelity"]["contact_layout"]["ranges"] == layout.ranges
        # one block per (voxel, pool) the shard's walkers start in
        assert len(pk.meta["fidelity"]["surface_quantisation_sums"]["blocks"]["keys"]) == 1
    merged = merge_packs(shards, id="t/merged")
    fid = merged.meta["fidelity"]
    assert contact_container(merged) == layout.ranges
    x = np.concatenate([readings(pk, piece)[1] for pk, piece in zip(shards, pieces)])
    w = weights_of(merged)
    by_hand = float(np.abs((w @ x) / w.sum()).max())
    assert fid["err_surface_quantisation"] == pytest.approx(by_hand, rel=1e-6)
    assert fid["surface_quantisation_weights"] == "exact"
    budget = fid["contact_budget"]
    assert budget["F_planned"] == pytest.approx(layout.floor)
    assert budget["limit"] == pytest.approx(layout.budget * min(budget["F_measured"], budget["F_planned"]), rel=1e-5)
    assert fid["err_surface_quantisation"] <= budget["limit"]
    from dmipy_replay.phantom.grid import Grid

    con = Consolidator(tmp_path / "layout", grid=Grid.from_meta(shards[0].meta["fidelity"]["per_voxel"]["grid"]))
    for i, pk in enumerate(shards):
        con.add(str(i), pk)
    manifest, _ = con.finish("t/layout")
    cfid = manifest["meta"]["fidelity"]
    assert cfid["err_surface_quantisation"] == pytest.approx(by_hand, rel=1e-6)
    assert cfid["contact_layout"]["ranges"] == layout.ranges
    assert cfid["contact_budget"]["F_measured"] == pytest.approx(budget["F_measured"], rel=1e-5)


def test_the_certified_floor_is_the_plug_in_standard_error_and_the_smaller_floor_binds():
    """F_measured is the plug-in standard error of the merged pack's weighted mean surface reading, by hand from its
    walkers (the largest over the rows), never one split-half draw. The budget is held to min(F_measured, F_planned):
    a layout planned for a larger floor is bound by the measured one, a layout planned for a smaller floor by its plan
    -- and refused when the union's quantisation exceeds that plan's budget."""
    grid, pieces = blocks(cylinder_walk(0))
    ranges = planned().ranges

    def merged_with(F_planned):
        layout = ContactLayout(ranges, floor=F_planned, K=8)
        return merge_packs([build(p, id=f"t/b{i}", voxel_grid=grid, blt_container=layout) for i, p in enumerate(pieces)],
                           id="t/m")

    loose = merged_with(1.0)
    b = loose.meta["fidelity"]["contact_budget"]
    s, _ = readings(loose)
    F = plug_in_se(s, weights_of(loose))
    assert b["F_measured"] == pytest.approx(F, rel=1e-5)
    assert b["F_measured"] == pytest.approx(contact_signal_se(loose.meta["fidelity"]["surface_quantisation_sums"]), rel=1e-5)
    assert (b["bound"], b["F_planned"]) == ("measured", 1.0)
    assert b["limit"] == pytest.approx(0.1 * F, rel=1e-5)
    q = loose.meta["fidelity"]["err_surface_quantisation"]
    assert 0.0 < q <= b["limit"]
    # planned at half the term's own budget floor: the plan binds and the union is over it
    tight_floor = 0.5 * q / 0.1
    assert tight_floor < F
    with pytest.raises(ValueError, match=r"contact_quantisation_over_budget: the merge of 2 shards .* F_planned "):
        merged_with(tight_floor)
    # planned between the term's floor and the measured one: the plan binds and the union holds
    mid = 0.5 * (q / 0.1 + F)
    b = merged_with(mid).meta["fidelity"]["contact_budget"]
    assert (b["bound"], b["limit"]) == ("planned", pytest.approx(0.1 * mid, rel=1e-5))


@lru_cache(maxsize=None)
def overlapping():
    """Two independent seeds of the walk on ONE grid, both covering both voxels, a pass of N and a top-up of 3 N walkers,
    each with its own census weights (half the cell over its walker count): a recertifying merge renormalises every
    (voxel, pool) to the union, the two passes by different factors."""
    walks = (cylinder_walk(0), cylinder_walk(1, 3 * N))
    grid = halves_grid(*walks)
    shards = tuple(build(w_, id=f"t/pass{i}", voxel_grid=grid, weights=np.full(w_.n_walkers, 0.5 / w_.n_walkers))
                   for i, w_ in enumerate(walks))
    return walks, shards, merge_packs(list(shards), id="t/union", overlap="recertify")


def test_an_exact_block_merge_equals_the_term_of_the_merged_packs_walkers():
    """Shards whose walkers the merge renormalises per (voxel, pool) (a recertifying merge of two passes): each block's
    sums scaled by its factor and added equal, to 1e-12, the mean change and the plug-in floor recomputed from the merged
    pack's walkers with its final weights."""
    walks, shards, merged = overlapping()
    w = weights_of(merged)
    own = np.concatenate([weights_of(pk) for pk in shards])
    ratio = w / own
    assert ratio.std() / ratio.mean() > 0.05                        # the merge really reweights the walkers, unalike
    x = np.concatenate([readings(pk, w_)[1] for pk, w_ in zip(shards, walks)])
    s, _ = readings(merged)
    sums = merged.meta["fidelity"]["surface_quantisation_sums"]
    m, _ = contact_quantisation_stats(sums)
    np.testing.assert_allclose(m, (w @ x) / w.sum(), rtol=0, atol=1e-12)
    assert contact_signal_se(sums) == pytest.approx(plug_in_se(s, w), abs=1e-12)
    assert merged.meta["fidelity"]["err_surface_quantisation"] == pytest.approx(float(np.abs(m).max()), rel=1e-6)
    assert merged.meta["fidelity"]["surface_quantisation_weights"] == "exact"
    assert len(sums["blocks"]["keys"]) == 2                          # the union's blocks, so a merged pack merges again


def test_a_block_the_merge_weights_unalike_is_refused_by_name():
    """A shard whose walkers of one (voxel, pool) carry unequal weights is no census the merge could renormalise, and its
    block sums could not be scaled to it: refused by name. As the pieces of one plan the shards keep their weights."""
    walks = (cylinder_walk(0), cylinder_walk(1))
    grid = halves_grid(*walks)
    rng = np.random.default_rng(3)
    shards = [build(w_, id=f"t/u{i}", voxel_grid=grid, weights=rng.uniform(0.5, 1.5, w_.n_walkers) / w_.n_walkers)
              for i, w_ in enumerate(walks)]
    with pytest.raises(ValueError, match="^merge_weights_not_a_census:"):
        merge_packs(shards, id="t/unalike", overlap="recertify")
    kept = merge_packs(shards, id="t/planned", overlap="recertify", weights="planned")
    np.testing.assert_array_equal(kept.spin_weights, np.concatenate([s.spin_weights for s in shards]))


def test_a_layout_is_fixed_ranges_and_a_planned_floor():
    layout = planned()
    assert isinstance(layout, ContactLayout) and layout.K == 8 and layout.floor > 0
    assert layout.ranges[0]["bands"][0] == 0 and layout.ranges[-1]["bands"][1] == 8
    assert ContactLayout.from_meta(json.loads(json.dumps(layout.to_meta()))) == layout
    rec = layout.record
    assert rec["criterion"] == pytest.approx(abs(rec["mean"]) + 3 * rec["se"])
    assert rec["criterion"] <= layout.budget * layout.floor
    # F_planned is the pilot's plug-in standard error scaled to the planned walker count
    pilot = cylinder_walk(9, 200)
    half = plan_contact_container(pilot, n_walkers=4 * N, K=8, blt_temporal_K=8, **settings(pilot))
    assert half.floor == pytest.approx(layout.floor / 2.0, rel=1e-9)
    with pytest.raises(TypeError):
        plan_contact_container(pilot, n_walkers=N, floor_risk=0.05, K=8, **settings(pilot))
    with pytest.raises(ValueError, match="exactly one"):
        plan_contact_container(pilot, K=8, **settings(pilot))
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
    with the numbers."""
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
def doctored(pk, means):
    """``pk`` with its recorded change sums replaced: every row's mean change ``means`` (by row index; 0 elsewhere) in
    every block, at one fixed standard error; the blocks, their weights and the signal sums as recorded."""
    meta = json.loads(json.dumps(pk.meta))
    s = meta["fidelity"]["surface_quantisation_sums"]
    rows = len(s["rows"])
    mean = np.zeros(rows); mean[:len(means)] = means
    W, W2 = np.asarray(s["weight"]), np.asarray(s["weight_sq"])
    s["change"] = dict(weighted_sum=np.outer(W, mean).tolist(), weighted_sq_sum=np.outer(W2, mean).tolist(),
                       weighted_sq_sq_sum=(np.outer(W2, mean ** 2) + 1e-12).tolist())
    return type(pk)(pk.arrays, meta)


@lru_cache(maxsize=None)
def block_shards():
    """Two voxel blocks of one walk, of 100 and 300 walkers, on the walk's layout."""
    grid, pieces = blocks(cylinder_walk(0), q=0.25)
    return tuple(build(piece, id=f"t/block{i}", voxel_grid=grid) for i, piece in enumerate(pieces))


def test_noisy_shards_each_over_budget_merge_into_a_pack_within_it():
    """Two shards whose mean changes are each over the union's limit, of opposite signs and weights 1 : 3: the union's
    mean (their summed sums over their summed weights) is zero, within the budget: ACCEPTED. An assembly from the
    UNWEIGHTED shard means would read (a - a/3) / 2 = a/3, over the limit, and refuse it."""
    a_pk, b_pk = block_shards()
    limit = merge_packs([a_pk, b_pk], id="t/ref").meta["fidelity"]["contact_budget"]["limit"]
    a = 4.0 * limit                                         # each shard alone is four limits over
    rows = len(a_pk.meta["fidelity"]["surface_quantisation_sums"]["rows"])
    j = rows - 1                                            # the largest relaxivity, the last gate
    means_a, means_b = np.zeros(rows), np.zeros(rows)
    means_a[j], means_b[j] = a, -a / 3.0
    assert (a_pk.n_walkers, b_pk.n_walkers) == (100, 300)                 # unit weights: the weights are the counts
    shards = [doctored(a_pk, means_a), doctored(b_pk, means_b)]
    for pk in shards:
        m, _ = contact_quantisation_stats(pk.meta["fidelity"]["surface_quantisation_sums"])
        assert np.abs(m).max() > limit
    merged = merge_packs(shards, id="t/noisy")
    assert merged.meta["fidelity"]["err_surface_quantisation"] <= 1e-12 + merged.meta["fidelity"]["contact_budget"]["limit"]


def test_a_coherent_bias_over_the_budget_is_refused_at_assembly():
    a_pk, b_pk = block_shards()
    limit = merge_packs([a_pk, b_pk], id="t/ref").meta["fidelity"]["contact_budget"]["limit"]
    rows = len(a_pk.meta["fidelity"]["surface_quantisation_sums"]["rows"])
    bias = np.zeros(rows); bias[-1] = 1.5 * limit            # the same sign and size in both shards
    shards = [doctored(a_pk, bias), doctored(b_pk, bias)]
    with pytest.raises(ValueError, match=r"contact_quantisation_over_budget: the merge of 2 shards changes the surface reading"):
        merge_packs(shards, id="t/coherent")


def test_shards_of_different_layouts_are_refused():
    a_pk, b_pk = block_shards()
    meta = json.loads(json.dumps(b_pk.meta))
    meta["fidelity"]["contact_layout"]["ranges"] = [{"bands": [0, 8], "bits": 16}]
    with pytest.raises(ValueError, match="different contact layouts"):
        merge_packs([a_pk, type(b_pk)(b_pk.arrays, meta)], id="t/two")


# ------------------------------------------------------------------------------------------- a shard set
def shard_set_paths(tmp_path, layout=None):
    from dmipy_sim.replay.container import write_rpk

    grid, pieces = blocks(cylinder_walk(0))
    paths = []
    for i, piece in enumerate(pieces):
        pk = build(piece, id=f"t/set{i}", voxel_grid=grid, **({} if layout is None else dict(blt_container=layout)))
        path = str(tmp_path / f"shard-{i}.rpk")
        write_rpk(path, pk.arrays, pk.meta)
        paths.append(path)
    return grid, pieces, paths


def test_a_shard_set_certifies_the_contact_term_and_refuses_one_over_budget(tmp_path):
    """``consolidate_shard_set``'s default fidelity certifies the contact term from the shards' sums (the shards' own
    weights, which the layout keeps) and states the budget; a set over budget x min(F_measured, F_planned) is refused by
    name before any row is moved."""
    from dmipy_sim.replay.consolidate import consolidate_shard_set

    grid, pieces, paths = shard_set_paths(tmp_path)
    manifest, _ = consolidate_shard_set(paths, str(tmp_path / "set"), grid=grid, id="t/set", sub=(1, 1, 1))
    fid = manifest["meta"]["fidelity"]
    assert fid["source"] == "largest_per_shard"
    from dmipy_replay import read_rpk

    shards = [read_rpk(p) for p in paths]
    x = np.concatenate([readings(pk, piece)[1] for pk, piece in zip(shards, pieces)])
    w = np.concatenate([weights_of(pk) for pk in shards])
    assert fid["err_surface_quantisation"] == pytest.approx(float(np.abs((w @ x) / w.sum()).max()), rel=1e-6)
    assert fid["contact_layout"]["ranges"] == planned().ranges
    s = np.concatenate([readings(pk)[0] for pk in shards])
    assert fid["contact_budget"]["F_measured"] == pytest.approx(plug_in_se(s, w), rel=1e-6)
    assert fid["err_surface_quantisation"] <= fid["contact_budget"]["limit"]
    over = ContactLayout(planned().ranges, floor=1e-9, K=8)                # planned for a floor no union reaches
    (tmp_path / "over").mkdir()
    _, _, over_paths = shard_set_paths(tmp_path / "over", over)
    with pytest.raises(ValueError, match=r"contact_quantisation_over_budget: the shard set of 2 shards"):
        consolidate_shard_set(over_paths, str(tmp_path / "over_set"), grid=grid, id="t/over", sub=(1, 1, 1))
    assert not (tmp_path / "over_set" / "manifest.json").exists()


# ----------------------------------------------------------------------- re-encodings that carry no layout
@lru_cache(maxsize=None)
def one_window(rho2):
    walk = _walk_geometry(300, D0, d.Cylinder(2e-6, (0, 0, 1)), 0.01, 5e-4, seed=0, require_gpu=False, K=16, window_T=0.01)
    return build_replay_pack(walk, id=f"t/one{rho2}", license="x", citation="x", device="numpy", blt_temporal_K=16,
                             **stated(dict(rho2_list=[rho2] if rho2 else []), G_max=3.0, of=walk))


@pytest.mark.parametrize("rho2", [1e-4, 0.0])
def test_append_windows_and_rewindow_refuse_an_uncertified_contact_budget(rho2, tmp_path):
    """A continuation's appended windows and a rewindowed pack re-encode the contact channel without the walk's layout or
    its sums: refused by name under a positive relaxivity, built under none."""
    from dmipy_sim.replay.continuation import append_windows, continue_walk
    from dmipy_sim.replay.reencode import rewindow_pack

    pack = one_window(rho2)
    assert pack.meta["compression"]["channels"]["boundary_local_time"] is not None
    cont = continue_walk(pack, 0.01, seed=7, require_gpu=False)
    if rho2 > 0.0:
        with pytest.raises(ValueError, match="contact_budget_uncertified: append_windows"):
            append_windows(pack, cont, seed=7)
        with pytest.raises(ValueError, match="contact_budget_uncertified: rewindow_pack"):
            rewindow_pack(pack, 0.005, out_path=str(tmp_path / "rw.rpk"))
    else:
        assert append_windows(pack, cont, seed=7).n_windows == 2
        assert rewindow_pack(pack, 0.005, out_path=str(tmp_path / "rw.rpk")).n_windows == 2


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


@pytest.mark.parametrize("setting", sorted(ARITHMETIC_SETTINGS))
def test_layout_decision_is_the_recorded_bits_on_every_cpu_arithmetic(setting):
    """Every number the contact layout decision compares -- a derived pack's error and limit per layout tried, on 64
    bands where a BLAS kernel and NumPy's SIMD exp both move last bits, and a walk's planned criterion -- is the
    recorded bits under every arithmetic setting, so no machine chooses another layout at the threshold."""
    expected = (DATA / "layout_decision.sha256").read_text().split()[0]
    assert run_under(setting, DATA / "layout_decision.py") == expected, ARITHMETIC_SETTINGS[setting]


def test_layout_decision_in_process_is_the_recorded_bits():
    from tests.data.replay_fidelity.layout_decision import decision_digest, decision_records

    records = decision_records()
    tried = records["synthetic"]
    assert len(tried) == 6 and max(r["bits"] for r in tried[-1]["ranges"]) == 8      # five refused, the sixth holds
    assert all(t["error"] > t["limit"] for t in tried[:-1]) and tried[-1]["error"] <= tried[-1]["limit"]
    assert decision_digest(records) == (DATA / "layout_decision.sha256").read_text().split()[0]


def test_surface_reading_is_the_readers_to_rounding():
    """The writer's fixed-order contact reading is the reader's formula: the same log-weights to the last bits."""
    from dmipy_sim.replay.bank import _surface_reading
    from tests.data.replay_fidelity.layout_decision import synthetic_contact

    endpoint, bands = synthetic_contact()
    T = 0.01
    arrays, meta = cx.encode_boundary_bands(np.zeros(len(endpoint), np.float32), endpoint.astype(np.float32), bands, T=T,
                                            dtype=np.float64, container=None)
    for gate in [None] + _surface_gates(129):
        ours = _surface_reading(arrays, meta, 2.5e4, gate, T / 128)
        theirs = rc.surface_logweight_bridge(arrays, meta, 2.5e4, gate, T / 128)
        np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-15)
