"""Shards a walker wrote (dmipy-sim#756): packs with whole-cell fidelity and their walkers' own ``voxel_ijk``
(n, 3), from several rounds that read the field at their own intervals. The grid is the recipe's: the consolidator
certifies them on it, and the layout it writes is the layout of shards packed with ``voxel_grid=``."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from dmipy_sim.replay.consolidate import consolidate
from dmipy_sim.replay.consolidate import manifest_grid
from dmipy_replay.phantom import Grid
from dmipy_sim.replay import bank
from dmipy_sim.replay.bank import (build_replay_pack, combine_window_fidelity, declare_whole_cell_fidelity, merge_packs,
                                   plan_contact_container,
                                   voxel_certificate)
from dmipy_replay import ReplayPack, read_rpk
from dmipy_sim.replay.container import write_rpk
from dmipy_sim.spec import StratifiedByVoxel
from dmipy_sim import walk
from tests.conftest import spec_without_source
from tests.test_field_read_interval import BLOCK, FINE
from tests._envelope import walk_envelope


def as_written_by_a_walker(pack, path):
    """``pack`` as a walker writes a shard: whole-cell fidelity and each walker's own voxel."""
    ijk, _ = Grid.from_meta(pack.meta["fidelity"]["per_voxel"]["grid"]).bin(pack.r0)
    arrays = {k: v for k, v in pack.arrays.items() if k != "voxel_certificate"}
    arrays["voxel_ijk"] = ijk.astype(np.int32)
    meta = json.loads(json.dumps(pack.meta)); del meta["fidelity"]["per_voxel"]
    declare_whole_cell_fidelity(meta)
    write_rpk(path, arrays, meta)
    return read_rpk(path)


def certified_table(out):
    pack = ReplayPack.open(out)
    return pack, pack.columns_over(["voxel_ijk", "voxel_certificate"], [(0, 0)])


# ------------------------------------------------------------------------------------- blocks of rounds, no field
@pytest.fixture(scope="module")
def rounds(spec_grid):
    """Block 0 walked in two rounds of different counts (4 and 12 walkers per voxel and pool) over the same voxels and
    block 1 in one: ``(grid, certified shards dir, walker-written shards dir, certified packs, written packs)``."""
    spec, grid, tmp = spec_grid
    spec = spec_without_source(spec)
    tmp = tmp / "walker"; os.makedirs(str(tmp / "certified"), exist_ok=True); os.makedirs(str(tmp / "written"), exist_ok=True)
    plan = [("block-0000.p1.a.r0", 0, 4, 100), ("block-0000.p1.a.r1", 0, 12, 200), ("block-0001.p1", 1, 12, 300)]
    cert, written, walks = [], [], []
    for name, block, per, seed in plan:
        want = np.zeros(grid.shape, np.int64); want[block] = per
        walks.append(walk(spec, T_max=8e-4, block_h=2e-4, seed=seed, require_gpu=False, K=3,
                          seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want}), envelope=walk_envelope(of=spec)))
    # the shards of one walk share the contact layout, fixed once (on its first block, planned for the whole walk)
    layout = plan_contact_container(walks[0], n_walkers=sum(w_.n_walkers for w_ in walks), K=3)
    for (name, *_), w in zip(plan, walks):
        pk = build_replay_pack(w, id=f"t/{name}", license="x", citation="x", K=3, voxel_grid=grid, blt_container=layout,
                               out_path=str(tmp / "certified" / f"{name}.rpk"))
        cert.append(pk); written.append(as_written_by_a_walker(pk, str(tmp / "written" / f"{name}.rpk")))
    return grid, str(tmp / "certified"), str(tmp / "written"), cert, written, tmp


def test_a_walkers_shards_merge_with_the_union_weights_of_their_voxels(rounds):
    """The rounds of a block share (voxel, pool) cells: the merge renormalises their weights to the union by the walkers'
    own ``voxel_ijk``, as it does by the certificate's grid for packed shards, and keeps ``voxel_ijk`` walker-leading."""
    grid, _, _, cert, written, _ = rounds
    a = merge_packs(cert[:2], id="t/a", overlap="recertify")
    b = merge_packs(written[:2], id="t/b", overlap="recertify")
    np.testing.assert_allclose(np.asarray(b.spin_weights), np.asarray(a.spin_weights), rtol=1e-6)
    assert not np.allclose(np.asarray(b.spin_weights), np.concatenate([np.asarray(p.spin_weights) for p in written[:2]]))
    assert np.asarray(b.arrays["voxel_ijk"]).shape == (b.n_walkers, 3)
    assert b.meta["fidelity"]["per_voxel"]["scope"] == "whole_cell"
    np.testing.assert_array_equal(np.asarray(b.arrays["voxel_ijk"]), np.concatenate([np.asarray(p.arrays["voxel_ijk"]) for p in written[:2]]))


def test_multi_window_build_and_merge_keep_the_pack_voxel_certificate(spec_grid, tmp_path):
    spec, grid, _ = spec_grid
    spec = spec_without_source(spec)
    paths = []
    counts = np.full(grid.shape, 4)
    walks = {seed: walk(spec, T_max=8e-4, window_T=4e-4, block_h=2e-4, seed=seed, require_gpu=False, K=3,
                        seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": counts, "intra": counts}),
                        envelope=walk_envelope(of=spec)) for seed in (100, 200)}
    layout = plan_contact_container(walks[100], n_walkers=sum(w_.n_walkers for w_ in walks.values()), K=3)
    for seed, cw in walks.items():
        path = tmp_path / f"shard-{seed}.rpk"
        build_replay_pack(cw, id="t/shard", license="x", citation="x", K=3, voxel_grid=grid, blt_container=layout, out_path=str(path))
        pk = read_rpk(path)
        assert pk.n_windows == 2
        fid = pk.meta["fidelity"]
        assert "per_voxel" in fid
        windows = [window["per_voxel"] for window in fid["windows"]]
        assert fid["per_voxel"]["floor_max"] == max(window["floor_max"] for window in windows)
        assert fid["per_voxel"]["err_max"] is None
        assert fid["per_voxel"]["within_2x_floor_fraction"] is None
        assert fid["per_voxel"]["grid"] == grid.to_meta()
        paths.append(path)

    merged = merge_packs(paths, id="t/merged", overlap="recertify", out_path=str(tmp_path / "merged.rpk"))
    assert merged.n_windows == 2
    summary = merged.meta["fidelity"]["per_voxel"]
    assert summary["grid"] == grid.to_meta()
    assert summary["shards"] == 2 and summary["recertified"]
    np.testing.assert_array_equal(merged.arrays["voxel_certificate"][..., 0], np.full((8, 2), 8))


def test_multi_window_build_combines_voxel_fidelity_over_all_windows(monkeypatch, tmp_path):
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.geometry import FreeDiffusion

    grid = Grid(shape=(3, 1, 1), voxel_size_m=(1e-3,) * 3, origin_m=(-5e-4,) * 3)
    cw = _walk_geometry(12, 2e-9, FreeDiffusion(), 8e-4, 2e-4, seed=7, require_gpu=False, K=3, window_T=4e-4)
    # Controlled certificate rows exercise finite errors, which the coded floor estimator leaves unknown.
    floors = ([0.125, 0.25, 0.25], [0.0625, 0.125, 0.5])
    errors = ([0.125, 0.25, 0.25], [0.25, 0.5, 0.5])
    measurements = iter(zip(floors, errors))

    def measure(*args, **kwargs):
        floor, error = next(measurements)
        return (np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), [0], np.full((3, 1), 4),
                np.array(floor)[:, None], np.array(error)[:, None])

    monkeypatch.setattr(bank, "voxel_floor_coded", measure)
    path = tmp_path / "windows.rpk"
    build_replay_pack(cw, id="test/windows", license="x", citation="x", K=3,
                      envelope=walk_envelope(of=cw.spec), voxel_grid=grid, out_path=str(path))
    fidelity = read_rpk(path).fidelity
    summary = fidelity["per_voxel"]
    assert summary["floor_max"] == 0.5
    assert summary["floor_median"] == 0.25
    assert summary["err_max"] == 0.75
    assert summary["within_2x_floor_fraction"] == pytest.approx(1 / 3, abs=5e-7)
    assert summary["windows_combined"] == "worst over windows"


@pytest.mark.parametrize("key, value", [
    ("walkers_min", 5),
    ("n_voxels", 2),
    ("grid", {"shape": [2, 1, 1]}),
    ("pools", [1]),
    ("thin_voxels", 1),
])
def test_window_voxel_census_disagreement_is_refused_by_name(key, value):
    summary = dict(grid={"shape": [1, 1, 1]}, pools=[0], n_voxels=1, walkers_min=4, thin_voxels=0,
                   floor_max=0.1, floor_median=0.1, err_max=None, within_2x_floor_fraction=None)
    with pytest.raises(ValueError, match=rf"window 1 disagrees with window 0 in fidelity\.per_voxel\.{key}"):
        combine_window_fidelity([dict(per_voxel=summary), dict(per_voxel=dict(summary, **{key: value}))])


def _two_window_rows():
    """Certificate rows for the two windows of the smallest multi-window fixture: window 1's floor exceeds
    window 0's on voxel 2."""
    ijk = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    pools = [0]
    counts = np.full((3, 1), 4)
    floors = ([0.125, 0.25, 0.25], [0.0625, 0.125, 0.5])
    errors = ([0.125, 0.25, 0.25], [0.25, 0.5, 0.5])
    rows = [(ijk, pools, np.stack([counts, np.array(f)[:, None], np.array(e)[:, None]], axis=-1))
            for f, e in zip(floors, errors)]
    return rows, floors, errors


def test_multi_window_build_stores_the_voxel_table_bounded_over_all_windows(monkeypatch, tmp_path):
    """A two-window build stores ONE voxel table bounded over the windows: per (voxel, pool) the walkers of the
    one census, the largest floor over the windows and the summed error, and its ``fidelity.per_voxel`` is the
    summary of that stored table."""
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.geometry import FreeDiffusion

    grid = Grid(shape=(3, 1, 1), voxel_size_m=(1e-3,) * 3, origin_m=(-5e-4,) * 3)
    cw = _walk_geometry(12, 2e-9, FreeDiffusion(), 8e-4, 2e-4, seed=7, require_gpu=False, K=3, window_T=4e-4)
    rows, floors, errors = _two_window_rows()
    measurements = iter(rows)

    def measure(*args, **kwargs):
        ijk, pools, cert = next(measurements)
        return ijk, pools, cert[..., 0], cert[..., 1], cert[..., 2]

    monkeypatch.setattr(bank, "voxel_floor_coded", measure)
    path = tmp_path / "windows.rpk"
    build_replay_pack(cw, id="test/windows", license="x", citation="x", K=3,
                      envelope=walk_envelope(of=cw.spec), voxel_grid=grid, out_path=str(path))
    pack = read_rpk(path)
    assert pack.n_windows == 2
    np.testing.assert_array_equal(np.asarray(pack.arrays["voxel_ijk"]), rows[0][0])
    cert = np.asarray(pack.arrays["voxel_certificate"], np.float64)
    np.testing.assert_allclose(cert[..., 0], rows[0][2][..., 0], rtol=1e-6)                          # the walkers are window 0's
    np.testing.assert_allclose(cert[..., 1], np.maximum(floors[0], floors[1])[:, None], rtol=1e-6)     # the row-wise max floor
    assert cert[2, 0, 1] > rows[0][2][2, 0, 1]                                                          # window 1's larger floor is the one stored
    np.testing.assert_allclose(cert[..., 2], (np.array(errors[0]) + np.array(errors[1]))[:, None], rtol=1e-6)  # the row-wise sum
    # the summary of the stored table is the combined fidelity.per_voxel
    pv = pack.meta["fidelity"]["per_voxel"]
    recomputed = bank.per_voxel_summary(grid.to_meta(), rows[0][1], cert, windows_combined="worst over windows")
    assert set(pv) == set(recomputed)
    for k, v in recomputed.items():
        if isinstance(v, float):
            assert pv[k] == pytest.approx(v, rel=5e-6), k       # the meta states six significant digits
        else:
            assert pv[k] == v, k


def test_a_single_window_build_stores_its_own_voxel_table(monkeypatch, tmp_path):
    """One window: the stored table is the window's own rows and the summary its own, with no window bound."""
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.geometry import FreeDiffusion

    grid = Grid(shape=(3, 1, 1), voxel_size_m=(1e-3,) * 3, origin_m=(-5e-4,) * 3)
    cw = _walk_geometry(12, 2e-9, FreeDiffusion(), 8e-4, 2e-4, seed=7, require_gpu=False, K=3)
    rows, _, _ = _two_window_rows()
    ijk, pools, cert = rows[0]

    def measure(*args, **kwargs):
        return ijk, pools, cert[..., 0], cert[..., 1], cert[..., 2]

    monkeypatch.setattr(bank, "voxel_floor_coded", measure)
    path = tmp_path / "single.rpk"
    build_replay_pack(cw, id="test/single", license="x", citation="x", K=3,
                      envelope=walk_envelope(of=cw.spec), voxel_grid=grid, out_path=str(path))
    pack = read_rpk(path)
    assert pack.n_windows == 1
    np.testing.assert_array_equal(np.asarray(pack.arrays["voxel_ijk"]), ijk)
    np.testing.assert_allclose(np.asarray(pack.arrays["voxel_certificate"], np.float64), cert, rtol=1e-6)
    pv = pack.meta["fidelity"]["per_voxel"]
    assert "windows_combined" not in pv
    recomputed = bank.per_voxel_summary(grid.to_meta(), pools, np.asarray(pack.arrays["voxel_certificate"], np.float64))
    assert set(pv) == set(recomputed)
    for k, v in recomputed.items():
        if isinstance(v, float):
            assert pv[k] == pytest.approx(v, rel=5e-6), k
        else:
            assert pv[k] == v, k


def test_a_later_window_handing_its_rows_in_another_voxel_order_is_refused_by_name():
    """The windows' certificate rows are in window 0's voxel order; another order is refused by name."""
    rows, _, _ = _two_window_rows()
    ijk, pools, cert = rows[1]
    with pytest.raises(ValueError, match="window 1 hands its voxel rows in another order than window 0's voxel_ijk"):
        bank._combine_window_certificates([rows[0], (ijk[::-1], pools, cert[::-1])])


def test_a_later_window_with_another_walker_census_is_refused_by_name():
    """One census across the windows: a later window whose (voxel, pool) walker counts differ is refused by name."""
    rows, _, _ = _two_window_rows()
    ijk, pools, cert = rows[1]
    other = cert.copy(); other[1, 0, 0] = 5.0
    with pytest.raises(ValueError, match="window 1 disagrees with window 0 in the per-voxel walker census"):
        bank._combine_window_certificates([rows[0], (ijk, pools, other)])


def test_the_pack_certificate_is_the_one_a_build_with_the_grid_measures(rounds):
    grid, _, _, cert, written, _ = rounds
    arrays, pv = voxel_certificate(written[2], grid)
    np.testing.assert_array_equal(arrays["voxel_ijk"], cert[2].arrays["voxel_ijk"])
    np.testing.assert_allclose(arrays["voxel_certificate"], cert[2].arrays["voxel_certificate"], rtol=1e-6, equal_nan=True)
    # the pack's meta states six significant digits (``_round_sig``): a relative half unit of the last one is 5e-6
    for k in ("n_voxels", "walkers_min", "floor_max", "floor_median", "thin_voxels", "pools"):
        assert pv[k] == pytest.approx(cert[2].meta["fidelity"]["per_voxel"][k], rel=5e-6)


def test_a_layout_of_walkers_shards_is_the_layout_of_certified_shards(rounds, tmp_path):
    grid, cdir, wdir, cert, written, tmp = rounds
    ref, ref_idx = consolidate(cdir, str(tmp_path / "ref"), blocks=[0, 1], id="t/layout")
    man, idx = consolidate(wdir, str(tmp_path / "out"), blocks=[0, 1], id="t/layout", grid=grid)
    assert idx == ref_idx
    pv, pv_ref = man["meta"]["fidelity"]["per_voxel"], ref["meta"]["fidelity"]["per_voxel"]
    assert pv["n_voxels"] == pv_ref["n_voxels"] == 8 and pv["shards"] == pv_ref["shards"] == 2
    assert pv["within_2x_floor_fraction"] is None and pv["err_max"] is None            # the error is the pack's, not a voxel's
    for k in ("walkers_min", "floor_max", "floor_median", "thin_voxels", "pools"):
        assert pv[k] == pytest.approx(pv_ref[k], rel=5e-6)      # both state six significant digits
    assert pv["grid"] == pv_ref["grid"]
    pack, table = certified_table(str(tmp_path / "out")); _, table_ref = certified_table(str(tmp_path / "ref"))
    np.testing.assert_array_equal(table["voxel_ijk"], table_ref["voxel_ijk"])
    np.testing.assert_allclose(table["voxel_certificate"], table_ref["voxel_certificate"], rtol=1e-5, equal_nan=True)
    assert pack.meta["fidelity"]["per_voxel"]["grid"] == grid.to_meta() and pack.n_rows == sum(p.n_walkers for p in cert)
    # the rows of the block of two rounds are the union's: one weight per (voxel, pool) cell, summing to the cell's fraction
    pack_ref = ReplayPack.open(str(tmp_path / "ref"))
    np.testing.assert_allclose(np.asarray(pack.view(contact=True).spin_weights), np.asarray(pack_ref.view(contact=True).spin_weights), rtol=1e-5)


def test_the_grid_is_the_recipes_and_nothing_else_stands_in_for_it(rounds, tmp_path):
    grid, cdir, wdir, *_ = rounds
    with pytest.raises(ValueError, match="no per-voxel certificate .* no voxel grid is given"):
        consolidate(wdir, str(tmp_path / "none"), blocks=[1], id="t/none")
    other = Grid(shape=(2, 2, 2), voxel_size_m=(10e-6,) * 3, origin_m=(7e-6,) * 3)
    with pytest.raises(ValueError, match="is not the recipe's"):
        consolidate(cdir, str(tmp_path / "other"), blocks=[1], id="t/other", grid=other)


def test_the_grid_of_a_manifest():
    g = manifest_grid(dict(grid=dict(shape=[2, 3, 4], voxel_size_m=[1e-5, 2e-5, 3e-5], origin_m=[0.0, 1e-6, 2e-6], attach="substrate")))
    assert g.shape == (2, 3, 4) and g.voxel_size_m == (1e-5, 2e-5, 3e-5) and g.origin_m == (0.0, 1e-6, 2e-6)


# ----------------------------------------------------------------- two blocks that read the strand field at their own intervals
@pytest.fixture(scope="module")
def field_blocks(tmp_path_factory):
    """Block 0 reads the field at the step, block 1 once per block; each one slab of the grid, walked with the strand
    field by the adaptive producer: ``(grid, directory of shards written by a walker, packs)``."""
    from dmipy_sim.io.strands import concat_centerlines, write_tck
    from dmipy_sim.spec import disco_spec
    tmp = tmp_path_factory.mktemp("fieldblocks"); os.makedirs(str(tmp / "w"))
    cls_ = [np.array([[x, 0, -12e-6], [x, 0.5e-6, 0], [x, 0, 12e-6]]) + 10e-6 for x in (-5e-6, 0, 5e-6)]
    tck, dia = str(tmp / "t.tck"), str(tmp / "d.txt")
    write_tck(tck, *concat_centerlines(cls_), coordinate_unit_m=25e-6)
    np.savetxt(dia, np.array([2 * r for r in (1.5e-6, 1.0e-6, 2.0e-6)]) / 1e-3)
    spec = disco_spec(tck, dia, side_m=20e-6)
    grid = Grid(shape=(2, 2, 2), voxel_size_m=(10e-6,) * 3, origin_m=(5e-6,) * 3)
    packs = []
    for block, interval in ((0, FINE), (1, BLOCK)):
        want = np.zeros(grid.shape, np.int64); want[block] = 6
        w = walk(spec, None, 4e-4, BLOCK, seed=3 + block, n_probe=2000, require_gpu=False, adaptive_steps=True, K=4,
                      field_cutoff_max_m=25e-6, seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want}),
                      **({} if interval is None else dict(field_read_interval=interval)), envelope=walk_envelope(of=spec))
        pk = build_replay_pack(w, id=f"t/b{block}", license="x", citation="x", K=4, susc_path_K=4, device="numpy", voxel_grid=grid,
                               position_container=None, blt_container=None)
        packs.append(as_written_by_a_walker(pk, str(tmp / "w" / f"block-{block:04d}.p1.rpk")))
    return grid, str(tmp / "w"), packs


def test_a_layout_of_blocks_reads_the_field_at_the_coarsest(field_blocks, tmp_path):
    grid, wdir, (b0, b1) = field_blocks
    assert b0.meta["walk_params"]["field_read_interval"] < b1.meta["walk_params"]["field_read_interval"]
    man, idx = consolidate(wdir, str(tmp_path / "out"), blocks=[0, 1], id="t/field", grid=grid)
    meta = man["meta"]
    assert meta["walk_params"]["field_read_interval"] == b1.meta["walk_params"]["field_read_interval"] == pytest.approx(BLOCK)
    env, env1 = meta["replay_envelope"]["field_read"], b1.meta["replay_envelope"]["field_read"]
    assert {k: v for k, v in env.items() if k != "read_limit_B0_chi_T"} == {k: v for k, v in env1.items() if k != "read_limit_B0_chi_T"}
    # the term at the coarsest interval on the blocks' read series together (walker-weighted)
    from dmipy_sim.engine.accumulate import field_read_term
    n = np.asarray([b.meta["walk_params"]["n_walkers"] for b in (b0, b1)], np.float64)
    qv = (n[:, None] * np.asarray([b.meta["walk_params"]["qv"]["field_increments"] for b in (b0, b1)])).sum(0) / n.sum()
    consts = np.max([b.meta["compression"]["channels"]["susc_field_basis"]["read"]["constants"] for b in (b0, b1)], axis=0)
    at = env1["term_at"]
    assert meta["fidelity"]["terms"]["field_read"] == pytest.approx(field_read_term(BLOCK, qv, at["B0"], at["chi"], consts))
    assert meta["fidelity"]["terms"]["field_read"] > b0.meta["fidelity"]["terms"]["field_read"]
    assert [s["field_read_interval"] for s in meta["provenance"]["shards"]] == [b0.meta["walk_params"]["field_read_interval"], BLOCK]
    t = meta["fidelity"]["terms"]
    assert meta["fidelity"]["err_max"] >= t["truncation"] + sum(t["quadrature"].values()) + t["field_read"] + t["rounding"] - 1e-15
    pack = ReplayPack.open(str(tmp_path / "out"))
    pv = pack.meta["fidelity"]["per_voxel"]
    assert pv["n_voxels"] == 8 and pv["floor_median"] > 0 and pv["grid"] == grid.to_meta()
