"""A distributed fill: the packs of disjoint voxel blocks of one walk merge into one pack.

Each device seeds and walks its block of the voxel grid and packs it with the per-voxel certificate; `merge_packs`
concatenates the walker-indexed arrays, unions the certificates, and refuses two shards that hold the same voxel.
The merged pack replays exactly as the shards combined by their walker weights.
"""
from __future__ import annotations

import dataclasses
import warnings

import dmipy_replay.replay.compression as _r_compression

import numpy as np
import pytest

import dmipy_sim as d

import dmipy_replay as dr
from dmipy_sim.io.strands import write_tck
from dmipy_replay.phantom import Grid
from dmipy_sim.replay.bank import build_replay_pack, merge_packs, voxel_fidelity_volumes
from dmipy_sim.spec import disco_spec, StratifiedByVoxel
from dmipy_sim import walk
from dmipy_replay.spec.tissue import Tissue
from tests.conftest import spec_without_source
from tests._envelope import TEST_BAND_HZ, TEST_G_MAX, shard_containers, walk_envelope


@pytest.fixture(scope="module")
def shards(spec_grid):
    spec, grid, tmp = spec_grid
    spec = spec_without_source(spec)      # pack-merge mechanics, not the field tier
    packs = []
    for b in (0, 1):
        want = np.zeros(grid.shape, np.int64); want[b] = 12                    # the block: one x-slab of the grid
        w = walk(spec, T_max=8e-4, block_h=2e-4, seed=7 + b, require_gpu=False, K=3,
                      seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want}), envelope=walk_envelope(of=spec, G_max=TEST_G_MAX))
        packs.append(build_replay_pack(w, id=f"t/shard-{b}", license="x", citation="x", K=3, voxel_grid=grid,
                                       out_path=str(tmp / f"shard-{b}.rpk"), envelope=w.envelope.replace(band_hz=TEST_BAND_HZ),
                                       **shard_containers(packs)))
    return packs, grid, tmp


def test_the_merged_pack_replays_as_the_weight_combined_shards(shards):
    (a, b), grid, tmp = shards
    m = merge_packs([a, b], id="t/merged", out_path=str(tmp / "merged.rpk"))
    assert m.n_walkers == a.n_walkers + b.n_walkers and m.meta["walk_params"]["seed"] == [7, 8]
    seq = dr.set_b(dr.pgse([[1, 0, 0], [0, 0, 1]], 0.2e-3, 0.5e-3, gradient_strengths=0.1, n_t=m.n_t, slew_rate=np.inf), [1e9, 1e9])
    wa, wb = np.asarray(a.spin_weights).sum(), np.asarray(b.spin_weights).sum()
    def combined(**kw):                                                        # the shards' complex signals, by weight
        return np.abs((wa * a.replay(seq, complex_signal=True, **kw) + wb * b.replay(seq, complex_signal=True, **kw)) / (wa + wb))
    expect = combined()
    np.testing.assert_allclose(m.replay(seq), expect, rtol=1e-6)
    np.testing.assert_allclose(m.replay(seq, tissue=Tissue(rho2=1e-5)), combined(tissue=Tissue(rho2=1e-5)), rtol=1e-6)
    from dmipy_replay import read_rpk
    back = read_rpk(str(tmp / "merged.rpk"))
    np.testing.assert_allclose(back.replay(seq), expect, rtol=1e-6)
    # the certificate: the union of the two blocks, each voxel from its shard
    g, floors, counts = voxel_fidelity_volumes(m)
    _, fa, ca = voxel_fidelity_volumes(a); _, fb, cb = voxel_fidelity_volumes(b)
    for name in counts:
        np.testing.assert_array_equal(counts[name], ca[name] + cb[name])
        np.testing.assert_allclose(floors[name], np.where(ca[name] > 0, fa[name], fb[name]))
    pv = m.meta["fidelity"]["per_voxel"]
    assert pv["shards"] == 2 and pv["n_voxels"] == 8 and m.meta["provenance"]["shards"][1]["id"] == "t/shard-1"
    assert not m.meta["compression"]["precision_tiers"]["usable"]                 # ordered by shard, not shuffled


def test_voxel_blocks_state_the_floor_of_the_union(shards):
    """Disjoint voxels under a per-voxel certificate: each voxel's row is one shard's, the pack-level floor is the union's
    own (``exact_union``), and the restated ``within_2x_floor`` follows the merged values."""
    (a, b), grid, tmp = shards
    fid = merge_packs([a, b], id="t/blocks").meta["fidelity"]
    fa, fb = a.meta["fidelity"], b.meta["fidelity"]
    assert fid["floor_combined"] == "exact_union"
    assert fid["floor_max"] <= max(fa["floor_max"], fb["floor_max"]) and fid["err_max"] == max(fa["err_max"], fb["err_max"])
    assert fid["within_2x_floor"] == bool(fid["err_max"] <= 2 * fid["floor_max"])


def test_two_shards_of_the_same_block_are_refused(shards):
    (a, b), grid, tmp = shards
    with pytest.raises(ValueError, match="same voxel"):
        merge_packs([a, a], id="t/dup")



def test_passes_of_one_block_merge_with_the_union_weights(spec_grid):
    """A first pass of 4 walkers per voxel and pool and a top-up of 12, seeded apart, walked on the same block:
    the merged shard's walkers of a (voxel, pool) all carry one weight, the voxel's fraction over the union's
    count (each pass alone summed to that fraction with its own count), the certificate counts the union, and
    the replay is the union's weighted signal, not the two passes weighed alike."""
    spec, grid, tmp = spec_grid
    spec = spec_without_source(spec)      # pack-merge mechanics, not the field tier
    packs, walks = [], []
    for p_, per in ((1, 4), (2, 12)):
        want = np.zeros(grid.shape, np.int64); want[0] = per
        w = walk(spec, T_max=8e-4, block_h=2e-4, seed=100 * p_, require_gpu=False, K=3,
                      seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want}), envelope=walk_envelope(of=spec, G_max=TEST_G_MAX))
        walks.append(w)
        packs.append(build_replay_pack(w, id=f"t/pass-{p_}", license="x", citation="x", K=3, voxel_grid=grid, out_path=str(tmp / f"pass-{p_}.rpk"),
                                       envelope=w.envelope.replace(band_hz=TEST_BAND_HZ), **shard_containers(packs)))   # its 3 bands
    m = merge_packs(packs, id="t/union", out_path=str(tmp / "union.rpk"), overlap="recertify")
    from dmipy_sim.replay import compression as _cx
    start = _r_compression.read_position_coeffs(m.arrays, dtype=np.float64)[:, 0, :]                          # the walkers' start positions
    vox = grid.bin(start)[0]; pool = np.asarray(_r_compression.decode_occupancy(m.arrays, m.meta["compression"]["channels"]["compartment"])["comp"][0])   # the label at the start
    cells = [tuple(v) + (int(p_),) for v, p_ in zip(vox.tolist(), pool)]
    shard = np.repeat([0, 1], [pk.n_walkers for pk in packs])
    wm = np.asarray(m.spin_weights, np.float64); ws = np.concatenate([np.asarray(pk.spin_weights, np.float64) for pk in packs])
    for c in set(cells):
        sel = np.array([k_ == c for k_ in cells])
        np.testing.assert_allclose(wm[sel], wm[sel][0], rtol=1e-6)                                     # one weight per (voxel, pool)
        own = [ws[sel & (shard == s_)].sum() for s_ in (0, 1) if (sel & (shard == s_)).any()]        # each pass's census of the fraction
        np.testing.assert_allclose(wm[sel].sum(), np.mean(own), rtol=1e-6)                             # the union takes their mean
    g, floors, counts = voxel_fidelity_volumes(m)
    for name in counts:
        assert counts[name][0].sum() == 16 * 4 and counts[name][1].sum() == 0
    seq = dr.set_b(dr.pgse([[1, 0, 0]], 0.2e-3, 0.5e-3, gradient_strengths=0.1, n_t=m.n_t, slew_rate=np.inf), [1e9])
    E = np.concatenate([pk.walker_signals(seq)[2] for pk in packs])                     # per-walker complex signals
    np.testing.assert_allclose(m.replay(seq), np.abs((wm[:, None] * E).sum(0) / wm.sum()), rtol=1e-6)
    alike = np.abs((ws[:, None] * E).sum(0) / ws.sum())
    assert not np.allclose(m.replay(seq), alike, rtol=1e-6)


def test_pieces_of_one_drawn_plan_keep_the_plans_weights(spec_grid, monkeypatch):
    """One draw of 6 walkers per voxel and pool, cut into a piece with extra water alone and a piece with the rest of it
    and all intra water: every walker already has its weight in the whole, so the joined pack weighs each pool as the
    plan does. Weighed as independent samples the pool in two pieces would count half."""
    from dmipy_sim.spec.seeding import DrawnSeeds
    from dmipy_sim.spec.walk import draw_seeds
    spec, grid, tmp = spec_grid
    spec = spec_without_source(spec)
    want = np.zeros(grid.shape, np.int64)
    want[0] = 6
    drawn = draw_seeds(spec, StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want}), 11)
    parts = [{"extra": slice(0, None, 2), "intra": slice(0, 0)}, {"extra": slice(1, None, 2), "intra": slice(None)}]
    packs, pools = [], []
    for i, part in enumerate(parts):
        piece = DrawnSeeds(positions={k: np.asarray(drawn.positions[k])[s] for k, s in part.items()},
                           weights={k: np.asarray(drawn.weights[k])[s] for k, s in part.items()}, grid=grid, seed=11,
                           drawn_from=drawn.drawn_from)
        w = walk(spec, T_max=8e-4, block_h=2e-4, seed=40 + i, require_gpu=False, K=3, seeding=piece,
                 envelope=walk_envelope(of=spec, G_max=TEST_G_MAX))
        pools.append(np.asarray(w.compartment).reshape(w.n_walkers, -1)[:, 0])
        packs.append(build_replay_pack(w, id=f"t/piece-{i}", license="x", citation="x", K=3, voxel_grid=grid,
                                       envelope=w.envelope.replace(band_hz=TEST_BAND_HZ), **shard_containers(packs)))
    own = np.concatenate([np.asarray(pk.spin_weights) for pk in packs])
    joined = merge_packs(packs, id="t/planned", overlap="recertify", weights="planned")
    np.testing.assert_array_equal(joined.spin_weights, own)
    in_extra = np.concatenate(pools) == next(p.id for p in spec.pools if p.name == "extra")
    assert in_extra.sum() == len(drawn.positions["extra"])
    share = np.asarray(drawn.weights["extra"]).sum() / sum(np.asarray(v).sum() for v in drawn.weights.values())
    np.testing.assert_allclose(own[in_extra].sum() / own.sum(), share, rtol=1e-6)
    independent = np.asarray(merge_packs(packs, id="t/independent", overlap="recertify").spin_weights)
    ratio = lambda w: w[in_extra].sum() / w[~in_extra].sum()
    from dmipy_sim.replay import bank
    asked = []
    original = bank.on_voxel_face
    monkeypatch.setattr(bank, "on_voxel_face", lambda positions, on: asked.append((len(positions), on.shape)) or original(positions, on))
    merge_packs(packs, id="t/faces", overlap="recertify")
    assert asked == [(own.size, tuple(grid.shape))]
    np.testing.assert_allclose(ratio(independent), ratio(own) / 2, rtol=1e-3)
    with pytest.raises(ValueError, match="'independent'.*'planned'"):
        merge_packs(packs, id="t/unknown", overlap="recertify", weights="own")


def test_weights_that_differ_within_a_pool_are_kept_or_refused_never_levelled(spec_grid):
    """Walkers of one pool on three objects with their own weights (a share over an unequal count each), over two pieces:
    kept as they are in the pieces of one plan, refused by name as independent samples."""
    spec, grid, tmp = spec_grid
    spec = spec_without_source(spec)
    want = np.zeros(grid.shape, np.int64)
    want[0] = 6
    share, packs, own = np.array([0.5, 1.0, 2.0]), [], []
    for i, counts in enumerate(([3, 1, 2], [1, 3, 2])):
        w = walk(spec, T_max=8e-4, block_h=2e-4, seed=60 + i, require_gpu=False, K=3, envelope=walk_envelope(of=spec, G_max=TEST_G_MAX),
                 seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want}))
        object_of = np.resize(np.repeat(np.arange(3), counts), w.n_walkers)
        w = dataclasses.replace(w, weights=(share / 4)[object_of].astype(np.float32))
        own.append(w.weights)
        pk = build_replay_pack(w, id=f"t/three-{i}", license="x", citation="x", K=3, voxel_grid=grid,
                               envelope=w.envelope.replace(band_hz=TEST_BAND_HZ), **shard_containers(packs))
        packs.append(pk)
    np.testing.assert_array_equal(merge_packs(packs, id="t/three", overlap="recertify", weights="planned").spin_weights, np.concatenate(own))
    with pytest.raises(ValueError, match="^merge_weights_not_a_census:"):
        merge_packs(packs, id="t/three", overlap="recertify")


def test_a_walker_across_a_face_is_no_sample_of_the_neighbour():
    """Two shards that each sampled their own voxel, and a start of the one stored just across the face: alone in the
    neighbour it does not halve that voxel's pool, and beside other walkers it is not refused for its own weight."""
    from dmipy_sim.replay.bank import on_voxel_face, union_weights
    grid = Grid(shape=(2, 1, 1), voxel_size_m=(1e-5,) * 3, origin_m=(5e-6,) * 3)
    n, other = 9941, 7000
    rng = np.random.default_rng(3)
    x = np.r_[rng.uniform(1e-7, 9.9e-6, n), np.nextafter(np.float32(1e-5), np.float32(1)), rng.uniform(1.01e-5, 1.99e-5, other)]
    P = np.stack([x, np.full(x.size, 3e-6), np.full(x.size, 4e-6)], 1).astype(np.float32)
    own = np.r_[np.full(n + 1, 1.0 / (n + 1)), np.full(other, 1.0 / other)]
    vox = grid.bin(P)[0][:, 0]
    face = on_voxel_face(P, grid)
    assert face.sum() == 1 and face[n] and vox[n] == 1
    pool = np.zeros(x.size, np.int64)
    apart = np.r_[np.zeros(n + 1, np.int64), np.ones(other, np.int64)]
    joined = union_weights(own, apart, vox, pool, on_face=face)
    for v in (0, 1):
        assert abs(joined[vox == v].sum() - 1) < 2.1e-4
    np.testing.assert_allclose(joined, own, rtol=1e-12)
    together = np.zeros(x.size, np.int64)
    np.testing.assert_allclose(union_weights(own, together, vox, pool, on_face=face), own, rtol=1e-12)
    # a start of the voxel itself near its face weighs what its neighbours in the voxel weigh, and is counted with them
    small, large = 100, 400
    weights = np.r_[np.full(small, 1 / small), np.full(large, 1 / large)]
    near = np.arange(small + large) < 30
    zero = np.zeros(small + large, np.int64)
    both = union_weights(weights, np.repeat([0, 1], [small, large]), zero, zero, on_face=near)
    np.testing.assert_allclose(both.sum(), 1, rtol=1e-12)
    with pytest.raises(ValueError, match="^merge_censuses_disagree: voxel 1") as halved:   # counted as a sample, it would halve the pool
        union_weights(own, apart, vox, pool)
    assert "1 walkers" in str(halved.value) and "7000 walkers" in str(halved.value)
    with pytest.raises(ValueError, match="^merge_weights_not_a_census:"):
        union_weights(own, together, vox, pool)


def test_shards_agree_to_rounding_and_differ_for_real(shards, tmp_path):
    """Two shards of one spec computed on two machines differ in the substrate frame by an ulp (BLAS rounding); the
    merge takes them as the same spec. A real difference in the walk parameters is still refused, naming it."""
    import copy
    from dmipy_replay import ReplayPack
    packs, grid, tmp = shards
    a, b = packs
    meta = copy.deepcopy(b.meta)
    frame = np.asarray(meta["walk_params"]["substrate_frame"], float)
    meta["walk_params"]["substrate_frame"] = (frame * (1 + 2e-16)).tolist()          # an ulp: not a different spec
    b_ulp = ReplayPack(dict(b.arrays), meta)
    m = merge_packs([a, b_ulp], id="t/ulp", overlap="refuse")
    assert m.n_walkers == a.n_walkers + b.n_walkers
    meta = copy.deepcopy(b.meta)                                                     # the cited file's local path is the machine's
    for f in (meta.get("substrate", {}).get("provenance") or {}).get("files") or []:
        f["path"] = "/another/machine/" + f["path"].split("/")[-1]
    meta["substrate"].setdefault("provenance", {})["software"] = {"name": "dmipy-sim", "version": "0.0.0"}   # another writer
    assert merge_packs([a, ReplayPack(dict(b.arrays), meta)], id="t/path", overlap="refuse").n_walkers == m.n_walkers
    meta = copy.deepcopy(b.meta); meta["walk_params"]["T_max"] = meta["walk_params"]["T_max"] * 2
    with pytest.raises(ValueError, match="differ in walk_params"):
        merge_packs([a, ReplayPack(dict(b.arrays), meta)], id="t/other", overlap="refuse")


# ---- two censuses of one (voxel, pool) that disagree are refused, not averaged -------------------------------------------------

def _census_shards(n_vox, n_per, fractions):
    """Walkers of ``len(fractions)`` shards over ``n_vox`` voxels of one pool: shard ``s`` has ``n_per`` walkers per voxel
    weighing alike, summing to ``fractions[s](voxel)``. Returns ``(w, shard, voxel, pool)``."""
    shard = np.repeat(np.arange(len(fractions)), n_vox * n_per)
    voxel = np.tile(np.repeat(np.arange(n_vox), n_per), len(fractions))
    w = np.concatenate([np.repeat(f(np.arange(n_vox)) / n_per, n_per) for f in fractions])
    return w, shard, voxel, np.zeros(w.size, np.int64)


def test_a_second_piece_holding_half_the_pool_is_refused_and_named():
    from dmipy_sim.replay.bank import union_weights
    base = lambda v: 0.4 + 0.2 * (v % 3) / 2
    half = lambda v: np.where(v == 7, 0.5 * base(v), base(v))                # shard 1 holds half of voxel 7's pool
    w, shard, voxel, pool = _census_shards(200, 300, [base, half, base])
    with pytest.raises(ValueError, match=r"^merge_censuses_disagree: voxel 7, pool 0: shard 1 holds a fraction") as e:
        union_weights(w, shard, voxel, pool)
    assert "weights='planned'" in str(e.value) and "standard errors" in str(e.value) and "300 walkers" in str(e.value)
    # the pieces of one plan keep their weights, and shards that agree are merged as before
    w2, shard2, voxel2, pool2 = _census_shards(200, 300, [base, base, base])
    joined = union_weights(w2, shard2, voxel2, pool2)
    np.testing.assert_allclose(np.bincount(voxel2, weights=joined), base(np.arange(200)) , rtol=1e-12)


def test_nine_tenths_of_the_pool_is_seen_only_where_the_counts_allow_it():
    """A piece holding nine tenths differs by 0.1 f: 1.3 standard errors at 300 walkers a voxel (not seen, and not
    refused), 10 at 20,000 (seen)."""
    from dmipy_sim.replay.bank import union_weights
    base = lambda v: np.full(v.shape, 0.5)
    nine = lambda v: np.where(v == 3, 0.45, 0.5)
    w, shard, voxel, pool = _census_shards(20, 300, [base, nine])
    assert abs(union_weights(w, shard, voxel, pool)[(voxel == 3)].sum() - 0.475) < 1e-9     # the mean of the two, unseen
    w, shard, voxel, pool = _census_shards(20, 20000, [base, nine])
    with pytest.raises(ValueError, match="^merge_censuses_disagree: voxel 3, pool 0"):
        union_weights(w, shard, voxel, pool)


def test_the_censuses_are_compared_per_pool_so_that_two_pools_errors_cannot_cancel():
    """Shard 1 holds half of pool 0 and the matching excess of pool 1: the voxel's total agrees, the pools do not."""
    from dmipy_sim.replay.bank import union_weights
    n = 400
    shard = np.repeat([0, 0, 1, 1], n); pool = np.repeat([0, 1, 0, 1], n); voxel = np.zeros(4 * n, np.int64)
    f = np.array([0.4, 0.4, 0.2, 0.6])
    w = np.repeat(f / n, n)
    with pytest.raises(ValueError, match="^merge_censuses_disagree: voxel 0, pool [01]"):
        union_weights(w, shard, voxel, pool)


def test_sound_merges_of_many_voxels_are_refused_by_chance_less_than_once_in_a_thousand():
    """1,000 merges of 2,000 voxels x 2 pools x 3 shards, each cell read as the walk reads it (N >= 200 uniform draws, the
    acceptance the fraction, the walkers the accepted draws up to the count wanted): the check refuses none beyond 1 in 1,000."""
    from dmipy_sim.replay.bank import census_limit, refuse_disagreeing_censuses
    rng = np.random.default_rng(11)
    cells, shards = 4000, 3
    refused = 0
    for _ in range(1000):
        p = rng.uniform(0.02, 1.0, cells)
        want = rng.integers(5, 300, cells)
        N = np.maximum(200, np.ceil(1.3 * want / p)).astype(np.int64)
        acc = rng.binomial(np.tile(N, (shards, 1)), np.tile(p, (shards, 1)))
        n = np.minimum(acc, want)
        f = acc / N
        keep = n > 0
        cell = np.tile(np.arange(cells), (shards, 1))
        sh = np.repeat(np.arange(shards)[:, None], cells, 1)
        try:
            refuse_disagreeing_censuses(cell[keep], sh[keep], f[keep], n[keep])
        except ValueError:
            refused += 1
    assert refused <= 1
    assert 4.5 < census_limit(2 * cells) < 6.0               # the limit follows from the comparison count


@pytest.mark.parametrize("first,second", [(10, 60), (10, 1000), (30, 160)])
def test_a_small_sound_shard_beside_a_large_one_is_not_refused(first, second):
    """Merges of 4,000 voxels, a small pass topped up by a larger one, each voxel drawn on until it has the walkers it wants
    (the walk's own rule, in one go) or a fixed number of points: a small shard that comes out low by chance is no part."""
    from dmipy_sim.replay.bank import refuse_disagreeing_censuses
    warnings.simplefilter("error")                             # no warning per voxel from the special functions
    rng = np.random.default_rng(3); V, p, refused = 4000, 0.4, 0
    cell, shard = np.tile(np.arange(V), 2), np.repeat([0, 1], V)
    for merge in range(200):
        if merge % 2:
            n = np.repeat([first, second], V)
            drawn = n + rng.negative_binomial(n, p)
        else:
            drawn = np.repeat([round(first / p), round(second / p)], V)
            n = rng.binomial(drawn, p)
        keep = n > 0
        try:
            refuse_disagreeing_censuses(cell[keep], shard[keep], (n / drawn)[keep], n[keep])
        except ValueError:
            refused += 1
    assert refused <= 2


def test_the_limit_grows_with_the_number_of_comparisons():
    from dmipy_sim.replay.bank import census_limit
    assert census_limit(1) < census_limit(100) < census_limit(1_000_000)
