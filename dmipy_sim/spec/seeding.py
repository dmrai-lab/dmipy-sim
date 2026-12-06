"""How a walk is seeded when the pack is meant to be cut into voxels (``Phantom.partition``): the same number
of walkers in every occupied voxel of a grid, per pool, with the weight ``f_pool,v / n_pool,v`` that keeps a
weighted per-voxel mean volume-correct. Uniform seeding gives Poisson counts per voxel -- a 5e5-walker DiSCo walk
puts ~8 walkers in each of 64,000 voxels -- so the per-voxel floor, the quantity a partition is certified on,
is set by the emptiest voxel; stratification puts the walkers where the certificate needs them.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

import numpy as np

from dmipy_replay.phantom.grid import Grid

POSITIONS_DIGEST_LAYOUT = ("SHA-256 of C-order little-endian float64 XYZ positions followed by C-order "
                           "little-endian int32 start-voxel labels, both in lexicographic pool-name order")


@dataclass(frozen=True)
class DrawnSeeds:
    """The seeds of a :class:`StratifiedByVoxel` already drawn (:func:`~dmipy_sim.spec.walk.draw_seeds`): per seeded
    pool name its start positions ``(n, 3)`` in substrate coordinates and its walker weights ``(n,)``, the grid
    they were stratified on, the seed they were drawn from and the seeding they realise. :func:`walk` takes
    one in place of the ``StratifiedByVoxel`` with the same result to the bit. ``voxel_by_pool`` maps each pool
    to its int32 labels (the grid's C-order flat tile index), in that pool's position order."""
    positions: dict
    weights: dict
    grid: Grid
    seed: int
    drawn_from: object = None
    voxel_by_pool: dict | None = None
    pool_record: dict | None = None

    def __post_init__(self):
        if set(self.positions) != set(self.weights):
            raise ValueError("positions and weights name different pools")
        if self.voxel_by_pool is not None and set(self.voxel_by_pool) != set(self.positions):
            raise ValueError("positions and start_voxel name different pools")
        for name in self.positions:
            P, w = np.asarray(self.positions[name]), np.asarray(self.weights[name])
            if P.ndim != 2 or P.shape[1] != 3 or w.shape != (P.shape[0],):
                raise ValueError(f"pool {name!r}: positions must be (n, 3) and weights (n,)")
            if self.voxel_by_pool is not None:
                v = np.asarray(self.voxel_by_pool[name])
                if (v.dtype != np.int32 or v.shape != w.shape
                        or np.any((v < 0) | (v >= self.grid.n_voxels))):
                    raise ValueError(f"pool {name!r}: start_voxel must hold one valid int32 tile index per position")

    @property
    def n_walkers(self):
        return int(sum(len(P) for P in self.positions.values()))

    @property
    def start_voxel(self):
        """One int32 C-order tile index per walker in the digest's pool order, or None without labels."""
        if self.voxel_by_pool is None:
            return None
        arrays = [self.voxel_by_pool[name] for name in sorted(self.voxel_by_pool)]
        return np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int32)

    @property
    def positions_sha256(self):
        """Digest of positions and start labels in :data:`POSITIONS_DIGEST_LAYOUT`, or None without labels."""
        if self.voxel_by_pool is None:
            return None
        h = hashlib.sha256()
        for arrays, dtype in ((self.positions, "<f8"), (self.voxel_by_pool, "<i4")):
            for name in sorted(arrays):
                h.update(np.ascontiguousarray(arrays[name], dtype=dtype))
        return h.hexdigest()

    def metadata(self):
        """The draw's grid, seed, positions digest and any measured pool evidence, or None without labels."""
        if self.voxel_by_pool is None:
            return None
        return dict(grid=self.grid.to_meta(), seed=self.seed, n_walkers=self.n_walkers,
                    positions_sha256=self.positions_sha256, positions_digest_layout=POSITIONS_DIGEST_LAYOUT,
                    pools=self.pool_record)


@dataclass(frozen=True)
class StratifiedByVoxel:
    """Seed ``walkers_per_voxel`` walkers of each seeded pool in every voxel of ``grid`` the pool occupies.

    ``walkers_per_voxel``: one count for every pool, or ``{pool name: count}``; a count is an int or an array of
    the grid's shape (a per-voxel budget, what :func:`plan_seeding` returns from a pilot's per-voxel floor); a
    pool whose array is zero in every voxel is not walked by that call (a round of a pass may hold none of a
    sparse pool), and the walk records only the pools it walked.
    ``trials_per_voxel_max`` bounds the rejection sampling per voxel. A packed myelinated cell uses exact
    volume fractions and refuses a positive count it cannot fill. For a bundle, a voxel holding a sliver of a pool is
    left with what it got, its walkers weighted by the sliver's measured volume fraction, rather than drawn
    for ever. ``census_draws`` is the least number of draws the per-voxel volume fraction of a swept-polyline
    pool is read on (:func:`fill_swept_by_voxel`): its relative spread is ``sqrt((1 - p) / (N p))`` with ``p``
    the share of a tube's clipped piece that lands in the voxel (near 1 for a tube well inside a voxel, a
    quarter for one centred on a voxel edge), and every seed drawn counts, so a voxel seeded with many
    walkers reads its volume at the precision those draws give. The grid is in substrate coordinates
    (``attach="substrate"``).
    """
    grid: Grid
    walkers_per_voxel: object
    trials_per_voxel_max: int = 200_000
    census_draws: int = 200

    def __post_init__(self):
        if not isinstance(self.grid, Grid):
            raise TypeError("grid must be a dmipy_replay.phantom.Grid")
        if self.grid.attach != "substrate":
            raise ValueError("a seeding grid is welded to the substrate: Grid(..., attach='substrate')")
        if int(self.trials_per_voxel_max) < 1:
            raise ValueError("trials_per_voxel_max must be at least 1")
        if int(self.census_draws) < 1:
            raise ValueError("census_draws must be at least 1")

    def count_for(self, pool_name):
        """``(n_voxels,)`` int: the walkers wanted per voxel of the grid for this pool (flattened C order)."""
        w = self.walkers_per_voxel
        if isinstance(w, dict):
            if pool_name not in w:
                raise ValueError(f"walkers_per_voxel names no count for pool {pool_name!r}: {sorted(w)}")
            w = w[pool_name]
        arr = np.asarray(w)
        if arr.ndim == 0:
            n = int(arr)
            if n < 0:
                raise ValueError("walkers_per_voxel cannot be negative")
            return np.full(self.grid.n_voxels, n, np.int64)
        arr = self.grid.check_volume(arr, "walkers_per_voxel")
        if (arr < 0).any():
            raise ValueError("a per-voxel walker count cannot be negative")
        return np.rint(arr).astype(np.int64).reshape(-1)

    def to_dict(self):
        w = self.walkers_per_voxel
        if isinstance(w, dict):
            w = {k: (int(v) if np.ndim(v) == 0 else np.asarray(v).tolist()) for k, v in w.items()}
        else:
            w = int(w) if np.ndim(w) == 0 else np.asarray(w).tolist()
        return dict(rule="stratified_by_voxel", grid=self.grid.to_meta(), walkers_per_voxel=w,
                    trials_per_voxel_max=int(self.trials_per_voxel_max), census_draws=int(self.census_draws))


def fill_per_voxel(pred, grid, want, *, trials_max, census_draws=200, rounds_max=50, batch=2_000_000, seed=0):
    """``want[v]`` points of a pool in voxel ``v`` of ``grid``, for every voxel, drawn IN the voxel: points uniform
    in the voxel, kept where ``pred(points) -> bool`` says the pool is (the pool's membership: inside its inside
    walls, outside its outside walls). The pool's volume fraction per voxel is the acceptance, read on at least
    ``census_draws`` draws (its relative spread ``sqrt((1 - f) / (N f))``), and every seed drawn counts. A voxel
    that wants nothing costs nothing, so a block of a grid is seeded at the cost of its own voxels; a voxel
    holding a sliver of the pool (no hit after ``trials_max`` draws, or short of ``want`` after them) is left
    with what it got. Returns ``(points, voxel, f, trials, n_drawn)``."""
    rng = np.random.default_rng(seed)
    want = np.asarray(want, np.int64).reshape(-1)
    n_vox = grid.n_voxels; shape = np.asarray(grid.shape)
    corner = np.asarray(grid.corner_m, float); step = np.asarray(grid.step_m, float)
    have = np.zeros(n_vox, np.int64); trials = np.zeros(n_vox, np.int64); acc = np.zeros(n_vox, np.int64)
    kept_p, kept_v = [], []; n_drawn = 0
    log = logging.getLogger("dmipy_sim")
    active = want > 0
    for _ in range(int(rounds_max)):
        short = active & ((have < want) | (trials < int(census_draws))) & (trials < int(trials_max))
        if not short.any():
            break
        vids = np.flatnonzero(short)
        rate = np.where(trials[vids] > 0, acc[vids] / np.maximum(trials[vids], 1), 0.5)
        n_try = np.ceil(1.3 * (want[vids] - have[vids]) / np.maximum(rate, 0.02)).astype(np.int64) + 4
        n_try = np.maximum(n_try, int(census_draws) - trials[vids])
        n_try = np.minimum(n_try, int(trials_max) - trials[vids])
        if n_try.sum() > int(batch):                                    # a round is bounded; the loop continues
            n_try = np.maximum((n_try * (int(batch) / n_try.sum())).astype(np.int64), 1)
        v_all = np.repeat(vids, n_try); n_drawn += len(v_all)
        ijk = np.stack(np.unravel_index(v_all, tuple(shape)), axis=1)
        P = corner + (ijk + rng.uniform(0.0, 1.0, (len(v_all), 3))) * step
        ok = np.asarray(pred(P), bool)
        trials += np.bincount(v_all, minlength=n_vox); acc += np.bincount(v_all[ok], minlength=n_vox)
        Pk, vk = P[ok], v_all[ok]
        o = np.argsort(vk, kind="stable"); vk, Pk = vk[o], Pk[o]
        st = np.searchsorted(vk, np.arange(n_vox))
        rank = np.arange(len(vk)) - st[vk] + have[vk]
        take = rank < want[vk]
        kept_p.append(Pk[take]); kept_v.append(vk[take]); have += np.bincount(vk[take], minlength=n_vox)
        log.info("fill_per_voxel: %d drawn, %d voxels occupied, %d short, %d kept", n_drawn, int((acc > 0).sum()),
                 int((active & (have < want) & (trials < int(trials_max))).sum()), int(have.sum()))
    P = np.concatenate(kept_p) if kept_p else np.zeros((0, 3)); v = np.concatenate(kept_v) if kept_v else np.zeros(0, np.int64)
    f = np.where(trials > 0, acc / np.maximum(trials, 1), 0.0)
    return P, v, f, trials, n_drawn


def _clip_segments_to_voxels(A, B, r, grid):
    """Every (segment, voxel) pair whose tube can meet the voxel, with the centerline's parameter interval inside
    the voxel grown by the radius: ``(seg, vox, t0, t1)``. A segment's bounding box grown by ``r`` gives the voxel
    range; Liang-Barsky against each of those voxels grown by ``r`` gives the interval."""
    corner = np.asarray(grid.corner_m, float); step = np.asarray(grid.step_m, float); sh = np.asarray(grid.shape)
    lo = np.minimum(A, B) - r[:, None]; hi = np.maximum(A, B) + r[:, None]
    i_lo = np.floor((lo - corner) / step).astype(np.int64); i_hi = np.floor((hi - corner) / step).astype(np.int64)
    ilo = np.clip(np.minimum(i_lo, i_hi), 0, sh - 1)
    ihi = np.clip(np.maximum(i_lo, i_hi), 0, sh - 1)
    span = ihi - ilo + 1; n_pairs = np.prod(span, axis=1)
    face_lo = np.minimum(corner, corner + sh * step); face_hi = np.maximum(corner, corner + sh * step)
    keep = np.all(hi >= face_lo, axis=1) & np.all(lo <= face_hi, axis=1)
    counts = np.where(keep, n_pairs, 0)
    seg = np.repeat(np.arange(len(A)), counts)
    # the voxel offsets within each segment's range, enumerated in the SAME order a meshgrid(indexing="ij") would
    # give (the last axis fastest): a flat index 0..n_pairs-1 per segment, decoded by the span products.
    starts = np.concatenate([[0], np.cumsum(counts)])[:-1]                    # each segment's run start in `seg`
    local = np.arange(len(seg)) - starts[seg]
    sy_sz = span[:, 1] * span[:, 2]
    i = local // sy_sz[seg]
    rem = local - i * sy_sz[seg]
    j = rem // span[seg, 2]
    k = rem - j * span[seg, 2]
    off = np.stack([i, j, k], axis=1)
    ijk = ilo[seg] + off
    near = corner + ijk * step; far = corner + (ijk + 1) * step
    vlo = np.minimum(near, far) - r[seg][:, None]; vhi = np.maximum(near, far) + r[seg][:, None]
    D = B[seg] - A[seg]; A_ = A[seg]
    t0 = np.zeros(len(seg)); t1 = np.ones(len(seg))
    for ax in range(3):
        d = D[:, ax]; a = A_[:, ax]
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (vlo[:, ax] - a) / d; tb = (vhi[:, ax] - a) / d
        par = np.abs(d) < 1e-30
        tin = np.where(par, -np.inf, np.minimum(ta, tb)); tout = np.where(par, np.inf, np.maximum(ta, tb))
        outside = par & ((a < vlo[:, ax]) | (a > vhi[:, ax]))
        t0 = np.where(outside, 1.0, np.maximum(t0, tin)); t1 = np.where(outside, 0.0, np.minimum(t1, tout))
    ok = t1 > t0
    vox = np.ravel_multi_index(tuple(ijk[ok].T), grid.shape)
    return seg[ok], vox, t0[ok], t1[ok]


def fill_swept_by_voxel(A, B, r, grid, want, *, seed=0, census_draws=200, rounds_max=20, margin=None):
    """``want[v]`` points uniform inside the swept polylines (segments ``A -> B`` of radius ``r``) AND inside voxel
    ``v``, for every voxel of ``grid``, drawn per voxel: a segment whose tube meets the voxel, by its clipped
    volume, a point uniform in that clipped piece, kept when it lies in the voxel (the disc pokes out of it near
    a face; nine in ten are kept). The pool's per-voxel volume fraction ``f`` is the clipped volume times the
    acceptance over the voxel's volume, the unbiased estimate of ``tube AND voxel``, read on at least
    ``census_draws`` draws per voxel (a relative spread of ``sqrt((1 - p) / (N p))`` at acceptance ``p``: 2 % at
    200 draws for a tube well inside the voxel, 12 % for one centred on a voxel edge). Returns ``(points, voxel, f, n_drawn)``; a voxel no tube meets
    gets nothing, and ``f = 0`` there; a sliver a tube barely touches (a few draws in a thousand land in the
    voxel) may be left short after ``rounds_max`` rounds. Overlapping tubes count twice, as everywhere in the
    strand family. A seed sits at least ``margin`` inside its wall (default: the family's representable nudge
    at the grid's coordinates, :func:`~dmipy_sim.geometry._boundary.representable_nudge`): a point drawn up to
    the wall itself reads as outside to a float32 classification at millimetre coordinates -- one seed in 40k
    on the 1 mm DiSCo strands -- and a walk that then keeps it inside its tube is refused as a pool change."""
    from ..geometry._boundary import representable_nudge
    rng = np.random.default_rng(seed)
    A = np.asarray(A, float); B = np.asarray(B, float); r = np.asarray(r, float)
    want = np.asarray(want, np.int64).reshape(-1)
    if margin is None:
        extent = float(np.abs(np.asarray(grid.corner_m)).max() + np.max(np.asarray(grid.shape) * np.asarray(grid.voxel_size_m)))
        margin = representable_nudge(1e-4 * float(r.min()), extent)
    margin = float(margin)
    seg, vox, t0, t1 = _clip_segments_to_voxels(A, B, r, grid)
    L = np.linalg.norm(B - A, axis=1)
    w_pair = np.pi * r[seg] ** 2 * L[seg] * (t1 - t0)                 # the clipped piece's volume
    W_vox = np.bincount(vox, weights=w_pair, minlength=grid.n_voxels)
    order = np.argsort(vox, kind="stable"); seg, vox, t0, t1, w_pair = seg[order], vox[order], t0[order], t1[order], w_pair[order]
    starts = np.searchsorted(vox, np.arange(grid.n_voxels + 1))
    have = np.zeros(grid.n_voxels, np.int64); drawn = np.zeros(grid.n_voxels, np.int64); acc = np.zeros(grid.n_voxels, np.int64)
    kept_p, kept_v = [], []
    V_vox = float(np.prod(grid.voxel_size_m))
    active = (want > 0) & (W_vox > 0)
    for _ in range(int(rounds_max)):
        short = active & ((have < want) | (drawn < int(census_draws)))
        if not short.any():
            break
        vids = np.flatnonzero(short)
        rate = np.where(drawn[vids] > 0, acc[vids] / np.maximum(drawn[vids], 1), 0.9)
        n_try = np.ceil(1.3 * (want[vids] - have[vids]) / np.maximum(rate, 0.05)).astype(np.int64) + 4
        n_try = np.maximum(n_try, int(census_draws) - drawn[vids])
        v_all = np.repeat(vids, n_try)
        # a pair within the voxel by its clipped volume: inverse-cdf on the voxel's own run of pairs
        u = rng.uniform(0.0, 1.0, len(v_all))
        cum = np.cumsum(w_pair); base = np.where(starts[v_all] > 0, cum[starts[v_all] - 1], 0.0)
        target = base + u * W_vox[v_all]
        p = np.clip(np.searchsorted(cum, target, side="right"), starts[v_all], starts[v_all + 1] - 1)
        k = seg[p]; t = t0[p] + (t1[p] - t0[p]) * rng.uniform(0.0, 1.0, len(p))
        C = A[k] + (B[k] - A[k]) * t[:, None]
        T = (B[k] - A[k]) / np.maximum(L[k], 1e-30)[:, None]
        ref = np.tile([0.0, 0.0, 1.0], (len(k), 1)); ref[np.abs((T * ref).sum(1)) > 0.9] = [1.0, 0.0, 0.0]
        e1 = np.cross(T, ref); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(T, e1)
        rad = np.maximum(r[k] - margin, 0.0) * np.sqrt(rng.uniform(0.0, 1.0, len(k))); th = rng.uniform(0.0, 2 * np.pi, len(k))
        P = C + rad[:, None] * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
        ijk, inside = grid.bin(P)
        v_hit = np.where(inside, np.ravel_multi_index(tuple(np.clip(ijk, 0, np.asarray(grid.shape) - 1).T), grid.shape), -1)
        ok = v_hit == v_all
        drawn += np.bincount(v_all, minlength=grid.n_voxels); acc += np.bincount(v_all[ok], minlength=grid.n_voxels)
        Pk, vk = P[ok], v_all[ok]
        o = np.argsort(vk, kind="stable"); vk, Pk = vk[o], Pk[o]
        st = np.searchsorted(vk, np.arange(grid.n_voxels))
        rank = np.arange(len(vk)) - st[vk] + have[vk]
        take = rank < want[vk]
        kept_p.append(Pk[take]); kept_v.append(vk[take]); have += np.bincount(vk[take], minlength=grid.n_voxels)
    f = np.where(drawn > 0, W_vox * acc / np.maximum(drawn, 1) / V_vox, 0.0)
    P = np.concatenate(kept_p) if kept_p else np.zeros((0, 3)); v = np.concatenate(kept_v) if kept_v else np.zeros(0, np.int64)
    return P, v, f, int(drawn.sum())


def plan_seeding(per_voxel_floor, walkers_per_voxel_pilot, *, target_floor, grid, minimum=2):
    """The per-voxel walker counts that bring a pilot's per-voxel Monte-Carlo floor down to ``target_floor``:
    ``n = n_pilot (floor / target)^2`` (the floor falls as one over the square root of the count), at least
    ``minimum`` where the pilot saw the pool. Inputs are dicts ``{pool name: array of the grid's shape}``;
    returns a :class:`StratifiedByVoxel` on ``grid``."""
    counts = {}
    for name, fl in per_voxel_floor.items():
        fl = grid.check_volume(fl, f"per_voxel_floor[{name!r}]")
        n0 = grid.check_volume(walkers_per_voxel_pilot[name], f"walkers_per_voxel_pilot[{name!r}]")
        seen = n0 > 0
        n = np.zeros(grid.shape)
        n[seen] = np.maximum(minimum, np.ceil(n0[seen] * (fl[seen] / float(target_floor)) ** 2))
        counts[name] = n
    return StratifiedByVoxel(grid=grid, walkers_per_voxel=counts)
