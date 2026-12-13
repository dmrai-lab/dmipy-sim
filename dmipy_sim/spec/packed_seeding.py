"""Exact volume shares and stratified starts for periodic packed cylinders."""
from itertools import product

import numpy as np

from dmipy_replay.spec.substrate import SpecError

from ..geometry.myelin import PackedMyelinatedCylinders
from .build import geometry_from_spec
from .seeding import DrawnSeeds, StratifiedByVoxel


def _tiles(spec, geometry, grid):
    """Lower corner and side lengths (m) of the grid's tiles in the primary cell."""
    side = geometry.cell_arrays().cell_size
    signed_step = np.asarray(grid.step_m, dtype=float)
    step = np.abs(signed_step)
    corner = np.asarray(grid.corner_m, dtype=float)
    shape = np.asarray(grid.shape)
    low = np.array([-side / 2, -side / 2, spec.domain.box_min[2]])
    extent = np.array([side, side, spec.domain.box_max[2] - low[2]])
    expected_corner = low + np.where(signed_step < 0, extent, 0)
    if (grid.n_voxels > np.iinfo(np.int32).max + 1
            or not np.all(np.isfinite([step, corner])) or shape[2] != 1
            or np.any(np.abs(extent / step - shape) > 1e-9)
            or np.any(np.abs((corner - expected_corner) / step) > 1e-9)):
        raise SpecError("StratifiedByVoxel grid must tile the packed cell in [-L/2, L/2) "
                        "and span its open axis in one layer (tolerance 1e-9 in tile units)")
    return low, extent / shape


def _disc_rectangle(radius, lo, hi):
    """Intersection area (m²) between a centred disc and a rectangle."""
    nearest = np.maximum(np.maximum(lo, -hi), 0)
    if nearest @ nearest >= radius ** 2:
        return 0.0
    farthest = np.maximum(np.abs(lo), np.abs(hi))
    if farthest @ farthest <= radius ** 2:
        return float(np.prod(hi - lo))
    if np.all(lo <= -radius) and np.all(hi >= radius):
        return np.pi * radius ** 2

    def quadrant(x, y):
        # Integral of min(|y|, sqrt(1 - t²)) from 0 to |x|, with oriented limits.
        u, v = np.minimum(np.abs([x, y]), 1)
        flat = np.minimum(u, np.sqrt((1 - v) * (1 + v)))
        circular = (np.arcsin(u) - np.arcsin(flat)
                    + u * np.sqrt((1 - u) * (1 + u))
                    - flat * np.sqrt((1 - flat) * (1 + flat))) / 2
        return np.sign(x) * np.sign(y) * (flat * v + circular)

    (x0, y0), (x1, y1) = np.asarray([lo, hi], np.longdouble) / radius
    area = quadrant(x1, y1) - quadrant(x0, y1) - quadrant(x1, y0) + quadrant(x0, y0)
    return float(max(area, 0) * radius ** 2)


def _fractions(geometry, grid, low, step):
    centers, inner, outer = geometry.cylinder_sections()
    side = step[0] * grid.shape[0]
    centers = (centers + side / 2) % side - side / 2
    shape = np.asarray(grid.shape[:2])
    area = np.zeros((4, *shape), dtype=np.float64)
    for center, ri, ro, sheathed in zip(centers, inner, outer, geometry.sheathed):
        for shift in product((-side, 0, side), repeat=2):
            c = center + shift
            first = np.maximum(np.floor((c - ro - low[:2]) / step[:2]).astype(int), 0)
            last = np.minimum(np.ceil((c + ro - low[:2]) / step[:2]).astype(int), shape)
            for i, j in product(range(first[0], last[0]), range(first[1], last[1])):
                lo = low[:2] + np.array([i, j]) * step[:2] - c
                hi = lo + step[:2]
                lumen = _disc_rectangle(ri, lo, hi)
                outside = _disc_rectangle(ro, lo, hi) if sheathed else lumen
                area[0 if sheathed else 1, i, j] += lumen
                area[2, i, j] += max(outside - lumen, 0)
                area[3, i, j] += outside
    for axis in np.flatnonzero(np.asarray(grid.step_m[:2]) < 0):
        area = np.flip(area, axis=int(axis) + 1)
    sealed, exchanging, myelin, occupied = area.reshape(4, -1) / np.prod(step[:2])
    return dict(intra_sealed=sealed, intra_exchanging=exchanging, intra=sealed + exchanging,
                myelin=myelin, extra=np.maximum(1 - occupied, 0))


def plan_packed_seeding(spec, grid, voxel_totals):
    """Allocate integer walker totals per voxel across the packed cell's seeded pools.

    ``voxel_totals`` is an integer scalar or an array of the grid's shape. Counts are
    proportional to exact volume shares, with largest-remainder rounding and ties
    resolved by pool ID. Within a voxel the final weights also include each pool's
    water fraction and may differ because counts are integers.
    """
    geometry = geometry_from_spec(spec)
    if not isinstance(geometry, PackedMyelinatedCylinders):
        raise SpecError("plan_packed_seeding requires a PackedMyelinatedCylinders spec")
    low, step = _tiles(spec, geometry, grid)
    fractions = _fractions(geometry, grid, low, step)
    totals = np.asarray(voxel_totals)
    if totals.ndim:
        grid.check_volume(totals, "voxel_totals")
    if not np.issubdtype(totals.dtype, np.integer) or np.any(totals < 0):
        raise ValueError("voxel_totals must contain nonnegative integers")
    totals = np.broadcast_to(totals, grid.shape).reshape(-1).astype(np.int64)
    pools = [spec.pool(pid).name for pid in sorted(spec.seeding.pools)]
    shares = np.stack([fractions[name] for name in pools], axis=1)
    mass = shares.sum(axis=1)
    if np.any((mass == 0) & (totals > 0)):
        raise SpecError("voxel_totals requests walkers in a tile without seeded pools")
    exact = np.divide(shares * totals[:, None], mass[:, None],
                      out=np.zeros_like(shares), where=mass[:, None] > 0)
    counts = np.floor(exact).astype(np.int64)
    priority = np.argsort(-(exact - counts), axis=1, kind="stable")
    rows, ranks = np.nonzero(np.arange(len(pools)) < (totals - counts.sum(axis=1))[:, None])
    counts[rows, priority[rows, ranks]] += 1
    return StratifiedByVoxel(grid, {name: counts[:, i].reshape(grid.shape) for i, name in enumerate(pools)})


def draw_packed_seeds(spec, geometry, seeding, seed):
    """Draw exact counts by rejection in the packed cell's nonempty requested tiles."""
    import jax

    grid = seeding.grid
    low, step = _tiles(spec, geometry, grid)
    fractions = _fractions(geometry, grid, low, step)
    pools = {spec.pool(pid).name: spec.pool(pid) for pid in spec.seeding.pools}
    if isinstance(seeding.walkers_per_voxel, dict):
        for name in seeding.walkers_per_voxel.keys() - pools.keys():
            if np.any(np.asarray(seeding.walkers_per_voxel[name]) != 0):
                raise SpecError(f"pool {name!r} is not in spec.seeding.pools")
    counts = {name: seeding.count_for(name) for name in pools}
    for name, want in counts.items():
        empty = np.flatnonzero((want > 0) & (fractions[name] == 0))
        if len(empty):
            raise SpecError(f"pool {name!r}, voxel {empty[0]}: positive count in a tile with zero pool volume")

    centers, inner, outer = geometry.cylinder_sections()
    side = step[0] * grid.shape[0]
    batch_size = min(1024, max(1, 200_000 // len(inner)))
    reverse = np.asarray(grid.step_m) < 0
    shape = np.asarray(grid.shape)
    sheathed = geometry.sheathed
    positions, labels, weights, records = {}, {}, {}, {}
    classify = jax.jit(jax.vmap(lambda p: geometry.pool_of(geometry.classify_position(p))))
    cpu = jax.devices("cpu")[0]
    for name, pool in pools.items():
        points, voxels, water = [], [], []
        want = counts[name]
        f = fractions[name]
        acceptance = [None] * grid.n_voxels
        trials = np.zeros(grid.n_voxels, np.int64)
        for voxel in np.flatnonzero(want):
            tile = np.asarray(np.unravel_index(voxel, grid.shape))
            corner = low + np.where(reverse, shape - 1 - tile, tile) * step
            rng = np.random.default_rng((int(seed), int(voxel), pool.id))
            n_have = n_hit = 0
            limit = int(seeding.trials_per_voxel_max)
            while n_have < want[voxel] and trials[voxel] < limit:
                remaining = int(want[voxel] - n_have)
                n_try = int(min(batch_size, limit - trials[voxel], np.ceil(remaining / f[voxel]) + 8))
                candidates = corner + rng.random((n_try, 3)) * step
                delta = candidates[:, None, :2] - centers
                delta -= side * np.floor(delta / side + 0.5)
                d2 = np.sum(delta ** 2, axis=2)
                lumen = d2 < inner ** 2
                in_outer = d2 < outer ** 2
                member = {
                    "intra": lambda: lumen.any(axis=1),
                    "intra_sealed": lambda: lumen[:, sheathed].any(axis=1),
                    "intra_exchanging": lambda: lumen[:, ~sheathed].any(axis=1),
                    "myelin": lambda: (in_outer & ~lumen).any(axis=1),
                    "extra": lambda: ~in_outer.any(axis=1),
                }[name]()
                trials[voxel] += n_try
                n_hit += int(member.sum())
                candidates = candidates[member]
                if not len(candidates):
                    continue
                # A draw must stay on the same side of each wall and tile face in the walk's float32 starts.
                device_points = candidates.astype(np.float32)
                ijk, inside = grid.bin(device_points.astype(np.float64))
                primary = np.all((device_points[:, :2] >= low[:2])
                                 & (device_points[:, :2] < -low[:2]), axis=1)
                padded = np.pad(device_points, ((0, batch_size - len(device_points)), (0, 0)))
                actual = np.asarray(classify(jax.device_put(padded, cpu)))[:len(device_points)]
                kept = candidates[inside & primary & (ijk == tile).all(axis=1) & (actual == pool.id)][:remaining]
                points.append(kept)
                n_have += len(kept)
            if n_have != want[voxel]:
                raise SpecError(f"pool {name!r}, voxel {voxel}: drew {n_have} of {want[voxel]} requested "
                                f"walkers in {trials[voxel]} trials (trials_per_voxel_max)")
            acceptance[voxel] = n_hit / int(trials[voxel])
            voxels.append(np.full(n_have, voxel, dtype=np.int32))
            water.append(np.full(n_have, f[voxel] * pool.water_fraction / n_have))
        positions[name] = np.concatenate(points) if points else np.empty((0, 3))
        labels[name] = np.concatenate(voxels) if voxels else np.empty(0, np.int32)
        weights[name] = np.concatenate(water) if water else np.empty(0)
        records[name] = dict(volume_fraction=f.tolist(), acceptance=acceptance, trials=trials.tolist())
    return DrawnSeeds(positions, weights, grid, int(seed), seeding, voxel_by_pool=labels, pool_record=records)
