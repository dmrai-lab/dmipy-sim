"""Periodic packings of many objects, with minimum-image geometry.

One wall kernel, :func:`packed_wall_kernel`, serves the cylinder (2-D cross-section) and the
sphere (3-D) packs: it ray-traces the step against the walls within reach, reflects off the one
it meets first, and keeps going until the path is spent.
"""
from __future__ import annotations
from functools import cached_property
from math import ceil, prod
from dmipy_sim._lazy_jax import jax, jnp
import numpy as np

from ..math.step_law import LONGEST_STEP
from ._boundary import (keep_side_radial, keep_side_radial_host, ray_sphere_t, specular, transmit_probability, trial_granted, off_wall,
                        trial_granted64, trial_tie_word, trial_k,
                        BounceLoop, WallHit, TrialLog, bounce_budget, wall_push, path_piece_moment)
from .base import permeability_of, Geometry, LengthScales, acquisition_rotation, placement_seed, seed_rows, pad_rows
from .packing import ExteriorNeck, packed_clearance, periodic_min_neck

_TINY = 1e-30


def packed_candidate_count(N, R_min, step_max, dim):
    """Objects whose wall can lie within one step of a point: disjoint objects of radius at least
    ``R_min`` each subtend, from that point, an angle of at least ``2 asin(R / (R + step))``, so at
    most ``pi (1 + step / R)`` disks (2-D) or ``2 / (1 - cos theta)`` balls (3-D) fit. Never fewer
    than 8 unless the pack itself is smaller."""
    x = float(R_min) / (float(R_min) + float(step_max))
    if dim == 2:
        n = np.ceil(np.pi * (1.0 + float(step_max) / float(R_min))) + 2
    else:
        n = np.ceil(2.0 / (1.0 - np.sqrt(max(0.0, 1.0 - x * x)))) + 2
    return int(min(N, max(8, n)))


#: How a walker's permeability factor ``f_w`` enters a :class:`PackedCylinders` walk (the walk's
#: ``work["permeability_factor"]["rule"]``): the product with the ``kappa / D`` the walk reads, in float32
#: (:func:`~dmipy_sim.engine.physics.walker_kappa_over_D`).
PERMEABILITY_FACTOR_RULE = ("PackedCylinders: walker w's trials at cylinder k read "
                            "kappa_over_D_w = float32(float32(kappa[k] / D) * float32(permeability_factor[w])) (1/m), "
                            "float32(kappa[k] / D) the float32 of the stated permeability over the walk's diffusivity "
                            "(one number, or one per cylinder)")

#: How a walker's node factor at an object enters a :class:`PackedCylinders` walk with object nodes (the walk's
#: ``work["object_nodes"]["rule"]``): the factor rule with the node's factor in place of the walker's.
OBJECT_NODES_RULE = ("PackedCylinders: a walker w under the object nodes' mask reads, at cylinder k, "
                     "kappa_over_D_wk = float32(float32(kappa[k] / D) * float32(factors[node(seed, w, k)])) (1/m), "
                     "w the walker's stable index first_walker + row; a walker outside the mask reads its "
                     "permeability_factor rule, or the stated kappa / D")


def packed_wall_kernel(centers, radii, L, eps, nudge, step_max, min_gap, count=False, budget=None, trials=False,
                       nodes=None, *, full_reach=False):
    """The wall interaction of a periodic pack of disjoint objects, in ``centers``' space.

    ``centers`` is ``(N, 2)`` for parallel cylinders (the cross-section plane) or ``(N, 3)`` for
    spheres; ``|q - c_k| = radii_k`` are the walls, ``L`` the periodic side length or lengths (m). Ray-traced hits
    against the walls within reach of the step, ``d_perp = remaining * |cos alpha|`` at the hit,
    specular multi-bounce reflection off the wall the ray actually meets, a strict side sentinel
    at the end (:mod:`._boundary`). A walker's side -- outside every object, or inside one -- is
    carried state that changes only where a crossing is granted.

    Every wall encounter is its own trial, ``p = x / (1 + x)`` with ``x = 2 (kappa/D) d_perp``
    (:func:`~dmipy_sim.geometry._boundary.transmit_probability`), decided by an independent 32-bit word
    (:func:`~dmipy_sim.geometry._boundary.trial_granted`: the realised probability is ``floor(p 2^32) / 2^32``). To first order
    in ``x`` the trials summed over the encounters of a step are ``(kappa/D)`` times the boundary local
    time the reflections record, the same estimator the surface-relaxivity channel is validated
    on (Brownstein-Tarr), so the transmission does not depend on how many walls a step happens
    to meet. Deciding only at the first encounter would under-permeate by the number of
    encounters per step wherever a step spans a gap between two walls -- eight-fold on a dense
    pack whose gap is an eighth of the step -- and the only cure would be sub-stepping down to
    the narrowest gap of the pack, at ``(step / gap)^2`` cost, for a passage most walkers never
    visit.

    The bounce budget and the candidate count come from the worst case a step of ``step_max``
    can meet (:func:`bounce_budget`, :func:`packed_candidate_count`).
    With ``full_reach``, ``step_max`` is the longest displacement in metres for the sealed path
    and the lookup includes every candidate and periodic image that can intersect a path of that length.

    ``kappa_over_D`` is one number for every object or an array of one per object (``(N,)``, the order of
    ``centers``): the trial of an encounter reads the permeability of the object the ray meets.

    ``nodes`` (an :class:`~dmipy_sim.engine.physics.ObjectNodeTable`, or None) is the node table of a walk with
    object nodes, closed over as the cell's arrays are: ``wall(..., node_key=, node_on=)`` then reads the trial at
    object ``k`` at ``float32(kappa_over_D_k * factors[node(node_key, k)])``, the node computed once per candidate
    object per call, where ``node_on`` (a bool, None for True) holds; where it does not, the trial reads exactly the
    ``kappa_over_D`` of the call without ``node_key`` (a ``jnp.where`` on the threshold). ``node_key=None`` is the
    kernel without object nodes, the same program as before.

    Returns ``wall(p, d_hat, step_l, inside0, kappa_over_D, rho_over_D, key, node_key=None, node_on=None)`` giving a
    :class:`~dmipy_sim.geometry._boundary.WallHit` in ``centers``' space: the end position, the surface
    log-weight increment ``-2 (rho/D) d_perp`` summed over every encounter that touches a wall, reflected or crossed (plus the nudge's push on a reflection), whether the side changed (an odd
    number of crossings), whether the end sentinel had to correct the side, the encounters when ``count``
    (reflections and every crossing granted), and whether the budget ran out. With ``trials`` the hit also carries
    the step's trials (:class:`~dmipy_sim.geometry._boundary.TrialLog`: every encounter is one, of the object met, with
    its overshoot ``2 d_perp / R`` and its outcome).
    """
    N, dim = int(centers.shape[0]), int(centers.shape[1])
    R_min = float(np.min(np.asarray(radii)))
    loop = BounceLoop(bounce_budget(R_min, nudge, min_gap, step_max) if budget is None else budget,
                      count=count, log=trials)
    if full_reach:
        # Every reachable object contains a disjoint ball of radius R_min
        # within step_max + 2 R_min of the start, even in a periodic image.
        n_cand = min(N, ceil(min(N, 2 + step_max / R_min) ** dim))
    else:
        n_cand = packed_candidate_count(N, R_min, step_max, dim)
    f32 = jnp.float32
    ar = jnp.arange(n_cand)
    L = jnp.asarray(L)
    periods = np.broadcast_to(np.asarray(L), (dim,))
    r_max = float(np.max(np.asarray(radii)))
    offsets: list[np.ndarray | tuple[float, ...]]
    if full_reach:
        # Each axis starts within half a period of its nearest image.
        reach = [max(0, ceil((step_max + r_max) / side - 0.5)) for side in periods]
        if n_cand * prod(2 * n + 1 for n in reach) > np.iinfo(np.int32).max:
            raise ValueError("position_integrals.step_s: periodic wall lookup exceeds the image index range")
        offsets = [side * np.arange(-n, n + 1) for side, n in zip(periods, reach, strict=True)]
    else:
        offsets = [(-side, 0.0, side) if side / 2.0 - r_max < step_max else (0.0,) for side in periods]
    shifts = np.stack(np.meshgrid(*offsets, indexing="ij"), axis=-1).reshape(-1, dim)
    n_images = len(shifts)
    image_shifts = jnp.asarray(shifts, f32)
    image_rows = jnp.repeat(ar, n_images) if n_images > 1 else ar
    hit_rows = jnp.arange(n_cand * n_images)

    def _wrap(q):
        return q - L * jnp.floor(q / L + f32(0.5))

    def wall(p, d_hat, step_l, inside0, kappa_over_D, rho_over_D, key, node_key=None, node_on=None, *, integrate_path=False, coin=None, factor=None, coin_radii=None):
        if node_key is not None and nodes is None:
            raise ValueError("a node key is read against the kernel's node table; this kernel was built without one")
        words = jax.random.bits(key, (loop.budget,), dtype=jnp.uint32)      # one 32-bit word per encounter
        q_all = _wrap(p[None, :] - centers)                                    # (N, dim)
        dist_wall = jnp.sqrt(jnp.sum(q_all * q_all, -1)) - radii
        if n_cand < N:
            _, idx = jax.lax.top_k(-dist_wall, n_cand)                         # walls within reach
        else:
            idx = ar
        c_c, R_c = centers[idx], radii[idx]
        if n_images > 1:
            R_c = R_c[image_rows]
        per_object = jnp.ndim(kappa_over_D) == 1                               # static: one kappa per object
        k_c = kappa_over_D[idx] if per_object else kappa_over_D
        if node_key is not None:                                               # the walker's node factor per candidate
            node_factors = nodes.factors[nodes.node_of(node_key, idx)]
            if coin is None:
                k_n = k_c * node_factors            # (n_cand,)

        def rule(pp, d, rem, state, i):
            q = _wrap(pp[None, :] - c_c)
            if n_images > 1:
                q = (q[:, None, :] + image_shifts).reshape(-1, dim)
            d2 = jnp.sum(q * q, -1)
            kc = jnp.argmin(d2 / (R_c * R_c))
            in_own = d2[kc] < R_c[kc] * R_c[kc]                                # inside one object
            t_en, t_ex, disc = ray_sphere_t(q, d, R_c)
            t = jnp.where((hit_rows == kc) & in_own, t_ex, t_en)
            t = jnp.where((disc > 0) & (t > eps) & (t < rem), t, jnp.inf)
            kh = jnp.argmin(t)
            t_hit = t[kh]
            any_hit = jnp.isfinite(t_hit) & (rem > 0)
            t_safe = jnp.where(any_hit, t_hit, f32(0.0))
            R_hit = R_c[kh]
            raw = q[kh] + t_safe * d
            n_out = raw / jnp.maximum(jnp.linalg.norm(raw), _TINY)
            rem_a = rem - t_safe
            cos_a = jnp.sqrt(jnp.maximum(disc[kh], f32(0.0))) / R_hit
            d_perp = jnp.where(any_hit, rem_a * cos_a, f32(0.0))
            stay_in = in_own & (kh == kc)
            obj = image_rows[kh] if n_images > 1 else kh
            k_hit = k_c[obj] if per_object else k_c
            if coin is None:
                if node_key is not None:
                    k_hit = k_n[obj] if node_on is None else jnp.where(node_on, k_n[obj], k_hit)
                granted = trial_granted(words[i], transmit_probability(k_hit, d_perp))
            else:
                scale = 1.0 if factor is None else factor
                if node_key is not None:
                    scale = node_factors[obj] if node_on is None else jnp.where(node_on, node_factors[obj], scale)
                overshoot = f32(2.0) * d_perp / R_hit
                granted = trial_granted64(words[i], overshoot, trial_k(k_hit, coin_radii[idx[obj]], scale),
                                          lambda: trial_tie_word(coin[0], coin[1], coin[2], i))
            transmit = any_hit & granted
            d_refl = specular(d, n_out)
            d_refl = d_refl / jnp.maximum(jnp.linalg.norm(d_refl), _TINY)
            q_off = off_wall(R_hit * n_out, n_out, stay_in, nudge)
            q_off, _ = keep_side_radial(q_off, q_off, R_hit, stay_in, nudge, active=~transmit)
            reflecting = any_hit & (~transmit)
            p_new = jnp.where(reflecting, pp + (q_off - q[kh]), pp + rem * d)
            d_new = jnp.where(reflecting, d_refl, d)
            rem_new = jnp.where(reflecting, jnp.maximum(rem_a - nudge, f32(0.0)), f32(0.0))
            dlw = jnp.stack([jnp.where(any_hit, -rho_over_D * wall_push(transmit, d_perp, nudge, cos_a, rem_a), f32(0.0)),
                             transmit.astype(f32)])
            if integrate_path:
                nudge_length = jnp.where(reflecting, rem_a - rem_new, f32(0))
                state = path_piece_moment(state, p, pp, d, rem, t_safe, p_new, reflecting, nudge_length)
            if trials:
                if coin is None:
                    overshoot = f32(2.0) * d_perp / R_hit
                entry = TrialLog(any_hit, idx[obj].astype(jnp.int32), overshoot, transmit)
                return p_new, d_new, rem_new, state, dlw, transmit, reflecting, entry
            return p_new, d_new, rem_new, state, dlw, transmit, reflecting

        state_init = jnp.zeros_like(p) if integrate_path else None
        b = loop(rule, p, d_hat, step_l, dlog_init=jnp.zeros(2, f32), state_init=state_init)
        p_f, dlw = b.r, b.dlog_w
        dlog_w = dlw[0]
        # The side is the one at the START of the step, flipped once per granted crossing.
        crossed = (jnp.round(dlw[1]).astype(jnp.int32) % 2) == 1
        want_in = jnp.logical_xor(inside0, crossed)
        q_f = _wrap(p_f[None, :] - centers)
        k_f = jnp.argmin(jnp.sqrt(jnp.sum(q_f * q_f, -1)) - radii)               # nearest wall
        p_f, illegal = keep_side_radial(p_f, q_f[k_f], radii[k_f], want_in, nudge)
        n_hits = None if b.n_reflections is None else b.n_reflections + jnp.round(dlw[1]).astype(jnp.int32)
        hit = WallHit(p_f, dlog_w, crossed, illegal, n_hits, b.exhausted, b.log)
        if integrate_path:
            average = jnp.where(step_l > 0, b.state / jnp.maximum(step_l, _TINY), jnp.zeros_like(p))
            return hit, average
        return hit

    wall.bounce_loop = loop
    wall.n_cand = n_cand
    return wall


def _seeded_pool(pool):
    """The pool a packed cell seeds: ``None`` (both, by volume), ``"extra"`` or ``"intra"``."""
    if pool is None or pool in ("extra", "intra"):
        return pool
    raise ValueError(f"pool is None (both pools, by volume), 'extra' or 'intra'; got {pool!r}")


def _seed_periodic(n_walkers, key, L, radii, centers, ndim, pool, rng=None, host=False):
    """``(n_walkers, ndim)`` points uniform over the periodic cell with bounds ``-L/2`` and ``L/2``, kept by membership when
    ``pool`` names one: inside any object for ``"intra"``, outside every object for ``"extra"``. The draws come from
    ``rng`` when one is given (a seeding that continues another's stream), else from a generator seeded by ``key``.

    The accept test above runs in float64; a point within half a float32 ulp of a wall can round onto or past it
    once cast to float32 below. Every accepted point is therefore pulled strictly onto its intended side of its
    NEAREST wall (:func:`keep_side_radial`) -- the same end-of-step sentinel :func:`packed_wall_kernel` applies --
    so the first step's classification can never disagree with the pool it was seeded into (#627)."""
    if rng is None:
        rng = np.random.default_rng(placement_seed(key))
    accepted, n_have = [], 0
    while n_have < n_walkers:
        batch = max(n_walkers * 4, 1024) if pool is not None else n_walkers
        pts = rng.uniform(-L / 2.0, L / 2.0, (batch, ndim))
        if pool is not None:
            inside = _inside_any(pts, L, radii, centers)
            pts = pts[inside if pool == "intra" else ~inside]
        accepted.append(pts)
        n_have += len(pts)
    pts = np.concatenate(accepted, axis=0)[:n_walkers].astype(np.float32)
    if pool is not None and len(pts):
        pts = _seed_keep_side(pts, L, np.asarray(radii), np.asarray(centers), pool == "intra", host=host)
    return pts


#: Points a seeding's object tests take at a time: bounds the (points, candidates) tables.
_SEED_CHUNK = 4096


def _near_objects(pts, centers, L, reach):
    """``(idx, cell)`` for the points ``pts`` (n, ndim) of the periodic cell with bounds ``-L/2`` and ``L/2``: ``idx`` (n, K) holds,
    ascending along each row and padded with ``-1``, the indices of every object whose centre lies within ``reach`` of
    the point in the minimum image (and of some farther ones). An object a row leaves out is at least ``cell`` from
    its point in the minimum image (``cell >= reach``); ``cell`` is ``inf`` when every row lists every object.

    The objects are binned on a grid of side ``cell`` (at most about one cell per object) and a point lists the objects
    of its own cell and of the cells around it; the binning only chooses which exact tests a seeding makes, so its
    rounding is absorbed by the margins its callers keep (:func:`_inside_any`, :func:`_nearest_wall`)."""
    pts = np.asarray(pts, np.float64)
    centers = np.asarray(centers, np.float64)
    n, ndim = pts.shape
    N = len(centers)
    G = int(np.ceil(N ** (1.0 / ndim)))
    if reach > 0.0:
        G = min(G, int(np.floor(np.min(L) / reach)))
    if G < 3:
        return np.broadcast_to(np.arange(N), (n, N)), np.inf
    cell = L / G
    strides = G ** np.arange(ndim)

    def cells(x):
        return np.minimum((np.mod(x + L / 2.0, L) / cell).astype(np.int64), G - 1)

    cid = cells(centers) @ strides
    order = np.argsort(cid, kind="stable")
    counts = np.bincount(cid, minlength=G ** ndim)
    starts = np.cumsum(counts) - counts
    j = np.arange(int(counts.max()))
    pc = cells(pts)
    cols = []
    for off in np.array(np.meshgrid(*[(-1, 0, 1)] * ndim, indexing="ij")).reshape(ndim, -1).T:
        nb = ((pc + off) % G) @ strides
        cols.append(np.where(j < counts[nb][:, None], order[np.minimum(starts[nb][:, None] + j, N - 1)], N))
    idx = np.sort(np.concatenate(cols, axis=1), axis=1)
    idx = idx[:, :max(1, int((idx < N).sum(axis=1).max()))]
    return np.where(idx < N, idx, -1), float(np.min(cell))


def _inside_any(pts, L, radii, centers):
    """``(n,)`` bool: whether each float64 point of ``pts`` (n, ndim) lies inside any object, ``|dq|^2 < r_k^2`` with
    ``dq`` its minimum-image offset ``dq - L round(dq / L)`` from object ``k``'s centre, every operation the
    accept test's own in float64. The test is made against the objects near enough to hold the point
    (:func:`_near_objects`, within 1.001 times the largest radius): every other test is false, so the answer is the
    test of every object, without the (points, objects) table a cell of 10^4 objects would make."""
    n, ndim = pts.shape
    N = len(radii)
    inside = np.zeros(n, dtype=bool)
    if N == 0:
        return inside
    centers = np.asarray(centers)
    r2 = np.array([radii[k] ** 2 for k in range(N)])         # each object's own radius ** 2, as the test squares it
    idx, _ = _near_objects(pts, centers, L, 1.001 * float(np.max(np.abs(radii))))
    for a in range(0, n, _SEED_CHUNK):
        ib = idx[a:a + _SEED_CHUNK]
        valid = ib >= 0
        k = np.where(valid, ib, 0)
        dq = (pts[a:a + _SEED_CHUNK, None, :] - centers[k]).reshape(-1, ndim)
        dq -= L * np.round(dq / L)   # minimum-image
        hit = (np.sum(dq ** 2, axis=1) < r2[k.ravel()]).reshape(k.shape)
        inside[a:a + _SEED_CHUNK] = np.any(hit & valid, axis=1)
    return inside


def _wall_gaps(p, centers, radii, L, idx):
    """``(q, gap)``: the float32 minimum-image offsets ``q`` (rows, K, ndim) of the points ``p`` (rows, ndim) from the
    objects ``idx`` (rows, K; ``-1`` none) and their wall gaps ``sqrt(|q|^2) - r`` (rows, K; ``inf`` where none), every
    operation rounded to float32 in the order of the eager JAX it replaces (``|q|^2`` summed in index order)."""
    valid = idx >= 0
    k = np.where(valid, idx, 0)
    q = p[:, None, :] - centers[k]
    q = q - L * np.round(q / L)                                  # minimum-image
    d2 = q[..., 0] * q[..., 0]
    for i in range(1, q.shape[-1]):
        d2 = d2 + q[..., i] * q[..., i]
    return q, np.where(valid, np.sqrt(d2) - radii[k], np.float32(np.inf))


def _nearest_wall(p, centers, radii, L):
    """``(k, q)``: for every float32 point of ``p`` (n, ndim), the object whose wall is nearest, ``argmin_k sqrt(|q_k|^2)
    - r_k`` over every object (the first on a tie), and its float32 minimum-image offset ``q_k``; ``centers``, ``radii``
    and ``L`` float32.

    A point's nearest wall is searched among the objects of the grid cells around it (:func:`_near_objects`, a side of
    at least three times the largest radius). Every object left out is at least ``cell`` from the point, so its gap is
    at least ``cell - r_max``: when the nearest gap found is below that, by a margin of ``cell / 1000`` that no float32
    rounding of these lengths approaches, the argmin over every object is among those searched, and their ascending order
    keeps its first-on-a-tie choice. A point not certified so is searched over every object."""
    n, ndim = p.shape
    N = len(radii)
    r_max = float(np.max(radii))
    idx, cell = _near_objects(p, centers, np.asarray(L, np.float64), 3.0 * r_max)
    bound = cell - r_max - 1e-3 * cell if np.isfinite(cell) else np.inf     # every object searched: every point sure
    k = np.empty(n, dtype=np.int64)
    q = np.empty((n, ndim), dtype=np.float32)
    rest = []
    for a in range(0, n, _SEED_CHUNK):
        rows = np.arange(a, min(n, a + _SEED_CHUNK))
        qa, gap = _wall_gaps(p[rows], centers, radii, L, idx[rows])
        j = np.argmin(gap, axis=1)
        sure = gap[np.arange(len(rows)), j] < bound
        k[rows] = idx[rows, j]
        q[rows] = qa[np.arange(len(rows)), j]
        rest.append(rows[~sure])
    rest = np.concatenate(rest) if rest else np.zeros(0, dtype=np.int64)
    step = max(1, (1 << 22) // max(1, N))
    for a in range(0, len(rest), step):
        rows = rest[a:a + step]
        qa, gap = _wall_gaps(p[rows], centers, radii, L, np.broadcast_to(np.arange(N), (len(rows), N)))
        j = np.argmin(gap, axis=1)
        k[rows] = j
        q[rows] = qa[np.arange(len(rows)), j]
    return k, q


def _seed_keep_side(pts, L, radii, centers, want_inside, host=False):
    """Pull every float32 point of ``pts`` (n, ndim) strictly onto ``want_inside``'s side of its nearest object's
    wall, in the periodic minimum image -- the correction :func:`_seed_periodic` applies once it has cast its float64
    accept test down to float32 (#627).

    The nearest wall is found in NumPy float32 (:func:`_nearest_wall`), whose every operation rounds as the eager JAX
    primitives that searched every object did; the pull is :func:`keep_side_radial`, run eagerly over the points padded
    to :func:`~dmipy_sim.geometry.base.seed_rows` rows, so a placement's calls compile it once."""
    pts = np.asarray(pts, np.float32)
    n = len(pts)
    radii_32 = np.asarray(radii, np.float32)
    k, q = _nearest_wall(pts, np.asarray(centers, np.float32), radii_32, np.float32(L))
    if host:                    # a native backend's walk: the same float32 operations in NumPy, no JAX
        return keep_side_radial_host(pts, q, radii_32[k], want_inside, np.float32(1e-4 * float(np.min(radii))))
    nudge = jnp.float32(1e-4 * float(np.min(radii)))
    rows = seed_rows(n)
    out, _ = jax.vmap(lambda p, qk, rk: keep_side_radial(p, qk, rk, want_inside, nudge))(
        jnp.asarray(pad_rows(pts, rows, 0)), jnp.asarray(pad_rows(q, rows, 0)), jnp.asarray(pad_rows(radii_32[k], rows, 1)))
    return np.asarray(out)[:n]


def _packed_inputs(L, radii, centers, dim):
    """Finite positive periods and radii, and finite centres with one row per object."""
    lengths = np.asarray(L, np.float64)
    if lengths.shape not in ((), (dim,)) or not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError(f"cell sides must be a positive finite length or {dim} positive finite lengths in metres")
    if lengths.ndim == 0:
        periods = float(lengths)
    elif np.all(lengths == lengths[0]):
        periods = float(lengths[0])
    else:
        periods = lengths.copy()
    radii = np.asarray(radii, np.float64).ravel()
    centers = np.asarray(centers, np.float64)
    if not radii.size or not np.all(np.isfinite(radii) & (radii > 0)):
        raise ValueError("radii must be nonempty, finite and positive in metres")
    if centers.shape != (len(radii), dim) or not np.all(np.isfinite(centers)):
        raise ValueError(f"centers must be a finite ({len(radii)}, {dim}) array in metres")
    return periods, radii, centers


class _PackedCell(Geometry):
    """The periodic data and length scales shared by plain cylinder and sphere packs."""

    _centers_jax: jnp.ndarray
    _radii_jax: jnp.ndarray
    _L_jax: jnp.ndarray
    _eps_detect: jnp.ndarray
    _nudge: jnp.ndarray

    def trial_coin_geometry(self):
        return self._radii_np.copy()

    def _init_cell(self, L, radii, centers, dim):
        """Check the periodic cell and return its periods, radii and centres in metres."""
        L, radii, centers = _packed_inputs(L, radii, centers, dim)
        kind = "cylinders" if centers.shape[1] == 2 else "spheres"
        self.min_gap, self.gap_report = packed_clearance(
            type(self).__name__, centers, radii, L, hint=f"Place the {kind} with pack_{kind} or move the centres apart.")
        self._periodic_dim = dim
        self._periods = L
        self._radii_np = radii.copy()
        self._centers_np = centers.copy()
        self._path_kernel = None
        return L, radii, centers

    @property
    def length_scales(self) -> LengthScales:
        """Smallest radius and minimum periodic wall clearance in metres."""
        return LengthScales(min_feature=float(np.min(self._radii_np)), min_gap=self.min_gap)

    @cached_property
    def exterior_neck(self) -> ExteriorNeck:
        """Return the narrowest neck and its gap over the periodic cell, in metres."""
        return periodic_min_neck(self._centers_np, self._radii_np, self._periods, self.min_gap)

    def exterior_path_bounce_budget(self, longest_step_m: float) -> int:
        """Size the sealed exterior loop from the cell clearance and the actual longest step."""
        return bounce_budget(float(np.min(self._radii_np)), self._nudge, self.min_gap, longest_step_m, cap=None)

    def prepare_path_step(self, longest_step_m: float, budget: int | None) -> None:
        """Size the sealed path lookup for the longest step in metres and its bounce budget."""
        self._path_kernel = packed_wall_kernel(
            self._centers_jax, self._radii_jax, self._L_jax, self._eps_detect, self._nudge,
            longest_step_m, self.min_gap, budget=budget, full_reach=True)

    @property
    def cell_sides(self) -> tuple[float, ...]:
        """The periodic side lengths in metres, in axis order."""
        return tuple(float(x) for x in np.broadcast_to(self._periods, (self._periodic_dim,)))

    @property
    def rectangular_periodic_cell(self) -> bool:
        """Whether the periodic cell has unequal side lengths."""
        return np.ndim(self._periods) != 0

    @property
    def cell_measure(self) -> float:
        """The periodic cell area (m²) or volume (m³)."""
        return float(self._periods ** self._periodic_dim if np.ndim(self._periods) == 0
                     else np.prod(self._periods))

    @property
    def centers(self) -> np.ndarray:
        """The stated centres in metres, in object order."""
        return self._centers_np.copy()

    @property
    def radii(self) -> np.ndarray:
        """The stated radii in metres, in object order."""
        return self._radii_np.copy()

    # ---- the declared pool, and the check explicit starts are held to -------------------------------------

    def seeded_pool_ids(self):
        """The pool this cell declares: ``pool="intra"`` -> (1,), ``pool="extra"`` -> (0,), and ``None``
        for the default ``pool=None``, which seeds both pools by volume and so declares no single pool to
        contradict (a mixed start -- the Kärger initial condition -- is legitimate there). ``None`` as well where a
        wall lets water through: a walker of either pool may be on either side."""
        return None if self.pool is None or self._water_crosses() else ((1,) if self.pool == "intra" else (0,))

    def start_pool_ids(self, pts):
        """Pool id of each host-side start by the cell's own seeding test (:func:`_inside_any`, the
        NumPy float64 accept test :func:`_seed_periodic` keeps): inside any object -> 1 (the lumen pool),
        outside every object -> 0. Cylinders are tested on their cross-section (z is free along the
        axis); spheres on all three coordinates."""
        pts = np.asarray(pts, np.float64)
        dim = self._periodic_dim
        inside = _inside_any(pts[:, :dim], self._periods, self._radii_np, self._centers_np)
        return np.where(inside, 1, 0).astype(np.int64)

    def starts_on_wall(self, pts):
        """Starts within the walk's own nudge of an object wall -- ``self._nudge`` = 1e-4·min(radii), the
        push :func:`keep_side_radial` gives a walker off the wall it hit, and the margin the seeding itself
        keeps (:func:`_seed_keep_side`) -- by the cell's own host nearest-wall search (:func:`_nearest_wall`),
        so a walk continued from its own end is not refused by rounding. Called only for the starts that
        contradict the declared pool."""
        pts = np.asarray(pts, np.float32)
        if len(pts) == 0:
            return np.zeros(0, bool)
        dim = self._periodic_dim
        k, q = _nearest_wall(pts[:, :dim], np.asarray(self._centers_np, np.float32),
                             np.asarray(self._radii_np, np.float32),
                             np.asarray(self._periods, np.float32))
        gap = np.linalg.norm(q, axis=1) - np.asarray(self._radii_np, np.float32)[k]
        return np.abs(gap) <= float(self._nudge)


class PackedCylinders(_PackedCell):
    """Diffusion in a periodic rectangular cross-section packed with cylinders: two pools of water.

    The lumens are pool 1 (intra) and the interstitial space pool 0 (extra); both hold water,
    and walkers are seeded uniformly over the cell by default, so the intra fraction is the
    cylinders' area fraction. ``pool="extra"`` or ``"intra"`` seeds one pool alone. A walker
    is reflected specularly (or permeated, with ``permeability``) at a cylinder wall from
    either side. The walls repeat along both cross-section axes. Diffusion along the
    shared cylinder axis is unrestricted.

    All N cylinders are parallel along +z of the substrate frame.
    Use ``pack_cylinders()`` to generate collision-free centre positions.

    Parameters
    ----------
    radii : array-like, shape (N,)
        Cylinder radii in metres.
    centers : np.ndarray, shape (N, 2)
        Cylinder centre positions in the cross-section plane, metres.
        Must come from ``pack_cylinders()`` (or otherwise be non-overlapping): a negative clear gap,
        periodic images included, is refused by name at construction, listing the overlapping pairs.
    L : float or pair of float
        One side length for a square, or the x and y side lengths, in metres.
    permeability : float, array-like (N,) or PermeabilitySchedule, optional
        Membrane permeability κ (m/s) of every cylinder's wall, one per cylinder (the order of ``radii``), or a
        :class:`~dmipy_sim.geometry.PermeabilitySchedule` (κ piecewise constant in time, each value one number or one
        per cylinder). A wall encounter's trial reads the κ of the cylinder met. Default None (reflecting).
    orientation : array-like, shape (3,), optional
        The axis's direction in the lab: the POSE of the substrate for :func:`~dmipy_sim.simulate`. The walk runs
        in the substrate's own frame (the axis along +z) and the engine rotates the acquisition into it
        (``_orient_R``, as for a Mesh), so the walkers and the wall rules never see the pose and a tilted
        substrate costs what an upright one does. A pack built from a walk of this geometry is in the substrate
        frame; a pose is given at replay.
        Default [0, 0, 1].

    Attributes
    ----------
    min_gap : float
        Minimum clear gap between any two cylinder surfaces (including periodic
        images), metres. It sizes the bounce budget of the wall kernel.

    Notes
    -----
    Reflection algorithm
    ~~~~~~~~~~~~~~~~~~~~
    :func:`packed_wall_kernel`: the step is ray-traced against the cylinders within reach,
    reflected off the first wall it meets, and continued until its path is spent, so a step
    longer than a gap zig-zags across it rather than ending inside the neighbour.

    Periodic boundary conditions
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    A minimum-image convention is applied when computing ray-circle
    intersections, so cylinders near the box edge correctly interact with
    walkers near the opposite edge.  The position itself is continuous: the walk
    records the unwrapped path, and only the wall queries fold it into the cell.
    """
    replay_parity = True
    supports_path_step = True
    supports_exterior_neck_curve = True

    supports_permeability = True   #: has a membrane a walker can cross
    carries_side = True            #: `permeate` accepts the walker's own side

    @property
    def placement_is_stationary(self):
        """Whether the placement's law is the walk's stationary law: the placement is uniform over the whole cell when
        it names no pool (``pool=None``); a placement of one pool is stationary only behind sealed walls, which the
        walk reads from the permeability itself (:func:`~dmipy_sim.engine.physics.start_record`)."""
        return self.pool is None

    # `classify_position` returns 0=extra and 1..N = the cylinder the walker is in,
    # i.e. an OBJECT id, not a pool id. core._walk_geometry collapses it to a
    # two-pool label for `comp_traj` (0=extra, 1=intra) -- both because relaxation is
    # per-pool, not per-cylinder, and because an object id overflows the int8 channel
    # above 127 cylinders.
    classify_returns_object_id = True

    def __init__(self, radii, centers, L, orientation=(0., 0., 1.),
                 surface_relaxivity_t2=None, permeability=None, pool=None):
        L, radii, centers = self._init_cell(L, radii, centers, 2)
        self.pool = _seeded_pool(pool)
        self.surface_relaxivity_t2 = (
            float(surface_relaxivity_t2)
            if surface_relaxivity_t2 is not None else None
        )
        self.permeability, self.permeability_table = permeability_of(permeability, len(radii), "PackedCylinders")

        orientation = np.asarray(orientation, dtype=np.float64)
        self.orientation = (orientation / np.linalg.norm(orientation)).astype(np.float32)
        self._orient_R = acquisition_rotation(self.orientation)

        # JAX-side constants baked in at construction time
        self._L_jax       = jnp.float32(L)
        self._radii_jax   = jnp.array(radii,   dtype=jnp.float32)   # (N,)
        self._centers_jax = jnp.array(centers, dtype=jnp.float32)   # (N, 2)

        min_r = float(np.min(radii))
        self._eps_detect = jnp.float32(1e-7 * min_r)
        self._nudge      = jnp.float32(1e-4 * min_r)

        # the wall kernel, built here (outside any trace) at the worst-case step the sub-step
        # rule allows, R_min / 6
        self._build_kernel = lambda count, budget, trials=False, nodes=None: packed_wall_kernel(
            self._centers_jax, self._radii_jax, self._L_jax, self._eps_detect, self._nudge, step_max=LONGEST_STEP * min_r / 6.0,
            min_gap=self.min_gap, count=count, budget=budget, trials=trials, nodes=nodes)
        self._walls = {(c, None): self._build_kernel(c, None) for c in (False, True)}

    def init_positions(self, n_walkers, key):
        """Uniform placement in the periodic box: over the whole cell (``pool=None``, so the lumens hold their
        area fraction of the walkers), or in the one pool named. z = 0; walkers are free along the axis."""
        xy = _seed_periodic(n_walkers, key, self._periods, self._radii_np, np.array(self._centers_jax), 2, self.pool)
        return jnp.array(np.concatenate([xy, np.zeros((n_walkers, 1), dtype=np.float32)], axis=1), dtype=jnp.float32)

    @property
    def _kernel(self):
        """The pack's wall kernel (:func:`packed_wall_kernel`) at the current ``count_walls`` and ``bounce_budget``.
        Both counting variants at the derived budget are built in the constructor, an overridden budget's on first
        use -- which the engine makes outside any trace (`_bounce_budget_override` touches `bounce_loop` when it
        sets the override): a kernel built lazily inside a trace closes over that trace's tracers (its candidate
        index) and leaks them into the next program."""
        key = (bool(self.count_walls), self.bounce_budget) + ((True,) if self.log_trials else ())
        table = self.object_node_table
        full = key if table is None else key + (("object nodes",) + table.key,)
        if full not in self._walls:
            self._walls[full] = self._build_kernel(*key, **({} if table is None else dict(nodes=table)))
        return self._walls[full]

    @property
    def bounce_loop(self):
        return self._kernel.bounce_loop

    def trial_objects(self, diffusivity):
        """Every object's wall is plain: ``(radii, D)`` with the walk's one diffusivity (both pools step at it)."""
        return self._radii_np.copy(), np.full(len(self._radii_np), float(diffusivity))

    def permeability_factor_rule(self):
        """:data:`PERMEABILITY_FACTOR_RULE`."""
        return PERMEABILITY_FACTOR_RULE

    def object_nodes_rule(self):
        """:data:`OBJECT_NODES_RULE`."""
        return OBJECT_NODES_RULE

    def permeability_factor_gap(self):
        """``None`` when the cell's walls are stated permeable and constant in time: a walker's factor scales the
        ``kappa / D`` every step of the walker reads (one number, or one per cylinder, whose ratios it keeps; a
        cylinder stated sealed stays sealed). Else the reason a permeability per walker is refused."""
        if self.permeability is None or not float(self.permeability) > 0.0:
            return ("PackedCylinders: a permeability per walker scales the cell's stated permeability, and this cell's "
                    "walls are impermeable: there is nothing to scale")
        table = self.permeability_table
        if table is not None and np.asarray(table.breakpoints).size:
            return ("PackedCylinders: a permeability per walker scales a permeability constant in time; this cell "
                    "states a schedule (PermeabilitySchedule), and a permeability varying by walker and in time is "
                    "not walked")
        return None

    def _wall(self, r, step, kappa_over_D, rho_over_D, perm_key, side=None, node_key=None, node_on=None, *, coin=None, factor=None):
        """Wall interaction in the pack: reflect off the cylinders the step meets, or cross one
        where its membrane grants it (a Powles trial at every encounter). Multi-bounce, so a step longer than the gap
        between two cylinders zig-zags across it instead of ending inside the neighbour.

        With ``side`` (int8, ``< 0`` intra, ``>= 0`` extra) the walker's own compartment rules
        the sentinel; without it the side is read at the start of the step. ``node_key`` / ``node_on`` are the
        walker's object nodes (:func:`packed_wall_kernel`). Returns a :class:`~dmipy_sim.geometry._boundary.WallHit`.
        """
        r_c, step_c = r, step
        r2, step_xy, step_z = r_c[:2], step_c[:2], step_c[2]
        step_l_xy = jnp.linalg.norm(step_xy)
        d_hat_xy = jnp.where(step_l_xy > 0, step_xy / jnp.maximum(step_l_xy, self._eps_detect),
                             jnp.zeros(2, jnp.float32))
        if side is not None:
            inside0 = side < jnp.int8(0)
        else:
            q_all = r2[None, :] - self._centers_jax
            q_all = q_all - self._L_jax * jnp.floor(q_all / self._L_jax + jnp.float32(0.5))
            inside0 = jnp.any(jnp.sum(q_all * q_all, axis=1) < self._radii_jax ** 2)
        rung = jnp.float32(kappa_over_D) if coin is None else kappa_over_D
        h = self._kernel(r2, d_hat_xy, step_l_xy, inside0, rung, jnp.float32(rho_over_D),
                         perm_key, node_key=node_key, node_on=node_on, coin=coin, factor=factor,
                         coin_radii=None if coin is None else jnp.asarray(self.trial_coin_geometry()))
        return h._replace(r=jnp.stack([h.r[0], h.r[1], r_c[2] + step_z]))

    def path_step(self, r, step, key, label):
        """End, mean displacement along the step, and whether the bounce budget was exhausted."""
        xy = step[:2]
        length = jnp.linalg.norm(xy)
        direction = jnp.where(length > 0, xy / jnp.maximum(length, self._eps_detect),
                              jnp.zeros(2, jnp.float32))
        kernel = self._kernel if self._path_kernel is None else self._path_kernel
        hit, average = kernel(r[:2], direction, length, label != 0, jnp.float32(0), jnp.float32(0),
                              key, integrate_path=True)
        return jnp.append(hit.r, r[2] + step[2]), jnp.append(average, step[2] / 2), hit.exhausted

    def classify_position(self, r: jnp.ndarray) -> jnp.ndarray:
        """Compartment ID: 0=extra-axonal, 1..N = intra_k (inside cylinder k).

        Walkers in the periodic extra-axonal space return 0.  Walkers inside
        cylinder k (k = 1..N in 1-indexed) return k.

        Parameters
        ----------
        r : (3,) float32, position in lab frame.
        """
        L          = self._L_jax
        centers_2d = self._centers_jax    # (N, 2)
        radii_arr  = self._radii_jax      # (N,)

        r2  = r[:2]

        # Minimum-image distances to each cylinder centre
        q_all = r2[None, :] - centers_2d                              # (N, 2)
        q_all = q_all - L * jnp.floor(q_all / L + jnp.float32(0.5))
        dist2 = jnp.sum(q_all ** 2, axis=1)                          # (N,)

        # For each cylinder, 1-indexed ID if inside, else 0
        inside_k = dist2 < radii_arr ** 2                             # (N,) bool
        ids      = jnp.arange(1, radii_arr.shape[0] + 1, dtype=jnp.int32)  # 1..N
        # Pick the first (smallest index) cylinder the walker is inside; 0 if none.
        # Use a reduction: if inside_k[i] then ids[i] else 0; max gives intra ID
        # (only one cylinder should contain the walker at a time).
        intra_id = jnp.max(jnp.where(inside_k, ids, jnp.int32(0)))
        return intra_id

    def volume(self, L: float = 1.0) -> float:
        """Total intra-cylindrical volume: Σ π·Rk²·L (m³).

        Parameters
        ----------
        L : float, optional
            Cylinder length in metres. Default 1.0 (per-unit-length).
        """
        return float(np.pi * np.sum(self._radii_np ** 2) * float(L))

    def surface_area(self, L: float = 1.0) -> float:
        """Total lateral surface area of all cylinders: Σ 2π·Rk·L (m²).

        Parameters
        ----------
        L : float, optional
            Cylinder length in metres. Default 1.0 (per-unit-length).
        """
        return float(2.0 * np.pi * np.sum(self._radii_np) * float(L))

    def volume_fraction(self) -> float:
        """Area of the cylinder cross-sections divided by the periodic cell area."""
        return float(np.pi * np.sum(self._radii_np ** 2) / self.cell_measure)


class PackedSpheres(_PackedCell):
    """Diffusion in a rectangular periodic domain packed with spheres: two pools of water.

    The spheres' interiors are pool 1 (intra) and the interstitial space pool 0 (extra); both
    hold water, and walkers are seeded uniformly over the cell by default, so the intra
    fraction is the spheres' volume fraction. ``pool="extra"`` or ``"intra"`` seeds one pool
    alone. A walker is reflected (or permeated) at a sphere's surface from either side.
    Periodic boundary conditions are applied via minimum-image convention; positions are
    kept unfolded for correct phase accumulation.

    Parameters
    ----------
    radii : array-like, shape (N,)
        Sphere radii in metres.
    centers : np.ndarray, shape (N, 3)
        Sphere centre positions in metres.
        Must come from ``pack_spheres()`` (or otherwise be non-overlapping): a negative clear gap,
        periodic images included, is refused by name at construction, listing the overlapping pairs.
    L : float or triple of float
        One side length for a cube, or the x, y and z side lengths, in metres.
    surface_relaxivity_t2 : float, optional
        Surface relaxivity ρ₂ in m/s.  Brownstein-Tarr weight on each
        reflection.  Default None (no surface relaxation).
    permeability : float, array-like (N,) or PermeabilitySchedule, optional
        Membrane permeability κ in m/s, one per sphere (the order of ``radii``), or a
        :class:`~dmipy_sim.geometry.PermeabilitySchedule` (piecewise constant in time, each value one number or one
        per sphere).  Bidirectional exchange: p = x/(1+x), x = 2κ·d_perp/D, per encounter, with the κ of the sphere
        met.  Default None (fully reflecting).

    Attributes
    ----------
    min_gap : float
        Minimum clear gap between any two sphere surfaces (including periodic
        images), metres. It sizes the bounce budget of the wall kernel.
    """
    replay_parity = True
    supports_path_step = True

    supports_permeability = True   #: has a membrane a walker can cross

    @property
    def placement_is_stationary(self):
        """Whether the placement's law is the walk's stationary law: the placement is uniform over the whole cell when
        it names no pool (``pool=None``); a placement of one pool is stationary only behind sealed walls, which the
        walk reads from the permeability itself (:func:`~dmipy_sim.engine.physics.start_record`)."""
        return self.pool is None

    # `classify_position` returns 0=extra and 1..N = the sphere the walker is in,
    # i.e. an OBJECT id, not a pool id. core._walk_geometry collapses it to a
    # two-pool label for `comp_traj` (0=extra, 1=intra) -- both because relaxation is
    # per-pool, not per-sphere, and because an object id overflows the int8 channel
    # above 127 spheres.
    classify_returns_object_id = True

    def __init__(self, radii, centers, L,
                 surface_relaxivity_t2=None, permeability=None, pool=None):
        L, radii, centers = self._init_cell(L, radii, centers, 3)
        self.pool = _seeded_pool(pool)
        self.surface_relaxivity_t2 = (
            float(surface_relaxivity_t2)
            if surface_relaxivity_t2 is not None else None
        )
        self.permeability, self.permeability_table = permeability_of(permeability, len(radii), "PackedSpheres")

        self._L_jax       = jnp.float32(L)
        self._radii_jax   = jnp.array(radii,   dtype=jnp.float32)   # (N,)
        self._centers_jax = jnp.array(centers, dtype=jnp.float32)   # (N, 3)

        min_r = float(np.min(radii))
        self._eps_detect = jnp.float32(1e-7 * min_r)
        self._nudge      = jnp.float32(1e-4 * min_r)

        # the wall kernel, built here (outside any trace) at the worst-case step the sub-step
        # rule allows, R_min / 6
        self._build_kernel = lambda count, budget, trials=False: packed_wall_kernel(
            self._centers_jax, self._radii_jax, self._L_jax, self._eps_detect, self._nudge, step_max=LONGEST_STEP * min_r / 6.0,
            min_gap=self.min_gap, count=count, budget=budget, trials=trials)
        self._walls = {(c, None): self._build_kernel(c, None) for c in (False, True)}

    def init_positions(self, n_walkers, key):
        """Uniform placement in the periodic box: over the whole cell (``pool=None``, so the spheres hold their
        volume fraction of the walkers), or in the one pool named."""
        return jnp.array(_seed_periodic(n_walkers, key, self._periods, self._radii_np, self._centers_np, 3, self.pool),
                         dtype=jnp.float32)

    @property
    def _kernel(self):
        """The pack's wall kernel (:func:`packed_wall_kernel`) at the current ``count_walls`` and ``bounce_budget``.
        Both counting variants at the derived budget are built in the constructor, an overridden budget's on first
        use -- which the engine makes outside any trace (`_bounce_budget_override` touches `bounce_loop` when it
        sets the override): a kernel built lazily inside a trace closes over that trace's tracers (its candidate
        index) and leaks them into the next program."""
        key = (bool(self.count_walls), self.bounce_budget) + ((True,) if self.log_trials else ())
        if key not in self._walls:
            self._walls[key] = self._build_kernel(*key)
        return self._walls[key]

    @property
    def bounce_loop(self):
        return self._kernel.bounce_loop

    def trial_objects(self, diffusivity):
        """Every object's wall is plain: ``(radii, D)`` with the walk's one diffusivity (both pools step at it)."""
        return self._radii_np.copy(), np.full(len(self._radii_np), float(diffusivity))

    def _wall(self, r, step, kappa_over_D, rho_over_D, perm_key, *, coin=None, factor=None):
        """Wall interaction in the pack: reflect off the spheres the step meets, or cross one where
        its membrane grants it (a Powles trial at every encounter). Multi-bounce, so a step longer than the gap
        between two spheres zig-zags across it instead of ending inside the neighbour. The side at
        the start of the step rules the end sentinel.
        """
        step_l = jnp.linalg.norm(step)
        d_hat = jnp.where(step_l > 0, step / jnp.maximum(step_l, self._eps_detect),
                          jnp.zeros(3, jnp.float32))
        q_all = r[None, :] - self._centers_jax
        q_all = q_all - self._L_jax * jnp.floor(q_all / self._L_jax + jnp.float32(0.5))
        inside0 = jnp.any(jnp.sum(q_all * q_all, axis=1) < self._radii_jax ** 2)
        rung = jnp.float32(kappa_over_D) if coin is None else kappa_over_D
        return self._kernel(r, d_hat, step_l, inside0, rung, jnp.float32(rho_over_D), perm_key, coin=coin, factor=factor,
                            coin_radii=None if coin is None else jnp.asarray(self.trial_coin_geometry()))

    def path_step(self, r, step, key, label):
        length = jnp.linalg.norm(step)
        direction = jnp.where(length > 0, step / jnp.maximum(length, self._eps_detect),
                              jnp.zeros(3, jnp.float32))
        kernel = self._kernel if self._path_kernel is None else self._path_kernel
        hit, average = kernel(r, direction, length, label != 0, jnp.float32(0), jnp.float32(0),
                              key, integrate_path=True)
        return hit.r, average, hit.exhausted

    def classify_position(self, r: jnp.ndarray) -> jnp.ndarray:
        """Compartment ID: 0=extra-axonal, 1..N = inside sphere k (1-indexed)."""
        L         = self._L_jax
        centers   = self._centers_jax
        radii_arr = self._radii_jax

        q_all = r[None, :] - centers
        q_all = q_all - L * jnp.floor(q_all / L + jnp.float32(0.5))
        dist2 = jnp.sum(q_all ** 2, axis=1)

        inside_k = dist2 < radii_arr ** 2
        ids      = jnp.arange(1, radii_arr.shape[0] + 1, dtype=jnp.int32)
        intra_id = jnp.max(jnp.where(inside_k, ids, jnp.int32(0)))
        return intra_id

    def volume(self) -> float:
        """Total intra-sphere volume: Σ (4/3)·π·Rk³ (m³)."""
        return float((4.0 / 3.0) * np.pi * np.sum(self._radii_np ** 3))

    def surface_area(self) -> float:
        """Total sphere surface area: Σ 4·π·Rk² (m²)."""
        return float(4.0 * np.pi * np.sum(self._radii_np ** 2))

    def volume_fraction(self) -> float:
        """The volume of the spheres divided by the periodic cell volume."""
        return self.volume() / self.cell_measure
