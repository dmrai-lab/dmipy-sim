"""The walk of a SURFACE pool: walkers confined to one straight cylinder surface (:mod:`dmipy_sim.spec.surface_pool`).

A cylinder surface is flat (developable): in the arc length ``s`` and the axial coordinate ``z`` it is the plane, ``s``
periodic on ``2 pi r``. A walker on it is Brownian motion in ``(s, z)``, so every step is an EXACT Gaussian increment
``N(0, 2 D dt)`` per coordinate, at any step: there is no wall, no wall interaction and no step-size bias. The walk
carries ``s`` unwrapped and records the walker's LAB position ``c + r cos(phi) e1 + r sin(phi) e2 + z a``, ``phi = s /
r`` about the instance's centre, through the engine's own accumulation chain (:func:`~dmipy_sim.engine.accumulate.moment_scan`
and :func:`~dmipy_sim.engine.accumulate.ring_scan`): the bridge's sine bands of the lab position per storage window,
exactly as every other producer stores them. Beside them the walk reads the pool's own path basis ``{cos n phi,
sin n phi, n = 1 .. N_b}`` (about the same centre; ``N_b`` the walk's basis order,
:func:`~dmipy_sim.spec.surface_pool.basis_channels`) every ``n_read`` steps and accumulates the trapezoid of the reads
onto the window's orthonormal cosine modes, the layout of the field channel (``susc_path_dct``: modes ``(n_w, 2 N_b,
K_c3)``), so that a reader with the field's Fourier coefficients on the circle, ``w(phi) = A + sum_n (a_n cos n phi +
b_n sin n phi)``, forms the phase ``int gate w dt``: the constant exactly (``A int gate dt``, the same for every
walker, so not a channel) and the orders from the channels. The basis is stored dithered
(:func:`dmipy_sim.replay.bank.quantise_surface_path`).

A pool may live on ONE instance or on every instance of its wall (``on_surface.instance = "all"``, one walk of many
lamellae): each walker then carries its instance, whose radius and centre are gathered once, on the host, from the
instance table (``(n_i,)`` radii, ``(n_i, 3)`` centres) and handed to the compiled walk as the walker's arguments (the
program embeds no table); nothing per instance is held beyond that table, and the walker's basis is about its own
instance's centre. The instance of every walker is ``stepping["instance"]``.

Seeding is ``uniform_by_area``: the instance drawn with probability proportional to its radius (its area, the axial
extent being common), ``phi`` uniform on ``[0, 2 pi)`` and ``z`` uniform on the domain's axial extent. The pool is
sealed and holds no volume; the walk states so in ``work``.

The random stream is counter-based: walker ``i`` of a seed draws its start from ``fold_in(fold_in(key(seed), i), 0)``
(its instance, when there are several, from ``fold_in`` of that key with 1) and step ``j`` (walk-wide) from ``fold_in(fold_in(key(seed), i), j + 1)``, so a walker's path does not depend on the
batch it was walked in or on the walker count.
"""
from __future__ import annotations

import logging
import math
import time
from typing import NamedTuple

from dmipy_sim._lazy_jax import jax, jnp
from ..spec.surface_pool import DEFAULT_BASIS_ORDER
import numpy as np

from .accumulate import (Kind, moment_scan, ring_scan, coefficient_form, field_mode_form, block_length,
                         accumulation_dtype, BLOCK_ORDER)
from .core import WALKER_LANES, walk_compiler_options

_log = logging.getLogger(__name__)

#: Walkers per compiled batch.
BATCH = 4096


def _step_sigma(D, dt):
    """The standard deviation of one exact step per coordinate, ``sqrt(2 D dt)``."""
    return math.sqrt(2.0 * float(D) * float(dt))


def _surface_step(state, xi, sigma, radius):
    """One exact step of a surface walker: ``state = (s, z, rho)`` (unwrapped arc length, axial coordinate and distance
    from the axis, metres), ``s`` and ``z`` moved by ``sigma * xi`` (``xi`` two standard normals). The surface has no
    wall and the walker never leaves it: ``rho`` stays the instance's ``radius`` exactly (it is carried so that a
    walker's distance from the axis is what the walk records, not an assumption of the recording)."""
    s, z, rho = state
    return (s + sigma * xi[0], z + sigma * xi[1], rho)


def _lab(s, z, rho, radius, center, e1, e2, axis):
    """The lab position (3,) float32 of ``(s, z, rho)``: ``c + rho cos(s / r) e1 + rho sin(s / r) e2 + z a`` (``rho =
    r`` on the surface)."""
    phi = s / radius
    return (center + rho * jnp.cos(phi) * e1 + rho * jnp.sin(phi) * e2 + z * axis).astype(jnp.float32)


def _basis(s, radius, order):
    """The path basis ``{cos n phi, sin n phi, n = 1 .. order}`` at arc length ``s``, ``phi = s / radius``, in
    channel order (``cos 1, sin 1, cos 2, sin 2, ..``; n_ch = 2 order), float32."""
    nphi = jnp.arange(1, int(order) + 1, dtype=jnp.float32) * (s / radius)
    return jnp.stack([jnp.cos(nphi), jnp.sin(nphi)], axis=1).reshape(-1).astype(jnp.float32)


def _as_instances(pool):
    """A :class:`~dmipy_sim.spec.surface_pool.SurfaceInstances` of ``pool`` (one, or already one)."""
    return pool.instances() if hasattr(pool, "instances") else pool


def surface_starts(pool, n, seed, first_walker=0, counts=None):
    """The starts ``(s0, z0, idx, which)`` of walkers ``first_walker .. first_walker + n - 1`` of ``seed``, uniform
    by area on the pool's surface instances (a ``SurfacePool`` or ``SurfaceInstances``): ``which`` (int32) the
    instance, drawn with probability proportional to its radius (none drawn for one instance); ``s0 = phi r`` with
    ``phi`` uniform on ``[0, 2 pi)`` and ``z0`` uniform on ``[z_min, z_max]`` (float32, metres); ``idx`` the walkers'
    indices in the seed (uint32). With ``counts`` (one walker count per instance) walker ``g`` of the seed is on the
    instance whose run of ``counts`` holds ``g``, and no instance is drawn."""
    inst = _as_instances(pool)
    base = jax.random.PRNGKey(int(seed))
    idx = jnp.arange(int(first_walker), int(first_walker) + int(n), dtype=jnp.uint32)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.fold_in(base, i), 0))(idx)
    u = jax.vmap(lambda k: jax.random.uniform(k, (2,), jnp.float32))(keys)
    if counts is not None:
        which = np.searchsorted(np.cumsum(counts), np.asarray(idx, np.int64), side="right").astype(np.int32)
    elif inst.n == 1:
        which = np.zeros(int(n), np.int32)
    else:
        v = np.asarray(jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 1), (), jnp.float32))(keys),
                       np.float64)
        cdf = np.cumsum(inst.radii) / inst.radii.sum()
        which = np.minimum(np.searchsorted(cdf, v, side="right"), inst.n - 1).astype(np.int32)
    R = jnp.asarray(inst.radii[which], jnp.float32)
    s0 = (u[:, 0] * (2.0 * np.pi)).astype(jnp.float32) * R
    z0 = (jnp.float32(inst.z_min) + u[:, 1] * jnp.float32(inst.z_max - inst.z_min)).astype(jnp.float32)
    return s0, z0, idx, which


def _instance_weights(counts, radii):
    """The weight of each walker of instance ``i``, ``N R_i / (n_i sum R)``: a walker stands for an arc of its
    circle, ``R_i / n_i`` of the area each, scaled to mean 1 over the walk's ``N`` walkers."""
    return counts.sum() * radii / (counts * radii.sum())


class SurfaceWalkCost(NamedTuple):
    """Resolution, work and boundary or physics notes for a cylinder-surface walk. Times are in seconds."""

    n_walkers: int
    T_max: float
    T_window: float
    n_windows: int
    K: int
    K_c3: int
    order: int
    block_s: float
    n_blocks: int
    sub_steps: int
    binding_rule: str
    notes: tuple[str, ...] = ()

    @property
    def dt_sim(self) -> float:
        return self.block_s / self.sub_steps

    @property
    def walker_steps(self) -> int:
        return self.n_walkers * self.n_blocks * self.sub_steps

    @property
    def scheduled_walker_steps(self) -> int:
        """Increments executed, including lanes padded for stable batch rounding."""
        padded = -(-self.n_walkers // WALKER_LANES) * WALKER_LANES
        return padded * self.n_blocks * self.sub_steps

    @property
    def wall_hits(self) -> int:
        return 0


def surface_walk_cost(n, T_max, *, K, block_h, sub_steps, window_T, K_c3, order):
    """Price exact arc and axial increments at the temporal resolution of the stored bands.

    A given block grid can align with pulse edges. Refining this grid resolves the
    position and angular basis reads, and requires no collision or wall length scale.
    """
    sub_steps = 8 if sub_steps is None else sub_steps
    for name, value in (("n_walkers", n), ("K", K), ("sub_steps", sub_steps), ("order", 1 if order == 0 else order)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"surface_pool_resolution: {name} must be a positive integer; got {value!r}")
    if K_c3 is None:
        K_c3 = K + 1
    if isinstance(K_c3, bool) or not isinstance(K_c3, (int, np.integer)) or K_c3 < 1:
        raise ValueError(f"surface_pool_resolution: K_c3 must be a positive integer; got {K_c3!r}")
    T_max = float(T_max)
    T_win = T_max if window_T is None else float(window_T)
    if not (math.isfinite(T_max) and math.isfinite(T_win) and T_max > 0 and T_win > 0):
        raise ValueError("surface_pool_resolution: T_max and window_T must be positive finite times")
    n_win = int(round(T_max / T_win))
    if n_win < 1 or abs(n_win * T_win - T_max) > 1e-9 * T_max:
        raise ValueError(f"the walk of {T_max} s is not a whole number of windows of {T_win} s")
    h = block_length(T_win, max(K, K_c3 - 1)) if block_h is None else float(block_h)
    if not math.isfinite(h) or h <= 0:
        raise ValueError("surface_pool_resolution: block_h must be a positive finite time")
    n_bw = int(round(T_win / h))
    if n_bw < 1 or abs(n_bw * h - T_win) > 1e-9 * T_win:
        raise ValueError(f"block_h {h} s does not divide the window {T_win} s")
    return SurfaceWalkCost(int(n), T_max, T_win, n_win, int(K), int(K_c3), int(order),
                           h, n_bw * n_win, int(sub_steps), "path_basis" if block_h is None else "given_grid")


def plan_surface_walk(spec, n, T_max, *, pool=None, K, block_h, sub_steps, window_T, K_c3, order, envelope=None):
    """Resolve the selected cylinder instances and price their walk for a duration in seconds.

    The selected pool and its host wall must support exact arc and axial diffusion without exchange,
    wall relaxation, binding or an in-walk susceptibility model.
    """
    from dmipy_replay.spec.substrate import SpecError, SubstrateSpec
    from ..spec.surface_pool import surface_instances_of

    declared = spec.to_dict() if isinstance(spec, SubstrateSpec) else spec
    sp = surface_instances_of(declared, pool, order=1 if order == 0 else order)
    wall = next(w for w in declared["walls"] if w["name"] == sp.wall)
    selected = next(p for p in declared["pools"] if p["id"] == sp.pool_id)
    if wall["surface"].get("length") is not None:
        raise SpecError(f"surface_pool_kind: wall {sp.wall!r} has end caps, and the surface walk follows an infinite cylinder.")
    if any((wall.get("permeability") or {}).values()):
        raise SpecError(f"surface_pool_permeability: wall {sp.wall!r} is permeable, and the surface walk "
                        "stays on its cylinder.")
    if any((wall.get("surface_relaxivity") or {}).values()):
        raise SpecError(f"surface_pool_relaxivity: wall {sp.wall!r} has surface relaxivity, and the surface walk "
                        "records diffusion without wall relaxation.")
    if any((wall.get("mt_reactivity") or {}).values()):
        raise SpecError(f"surface_pool_mt: wall {sp.wall!r} has magnetisation transfer, and the surface walk "
                        "follows diffusion without binding.")
    if selected.get("susceptibility") is not None:
        raise SpecError(f"surface_pool_field: pool {sp.pool!r} declares susceptibility, and the surface walk can "
                        "record an angular basis for field coefficients supplied at replay.")

    notes = []
    domain = declared["domain"]
    axial = sp.axis.index(1.0)
    if domain["boundary"][axial] == "periodic":
        notes.append(f"Axial periodic boundary {axial} leaves the walk unchanged because axial positions are unwrapped.")
    transverse = [i for i, bc in enumerate(domain["boundary"]) if bc == "periodic" and i != axial]
    if transverse:
        notes.append(f"Transverse periodic boundaries {transverse} permit cylinders across box faces, and positions stay unwrapped on the selected instance.")
    other_walls = [w["name"] for w in declared["walls"] if w["name"] != sp.wall]
    if other_walls:
        notes.append(f"The surface walk stays on wall {sp.wall!r} and does not interact with other walls {other_walls}.")
    other_sources = [p["name"] for p in declared["pools"] if p["id"] != sp.pool_id and p.get("susceptibility") is not None]
    if other_sources:
        notes.append(f"Susceptibility on other pools {other_sources} is outside this walk, which reads its angular basis only when requested.")
    if domain.get("surface_relaxivity"):
        notes.append("Domain surface relaxivity is unused because the cylinder walk accumulates no box-face local time.")
    if envelope is not None and envelope.rho2_max:
        notes.append("The envelope's surface relaxivity bound has no walk contribution because there are no wall hits.")
    cost = surface_walk_cost(n, T_max, K=K, block_h=block_h, sub_steps=sub_steps,
                             window_T=window_T, K_c3=K_c3, order=order)
    return sp._replace(order=order), cost._replace(notes=tuple(notes))


def walk_surface_pool(spec, n, T_max, *, pool=None, K=None, block_h=None, sub_steps=8, n_read=1, K_c3=None,
                      window_T=None, seed=0, first_walker=0, raw_subset=0, accumulation="float32",
                      order=DEFAULT_BASIS_ORDER, envelope=None, walkers_per_instance=None, require_gpu=False):
    """Walk the surface pool ``pool`` of ``spec`` (a SubstrateSpec or its dict,
    :func:`~dmipy_sim.spec.surface_pool.surface_instances_of`: one instance, or every instance of its wall) with ``n``
    walkers for ``T_max`` seconds and return a :class:`~dmipy_sim.coefficient_walk.CoefficientWalk`.

    ``K`` bands per window of ``window_T`` (the whole walk by default), accumulated in blocks of ``block_h`` (the band's
    own, :func:`~dmipy_sim.engine.accumulate.block_length`, by default) of ``sub_steps`` exact steps each; the path basis
    read every ``n_read`` steps and accumulated onto ``K_c3`` cosine modes (``K + 1`` by default). ``raw_subset`` keeps
    the first walkers' block ends: lab positions (``raw_positions``), the basis reads (``raw_field``, at every read
    instant) and the unwrapped arc length and axial coordinate (``stepping["raw_arc"]``, ``stepping["raw_axial"]``);
    ``stepping["instance"]`` (int32, every walker) is each walker's instance.
    ``order`` is the number of angular orders stored; 0 walks the positions alone (no basis, no field channel).
    ``walkers_per_instance`` (one count per instance, in the instance order; the walk's walkers ``0 .. sum - 1`` run
    through them in turn, ``n`` and ``first_walker`` taking a range of them as for any shard) replaces the
    seeding by area: the walk then carries ``weights`` ``N R_i / (n_i sum R)`` (mean 1 over the whole list), so the
    mean of the walk is the area mean whatever the counts. ``accumulation`` is the accumulators' dtype (float32, or float64 the reference).

    The walk records the plan's boundary and physics notes in ``work["surface_notes"]``. Its
    ``spec`` is the substrate it was walked from and ``diffusivity`` the pool's ``D``.
    ``require_gpu=True`` requires a GPU and ``None`` warns for large CPU walks."""
    from dmipy_replay.replay.compression import cosine_band_scale
    from ..coefficient_walk import CoefficientWalk, ensemble_block_stats
    from ..spec.surface_pool import basis_channels
    sp, cost = plan_surface_walk(spec, n, T_max, pool=pool, K=K, block_h=block_h, sub_steps=sub_steps,
                                 window_T=window_T, K_c3=K_c3, order=order, envelope=envelope)
    if require_gpu is not False:
        from .gpu import check_gpu
        check_gpu(n, require_gpu, what="surface pool walk")
    channels = basis_channels(sp.order) if order else ()
    counts = None if walkers_per_instance is None else np.asarray(walkers_per_instance)
    weights: np.ndarray | None = None
    if counts is not None:
        if (counts.shape != (sp.n,) or counts.dtype.kind not in "iu" or (counts < 1).any()
                or int(first_walker) + int(n) > counts.sum()):
            raise ValueError(f"surface_pool_counts: walkers_per_instance is {sp.n} positive integers whose sum covers "
                             f"walkers {first_walker} .. {int(first_walker) + int(n) - 1}; got {walkers_per_instance!r}")
        weights = np.repeat(_instance_weights(counts, sp.radii), counts)[int(first_walker):int(first_walker) + int(n)]
    T_max, T_win, n_win = cost.T_max, cost.T_window, cost.n_windows
    K, K_c3, m = cost.K, cost.K_c3, int(BLOCK_ORDER)
    h, n_bw, dt = cost.block_s, cost.n_blocks // n_win, cost.dt_sim
    sub_steps, n_read = cost.sub_steps, int(n_read)
    _acc = accumulation_dtype(accumulation)
    n_ch = len(channels)
    order = int(sp.order)
    n_raw = int(min(max(int(raw_subset), 0), int(n)))
    sigma = _step_sigma(sp.D, dt)
    e1, e2, ax = (jnp.asarray(v, jnp.float32) for v in (sp.e1, sp.e2, sp.axis))
    scale = jnp.asarray(cosine_band_scale(K, T_win), _acc)
    base = jax.random.PRNGKey(int(seed))
    sig = jnp.float32(sigma)

    def walker(raw):
        def one(s0, z0, idx, R, cen):                               # R, cen: the walker's instance, an argument
            wkey = jax.random.fold_in(base, idx)

            def inner(c, step):
                xi = jax.random.normal(jax.random.fold_in(wkey, step.astype(jnp.uint32) + jnp.uint32(1)), (2,), jnp.float32)
                return _surface_step(c, xi, sig, R), None

            kind = Kind(inner=inner, pos_of=lambda c: _lab(c[0], c[1], c[2], R, cen, e1, e2, ax), read_pos_of=lambda c: c[0])
            read = lambda s: _basis(s, R, order)
            phys0 = (s0, z0, R)
            carry0 = (phys0, read(s0) if order else None, None, None)

            def interval(c, b):
                c, mom = moment_scan(kind, c, sub_steps, m, dtype=_acc, read=read if order else None, n_ch=n_ch, n_read=n_read,
                                     dt_f=n_read * dt, step0=b * sub_steps, keep_reads=raw)
                phys = c[0]
                ys = (kind.pos_of(phys), phys[0], phys[1], mom[8] if raw else None)
                return c, ys, mom

            def window(c, w):
                r_start = kind.pos_of(c[0])
                c, ap, _ab, af, e, _n, (qp, _qb, qf, qd, _ec), _asg = ring_scan(
                    interval, c, n_bw, K, m, has_blt=False, dtype=_acc, K_c3=K_c3, n_ch=n_ch,
                    emit=(lambda ys: ys) if raw else None, offset=w * n_bw)
                C, resid = coefficient_form(r_start, kind.pos_of(c[0]), ap, scale)
                return c, (C, resid, field_mode_form(af, T_win) if order else None, qp, qf, qd, e)

            c, (C, resid, fc, qp, qf, qd, e) = jax.lax.scan(window, carry0, jnp.arange(n_win, dtype=jnp.int32))
            out = dict(C=C, resid=resid, fc=fc, qp=qp, qf=qf, qd=qd)
            if raw:
                flat = lambda a: a.reshape((n_win * n_bw,) + a.shape[2:])
                out["pos"] = jnp.concatenate([kind.pos_of(phys0)[None], flat(e[0])], axis=0)
                out["arc"] = jnp.concatenate([s0[None], flat(e[1])])
                out["axial"] = jnp.concatenate([z0[None], flat(e[2])])
                if order:
                    out["reads"] = jnp.concatenate([read(s0)[None], flat(e[3]).reshape((-1, n_ch))], axis=0)
            return out
        return jax.jit(jax.vmap(one), compiler_options=walk_compiler_options())

    s0_all, z0_all, idx_all, which_all = surface_starts(sp, n, seed, first_walker, counts)
    # the instance lookup, once per walker on the host: the program holds no instance table (no constant of n_i rows)
    R_all = jnp.asarray(np.asarray(sp.radii, np.float32)[which_all])
    cen_all = jnp.asarray(np.asarray(sp.centers, np.float32)[which_all])
    parts = []
    fns = {}
    for a in range(0, int(n), BATCH):
        b = min(a + BATCH, int(n))
        raw = a < n_raw
        if raw not in fns:
            fns[raw] = walker(raw)
        t0 = time.perf_counter()
        batch = tuple(values[a:b] for values in (s0_all, z0_all, idx_all, R_all, cen_all))
        padding = (a - b) % WALKER_LANES
        if padding:
            batch = tuple(jnp.concatenate([x, jnp.repeat(x[-1:], padding, axis=0)]) for x in batch)
        got = {k: np.asarray(v[:b - a]) for k, v in fns[raw](*batch).items() if v is not None}
        _log.info("surface walk batch of %d walkers: %.3f s", b - a, time.perf_counter() - t0)
        if raw:
            for k in ("pos", "arc", "axial", "reads"):
                if k in got:
                    got[k] = got[k][: max(0, n_raw - a)]
        parts.append(got)
    cat = lambda k: np.concatenate([p[k] for p in parts], axis=0)
    C, resid, qp = (cat(k) for k in ("C", "resid", "qp"))
    fc, qf, qd = (cat(k) if order else None for k in ("fc", "qf", "qd"))
    def rawcat(k):
        return np.concatenate([p[k] for p in parts if k in p], axis=0) if n_raw and k in parts[0] else None
    k0 = float(np.abs(resid).max()) if resid.size else 0.0
    block = dict(h=float(h), m=m, n_blocks=int(n_bw * n_win), rule=("band" if block_h is None else "given"),
                 precision=np.dtype(_acc).name, projection_precision=np.dtype(_acc).name,
                 **ensemble_block_stats(C, qp, None, k0, sp.D, T_max))
    if order:
        block["field_read"] = dict(interval_s=float(n_read * dt), reads_per_block=int(math.ceil(sub_steps / n_read)),
                                   rule="given", qv_increments_mean=[float(x) for x in np.asarray(qd).sum(axis=1).mean(axis=0)])
    work = dict(pool_rule="surface", surface_pool=sp.to_dict(), volume_fraction=0.0, surface_notes=list(cost.notes),
                step_rule=dict(kind="exact_gaussian_arc_axial", dt_s=float(dt), sigma_m=float(sigma)),
                walker_steps=cost.walker_steps, n_hits=cost.wall_hits,
                basis=dict(channels=list(channels), order=order, about="instance_centre", phi="s / r")
                if order else None, walkers_per_instance=None if counts is None else [int(x) for x in counts],
                rng=dict(kind="jax_threefry_fold_in", seed=int(seed), first_walker=int(first_walker),
                         start="fold_in(fold_in(key(seed), walker), 0)", step="fold_in(fold_in(key(seed), walker), step + 1)"))
    stepping = dict(kind="surface", instance=np.asarray(which_all, np.int32))
    if n_raw:
        stepping.update(raw_arc=rawcat("arc"), raw_axial=rawcat("axial"))
    return CoefficientWalk(
        position_coeffs=C, T=T_max, K=K, m=m, block=block, n_windows=n_win, dt_sim=float(dt), sub_steps=sub_steps,
        field_basis=dict(kind="surface_pool_basis", channels=list(channels), order=order, pool=sp.to_dict())
        if order else None, field_coeffs=fc, K_c3=K_c3 if order else None,
        field_read_interval=float(n_read * dt) if order else None, qv_field=qf, qv_field_increments=qd, weights=weights,
        raw_positions=rawcat("pos"), raw_field=rawcat("reads"), qv_positions=qp, seed=int(seed),
        first_walker=int(first_walker), envelope=envelope, diffusivity=float(sp.D), spec=spec, work=work, stepping=stepping)
