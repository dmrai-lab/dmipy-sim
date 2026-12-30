"""Geometry base class and the trivially-bounded geometries.

Holds the ABC every geometry implements, the two geometries with no curved wall
(free diffusion, a 1-D box), and the frame helpers shared across the package.
"""
from __future__ import annotations
import threading
from abc import ABC, abstractmethod
from typing import NamedTuple, Optional

from ._boundary import BounceLoop, WallHit, no_hit, path_piece_moment
from .packing import ExteriorNeck
from .._random import seed_key
from .._threefry import available as _threefry_available, fold_in as _fold_in, permutation as _permutation, randint_int32 as _randint_int32
from ..compartments import Compartments, POOL_NAMES
from dmipy_sim._lazy_jax import jax, jnp
import numpy as np


class LengthScales(NamedTuple):
    """The length scales the engine sizes a walk against, declared once per geometry.

    Attributes
    ----------
    min_feature : float or None
        The smallest confining scale a step must not skip: a pore radius, a slab width, the
        smallest object in a packing. The step law's envelope (a sphere of this radius for an
        undeclared ``pore_rate``, half of it for the longest step), the R/25 (membrane crossing)
        and R/8 (surface local time) sub-step rules divide this. ``None`` for an unbounded walk.
    pore_rate : float or None
        The eigenvalue per unit D (1/m^2) of the slowest mode the walk's step error is measured
        against (:mod:`dmipy_sim.math.step_law`): ``(2.0816 / R)^2`` for a sphere, ``(1.8412 / R)^2``
        for a cylinder, ``(pi / L)^2`` for a slab. ``None`` takes a sphere of ``min_feature``, the tightest of them;
        0 declares no confining mode on the feature (a label volume's voxel is a resolution), so the step law
        has no pore term and a build's pilot measures the step's error.
    wall_coefficient : float or None
        The first-order coefficient of the specular reflection on this surface, in units of
        ``lambda_1 dt / 5``, measured with the stepped matrix method: 0 for a flat wall, 0.5 for a
        cylinder, 0.85 for a sphere. ``None`` takes the envelope ``WALL_COEFFICIENT_ENVELOPE``.
    surface_pore : float or None
        The pore the relaxing walkers occupy, for the surface-relaxivity sub-step rule, where
        it differs from ``min_feature`` (a packed substrate's extra-axonal pore, ~1/(S_ext/V)).
        ``None`` means "same as ``min_feature``".
    lookup_cell : float or None
        The collision-lookup cell of a spatially indexed geometry (triangle mesh, segment grid).
        A sub-step longer than this outruns the candidate gather and misses walls, so it bounds
        the step independently of any pore size. ``None`` when there is no spatial index.
    is_mesh_feature : bool
        True when ``min_feature`` is a meshing parameter (a ``feature_radius``) rather than a
        physical pore, so the pore-based rules do not apply to it (see
        :func:`~dmipy_sim.engine.physics.tolerance_sub_steps`).
    min_gap : float or None
        The narrowest clearance between two objects of a packing, periodic images included.
        Declared for the packed geometries; not yet consumed by the sub-step rules.
    """
    min_feature: Optional[float] = None
    surface_pore: Optional[float] = None
    lookup_cell: Optional[float] = None
    is_mesh_feature: bool = False
    min_gap: Optional[float] = None
    pore_rate: Optional[float] = None
    wall_coefficient: Optional[float] = None


class PermeabilitySchedule:
    """A membrane permeability that is piecewise constant over the walk's time: ``values[0]`` from the start of the
    walk to ``breakpoints[0]``, ``values[j]`` from ``breakpoints[j - 1]`` to ``breakpoints[j]``, the last value from the
    last breakpoint to the end. Each value is one permeability (m/s) for every object of the geometry, or one per
    object (the objects' order: a packed cell's ``radii``, a slab's ``membranes``).

    A step of the walk takes the permeability at its MIDPOINT (:func:`~dmipy_sim.engine.physics.membrane_kappa`): a
    breakpoint on a step boundary is taken exactly, half a step from every time the walk reads, and one inside a step
    takes effect at the step boundary nearest to it. The walk records the stated schedule and where each breakpoint
    took effect (``CoefficientWalk.work["permeability"]``).

    Parameters
    ----------
    breakpoints : sequence of float
        The times (s from the start of the walk) at which the permeability takes its next value: positive, finite,
        strictly increasing; empty for a permeability constant in time.
    values : sequence
        ``len(breakpoints) + 1`` entries, each a non-negative number or a sequence of one per object.
    """

    def __init__(self, breakpoints, values):
        b = np.asarray(breakpoints, dtype=np.float64)
        if b.ndim != 1 or not np.all(np.isfinite(b)) or np.any(b <= 0.0) or np.any(np.diff(b) <= 0.0):
            raise ValueError(f"PermeabilitySchedule.breakpoints are positive, finite, strictly increasing times in "
                             f"seconds; got {breakpoints!r}")
        if isinstance(values, (str, bytes)) or not hasattr(values, "__len__") or len(values) != b.size + 1:
            raise ValueError(f"PermeabilitySchedule.values holds one entry per interval of time, "
                             f"len(breakpoints) + 1 = {b.size + 1}; got {values!r}")
        vals = []
        for j, v in enumerate(values):
            a = np.asarray(v, dtype=np.float64)
            if a.ndim > 1 or a.size == 0 or not np.all(np.isfinite(a)) or np.any(a < 0.0):
                raise ValueError(f"PermeabilitySchedule.values[{j}] is a non-negative permeability (m/s) or one per "
                                 f"object; got {v!r}")
            vals.append(float(a) if a.ndim == 0 else a.copy())
        shapes = {np.shape(v) for v in vals if np.ndim(v) == 1}
        if len(shapes) > 1:
            raise ValueError(f"PermeabilitySchedule.values give per-object arrays of different lengths: {sorted(shapes)}")
        self.breakpoints = tuple(float(x) for x in b)
        self.values = tuple(vals)

    def table(self, n_objects, owner):
        """The :class:`PermeabilityTable` of this schedule on ``n_objects`` objects of ``owner``: one column when every
        value is one number, else one per object (a number repeated)."""
        per_object = any(np.ndim(v) == 1 for v in self.values)
        n = int(n_objects) if per_object else 1
        rows = []
        for j, v in enumerate(self.values):
            a = np.asarray(v, dtype=np.float64)
            if a.ndim == 1 and a.shape != (int(n_objects),):
                raise ValueError(f"{owner} has {int(n_objects)} objects; PermeabilitySchedule.values[{j}] gives "
                                 f"{a.shape[0]} permeabilities")
            rows.append(np.broadcast_to(a, (n,)))
        return PermeabilityTable(np.asarray(self.breakpoints, np.float64), np.stack(rows))

    def __eq__(self, other):
        return (isinstance(other, PermeabilitySchedule) and self.breakpoints == other.breakpoints
                and len(self.values) == len(other.values)
                and all(np.array_equal(np.asarray(a), np.asarray(b)) and np.ndim(a) == np.ndim(b)
                        for a, b in zip(self.values, other.values)))

    def __repr__(self):
        vals = [v if np.ndim(v) == 0 else np.asarray(v).tolist() for v in self.values]
        return f"PermeabilitySchedule(breakpoints={list(self.breakpoints)}, values={vals})"


class PermeabilityTable(NamedTuple):
    """A geometry's membrane permeability per object and over the walk's time, as the walk reads it."""
    breakpoints: np.ndarray   #: (n_intervals - 1,) s, the times at which the next row holds
    values: np.ndarray        #: (n_intervals, n) m/s; n = 1 (every object) or the geometry's object count


def permeability_of(value, n_objects=1, owner="this geometry"):
    """``(kappa_max, table)``: a geometry's membrane permeability as it stores it.

    ``kappa_max`` is the largest permeability over the objects and over the walk's time -- the worst case that sizes
    the walk (the step law's membrane term, the event capacity) -- or ``None`` when no wall is ever permeable (the
    reflect path, the impermeable step rule, the compartment guard). ``table`` is ``None`` for one permeability of every
    object at every time, else the :class:`PermeabilityTable` the walk reads per object and per step.

    ``value`` is ``None``, one number, a sequence of one number per object (a geometry with ``n_objects > 1``), or a
    :class:`PermeabilitySchedule`. A negative permeability is refused, and so is a per-object sequence of the wrong
    length."""
    if value is None:
        return None, None
    if isinstance(value, PermeabilitySchedule):
        table = value.table(n_objects, owner)
    elif np.ndim(value) == 0:
        k = float(value)
        if not np.isfinite(k) or k < 0.0:
            raise ValueError(f"a permeability is a rate of crossing, finite and non-negative; got {k}")
        return (k if k > 0.0 else None), None
    else:
        a = np.asarray(value, dtype=np.float64)
        if int(n_objects) == 1:
            raise ValueError(f"{owner} has one wall: its permeability is one number (m/s) or a PermeabilitySchedule "
                             f"of numbers, not a sequence {value!r}")
        if a.shape != (int(n_objects),) or not np.all(np.isfinite(a)) or np.any(a < 0.0):
            raise ValueError(f"{owner} has {int(n_objects)} objects: a permeability per object is {int(n_objects)} "
                             f"finite non-negative numbers (m/s); got shape {a.shape}")
        table = PermeabilityTable(np.zeros(0, np.float64), a[None].copy())
    k_max = float(np.max(table.values))
    if k_max <= 0.0:
        return None, None
    return k_max, table


PLACEMENT_BLOCK = 4096
"""Walkers per placement block. Walker ``i`` of a seed starts at a row of block ``i // PLACEMENT_BLOCK``, which is the
geometry's own seeding of this many walkers from the block's key. A walker's start is therefore a function of the
seed and its index alone, whatever range of walkers a walk covers. The constant fixes the bytes of every walk: a
change of it is a change of every walk."""


def seed_rows(n):
    """The rows a seeding pads a batch of ``n`` points to before it runs a JAX correction over them (the side pins of
    :func:`~dmipy_sim.geometry.myelin._pin_seeds` and :func:`~dmipy_sim.geometry.packed._seed_keep_side`): ``n``
    rounded up to a power of two, and never fewer than :data:`PLACEMENT_BLOCK`. A placement's batches are therefore
    all one shape.

    Why: the corrections run eagerly, one primitive at a time, and JAX compiles each primitive once per shape. A
    seeding's batch sizes are drawn (the pools' counts are one multinomial draw), so unpadded every call met new shapes
    and compiled every primitive again: 11 of 12 profile samples of a mixed-cylinder placement were in the compiler,
    about 22 s a placement of 10,240 walkers. Why not a ``jax.jit`` of the correction: XLA fuses a jitted
    function and, on the CPU, contracts ``a * b + c`` into one fused multiply-add, so its float32 results are not the
    eager primitives' (measured on an AMD Ryzen 7 PRO 8700GE: 23 % of ``a * b + c`` and of the minimum image
    ``q - L round(q / L)`` differ), while the eager primitives round every operation, as NumPy does. A walker's start
    is a fixed byte of every walk, so the arithmetic stays the eager one; padding changes no row (every operation is
    per row) and the padded rows are dropped."""
    n = int(n)
    return max(PLACEMENT_BLOCK, 1 << max(0, n - 1).bit_length())


def pad_rows(a, rows, fill):
    """``a`` (its first axis ``n <= rows``) followed by ``rows - n`` rows of ``fill``, in ``a``'s dtype."""
    a = np.asarray(a)
    pad = np.full((int(rows) - len(a),) + a.shape[1:], fill, dtype=a.dtype)
    return np.concatenate([a, pad], axis=0)


def _is_host_key(key) -> bool:
    """A raw NumPy ``uint32`` key whose JAX derivation :mod:`dmipy_sim._threefry` reproduces: placed and drawn from
    without importing JAX (the walk a native backend takes). Any other key is JAX's."""
    return isinstance(key, np.ndarray) and key.dtype == np.uint32 and key.shape == (2,) and _threefry_available()


def placement_seed(key) -> int:
    """The NumPy seed of a placement drawn from the JAX key ``key``: an ``int32`` draw
    ``jax.random.randint(key, (), 0, 2**30, dtype=jnp.int32)``, returned as a Python ``int``.

    The draw is typed ``int32``, so it is the same number with JAX's 64-bit mode off and on. A walker's start is a
    function of the placement's seed, its index and the geometry alone, whatever the process's 64-bit mode.
    """
    if _is_host_key(key):
        return _randint_int32(key, 0, 2**30)
    return int(jax.random.randint(key, (), 0, 2**30, dtype=jnp.int32))


def _refuse_contradicting_starts(geometry, pts):
    """Refuse host-side starts ``pts`` (n, 3) float32 that contradict the pool ``geometry`` declares.

    The one rule, for every geometry that declares a pool (:meth:`Geometry.seeded_pool_ids`): a start whose
    pool -- read by the geometry's own inside test (:meth:`Geometry.start_pool_ids`) -- is not among the
    declared ids is refused by name, unless the geometry's walk treats it as ON its wall
    (:meth:`Geometry.starts_on_wall`), within the tolerance the walk itself uses. A geometry that declares
    no pool (``None``) checks nothing. The wall mask is computed only for the contradicting starts, so a
    walk whose starts all agree pays one inside test per start and nothing more.
    """
    ids = geometry.seeded_pool_ids()
    if ids is None or len(pts) == 0:
        return
    pools = np.asarray(geometry.start_pool_ids(pts)).ravel()
    bad = ~np.isin(pools, np.asarray(list(ids)))
    if not bad.any():
        return
    cand = np.flatnonzero(bad)
    on_wall = np.asarray(geometry.starts_on_wall(pts[cand]), bool).ravel()
    bad[cand[on_wall]] = False
    if not bad.any():
        return
    i = int(np.flatnonzero(bad)[0])
    names = ", ".join(repr(POOL_NAMES[k]) for k in ids)
    raise ValueError(
        f"r0: {int(bad.sum())} of {len(pts)} starting positions contradict the pool {names} that "
        f"{type(geometry).__name__} declares -- they lie in "
        f"{POOL_NAMES[int(pools[i])]!r} water; first at index {i}: "
        f"({pts[i, 0]:.6g}, {pts[i, 1]:.6g}, {pts[i, 2]:.6g}) m. r0 is read in the geometry's own frame, "
        f"not the lab frame (``orientation=``/``R=`` rotate the acquisition into that frame, not the "
        f"starts). Pass starts in the geometry's own frame and in the declared pool's water, or build the "
        f"geometry for the pool you walk.")


def initial_positions(geometry, n_walkers, key, r0=None, *, first_walker=0):
    """Seed positions for a walk: ``r0`` when the caller supplied one, else the geometry's own placement of the
    walkers ``first_walker .. first_walker + n_walkers - 1`` (:func:`placement`).

    The pool a geometry seeds is its own declaration (``Mesh(pool="extra")``,
    ``CurvedMyelinatedCylinder(pool="myelin")``), so a driver that seeds itself walks the pool the
    geometry was built for. A fibre bundle's extra-axonal water is the OUTER surface with
    ``pool="extra"``; seeding it inside by default re-simulated the intra pool under the name
    "extra", at 0.54x the extra pool's analytic ``(S/V)*D``.

    ``r0`` is read in the GEOMETRY'S OWN FRAME, not the lab frame: ``orientation=``/``R=`` rotate the
    acquisition into the geometry's frame, never the starts. Starts that contradict the pool the geometry
    declares are refused by name before the walk (:func:`_refuse_contradicting_starts`) -- with their
    number, the first one's index and position, and the frame they are read in -- because on a confining
    wall a start in the wrong water never samples the declared pool and the signal is silently that of the
    wrong water. A start on the wall within the tolerance the walk itself uses is not a contradiction.

    Every walk driver routes its seeding through here, so that "which pool did this run walk?" has one answer and
    one validation. A geometry whose seeding labels its walkers (``_init_compartments``) holds the labels of the
    walkers placed here once this returns.
    """
    if r0 is None:
        out, labels = placement(geometry, n_walkers, key, first_walker)
        if labels is not None:
            geometry._init_compartments = labels
        return out
    out = np.asarray(r0, np.float32) if _is_host_key(key) else jnp.asarray(r0, dtype=jnp.float32)
    if out.shape != (n_walkers, 3):
        raise ValueError(f"r0 must have shape ({n_walkers}, 3), got {tuple(out.shape)}")
    _refuse_contradicting_starts(geometry, np.asarray(r0, np.float32))
    return out


PLACEMENT_CACHE_SIZE = 4
"""Placements a geometry keeps: the walk in flight and the one placed ahead, with room for both their successors."""


class _PendingPlacement:
    """A placement being computed: the requests for its key wait on ``done`` and read ``result`` or ``error``."""

    __slots__ = ("done", "result", "error")

    def __init__(self):
        self.done = threading.Event()
        self.result = None
        self.error = None


def placement(geometry, n_walkers, key, first_walker=0):
    """``(r0, labels)``: the starts of the walkers ``first_walker .. first_walker + n_walkers - 1`` of the placement
    key ``key``, and their seeding labels (``None`` for a geometry whose seeding leaves none).

    Block ``b`` (:data:`PLACEMENT_BLOCK` walkers) is ``geometry.init_positions(PLACEMENT_BLOCK, fold_in(key, b))``, its
    rows taken in the order of a permutation drawn from the same block key: any range of walkers is then a uniform
    sample of its blocks' seedings, a stratified seeding's proportions included, and a block walked whole holds the
    geometry's seeding of it exactly. The result is cached on the geometry by ``(key, first_walker, n_walkers)``, so a
    producer that places the next walk's walkers in a thread while the device walks (:func:`dmipy_sim.spec.walk`'s
    ``context``) hands the walk the very arrays it would place itself.

    Concurrency: the cache's lock guards the dictionary alone, so a request whose placement is cached never waits for
    another key's computation. A missing key is registered as in flight and computed outside that lock; a request for
    the same key meanwhile waits for that one computation and gets its arrays (or its exception; a failed key is not
    cached, so the next request computes it again). The computations themselves are serialised on a second lock: a
    seeding reports its labels through the geometry's ``_init_compartments`` attribute and may build tables of its own
    on first use, so two seedings never run at once on one geometry. At most :data:`PLACEMENT_CACHE_SIZE` finished
    placements are kept, oldest evicted first; an in-flight one is never evicted."""
    n, first = int(n_walkers), int(first_walker)
    if n < 0 or first < 0:
        raise ValueError(f"a walk places n_walkers >= 0 walkers from first_walker >= 0; got {n} from {first}")
    host = _is_host_key(key)
    tag = (tuple(np.asarray(key if host or not jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else jax.random.key_data(key),
                            np.uint32).ravel().tolist()), first, n)
    lock = geometry.__dict__.setdefault("_placement_lock", threading.Lock())
    with lock:
        cache = geometry.__dict__.setdefault("_placement_cache", {})
        entry = cache.get(tag)
        if entry is not None and not isinstance(entry, _PendingPlacement):
            return entry                                                 # cached: never waits
        owner = entry is None
        if owner:
            entry = cache[tag] = _PendingPlacement()
    if not owner:                                                        # the same key, being computed: wait for it
        entry.done.wait()
        if entry.error is not None:
            raise entry.error
        return entry.result
    try:
        with geometry.__dict__.setdefault("_placement_compute_lock", threading.Lock()):
            got = _place(geometry, n, key, first, host=host)
    except BaseException as error:
        entry.error = error
        with lock:
            if cache.get(tag) is entry:
                del cache[tag]
        entry.done.set()
        raise
    entry.result = got
    with lock:
        cache[tag] = got
        finished = [t for t, v in cache.items() if not isinstance(v, _PendingPlacement)]
        for t in finished[:max(0, len(finished) - PLACEMENT_CACHE_SIZE)]:
            del cache[t]
    entry.done.set()
    return got


def _place(geometry, n, key, first, *, host=False):
    """The placement :func:`placement` caches, computed; the caller holds the geometry's placement compute lock.
    ``host``: ``key`` is a raw NumPy key and the keys, the permutation and the arrays returned are NumPy's."""
    if n == 0:
        return (np.zeros((0, 3), np.float32) if host else jnp.zeros((0, 3), jnp.float32)), None
    P = PLACEMENT_BLOCK
    b0, b1 = first // P, (first + n - 1) // P
    rows, labels = [], []
    for b in range(b0, b1 + 1):
        kb = _fold_in(key, b) if host else jax.random.fold_in(key, b)
        geometry.__dict__.pop("_init_compartments", None)        # the labels of THIS block's seeding, if any
        pos = np.asarray(geometry.init_positions(P, kb), np.float32)
        if pos.shape != (P, 3):
            raise ValueError(f"{type(geometry).__name__}.init_positions returned {pos.shape} for {P} walkers")
        order = (_permutation(_fold_in(kb, 1), P) if host
                 else np.asarray(jax.random.permutation(jax.random.fold_in(kb, 1), P)))
        rows.append(pos[order])
        lab = geometry.__dict__.pop("_init_compartments", None)
        labels.append(None if lab is None else np.asarray(lab)[order])
    lo = first - b0 * P
    r0 = np.asarray(np.concatenate(rows)[lo:lo + n], np.float32) if host else jnp.asarray(np.concatenate(rows)[lo:lo + n], jnp.float32)
    if all(lab is None for lab in labels):
        return r0, None
    if any(lab is None for lab in labels):
        raise ValueError(f"{type(geometry).__name__}'s seeding labelled some placement blocks and not others")
    labelled = np.concatenate(labels)[lo:lo + n]
    return r0, (np.asarray(labelled, np.int32) if host else jnp.asarray(labelled, jnp.int32))


class Geometry(ABC):
    """A substrate the walk moves through: where a walker may be and what a wall does to it.

    Every property the engine reads is declared here with its default, so a geometry that lacks
    a capability inherits the default and a misspelt attribute raises rather than being read as
    absent. Subclasses implement :meth:`init_positions`, :meth:`reflect`, :attr:`length_scales`
    and, where they have compartments, :meth:`classify_position`.
    """

    # -- device arrays built on first read ------------------------------------------------------------------------
    def defer_device(self, name, host, *, scalar=False):
        """Declare the float32 device array (or scalar) ``name`` of the host value ``host``, built when first read.

        A geometry that only a native backend walks reads none of its device arrays, so JAX is never imported for
        it; a JAX walk reads them as before (same dtype, same values)."""
        self.__dict__.setdefault("_deferred_device", {})[name] = (host, scalar)
        self.__dict__.pop(name, None)

    def device_host(self, name):
        """The float32 numpy value of the device array ``name`` (built or deferred), without building it: bitwise what
        the device array holds, for a reader that wants the value and not the array."""
        deferred = self.__dict__.get("_deferred_device")
        if deferred is not None and name in deferred:
            return np.asarray(deferred[name][0], np.float32)
        return np.asarray(getattr(self, name))

    def materialize_device(self):
        """Build every deferred device array now (what a JAX program's cache key reads)."""
        for name in list(self.__dict__.get("_deferred_device", ())):
            getattr(self, name)

    def __getattr__(self, name):
        deferred = self.__dict__.get("_deferred_device")
        if deferred is not None and name in deferred:
            with self.__dict__.setdefault("_deferred_lock", threading.RLock()):     # two threads build it once
                if name in self.__dict__:
                    return self.__dict__[name]
                host, scalar = deferred[name]
                with jax.ensure_compile_time_eval():            # concrete even when first read inside a trace
                    value = jnp.float32(host) if scalar else jnp.array(host, dtype=jnp.float32)
                self.__dict__[name] = value
                del deferred[name]
                return value
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @abstractmethod
    def init_positions(self, n_walkers: int, key: jax.Array) -> jnp.ndarray:
        """Return initial walker positions of shape (n_walkers, 3), float32."""

    @property
    @abstractmethod
    def length_scales(self) -> LengthScales:
        """The scales the walk is sized against -- see :class:`LengthScales`."""

    # ---- capability flags (class attributes; a subclass overrides what it supports) ----

    #: Does this geometry have a membrane a walker can cross? Absence of a `permeate`
    #: method used to be the signal, which meant "cannot cross" and "not implemented yet"
    #: were indistinguishable and a silent `reflect` fallback was the failure mode.
    supports_permeability = False

    #: Is the law of this geometry's own placement (`init_positions`) the walk's stationary law -- uniform over every
    #: pool a walker can reach? A walk with a permeable wall records its start as at spatial equilibrium only then
    #: (`engine.physics.start_record`); a placement that leaves a reachable pool empty is a start out of it.
    placement_is_stationary = False

    #: Does `_wall` accept a carried `side` (the walker's own compartment)? Only the
    #: geometries where a position alone cannot decide sidedness need it -- see #86.
    carries_side = False
    #: an interior walker carries the index of its tube, in the engine's per-walker ``side`` slot (``side`` then is
    #: that index, fixed for the walk, not a sign a granted crossing flips)
    carries_tube = False

    #: Does this geometry have a wall a walker can meet? Its `_wall` then resolves every step and accrues the
    #: boundary local time the surface tier is built from. False for free diffusion, and for the myelinated
    #: substrates, which are stepped by their own three-compartment kernels. Used to be inferred from the presence
    #: of a `reflect_with_log_weight` method, which every geometry now has.
    has_walls = True

    #: The :class:`~dmipy_sim.geometry._boundary.BounceLoop` this geometry's wall interaction runs -- its
    #: budget and whether the trip count is fixed -- or ``None`` for a wall that resolves one event per step
    #: (a slab, a shell, the curved tubes' two bounces) or no wall at all.
    bounce_loop = None

    #: A per-walk override of the loop's derived budget (an int), or None for the derivation. Set by
    #: ``_walk_geometry(bounce_budget=)`` for the duration of that walk and restored after it; the walk's
    #: ``work["exhausted_steps"]`` is the certificate that the budget was enough (zero: the trajectories of any
    #: larger budget, by the loop's own rule), and a pack refuses a walk that exhausted it.
    bounce_budget = None

    #: Count the wall encounters of every step (`WallHit.n_hits`, summed by a walk into ``CoefficientWalk.work``).
    #: Off by default because it is a carried integer in the loop and costs (+5 % on an analytic wall, measured);
    #: the pilot walk that calibrates a substrate's cost per hit turns it on, a production walk pays nothing.
    count_walls = False

    #: Return the transmission trials of every step at a plain wall on `WallHit.trials`
    #: (:class:`~dmipy_sim.geometry._boundary.TrialLog`). Set for the duration of one walk by
    #: ``_walk_geometry(record_trials=)``, which records them (:mod:`dmipy_sim.trial_record`); off, the wall
    #: interaction is the same program as before.
    log_trials = False

    def trial_objects(self, diffusivity):
        """The objects whose plain walls a walk records the trials of (:mod:`dmipy_sim.trial_record`), in the order of
        ``TrialLog.obj``: ``(radii (n_objects,), D (n_objects,))``, each object's radius (m) and the larger
        diffusivity (m^2/s) of the two pools its wall separates, for a walk at the reference ``diffusivity``; or None
        when the geometry has no plain wall."""
        return None

    #: Stepped by the dedicated three-compartment kernel `physics.make_myelin_step_fn`
    #: (`MyelinatedCylinder`) rather than by `reflect`.
    _is_myelinated = False

    #: Stepped by `physics.make_packed_myelin_traj_step_fn` / `make_packed_myelin_step_fn`.
    _is_packed_myelinated = False
    #: The producer's walk of this geometry is the fused oracle's walk (position parity to the MC-noise floor,
    #: tests/test_replay_parity.py), so ``simulate`` serves a signal from a coefficient walk. Declared by the
    #: geometry, never inferred from its class name.
    replay_parity = False

    #: The sealed step can return its unwrapped end and time-averaged displacement.
    supports_path_step = False

    #: The exterior neck curve was measured for parallel cylinder cross-sections.
    supports_exterior_neck_curve = False

    @property
    def exterior_neck(self) -> ExteriorNeck | None:
        """Return the narrowest periodic neck and its gap in metres, when defined."""
        return None

    def exterior_path_bounce_budget(self, longest_step_m: float) -> int | None:
        """Return the loop budget for sealed exterior paths at the longest step, in metres."""
        return None

    def prepare_path_step(self, longest_step_m: float, budget: int | None) -> None:
        """Size the sealed path lookup for a longest displacement in metres and the resolved bounce budget."""

    @property
    def path_bounce_loop(self) -> BounceLoop | None:
        """Return the bounce loop used to integrate sealed steps, if any."""
        return self.bounce_loop

    def path_step(self, r, step, key, label):
        """Return the unwrapped end, mean displacement in metres, and bounce exhaustion for a sealed step."""
        raise NotImplementedError(f"{type(self).__name__} cannot report reflected path pieces")

    #: `classify_position` returns an OBJECT id (0 = extra, 1..N = the object the walker is
    #: in) rather than a pool id. `core._walk_geometry` collapses it to two pools.
    classify_returns_object_id = False

    #: `length_scales.min_feature` is a meshing parameter, not a pore (mirrors the field on
    #: `LengthScales`).
    radius_is_mesh_feature = False

    def trajectory_walk_gap(self):
        """``None`` if `engine.core._walk_geometry` can produce a persistent walk of this
        geometry, else the reason it refuses (naming what the walk would need).

        Every entry point that calls `_walk_geometry` -- directly, or through
        `dmipy_sim.walk` -- checks this before any device work, so a spec whose geometry has
        no persistent walk is refused by name instead of discovered by a probe walk. The default
        (``None``) covers every geometry stepped by `reflect`/`interact`; a geometry with no such
        single-surface walk overrides this.
        """
        return None

    def permeability_factor_gap(self):
        """``None`` if a walk of this geometry takes a permeability per walker
        (`engine.core._walk_geometry`'s ``permeability_factor``), else the reason it refuses.

        A walker's factor scales the permeability the geometry states for its plain walls: the walls of a
        `PackedCylinders` cell and the plain cylinders of a `PackedMyelinatedCylinders` cell take it; every other
        geometry walks each walker at its stated permeability and refuses the argument by name.
        """
        return (f"{type(self).__name__} walks every walker at its stated permeability: a permeability per walker "
                f"(permeability_factor) is taken by PackedCylinders and by the plain cylinders of "
                f"PackedMyelinatedCylinders")

    def permeability_factor_rule(self):
        """The rule by which a walker's permeability factor enters its trials on this geometry, as the walk states it
        (``work["permeability_factor"]["rule"]``); ``None`` for a geometry that does not take one."""
        return None

    def object_nodes_rule(self):
        """The rule by which a walker's node factor at an object enters that object's trials on this geometry, as the
        walk states it (``work["object_nodes"]["rule"]``); ``None`` for a geometry that does not take object nodes
        (the geometries of :meth:`permeability_factor_gap`)."""
        return None

    #: The node table (:class:`~dmipy_sim.engine.physics.ObjectNodeTable`) the wall kernel closes over, set for the
    #: duration of one walk by ``_walk_geometry(object_nodes=)``; None, the wall interaction is the same program as
    #: before. A walker's node key (``interact(..., node_key=)``) is read against it.
    object_node_table = None

    # ---- wall / bulk properties (instance attributes; None = not set) ----

    #: Membrane permeability kappa (m/s): the largest over the geometry's objects and the walk's time, or None for
    #: walls that never let a walker cross.
    permeability = None
    #: The permeability per object and over time (:class:`PermeabilityTable`), or None when it is the one number
    #: ``permeability`` for every object at every time.
    permeability_table = None
    #: Transverse surface relaxivity rho (m/s), or None.
    surface_relaxivity_t2 = None
    #: Per-geometry override of the surface-relaxivity sub-step target `pore / frac`;
    #: 0 or a negative value disables surface sub-stepping (see `physics.surface_sub_steps`).
    surface_substep_frac = None
    #: A family's declared ceiling on the step, ``sqrt(6 D dt_p) <= min_feature / fraction`` (the curved tubes'
    #: two-bounce wall, measured); None takes the step law's first-order regime, ``min_feature / 2``
    #: (see `physics.tolerance_sub_steps`).
    reflection_step_fraction = None
    #: Acquisition rotation (geometry frame -> lab, 3x3) applied to G by the engine, or None.
    _orient_R = None
    #: Per-compartment bulk properties resolved per step by `physics.make_step_fn`
    #: (a Mesh with `intra=`/`extra=` dicts); None -> the scalar path.
    _D_comp_jax = None
    _inv_T2_comp_jax = None
    _inv_T1_comp_jax = None
    _D_comp_max = None
    _T2_comp = None
    _T1_comp = None
    #: Per-pool tissue properties (`dmipy_sim.compartments.Compartments`, keyed extra/intra/myelin);
    #: empty when the geometry was given none. The ONE spelling of per-compartment D/T2/T1/rho.
    compartments = Compartments()

    @property
    def rectangular_periodic_cell(self) -> bool:
        """Whether this geometry has a periodic packed cell with unequal side lengths."""
        return False

    #: The spec this geometry was built from by `spec.geometry_from_spec`, or None for a constructed one. A spec
    #: can say more than a geometry knows (nominal chi, the calibration field, request / realisation /
    #: provenance), so the geometry hands back the spec it came from rather than a regenerated one.
    _spec_source = None

    @property
    def spec(self):
        """The :class:`~dmipy_replay.spec.substrate.SubstrateSpec` of this geometry: the one it was built from, else the
        situation it puts a walker in written out (domain and faces, pools, walls and their physics, seeding)."""
        if self._spec_source is not None:
            return self._spec_source
        from ..spec.build import spec_of
        return spec_of(self)

    # ---- compartment labelling ----
    #
    # One convention for every geometry, the one the .rpk format uses: id 0 is the
    # extra-cellular / free pool; enclosed pools take positive ids (1 = intra / the lumen,
    # 2 = myelin where there is a sheath). Packed geometries with `classify_returns_object_id`
    # return 1..N for the object a walker is in and 0 outside all of them.

    def classify_position(self, r) -> jnp.ndarray:
        """Compartment id (int32) of position ``r``: 0 for the free pool, positive for an
        enclosed pool. The default is a single free pool."""
        return jnp.int32(0)

    def classify_position_carry(self, r, comp_prev):
        """Compartment label given the previous one; by default re-derived from ``r``.

        A geometry whose classifier can be undecidable at some positions overrides this to keep
        ``comp_prev`` there.
        """
        return self.classify_position(r)

    def pool_of(self, compartment):
        """The POOL id of a compartment id this geometry's classifier returns, elementwise.

        A geometry whose classifier returns the OBJECT a walker is in (``classify_returns_object_id``) has
        ``1..N`` mean one pool -- the lumen -- so the map is ``id > 0 -> 1``; every other classifier already
        returns pool ids and the map is the identity. `PackedMyelinatedCylinders` overrides it, since its
        encoded id carries the sheath as well. A caller at the API boundary calls this and never branches on
        the flag itself.
        """
        c = jnp.asarray(compartment, jnp.int32)
        return jnp.where(c > 0, jnp.int32(1), jnp.int32(0)) if self.classify_returns_object_id else c

    def transport_pool_of(self, compartment):
        """Transport pool id of a compartment label, normally its spec pool ID."""
        return self.pool_of(compartment)

    def check_connected_field_starts(self, encoded):
        """Require starts in the connected water of a geometry supporting weighted outside fields."""
        raise ValueError("field_weights requires a geometry with connected outside-field water")

    def classify_positions_exact(self, pts, chunk=100_000):
        """Exact labels for a batch of host-side points; the default vmaps `classify_position` in chunks of
        ``chunk`` points (a classifier gathers per point, and a 512k-walker start classified at once was 2.8 GB
        of intermediates on a shared device)."""
        pts = np.asarray(pts, np.float32)
        f = jax.jit(jax.vmap(self.classify_position))
        if pts.shape[0] <= chunk:
            return f(jnp.asarray(pts))
        return jnp.concatenate([f(jnp.asarray(pts[i:i + chunk])) for i in range(0, pts.shape[0], chunk)])

    # ---- the declared pool, and the check explicit starts are held to --------------------------------------
    #
    # A geometry that seeds ONE pool says so at construction (Mesh(pool="intra"), PackedSpheres(pool="extra"),
    # CurvedMyelinatedCylinder(pool="myelin")). A driver given explicit starts (r0) holds them to that
    # declaration (:func:`initial_positions`): a start in the wrong water on a confining wall never samples
    # the declared pool, and the signal is silently that of the wrong water. Three declared capabilities
    # carry the rule; every geometry inherits the defaults and overrides what it can answer.

    #: The pool ids this geometry's own placement starts walkers in, whatever a substrate asks for, where it knows one way
    #: of starting only; ``None`` where it was built for the pools its substrate seeds.
    #: :func:`~dmipy_sim.spec.build.refuse_other_starts` holds a substrate's ``seeding.pools`` against it.
    only_start_pools: tuple[int, ...] | None = None

    def seeded_pool_ids(self):
        """The pool ids (0 extra, 1 intra, 2 myelin) this geometry's own placement seeds, as a tuple, or
        ``None`` when it declares no single pool to contradict: it seeds every pool a walker can reach, it
        has one pool only, or its own inside test does not exist for arbitrary points (an open surface,
        whose seeding refuses and whose explicit starts are the documented escape). A driver given ``r0``
        refuses the starts that contradict this declaration (:func:`initial_positions`); a start the walk
        treats as on the wall (:meth:`starts_on_wall`) is not a contradiction."""
        return None

    def _water_crosses(self):
        """Whether a wall of this geometry lets water through (a permeability above zero, in either direction, on any
        object, at any time). Then the pool a walker started in does not hold it: it may end in the other water, a walk
        continued from there is right, and a start in either pool is legitimate, so nothing is declared to contradict."""
        table = getattr(self, "permeability_table", None)
        kappa = getattr(self, "permeability", None)
        return table is not None or (kappa is not None and float(kappa) > 0.0)

    def start_pool_ids(self, pts):
        """The pool id of each host-side start ``pts`` (n, 3), by this geometry's own inside test: the exact
        start labelling (:meth:`classify_positions_exact`) mapped through :meth:`pool_of`, so an object id
        collapses to its pool. Overridden where the geometry keeps a host-side test of its own (a mesh's
        exact containment, a packed cell's seeding test)."""
        comp = np.asarray(self.classify_positions_exact(np.asarray(pts, np.float32)))
        return np.asarray(self.pool_of(jnp.asarray(comp, jnp.int32))).ravel().astype(np.int64)

    def starts_on_wall(self, pts):
        """Mask over host-side starts ``pts`` (n, 3): the starts this geometry's walk treats as ON its wall --
        within the tolerance the walk itself uses -- which :func:`initial_positions` therefore does not
        refuse as contradicting the declared pool. Default: no start is on the wall (a strict test); a
        geometry whose walk pushes walkers off its wall by a named nudge or tie band overrides this with
        that tolerance, so a walk continued from its own end is not refused by rounding."""
        return np.zeros(len(pts), dtype=bool)

    def interact(self, r, step, *, kappa_over_D=0.0, rho_over_D=0.0,
                 key=None, side=None, node_key=None, node_on=None, **coin):
        """One wall interaction, for every geometry: reflect, or cross if granted.

        The single entry point the engine uses. `reflect`, `reflect_with_log_weight` and
        `permeate` are the same function at different argument values -- and measured, not even
        an optimisation: `reflect` and `permeate(kappa=0)` both cost 0.11 ms / 40k walkers,
        because XLA folds the constant and drops the dead transmit branch. Keeping them apart
        is what let them drift into four separate bugs (#88): packed geometries expelled intra
        walkers, analytic ones absorbed exterior walkers, `Mesh.reflect` silently lost box
        reflection, and mesh surface local time disagreed with itself by 0.07%. So a geometry
        implements ONE method, `_wall`, and the three names are wrappers here (#633).

        Returns a :class:`WallHit`, so a caller reads ``.r`` instead of unpacking a tuple
        whose length depended on which arguments were passed.

        ``node_key`` (four uint32, :func:`~dmipy_sim.engine.physics.object_node_keys`) is the walker's key of its
        object nodes, read against :attr:`object_node_table`, and ``node_on`` (a bool, or None for True) whether the
        walker draws them; a geometry that takes object nodes (:meth:`object_nodes_rule`) reads both, and the call
        without ``node_key`` is the same program as before.
        """
        kappa_is_zero = isinstance(kappa_over_D, (int, float)) and kappa_over_D == 0.0
        if not kappa_is_zero and not self.supports_permeability:
            raise NotImplementedError(
                f"{type(self).__name__} has no membrane: it cannot be given "
                f"kappa_over_D != 0. Build it with a permeable geometry, or pass "
                f"kappa_over_D=0 for a purely reflecting wall.")
        k = key if key is not None else seed_key(0)
        nodes = {} if node_key is None else self._node_operands(node_key, node_on)
        if side is not None:
            if not (self.carries_side or self.carries_tube):
                raise NotImplementedError(
                    f"{type(self).__name__} carries no side: a position exactly on its wall "
                    f"cannot be resolved from a label alone. Omit `side`.")
            return self._wall(r, step, kappa_over_D, rho_over_D, k, side, **nodes, **coin)
        return self._wall(r, step, kappa_over_D, rho_over_D, k, **nodes, **coin)

    def _node_operands(self, node_key, node_on):
        """The keyword operands of ``_wall`` for a walker's object nodes; refused on a geometry that takes none."""
        if self.object_nodes_rule() is None or self.object_node_table is None:
            raise NotImplementedError(f"{type(self).__name__} takes no object nodes here: a node key is read against "
                                      f"the walk's node table (_walk_geometry(object_nodes=))")
        return dict(node_key=node_key, node_on=node_on)

    def _wall(self, r, step, kappa_over_D, rho_over_D, key):
        """The one wall interaction of this geometry: ``(r, step)`` resolved against its walls at membrane
        permeability ``kappa_over_D`` and surface relaxivity ``rho_over_D``, ``key`` the draw of the crossing
        trials, as a :class:`WallHit`. A geometry implements this and nothing else; a geometry with a loop composes
        it as prepare -> `bounce_loop` -> sentinel. A geometry that carries a side takes ``side`` as well.

        Parameters
        ----------
        r : (3,) float32, current position
        step : (3,) float32, proposed displacement
        """
        raise NotImplementedError(f"{type(self).__name__} has no wall interaction")

    def reflect(self, r, step):
        """Impermeable wall interaction: `_wall` at kappa = 0 and rho = 0. Returns the new position."""
        return self._wall(r, step, jnp.float32(0.0), jnp.float32(0.0), seed_key(0)).r

    def reflect_with_log_weight(self, r, step, rho_over_D):
        """Impermeable wall interaction that also accrues surface relaxation: `_wall` at kappa = 0. Returns
        ``(r_new, dlog_w)``."""
        h = self._wall(r, step, jnp.float32(0.0), rho_over_D, seed_key(0))
        return h.r, h.dlog_w

    def permeate(self, r, step, kappa_over_D, rho_over_D, key, side=None, node_key=None, node_on=None, **coin):
        """Wall interaction with the membrane's permeability: `_wall` itself (``node_key`` / ``node_on`` as for
        :meth:`interact`). Returns the :class:`WallHit`."""
        nodes = {} if node_key is None else self._node_operands(node_key, node_on)
        if side is not None:
            return self._wall(r, step, kappa_over_D, rho_over_D, key, side, **nodes, **coin)
        return self._wall(r, step, kappa_over_D, rho_over_D, key, **nodes, **coin)


class FreeDiffusion(Geometry):
    """Unbounded free diffusion — walkers move without any reflection."""
    replay_parity = True
    has_walls = False
    supports_path_step = True

    @property
    def length_scales(self):
        return LengthScales()               # nothing to resolve

    def init_positions(self, n_walkers, key):
        return jnp.zeros((n_walkers, 3), dtype=jnp.float32)

    def _wall(self, r, step, kappa_over_D, rho_over_D, key):
        return no_hit(r + step, counting=self.count_walls)

    def path_step(self, r, step, key, label):
        """End and mean displacement along a free straight step."""
        return r + step, step / 2, jnp.bool_(False)

    def classify_position(self, r: jnp.ndarray) -> jnp.ndarray:
        """Compartment ID: always 0 (single compartment)."""
        return jnp.int32(0)


class Box1D(Geometry):
    """1D reflecting slab with walls at x=0 and x=length.

    Diffusion is unrestricted along y and z. Used for step 4 (eigenfunction
    series validation) and surface-relaxivity physics tests.

    Parameters
    ----------
    length : float
        Slab thickness in metres.
    surface_relaxivity_t2 : float, optional
        Surface relaxivity ρ₂ in m/s.  When set, each wall collision reduces
        the walker magnetisation weight by exp(-2·ρ₂·d_perp/D) where d_perp
        is the perpendicular overshoot depth at the wall.
        T2_surface = d / (2·ρ)  (V/S = d/2 for a slab).  Default None.
    """

    only_start_pools = (1,)
    replay_parity = True
    supports_path_step = True

    def __init__(self, length: float, surface_relaxivity_t2=None):
        self.length = float(length)
        self.surface_relaxivity_t2 = (
            float(surface_relaxivity_t2) if surface_relaxivity_t2 is not None else None
        )

    @property
    def length_scales(self):
        return LengthScales(min_feature=self.length, pore_rate=(np.pi / self.length) ** 2, wall_coefficient=0.0)   # a slab confines over its width; flat walls

    def volume(self) -> float:
        """Volume per unit cross-section area = slab thickness (m)."""
        return self.length

    def surface_area(self) -> float:
        """Surface area per unit cross-section area = 2 walls (dimensionless)."""
        return 2.0

    def classify_position(self, r: jnp.ndarray) -> jnp.ndarray:
        """Compartment id: 1 (the slab is one enclosed pool; its walls reflect, so every
        walker is inside it)."""
        return jnp.int32(1)

    def init_positions(self, n_walkers, key):
        x = jax.random.uniform(key, (n_walkers, 1), dtype=jnp.float32,
                                minval=0.0, maxval=self.length)
        yz = jnp.zeros((n_walkers, 2), dtype=jnp.float32)
        return jnp.concatenate([x, yz], axis=1)

    @property
    def path_bounce_loop(self) -> BounceLoop:
        """Return the bounded traversal of flights between the planes."""
        budget = 32 if self.bounce_budget is None else self.bounce_budget
        # A step starting on a wall can reflect before spending any length.
        return BounceLoop(budget, fixed=False)

    def path_step(self, r, step, key, label):
        """Return the folded endpoint, mean displacement in metres and exhaustion flag.

        For a sealed slab, each normal flight consumes a fraction of the
        step time proportional to its normal length. The other coordinates
        are linear in time over the full step, including steps parallel to a wall.
        """
        width = jnp.float32(self.length)
        start = r[0]
        length = jnp.abs(step[0])
        direction = jnp.sign(step[0])
        zero = jnp.zeros_like(length)

        def flight(x, dx, remaining, moment, _):
            wall = jnp.where(dx > 0, width, jnp.float32(0))
            distance = (wall - x) * dx
            hit = distance < remaining
            end = jnp.where(hit, wall, x + remaining * dx)
            moment = path_piece_moment(moment, start, x, dx, remaining, distance, end, hit, zero)
            return (end, jnp.where(hit, -dx, dx), jnp.where(hit, remaining - distance, zero),
                    moment, jnp.float32(0), jnp.bool_(False), hit)

        flights = self.path_bounce_loop(flight, start, direction, length, state_init=zero)
        mean_x = flights.state / jnp.where(length > 0, length, jnp.ones_like(length))
        return self.reflect(r, step), jnp.concatenate((mean_x[None], step[1:] / 2)), flights.exhausted

    def _wall(self, r, step, kappa_over_D, rho_over_D, key):
        """Reflect off slab walls and accumulate surface-relaxation log-weight.

        Implements the Brownstein-Tarr weight for a flat wall perpendicular to x:
            dlog_w = -2·ρ/D·d_perp
        where d_perp is the perpendicular overshoot past the wall.

        For a flat wall with normal (1,0,0), cos(α) = |step_x|/|step| and
        d_perp = remaining_step · cos(α) = x_overshoot (the x-component of
        the step past the wall boundary).

        Single-crossing-per-step approximation.  Valid when σ ≪ length.

        Parameters
        ----------
        r          : (3,) float32
        step       : (3,) float32
        rho_over_D : float32, ρ/D
        """
        L = jnp.float32(self.length)
        x_new_raw = r[0] + step[0]

        # Perpendicular overshoot at each wall (zero if not crossed)
        d_perp = (jnp.maximum(x_new_raw - L,               jnp.float32(0.0))
                  + jnp.maximum(-x_new_raw,                 jnp.float32(0.0)))
        any_cross = d_perp > jnp.float32(0.0)

        # Reflect (identical to reflect())
        x_new = jnp.mod(x_new_raw, 2.0 * L)
        x_new = jnp.where(x_new > L, 2.0 * L - x_new, x_new)
        y_new = r[1] + step[1]
        z_new = r[2] + step[2]
        r_out = jnp.array([x_new, y_new, z_new], dtype=jnp.float32)

        dlog_w = jnp.where(any_cross,
                           -jnp.float32(2.0) * rho_over_D * d_perp,
                           jnp.float32(0.0))
        zero_b = jnp.zeros((), bool)
        return WallHit(r_out, dlog_w, zero_b, zero_b, any_cross.astype(jnp.int32) if self.count_walls else None, zero_b)


def acquisition_rotation(orientation):
    """The ``_orient_R`` (substrate frame -> lab, 3x3 float32) of a substrate whose axis lies along the lab
    direction ``orientation``: ``R @ [0, 0, 1] = orientation``. ``None`` when that is +z already, so the engine
    skips the rotation. The walk runs in the substrate frame; this is applied to the ACQUISITION."""
    from dmipy_replay.replay.so3 import rotation_of
    a = np.asarray(orientation, np.float64).reshape(3)
    R = rotation_of(a / np.linalg.norm(a))
    return None if np.allclose(R, np.eye(3)) else np.ascontiguousarray(R, np.float32)


