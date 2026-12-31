"""The simulation entry points.

``simulate()`` walks the substrate to coefficients (:func:`_walk_geometry`: per walker the exact endpoints and
the sine-band projections of its path, accumulated as the walk runs) and contracts them with the waveform
(:meth:`~dmipy_replay.replay.replay.ReplayPack.replay`). The producers return a
:class:`~dmipy_sim.coefficient_walk.CoefficientWalk`; ``walk_cost`` prices one before it runs. The single-pass
integrator of the phase along the walk is the oracle (:mod:`dmipy_sim.engine._fused`), not an entry point.
"""

from dmipy_sim._lazy_jax import jax, jnp
import contextlib
import dataclasses
import gc
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NamedTuple
import numpy as np

from .backends import (JAX, is_out_of_memory, WalkRequest, CoefficientBatch, capability_refusal, event_capacity, resolve as resolve_backend,
                       trial_sum_dtype, PACKED_MYELINATED, RECTANGULAR_CELL, FIELD_IN_WALK, TRIAL_RECORD, PERMEABILITY_FACTOR, OBJECT_NODES,
                       JAX_CAPABILITIES, WEIGHTED_SALT_GROUP, weighted_field_refusal)
from ..fields.salted import RULE_SALT_GROUP
import logging

log = logging.getLogger(__name__)

from dmipy_replay.acquisition.waveforms import band_hz
from .accumulate import default_K
from .field_roundoff import (BACKEND_ROUNDOFF_VERSION, FIELD_ROUNDOFF_VERSION, backend_roundoff,
                             backend_roundoff_columns, backend_roundoff_kwargs, closed_form_coordinate_roundoff,
                             field_roundoff_model, window_read_weights,
                             field_roundoff_v2, float32_cast_error, weighted_column_roundoff,
                             WEIGHTED_COLUMN_ABSENT_NEAR_FAR)
from .physics import (make_myelin_traj_step_fn, make_packed_myelin_traj_step_fn,
                      seed_walkers, pair_step, start_record as _start_record, transient_error as _transient_error)
from ..geometry._boundary import LOCAL_TIME_RULE, require_coin64, trial_coin_key
from ..run import Run
from dmipy_replay.acquisition.rf import RFSchedule
from dmipy_replay.acquisition.scanner_sequence import Protocol


# ═══════════════════════════════════════════════════════════════════════════
# ROUTING
# ═══════════════════════════════════════════════════════════════════════════
# simulate() walks once (_walk_geometry -> CoefficientWalk), then contracts the walk's bands with the
# waveform, the scalar / per-compartment T2, T1 and the wall's surface relaxivity (ReplayPack.replay), when the
# geometry declares `replay_parity` (the producer's walk IS the fused walk, validated in
# tests/test_replay_parity.py) and _replay_gap() finds nothing the producer cannot walk (a dedicated fused step
# kernel, per-compartment D, a missing diffusivity); otherwise it runs the fused oracle (engine/_fused.py). The
# capability is declared on the geometry, never read off its name.

_BATCH_CACHE_ATTR = "_batch_cache"   # per-geometry {key: jitted batch function}, on the object


@contextlib.contextmanager
def _bounce_budget_override(geometry, bounce_budget):
    """``geometry.bounce_budget`` set to ``bounce_budget`` for the walk and restored after it. Touches
    ``geometry.bounce_loop`` once here, on the host, so a geometry that builds a kernel per budget (the packs) builds
    it outside any trace."""
    if bounce_budget is None:
        yield
        return
    if geometry.bounce_loop is None:
        raise ValueError(f"{type(geometry).__name__} has no bounce loop to size: bounce_budget= does not apply")
    if int(bounce_budget) < 1:
        raise ValueError(f"bounce_budget must be at least one collision per step, got {bounce_budget!r}")
    had, prev = "bounce_budget" in vars(geometry), geometry.bounce_budget
    geometry.bounce_budget = int(bounce_budget)
    geometry.bounce_loop                                 # built now, on the host
    try:
        yield
    finally:
        if had:
            geometry.bounce_budget = prev
        else:
            del geometry.bounce_budget


@contextlib.contextmanager
def _object_node_table(geometry, table):
    """``geometry.object_node_table`` set to ``table`` for the walk and restored after it. Touches
    ``geometry.bounce_loop`` once here, on the host, so a geometry that builds a kernel per setting (the packs) builds
    it outside any trace."""
    if table is None:
        yield
        return
    had, prev = "object_node_table" in vars(geometry), geometry.object_node_table
    geometry.object_node_table = table
    geometry.bounce_loop                                 # built now, on the host
    try:
        yield
    finally:
        if had:
            geometry.object_node_table = prev
        else:
            del geometry.object_node_table


@contextlib.contextmanager
def _trial_logging(geometry):
    """``geometry.count_walls`` and ``geometry.log_trials`` on for a walk that records its membrane trials, restored
    after it. Touches ``geometry.bounce_loop`` once here, on the host, so a geometry that builds a kernel per setting
    (the packs) builds it outside any trace."""
    saved = {k: (k in vars(geometry), getattr(geometry, k)) for k in ("count_walls", "log_trials")}
    geometry.count_walls = True
    geometry.log_trials = True
    geometry.bounce_loop                                 # built now, on the host
    try:
        yield
    finally:
        for k, (had, prev) in saved.items():
            if had:
                setattr(geometry, k, prev)
            else:
                delattr(geometry, k)


def _geometry_state(geometry):
    """The scalar state of a geometry that a step function bakes in at trace time.

    Device arrays are fixed at construction; the knobs a caller may set afterwards
    (``reflect_mode``, ``_GRAZE``, ``adaptive_nudge``, ...) are Python scalars, strings, bools
    or 0-d arrays. Their values are part of the cache key, so changing one after a walk builds a
    new program rather than replaying the old one.
    """
    geometry.materialize_device()
    items = []
    for k, v in sorted(vars(geometry).items()):
        if k == _BATCH_CACHE_ATTR or k == "_deferred_device":
            continue
        if isinstance(v, (bool, int, float, str, type(None))):
            items.append((k, v))
        elif isinstance(v, (np.ndarray, jnp.ndarray)) and v.ndim == 0:
            items.append((k, float(v)))
        elif isinstance(v, tuple) and all(isinstance(x, (bool, int, float, str)) for x in v):
            items.append((k, v))
    return tuple(items)


def cached_batch(geometry, key, build):
    """One compiled program per (geometry, configuration, shape), across calls.

    A second call on the same geometry reuses the compiled scan (a compile costs 4.8-6.4 s against a 20 ms kernel
    run). The jitted batch function is kept ON the geometry object (the closure
    references the geometry, so a side table keyed by it would pin it forever; on the object the
    reference is a cycle the garbage collector frees with the geometry), keyed on its scalar
    state and ``key`` -- everything the closure bakes in that is not a traced argument. ScannerSequence
    samples, walker positions, keys and labels are arguments, so a sweep over b, seed or direction
    recompiles nothing; a new walker count retraces inside ``jax.jit`` by shape, once.
    """
    try:
        per_geom = vars(geometry).setdefault(_BATCH_CACHE_ATTR, {})
    except TypeError:                      # no instance dict: no caching, same result
        return build()
    full = (key, _geometry_state(geometry))
    fn = per_geom.get(full)
    if fn is None:
        fn = build()
        per_geom[full] = fn
    return fn


def _replay_gap(geometry, diffusivity):
    """Why the coefficient producer cannot walk this run, or ``None`` when it can: a dedicated fused step kernel
    (the myelinated cylinders), per-pool diffusivity (that changes the walk itself, so it is not a replay knob) or
    no diffusivity (the producer sizes its step from it). Per-pool ``T2`` / ``T1`` ARE replay knobs: they gate the
    occupancy the walk records. :func:`simulate` serves a geometry from its coefficient walk when this is ``None``
    and the geometry declares ``replay_parity`` (its producer's walk IS the fused walk, tests/test_replay_parity.py)."""
    if geometry._is_myelinated:
        return "MyelinatedCylinder uses a dedicated fused step kernel (no replay walk)"
    if geometry._is_packed_myelinated:
        return ("PackedMyelinatedCylinders fused single-reflection kernel is not "
                "position-parity with the multi-bounce replay walk")
    if geometry._D_comp_jax is not None:
        return "per-compartment diffusivity (Mesh intra/extra D) alters the walk (fused-only)"
    if diffusivity is None:
        return "replay needs an explicit diffusivity for the sub-step auto-tune"
    return None


def _walk_band(G, dt, T):
    """``(K, f_band)`` of a walk that serves the waveform ``G`` (``(n_meas, n_t, 3)`` on a grid of ``dt``) over ``T``:
    the band the waveform reads (:func:`~dmipy_replay.acquisition.waveforms.band_hz`) sets the step law's band and the
    bands ``ceil(2 f T)`` the walk accumulates, never fewer than the storage default's."""
    f = band_hz(G, dt)
    if f is None:
        return None, None
    return max(default_K(T), int(np.ceil(2.0 * f * T - 1e-9))), float(f)


def _walk_pack(n_walkers, diffusivity, waveform, geometry, *, seed, T2, T1, r0, require_gpu, walker_batch_size,
               accumulation_dtype, sub_steps=None):
    """``(pack, tissue, pose)``: the coefficient walk of ``geometry`` over the span of ``waveform`` (one storage
    window, the band the waveform reads), assembled into an in-memory :class:`~dmipy_replay.replay.replay.ReplayPack`,
    with the :class:`~dmipy_sim.spec.tissue.Tissue` (scalar or per-pool ``T2`` / ``T1``, the wall's ``rho2``) and the
    pose (the geometry's placement in the bore) a replay of ``waveform`` reads. The walk depends only on (geometry,
    diffusivity, seed); the waveform and the relaxation are replay settings."""
    from ..replay.bank import build_replay_pack
    from ..replay.compression import acquisition_envelope
    from dmipy_replay.spec.tissue import Tissue

    G = np.asarray(waveform.G_eff, dtype=np.float64)
    dt = float(waveform.dt)
    T_max = dt * (G.shape[1] - 1)
    K, f_band = _walk_band(G, dt, T_max)

    rho = geometry.surface_relaxivity_t2
    has_surf = rho is not None and float(rho) > 0.0 and geometry.has_walls
    T2_comp, T1_comp = geometry._T2_comp, geometry._T1_comp
    relaxes = has_surf or T2 is not None or T1 is not None or T2_comp is not None or T1_comp is not None

    kw = dict(seed=seed, require_gpu=require_gpu, tiers=("all" if relaxes else ()), K=K, f_band=f_band, window_T=T_max,
              accumulation_dtype=accumulation_dtype)
    if r0 is not None:
        kw['r0'] = r0
    if walker_batch_size is not None:
        kw['walker_batch_size'] = walker_batch_size
    if sub_steps:
        kw['sub_steps'] = sub_steps
    walk = _walk_geometry(n_walkers, diffusivity, geometry, T_max, **kw)
    pack = build_replay_pack(walk, id="simulate", license="in-memory", citation="simulate",
                             envelope=acquisition_envelope(waveform, band_hz=float(walk.K) / (2.0 * float(walk.T_window)),
                                                           rho2_max=(float(rho) if has_surf else None)))

    pools = sorted(pack.substrate.pools, key=lambda p: p.id)

    def per_pool(scalar, by_id):
        """The ``{pool name: seconds}`` of the geometry's per-pool times when it has them, else of the one number."""
        if by_id is not None:
            return {p.name: float(by_id[p.id]) for p in pools}
        return None if scalar is None else {p.name: float(scalar) for p in pools}

    tissue = Tissue(T2=per_pool(T2, T2_comp), T1=per_pool(T1, T1_comp), rho2=(float(rho) if has_surf else None))
    return pack, tissue, geometry._orient_R


def _replay_signal(pack, waveform, tissue, pose):
    """The real part of the ensemble signal of ``waveform`` on ``pack`` as the walk's mean ``Re<exp(i phi)>``,
    ``float32`` of shape ``(n_measurements,)``."""
    S = pack.replay(waveform, tissue=tissue, orientation=pose, complex_signal=True, tol=None)
    return np.real(np.asarray(S)).astype(np.float32)


def simulate(
    n_walkers: int,
    diffusivity=None,
    waveform=None,
    geometry=None,
    seed: int = 123,
    T2: float = None,
    T1: float = None,
    r0=None,
    walker_batch_size: int = None,
    require_gpu=None,
    sub_steps: int = None,
    accumulation_dtype: str = "float32",
):
    """The signal of ``waveform`` on ``geometry``: the substrate walked to coefficients, the waveform contracted
    with them.

    The walk is :func:`_walk_geometry` over the waveform's span at the band the waveform reads
    (:func:`~dmipy_replay.acquisition.waveforms.band_hz`); the contraction is
    :meth:`~dmipy_replay.replay.replay.ReplayPack.replay` on the pack of that walk. The walk depends only on
    (geometry, diffusivity, seed), so the waveform, ``T2``, ``T1`` and the wall's surface relaxivity are replay
    settings of one walk. A run the coefficient walk is not validated to serve (a geometry that does not declare
    ``replay_parity``, or :func:`_replay_gap`: a dedicated fused step kernel, per-pool diffusivity, no diffusivity)
    runs on the fused oracle (:func:`~dmipy_sim.engine._fused.simulate_fused`), which integrates the phase along the walk.

    Parameters
    ----------
    n_walkers : int
        Number of random walkers.
    diffusivity : float, optional
        Diffusion coefficient in m²/s. Required for standard geometries.
        Omit for MyelinatedCylinder (D values are in the geometry).
    waveform : ScannerSequence
        The acquisition: a :class:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence`, a multi-TE
        :class:`~dmipy_replay.acquisition.scanner_sequence.Protocol` (one walk per echo time, the signals placed at
        their rows) or anything with a ``.waveform``. Its effective gradient has shape (n_measurements, n_t, 3).
    geometry : Geometry
        The substrate: a geometry or a :class:`~dmipy_replay.spec.substrate.SubstrateSpec`.
    seed : int
        Master PRNG seed (split into per-walker keys internally).
    T2 : float, optional
        Transverse relaxation time in seconds, in every pool, gated by the waveform's transverse coherence
        (1 transverse, 0 stored longitudinally). A plain spin echo has coherence 1 throughout. A per-pool
        ``T2`` on the geometry replaces it.
    T1 : float, optional
        Longitudinal relaxation time in seconds, acting through the coherence's complement: the stored
        (``chi_perp == 0``) block of a stimulated echo, e.g. the mixing time of a PGSTE. A spin echo never
        reaches it.
    r0 : array-like of shape (n_walkers, 3), optional
        Custom initial walker positions in metres, float32, **in the geometry's own frame** -- not the lab
        frame: ``orientation=``/``R=`` rotate the acquisition into the geometry's frame, never the starts.
        In place of ``geometry.init_positions()``: mixed initial conditions (f·N walkers inside cylinders,
        (1-f)·N outside, as the Kärger-model validation requires) on a geometry that declares no single
        pool. Starts that contradict the pool a geometry declares (``Mesh(pool="intra")`` given starts
        outside the closed surface, ``pool="extra"`` given starts inside) are refused by name before the
        walk, with their number, the first one's index and position, and the frame they are read in; a
        start on the wall within the tolerance the walk itself uses is not a contradiction. Compartment
        ids follow one convention: 0 is the extra-cellular / free pool and enclosed
        pools are positive (``Cylinder``, ``Sphere``, ``Ellipsoid``, ``Mesh``: 1 = intra; ``Box1D``: 1 = the slab;
        ``PackedCylinders``, ``PackedSpheres``: 1..N the object the walker is in).
    walker_batch_size : int, optional
        If set and smaller than ``n_walkers``, the walk runs in walker chunks of this size and the coefficients
        are joined: peak device memory is one chunk — use this on a small GPU.
    require_gpu : {None, True, False}, optional
        GPU guard against a silent CPU fallback.  ``True`` raises if no GPU is
        visible; ``False`` opts out (e.g. a CPU float64 reference check);
        ``None`` (default) warns when a large run is about to use the CPU.
    sub_steps : int, optional
        Fine sub-steps per step; overrides the per-geometry auto-tune.
    accumulation_dtype : {"float32", "float64"}
        The dtype the coefficient walk accumulates in (:func:`_walk_geometry`): ``"float32"`` the production
        precision, ``"float64"`` the reference precision of the same walk (JAX's x64 mode on in the calling process).
        A run on the fused oracle accumulates no coefficients and refuses ``"float64"`` by name.

    Returns
    -------
    signals : np.ndarray of shape (n_measurements,), float32
        Normalised signal: Re(<exp(i·phi)>) averaged over walkers.
    """
    with Run("simulate", params=dict(n_walkers=n_walkers, diffusivity=diffusivity, geometry=type(geometry).__name__)):
        from ..spec.build import as_geometry
        geometry = as_geometry(geometry)  # a SubstrateSpec or a Geometry
        _acq = waveform.waveform if hasattr(waveform, 'waveform') else waveform
        if isinstance(_acq, Protocol):
            # a multi-TE scheme: one sequence per echo time, one walk each, the signals placed at their rows
            kw = dict(seed=seed, T2=T2, T1=T1, r0=r0, walker_batch_size=walker_batch_size, require_gpu=require_gpu,
                      sub_steps=sub_steps, accumulation_dtype=accumulation_dtype)
            return _acq.scatter([simulate(n_walkers, diffusivity, seq, geometry, **kw) for seq in _acq])
        if geometry.replay_parity and _replay_gap(geometry, diffusivity) is None:
            pack, tissue, pose = _walk_pack(n_walkers, diffusivity, _acq, geometry, seed=seed, T2=T2, T1=T1, r0=r0,
                                            require_gpu=require_gpu, walker_batch_size=walker_batch_size,
                                            accumulation_dtype=accumulation_dtype, sub_steps=sub_steps)
            return _replay_signal(pack, _acq, tissue, pose)
        if _refuse_accumulation_dtype(accumulation_dtype, None, JAX).name != "float32":
            raise ValueError(f"accumulation_dtype={accumulation_dtype!r}: this run is the fused oracle's "
                             f"({type(geometry).__name__}), which integrates the phase along the walk and accumulates no "
                             f"coefficients")
        from ._fused import simulate_fused
        return simulate_fused(n_walkers, diffusivity, _acq, geometry, seed=seed, T2=T2, T1=T1, r0=r0,
                              walker_batch_size=walker_batch_size, require_gpu=require_gpu, sub_steps=sub_steps)


def simulate_mixture(compartments, waveform, seed=123, sub_steps=None):
    """Run a two- (or multi-) compartment simulation with no exchange.

    Each compartment is simulated independently; the final signal is the
    volume-fraction-weighted sum.

    Parameters
    ----------
    compartments : list of dicts, each with keys:
        - 'fraction'     : float, volume fraction (must sum to 1).
        - 'n_walkers'    : int, walkers for this compartment.
        - 'diffusivity'  : float, D in m²/s.
        - 'geometry'     : Geometry instance.
    waveform : ScannerSequence
    seed : int
        Base seed; each compartment gets seed + compartment_index.

    Returns
    -------
    signals : np.ndarray of shape (n_measurements,), float32
    """
    total = sum(c['fraction'] for c in compartments)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Compartment fractions must sum to 1, got {total}")

    signal = None
    for i, comp in enumerate(compartments):
        s = simulate(
            n_walkers=comp['n_walkers'],
            diffusivity=comp['diffusivity'],
            waveform=waveform,
            geometry=comp['geometry'],
            seed=seed + i,
            sub_steps=sub_steps,
        )
        weighted = comp['fraction'] * s
        signal = weighted if signal is None else signal + weighted

    return signal


def simulate_cpmg(n_walkers, diffusivity, waveform, geometry, *,
                  T2=None, seed=123, r0=None, sub_steps=None,
                  walker_batch_size=None, require_gpu=None):
    """Multi-echo CPMG signal from a SINGLE diffusion walk.

    One coefficient walk over the whole train, one replay per echo: the signal at echo ``k`` is the replay of the
    train up to that echo (its gradient and its refocusing pulses to the echo time), so the relaxation each echo
    has seen is the time elapsed to it. Build ``waveform`` with :func:`dmipy_replay.cpmg` (whose ``readout`` is
    every echo). A geometry the coefficient walk cannot serve (:func:`_replay_gap`) is refused: the multi-echo
    readout has no fused counterpart.

    Parameters
    ----------
    n_walkers : int
    diffusivity : float
        Bulk diffusivity (m²/s).
    waveform : ScannerSequence
        A multi-echo sequence, its ``readout`` every echo (e.g. from ``cpmg``).
    geometry : Geometry
    T2 : float, optional
        Transverse relaxation time (s) in every pool.
    r0 : array-like of shape (n_walkers, 3), optional
        Explicit start positions in metres, in the geometry's own frame.  Default:
        ``geometry.init_positions(n, key)``, which seeds the pool the geometry declares. Starts that
        contradict the declared pool are refused by name before the walk (see :func:`simulate`'s ``r0``);
        a fibre bundle's extra-axonal water is the OUTER surface built with ``pool="extra"``, not an
        intra-declared surface given outside starts. See :func:`dmipy_sim.geometry.initial_positions`.
    sub_steps : int, optional
        Fine sub-steps per step; overrides the per-geometry auto-tune.
    seed, walker_batch_size, require_gpu : see :func:`simulate`.

    Returns
    -------
    signals : np.ndarray, shape (n_echoes, n_measurements), float32
        Signal at each echo (echo k = k·TE), one column per gradient direction.
    """
    with Run("simulate_cpmg", params=dict(n_walkers=n_walkers, diffusivity=diffusivity, geometry=type(geometry).__name__)):
        from ..spec.build import as_geometry
        geometry = as_geometry(geometry)  # a SubstrateSpec or a Geometry
        if hasattr(waveform, 'waveform'):
            waveform = waveform.waveform
        echo_indices = [int(i) for i in waveform.readout]
        if len(echo_indices) < 2:
            raise ValueError("simulate_cpmg needs a multi-echo readout: build the train with cpmg(...)")
        gap = _replay_gap(geometry, diffusivity)
        if gap is not None:
            raise NotImplementedError(f"simulate_cpmg replays one coefficient walk at every echo, and cannot serve this run: {gap}")
        pack, tissue, pose = _walk_pack(n_walkers, diffusivity, waveform, geometry, seed=seed, T2=T2, T1=None, r0=r0,
                                        require_gpu=require_gpu, walker_batch_size=walker_batch_size,
                                        accumulation_dtype="float32", sub_steps=sub_steps)
        return np.stack([_replay_signal(pack, _until(waveform, i), tissue, pose) for i in echo_indices])


def _until(waveform, i):
    """``waveform`` up to its sample ``i``: the gradient to there and the RF events at or before it, read at
    that sample (a train cut at one of its echoes)."""
    t = i * float(waveform.dt)
    rf = [e for e in waveform.rf if e.t_s <= t + 1e-12]
    return dataclasses.replace(waveform, G=waveform.G[:, :i + 1], rf=RFSchedule(rf), readout=(int(i),))



def _record_channels(tiers):
    """Whether a walk records its surface / compartment channels: ``"all"`` yes, ``()`` no."""
    if tiers == "all":
        return True
    if tiers is None or (isinstance(tiers, (tuple, list, set, frozenset)) and len(tiers) == 0):
        return False
    raise ValueError(f"tiers must be 'all' (record every channel the geometry supports) or () "
                     f"(positions only), got {tiers!r}")

class _Rows:
    """The rows of one walk channel, written into a single preallocated array as the walker batches arrive.

    The host holds the channel once. A list of batches concatenated at the end held it twice, the list beside
    its concatenation, at the moment the walk is largest (dmrai-lab/dmipy-sim#438).
    """

    def __init__(self, n_rows, dtype=None):
        self.n_rows = int(n_rows); self.array_ = None; self.filled = 0
        self.dtype = dtype

    def append(self, rows):
        rows = np.asarray(rows)
        if self.array_ is None:
            self.array_ = np.empty((self.n_rows,) + rows.shape[1:], rows.dtype if self.dtype is None else self.dtype)
        self.array_[self.filled:self.filled + rows.shape[0]] = rows
        self.filled += rows.shape[0]

    def array(self):
        if self.array_ is None:
            return np.empty((0,), np.float32)
        return self.array_ if self.filled == self.n_rows else self.array_[:self.filled]


def walk_compiler_options():
    """The compiler options of the walk's batch programs: the CPU compiler's YNNPACK fusions off. Those fusions take over
    a batch's elementwise work above a size the compiler picks and round differently from its own loops (a cylinder's
    walkers moved by two float32 ulps between batches of 1024 and 4096), so with them a walk's bytes would depend on
    how its walkers were batched. ``{}`` for a compiler that has no such fusions (the option unknown to it). Decided
    once per process."""
    global _WALK_COMPILER_OPTIONS
    if _WALK_COMPILER_OPTIONS is None:
        opts = {"xla_cpu_experimental_ynn_fusion_type": ""}
        try:
            jax.jit(lambda x: x + 1.0, compiler_options=opts).lower(jnp.float32(0.0)).compile()
            _WALK_COMPILER_OPTIONS = opts
        except Exception:                    # an older compiler: no such option, and no such fusions to turn off
            _WALK_COMPILER_OPTIONS = {}
    return dict(_WALK_COMPILER_OPTIONS)


_WALK_COMPILER_OPTIONS = None

WALKER_LANES = 32
"""A JAX batch's walkers are padded to a whole number of this many lanes (the padding walked and dropped). The compiler
vectorises a batch across its walkers, and a batch narrower than the vector width is compiled to scalar code whose
transcendentals round differently: padded, every walker is computed by the same vector code whatever batch it falls
in, so a walk's bytes do not depend on how its walkers were batched or partitioned."""

DEFAULT_WALKER_BATCH = 50_000
"""Walkers per batch of :func:`_walk_geometry` unless the caller says otherwise."""

#: the length each sub-step rule divides, as the :class:`~dmipy_sim.geometry.base.LengthScales` field it reads;
#: ``None`` where the rule's scale is not a length (the binding rule reads the dwell time)
_RULE_LENGTH = {"step law": "min_feature", "regime": "min_feature", "collision lookup": "lookup_cell",
                "surface local time": "surface_pore", "binding": None}


class WalkResolution(NamedTuple):
    """What a trajectory walk resolves from its request before it walks: the blocks, the sub-step count and the
    rules that gave it, the field read and the :class:`~dmipy_sim.engine.backends.WalkRequest` a backend is handed."""
    record: bool              #: the surface / compartment channels are recorded beside the positions
    n_blocks: int             #: blocks over the walk
    block_h: float            #: the block length ``h`` (s)
    f_band: float             #: the band (Hz) the step law resolves
    rules: dict               #: the sub-step count each applicable rule asks for, by name
    override: object          #: the caller's pinned sub-step count, or None
    sub_steps: int            #: physics steps per block
    dt_sim: float             #: seconds per physics step
    step_rule: dict           #: ``CoefficientWalk.work["step_rule"]`` without ``dt_p`` / ``sub_steps``
    binding: str              #: the rule that sized the step (``"override"`` for a pinned count)
    length_scales: object     #: the geometry's :class:`~dmipy_sim.geometry.base.LengthScales`
    request: object           #: the :class:`~dmipy_sim.engine.backends.WalkRequest` of this walk
    jax_only: list            #: what this walk uses that only the JAX kernels implement
    K: int = None             #: the bands the walk accumulates per axis and channel, per window
    block_order: int = 3      #: the order ``m`` of the block table
    block_rule: str = None    #: how the block was set: ``"derived"`` (omega_K h = BLOCK_OMEGA_H) or ``"given"`` (``block_h``)
    n_windows: int = 1        #: the storage windows the walk accumulates separately
    K_c3: object = None       #: the field's band (modes per window), or None for "a pilot derives it"
    field_read: object = None #: the field read's record (``dict``: rule, ``dt_f``, ``n_read``, the term's inputs), or None without a field
    crossing: bool = False    #: the walkers can change pool (the occupancy is an event list)
    binding_mt: bool = False  #: the walk binds (an MT bound column)
    events_capacity: object = None  #: the events buffer per walker and column, or None for "a pilot sizes it"
    segments: object = None   #: the declared time segments' walk-wide block edges ``(A, B)``, or None


def _resolve_walk(geometry, diffusivity, T_max, block_h=None, *, tiers="all", sub_steps=None, kappa_MT=0.0, dwell_time=0.0,
                  f_band=None, seed=42, enforce_compartment=False, field_basis=None, K=None, block_order=None, window_T=None,
                  K_c3=None, field_read_interval=None, events_capacity=None, raw_subset=0, envelope=None, segments=None):
    """The resolution every walk shares: its storage windows, its band ``K`` per window, its blocks (the band's own,
    :func:`~dmipy_sim.engine.accumulate.block_length`, unless ``block_h`` gives one), the sub-step count per block
    (``physics.resolve_sub_steps`` over the rules ``physics.sub_step_rules`` at the band ``K / (2 T)``), the field
    read's interval (a given one, read every ``n`` steps within it and at every block end, else the step: the pilot's read,
    which :func:`_walk_geometry` replaces by the read the pilot derives,
    :func:`~dmipy_sim.engine.accumulate.field_read_of_pilot`), the geometries this walk cannot represent
    (refused), and the :class:`WalkResolution` a backend is handed. :func:`_walk_geometry` walks what this
    returns and :func:`walk_cost` reports it, so a cost and a walk state one count. ``segments`` are resolved to their
    block edges on the walk's block grid (:func:`~dmipy_sim.engine.accumulate.segment_blocks`), refused by name off it."""
    from .accumulate import (block_length, BLOCK_ORDER, default_K, window_count, field_rule_scale, field_read_of_pilot,
                             FIELD_READ_FLOOR, segment_blocks)
    if kappa_MT > 0.0:
        from .mt import refuse_unsupported_permeable_mt
        refuse_unsupported_permeable_mt(geometry, "_walk_geometry")
    record = _record_channels(tiers)
    n_windows, T_win = window_count(T_max, window_T)
    K = default_K(T_win) if K is None else int(K)
    if K < 1:
        raise ValueError(f"K is the number of bands a walk accumulates per window, at least 1; got {K}")
    if block_h is None:
        h, block_rule = block_length(T_win, K), "derived"     # omega_K h = BLOCK_OMEGA_H at the top band (#740)
    else:
        if float(block_h) > float(T_win) * (1.0 + 1e-9):
            raise ValueError(f"block_h = {float(block_h):.6g} s is longer than the storage window of {float(T_win):.6g} s")
        h, block_rule = float(T_win) / max(int(round(float(T_win) / float(block_h))), 1), "given"
    n_bw = int(round(float(T_win) / h))
    n_blocks = n_windows * n_bw
    dt_actual = float(T_win) / n_bw
    block_order = BLOCK_ORDER if block_order is None else int(block_order)
    if not 0 <= block_order <= 3:
        raise ValueError(f"block_order is the order m of the block table, 0..3; got {block_order}")
    if block_order == 0 and K > n_bw - 1:
        raise ValueError(f"at block_order=0 a window's bands are read from its {n_bw} blocks, which hold {n_bw - 1} "
                         f"bands; K={K} asks for more")
    seg = None if segments is None else segment_blocks(segments, dt_actual, n_bw, n_windows, block_order)

    # A walk that records the boundary local time is resolved at the surface criterion too, so a replayed rho
    # reproduces the fused engine's; MT binding adds its own.
    from .physics import (resolve_sub_steps as _resolve_sub_steps, sub_step_rules as _sub_step_rules,
                          length_scales_of as _length_scales_of, STEP_TOLERANCE)
    ls = _length_scales_of(geometry)
    # the band the step law resolves: the caller's (walk passes its envelope's), else the walk's own K / (2 T)
    f_band = float(K / (2.0 * float(T_win)) if f_band is None else f_band)
    mt_dwell = dwell_time if kappa_MT > 0.0 else None
    mt_kappa = float(kappa_MT) if kappa_MT > 0.0 else None
    rules = _sub_step_rules(geometry, diffusivity, dt_actual, surface=bool(record), mt_dwell_time=mt_dwell,
                            mt_kappa=mt_kappa, f_band=f_band)
    override = None if sub_steps is None else int(sub_steps)
    n_sub = _resolve_sub_steps(geometry, diffusivity, dt_actual, surface=bool(record), mt_dwell_time=mt_dwell,
                               mt_kappa=mt_kappa, override=sub_steps, f_band=f_band)
    binding = "override" if override else max(rules.items(), key=lambda kv: kv[1])[0]
    # what sized the step (CoefficientWalk.work["step_rule"]): the count each rule asked for, the tolerance, the
    # band, and the caller's override when there was one
    step_rule = dict(eps_D=float(STEP_TOLERANCE), f_band_hz=f_band, rules=dict(rules), override=override)
    dt_sim = dt_actual / n_sub
    # the soundness bound of physics.make_step_fn, here too because a permeable mesh routes through the REPLAY
    # backend (see _replay_gap) and never reaches make_step_fn
    from .physics import _warn_if_step_outruns_the_lookup as _warn_step
    _warn_step(geometry, diffusivity, dt_actual, n_sub, "trajectory walk")

    # Reject geometries whose boundaries this path cannot represent. The one source of truth is the geometry's own
    # `trajectory_walk_gap` (never a class-name list), which `dmipy_sim.walk` also checks before the walk.
    gap = geometry.trajectory_walk_gap()
    if gap is not None:
        raise NotImplementedError(f"_walk_geometry cannot walk a {type(geometry).__name__}: {gap}")
    if geometry._is_packed_myelinated and not record:
        raise NotImplementedError(
            "_walk_geometry on PackedMyelinatedCylinders requires the recorded channels "
            "(tiers='all'), which route to the fused kernel "
            "physics.make_packed_myelin_traj_step_fn. The position-only path has no "
            "compartment state and would return an unrestricted walk.")

    permeability = geometry.permeability
    # the field read: the caller's interval, or the pilot's (RPK.md 9.5.5) -- until the pilot has measured the read
    # series, the read is the step (the pilot's own, and the cost's bound)
    field_read = None
    if field_basis is not None:
        B0, chi = field_rule_scale(geometry.spec, envelope)
        if field_read_interval is not None and not float(field_read_interval) > 0.0:
            raise ValueError(f"field_read_interval is the interval (s) between the walk's reads of the field, positive; got {field_read_interval!r}")
        field_read = field_read_of_pilot({}, B0=B0, chi=chi, step_s=dt_sim, steps=n_sub, T_e=float(T_win), floor=FIELD_READ_FLOOR,
                                         given=(dt_sim if field_read_interval is None else float(field_read_interval)))
        if field_read_interval is None:
            field_read["rule"] = "pilot"
    # which occupancy the walk keeps: events where a walker can change pool (a permeable wall, a binding walk)
    crossing = bool(record) and (bool(permeability is not None and float(permeability) > 0.0)
                                 or (geometry._is_myelinated or geometry._is_packed_myelinated) and (
                                     bool(np.any(geometry.device_host("_kappa_inner_jax") > 0)) or bool(np.any(geometry.device_host("_kappa_outer_jax") > 0))))
    binding_mt = bool(record) and kappa_MT > 0.0
    # a raster (FieldGrid) is the request's own field, which a backend reads or refuses; any other basis is read by the
    # JAX kernels alone
    from ..fields.susceptibility_field import FieldGrid
    raster = isinstance(field_basis, FieldGrid)
    # MT binding at a walled geometry's walls (the "mt" kind) is a request a backend that declares MT_BINDING walks; the
    # myelinated substrates' binding is their own kernel's, and a mesh's binds through its own reflect_with_binding
    jax_only = [what for what, on in (
        ("a rectangular periodic packed cell", geometry.rectangular_periodic_cell),
        ("the myelinated substrates", geometry._is_packed_myelinated or geometry._is_myelinated),
        ("MT binding on a mesh's binding side (reflect_with_binding)", kappa_MT > 0.0 and hasattr(geometry, "reflect_with_binding")),
        ("MT binding without the recorded channels (tiers=())", kappa_MT > 0.0 and not record),
        (f"in-walk field sampling of a {type(field_basis).__name__}", field_basis is not None and not raster),
        ("the compartment guard", bool(enforce_compartment)),
        ("the time segments' rows (segments=)", seg is not None)) if on]
    # the C1 / bound event capacity a backend is handed before the pilot sized the buffer: the binomial bound at the
    # largest probability a hit of the walk's step changes a pool (backends.event_capacity, physics.crossing_p_max,
    # the binding probability of a hit as deep for MT); the walk's batches carry the pilot's capacity (or the
    # caller's), an impermeable walk records none
    if events_capacity is not None:
        events = int(events_capacity)
    elif crossing or binding_mt:
        from .physics import crossing_p_max
        from .mt import stick_probability
        from ..math.step_law import LONGEST_STEP
        D_pools = np.asarray(geometry._D_comp_jax) if geometry._D_comp_jax is not None else np.array([float(diffusivity)])
        D_min = float(np.min(D_pools[D_pools > 0])) if np.any(D_pools > 0) else float(diffusivity)   # a frozen pool has no hits
        p_max = crossing_p_max(geometry, D_min, dt_sim) if crossing else 0.0
        if binding_mt:                                 # a free walker binds at a hit, a bound one unbinds at dt / dwell
            d_max = LONGEST_STEP * float(np.sqrt(6.0 * float(diffusivity) * dt_sim))
            p_max = max(p_max, float(stick_probability(d_max, kappa_MT, float(diffusivity))),
                        min(1.0, dt_sim / float(dwell_time)))
        events = event_capacity(int(n_blocks) * int(n_sub), p_max)
    else:
        events = 0
    request = WalkRequest(
        geometry=geometry, block_h=float(dt_actual), n_blocks=int(n_blocks), sub_steps=int(n_sub), dt_sim=float(dt_sim),
        K=int(K), m=int(block_order), K_c3=(0 if K_c3 is None else int(K_c3)),
        field_read_interval=(0.0 if field_read is None else float(field_read["dt_f"])),
        events=int(events), raw_subset=int(raw_subset), field=(field_basis if raster else None),
        diffusivity=float(diffusivity), record=bool(record),
        kappa_over_D=(float(permeability) / float(diffusivity) if permeability is not None else 0.0),
        count_walls=bool(geometry.count_walls), bounce_budget=geometry.bounce_budget, seed=int(seed), n_windows=int(n_windows),
        kappa_MT_over_D=(float(kappa_MT) / float(diffusivity) if binding_mt else 0.0),
        dwell_time=(float(dwell_time) if binding_mt else 0.0))
    return WalkResolution(record, n_blocks, dt_actual, f_band, dict(rules), override, int(n_sub), dt_sim, step_rule, binding,
                          ls, request, jax_only, K, block_order, block_rule, n_windows,
                          (None if K_c3 is None else int(K_c3)), field_read, crossing, binding_mt,
                          (None if events_capacity is None else int(events_capacity)), seg)


def _refuse_accumulation_dtype(name, backend, backend_name):
    """The JAX dtype of a walk's accumulators for ``accumulation_dtype=name``
    (:func:`~dmipy_sim.engine.accumulate.accumulation_dtype`), refused by name for a backend other than the JAX
    kernels unless it is ``"float32"``: a backend accumulates in its own precision, which it states."""
    from .accumulate import accumulation_dtype, check_accumulation_name
    if backend is None:
        return accumulation_dtype(name)
    check_accumulation_name(name)           # a backend's walk reads no JAX state: the dtype is numpy's
    if name != "float32":
        raise ValueError(f"accumulation_dtype={name!r} is accumulated by the JAX kernels; the backend {backend_name!r} "
                         f"accumulates in its own precision. Walk with backend='jax' for a {name} accumulation")
    return np.dtype(name)


def _trial_record_dtype(record_trials, acc, backend, backend_name):
    """The dtype of the membrane-trial record's sums, the one statement the walk and its cost read: None without a
    record, ``acc`` (the accumulation dtype) on the JAX kernels, else the dtype the backend states
    (:func:`~dmipy_sim.engine.backends.trial_sum_dtype`, refused by name when it states none). A ``record_trials`` that
    is not a :class:`~dmipy_sim.trial_record.TrialRecordSpec` and a backend that does not declare
    :data:`~dmipy_sim.engine.backends.TRIAL_RECORD` are refused by name."""
    if record_trials is None:
        return None
    from ..trial_record import TrialRecordSpec
    if not isinstance(record_trials, TrialRecordSpec):
        raise TypeError(f"record_trials is a TrialRecordSpec (dmipy_sim.trial_record) or None, got {type(record_trials).__name__}")
    if backend is not None and TRIAL_RECORD not in getattr(backend, "capabilities", ()):
        raise ValueError(f"trial_record: the membrane trials are recorded by the JAX kernels; the backend {backend_name!r} "
                         f"walks without the record")
    return acc if backend is None else trial_sum_dtype(backend, backend_name)


def _trial_record_bytes(record_trials, trial_dtype):
    """The device bytes per walker of the trial record (:func:`~dmipy_sim.trial_record.bytes_per_walker`): 0 without a
    record, None when its capacity is not stated (``slots=None``: a pilot of the walk sizes it)."""
    if record_trials is None:
        return 0
    if record_trials.slots is None:
        return None
    from ..trial_record import bytes_per_walker
    return bytes_per_walker(record_trials.slots, record_trials.modes, trial_dtype.itemsize)


def _backend_refusal(backend, name, res, geometry, *, field_pilot=False):
    """Why ``backend`` (named ``name``) does not walk the resolved request ``res``, or None: the paths only the JAX
    kernels implement are refused for any other backend rather than fallen back from, and the backend may refuse
    the walk itself. A permeability per object or over time is walked by a backend that declares
    :data:`~dmipy_sim.engine.backends.PERMEABILITY_TABLE` among its ``capabilities``, several storage windows by one
    that declares :data:`~dmipy_sim.engine.backends.STORAGE_WINDOWS`. Of the paths the JAX kernels implement, the
    packed myelinated class is walked by a backend that declares
    :data:`~dmipy_sim.engine.backends.PACKED_MYELINATED` (the isolated myelinated cylinder by none), a periodic
    cell of unequal sides by one that declares :data:`~dmipy_sim.engine.backends.RECTANGULAR_CELL` and a closed-form
    field read in the walk by one that declares :data:`~dmipy_sim.engine.backends.FIELD_IN_WALK`; the rest are
    refused together, in their order."""
    have = getattr(backend, "capabilities", ())
    if geometry.carries_tube and geometry.tubes_overlap():
        return (f"backend {name!r}: the tubes of this {type(geometry).__name__} overlap, and an interior walker keeps "
                f"to the tube it started in, which only the jax kernels carry; it does not fall back")
    if geometry._is_packed_myelinated and PACKED_MYELINATED in have:
        gap = geometry.split_lumen_transport_gap()
        if gap is not None:
            return f"backend {name!r}: split lumen pools require the jax backend when {gap}"
    jax_only = [what for what in res.jax_only if not (
        (what == "the myelinated substrates" and geometry._is_packed_myelinated and PACKED_MYELINATED in have)
        or (what.startswith("in-walk field sampling of a") and FIELD_IN_WALK in have)
        or (what == "a rectangular periodic packed cell" and RECTANGULAR_CELL in have))]
    if jax_only:
        return (f"backend {name!r}: this walk uses {', '.join(jax_only)}, which only the jax kernels "
                f"implement; it does not fall back")
    reason = capability_refusal(backend, name, res.request, permeability_table=geometry.permeability_table is not None,
                                field_pilot=field_pilot)
    if reason:
        return reason
    reason = backend.refuses(res.request)
    if reason:
        return f"backend {name!r} refuses this walk of {type(geometry).__name__}: {reason}"
    return None


@dataclass(frozen=True)
class WalkMeasured:
    """A walk's cost measured on the real device and backend by :func:`walk_cost` (``measure=True``).

    Two pilot lengths separate fixed setup time from the time that grows with the blocks. A single valid length
    gives the full duration's time per block, including setup.
    """
    batch: int                        #: walkers of the pilot, the walk's real batch
    pilot_blocks: tuple                #: ``(n1, n2)``: the block counts of the two pilot lengths
    seconds_per_block: float           #: ``(t(n2) - t(n1)) / (n2 - n1)`` or ``t(n1) / n1`` at a single length
    fixed_seconds_per_call: float     #: ``t(n1) - n1 * seconds_per_block``, or zero at a single length
    seconds_per_walker_step: float    #: ``seconds_per_block / (batch * sub_steps)``
    projected_s: float                #: the full walk: ``walker_batches * (fixed_seconds_per_call + seconds_per_block * n_blocks)``


@dataclass(frozen=True)
class WalkProfile:
    """How a walk's rate scales with the batch size, measured by :func:`walk_cost` (``measure="profile"``): the same
    pilot at B/2, B, 2B and 4B (B the walk's batch), each shape timed as the minimum of ``PILOT_TIMED_CALLS`` calls after one untimed call."""
    walker_steps_per_s: dict          #: batch size -> rate, from the seconds per block
    seconds_per_block: dict            #: batch size -> seconds per block of the pilot (the per-call part removed)
    plateau_walker_steps_per_s: float #: the largest rate
    batch_fraction_of_plateau: float  #: the walk's batch rate over the plateau
    recommended_batch: int            #: the timed batch with the highest rate: for a fixed walker count it minimises the total time
    stopped_by: str                   #: why the profile ends: ``"given"`` (the caller's batch with B/2..4B), ``"rate fell"`` (the sweep passed
                                      #: its best), or the limit the sweep reached while the rate still rose: ``"memory"``, ``"n_walkers"``
    max_batch_memory: object          #: the largest batch the device's free memory holds, or None without a memory cap
    bytes_per_walker: int             #: device bytes of one walker through a batch (a lower bound)
    memory_cap: str                   #: where ``max_batch_memory`` comes from, or why there is none
    verdict: str                      #: about the walk's batch B: ``"under-filled"`` when 2B takes under :data:`UNDERFILLED_DOUBLING` x the
                                      #: time of B (the extra walkers cost under 20 %), measured when memory and walker rows permit;
                                      #: ``"memory-bound"`` when 2B does not fit; else ``"saturated"``; ``"unresolved"`` if too few walker rows


@dataclass(frozen=True)
class WalkCost:
    """What a trajectory walk costs, stated before it runs: the resolution :func:`_walk_geometry` walks, in work
    and bytes, and optionally the time measured on the real device."""
    n_walkers: int                    #: walkers of the walk
    walker_batch_size: int            #: walkers per batch (``n_walkers`` for a single batch)
    walker_batch_rule: str            #: what set it: ``"given"``, ``"recommended by the sweep"`` or ``"n_walkers capped by memory"``
    walker_batches: int               #: batches of the walk
    T_max: float                      #: seconds of diffusion time
    n_blocks: int                     #: blocks of the walk
    block_s: float                    #: the block length ``h`` (s)
    K: int                            #: bands per axis and channel, per window
    block_order: int                  #: the order ``m`` of the block table
    n_windows: int                    #: the storage windows the walk accumulates separately
    f_band_hz: float                  #: the band (Hz) the step law resolves: ``f_band``, else ``K / (2 T)``
    sub_steps: int                    #: physics steps per block
    dt_sim: float                     #: seconds per physics step
    sub_step_rules: dict              #: the sub-step count each applicable rule asks for, by name
    binding_rule: str                 #: the rule that sized the step (``"override"`` for a pinned count)
    binding_length: object            #: the :class:`~dmipy_sim.geometry.base.LengthScales` field that rule divides, or None
    binding_length_m: object          #: that length (m), or None
    length_scales: dict               #: ``min_feature``, ``min_gap``, ``lookup_cell``, ``surface_pore`` (m)
    walker_steps: int                 #: ``n_walkers * n_blocks * sub_steps``
    bytes_per_walker: int             #: device bytes of one walker through a batch (inputs, accumulators and outputs; a lower bound)
    accumulator_bytes_per_walker: int     #: the walk's accumulators per walker (level 2, a ring's moments, a block's moments, the field's, the events)
    backend: str                      #: the backend that would walk it
    backends_accepting: list          #: the other installed backends that do not refuse this request
    backends_refusing: dict           #: the other installed backends that refuse it, ``{name: reason}``
    K_c3: object = None               #: the field's band per window, or None for "a pilot derives it" (no field: 0)
    field_read_interval: object = None  #: the field read's interval (s), or None without a field
    field_reads_per_block: object = None  #: reads per block (every ``n_read`` steps and the block's end), or None without a field
    events_capacity: object = None    #: the events buffer per walker and column, or None for "a pilot sizes it" (no events: 0)
    trial_record_bytes_per_walker: object = 0  #: the membrane-trial record's bytes per walker (in ``bytes_per_walker``), None for "a pilot sizes it" (no record: 0)
    measured: object = None           #: :class:`WalkMeasured`, or None when not measured
    profile: object = None            #: :class:`WalkProfile`, or None unless ``measure="profile"``
    field_source_read: str | None = None  #: closed-form field read ("exact" or "near_far"), if present
    seeding: dict | None = None       #: resolved spec seeding or stratified draw metadata, for a spec walk


def _cost_of(res, geometry, n_walkers, walker_batch_size, backend_name, *, itemsize, batch_rule="given", n_ch=0,
             trial_bytes=0, weighted_columns=None, signed_partition=False, hybrid_field=False):
    """The :class:`WalkCost` of a resolved walk (``walker_batch_size`` None is one batch) accumulated in a dtype of
    ``itemsize`` bytes, its trial record (None: not yet sized) of ``trial_bytes`` per walker."""
    from .backends import installed
    n_walkers = int(n_walkers)
    size = n_walkers if (walker_batch_size is None or int(walker_batch_size) >= n_walkers) else int(walker_batch_size)
    ls = res.length_scales
    field = _RULE_LENGTH.get(res.binding)
    length = getattr(ls, field) if field else None
    if field == "surface_pore" and length is None:
        field, length = "min_feature", ls.min_feature
    accepting, refusing = [], {}
    for other in sorted(set(installed()) - {backend_name}):
        try:
            backend = resolve_backend(other)
            reason = None if weighted_columns is None else weighted_field_refusal(
                backend, other, weighted_columns, signed_partition=signed_partition, hybrid=hybrid_field)
            if reason is None:
                reason = _backend_refusal(backend, other, res, geometry)
        except Exception as e:                               # an installed backend that cannot load costs nothing
            reason = f"backend {other!r} could not be loaded: {e!r}"
        if reason:
            refusing[other] = reason
        else:
            accepting.append(other)
    f = lambda x: None if x is None else float(x)
    has_events = res.crossing or res.binding_mt
    return WalkCost(
        n_walkers=n_walkers, walker_batch_size=int(size), walker_batch_rule=batch_rule, walker_batches=-(-n_walkers // int(size)),
        T_max=float(res.block_h) * int(res.n_blocks), n_blocks=int(res.n_blocks), block_s=float(res.block_h),
        K=int(res.K), block_order=int(res.block_order), n_windows=int(res.n_windows), f_band_hz=float(res.f_band),
        sub_steps=int(res.sub_steps), dt_sim=float(res.dt_sim),
        sub_step_rules={k: int(v) for k, v in res.rules.items()},
        binding_rule=res.binding, binding_length=field, binding_length_m=f(length),
        length_scales=dict(min_feature=f(ls.min_feature), min_gap=f(ls.min_gap), lookup_cell=f(ls.lookup_cell),
                           surface_pore=f(ls.surface_pore)),
        walker_steps=n_walkers * int(res.n_blocks) * int(res.sub_steps),
        bytes_per_walker=_device_bytes_per_walker(res, n_ch=n_ch, itemsize=itemsize, trial_bytes=trial_bytes),
        accumulator_bytes_per_walker=_accumulator_bytes(res, n_ch=n_ch, itemsize=itemsize),
        backend=backend_name, backends_accepting=accepting, backends_refusing=refusing,
        K_c3=(0 if res.field_read is None else res.K_c3),
        field_read_interval=(None if res.field_read is None else res.field_read["dt_f"]),
        field_reads_per_block=(None if res.field_read is None else int(res.field_read["reads_per_block"])),
        events_capacity=(res.events_capacity if has_events else 0),
        trial_record_bytes_per_walker=trial_bytes)


def _announce_cost(run, cost):
    """The cost in the run's record (a ``cost`` row) and the log; a walk on the JAX kernels that an installed
    backend accepts also warns, naming the backend, the walker-steps and the rule that sized the step."""
    run.cost(**dataclasses.asdict(cost))
    log.info("  cost: %.3g walker-steps (%d walkers x %d blocks x %d sub-steps; %s rule) on the %s backend",
             cost.walker_steps, cost.n_walkers, cost.n_blocks, cost.sub_steps, cost.binding_rule, cost.backend)
    if cost.backend == JAX and cost.backends_accepting:
        names = ", ".join(cost.backends_accepting)
        msg = (f"this walk of {cost.walker_steps:.3g} walker-steps (the {cost.binding_rule} rule, "
               f"{cost.sub_steps} sub-steps) runs on the jax kernels; the installed backend {names} accepts the "
               f"same request: pass backend={cost.backends_accepting[0]!r}")
        run.warning(msg, walker_steps=cost.walker_steps, binding_rule=cost.binding_rule,
                    backends=cost.backends_accepting)
        log.warning("%s", msg)


#: ``walk_cost(measure="profile")`` calls a batch under-filled when doubling it costs less than this multiple of
#: its time: 1.2 is "the extra walkers cost under 20 %", the definition of a nearly free doubling
UNDERFILLED_DOUBLING = 1.2


def _accumulator_bytes(res, *, itemsize, n_ch=0):
    from .accumulate import accumulator_bytes
    K_c3 = 0 if res.field_read is None else (res.K_c3 or 0)
    cap = res.events_capacity or 0
    return accumulator_bytes(res.K, res.block_order, res.record, K_c3=K_c3, n_ch=(n_ch if res.field_read is not None else 0),
                             events_cap=(cap * ((1 if res.crossing else 0) + (1 if res.binding_mt else 0))),
                             n_seg=(0 if res.segments is None else len(res.segments[0])), itemsize=itemsize)


def _cost_field_channels(n_ch, weighted_columns, signed_partition, backend, *, hybrid_field, reference=True):
    """Count ordinary and weighted lanes, including JAX map samples and absolute roundoff terms."""
    if weighted_columns is None:
        return n_ch
    sample_width = 12 * weighted_columns if backend is None and reference else 0
    absolute_width = 2 * weighted_columns if backend is None and not hybrid_field else 0
    return n_ch + 2 * weighted_columns + (2 if signed_partition else 0) + sample_width + absolute_width


def _device_bytes_per_walker(res, *, itemsize, n_ch=0, trial_bytes=0):
    """Bytes one walker holds on the device through a batch: its start (3 float32) and key (2 uint32), its
    accumulators (:func:`~dmipy_sim.engine.accumulate.accumulator_bytes`) and its coefficients per window (the bands
    per axis and channel, two exact endpoints each; the field's modes), the accumulators and coefficients of
    ``itemsize`` bytes each (the accumulation dtype's) -- independent of the block count. The output buffers only:
    the walk's working set is not counted, so this is a lower bound. ``trial_bytes`` is the membrane-trial record's
    bytes per walker (:func:`_trial_record_bytes`; None, a capacity a pilot sizes, adds nothing)."""
    ch = 3 + (1 if res.record else 0)
    w = int(itemsize)
    per_window = w * ch * (int(res.K) + 2) + w * 4
    if res.field_read is not None:
        per_window += w * int(n_ch) * ((res.K_c3 or 0) + 1)
    return (20 + _accumulator_bytes(res, n_ch=n_ch, itemsize=w) + int(res.n_windows) * per_window
            + (trial_bytes or 0))


def _free_device_bytes():
    """Free bytes of the first JAX device (``bytes_limit - bytes_in_use``), or None where the device reports no
    memory statistics (the CPU)."""
    try:
        st = jax.devices()[0].memory_stats()
    except Exception:
        st = None
    if not st or "bytes_limit" not in st:
        return None
    return int(st["bytes_limit"]) - int(st.get("bytes_in_use", 0))


def _recommended(per_block):
    """The batch of ``per_block`` ({batch: seconds per block}) with the highest walkers per second."""
    return max(per_block, key=lambda b: b / per_block[b])


def _sweep(per_block_of, cap, limit):
    """The pilot timed (``per_block_of(batch)`` -> seconds per block) at 4096 * 2^k walkers below ``cap`` and at ``cap``
    itself (``limit`` names what ``cap`` is), stopping at the first point whose rate is below the best so far.
    Returns ``({batch: seconds per block}, stopped_by)``."""
    sizes = [b for b in (4096 * 2 ** k for k in range(64)) if b < cap] + [cap]
    per, best = {}, 0.0
    for b in sizes:
        per[b] = per_block_of(b)
        rate = b / per[b]
        if rate < best:
            return per, "rate fell"
        best = rate
    return per, limit


def _profile(per_block, vb, res, max_batch, stopped_by, n_ch=0, *, itemsize, trial_bytes=0):
    """The :class:`WalkProfile` of the seconds per block ``per_block`` ({batch: seconds}), the verdict read at batch ``vb``:
    the seconds per block of 2B against those of B."""
    rates = {b: b * res.sub_steps / tt for b, tt in sorted(per_block.items())}
    plateau = max(rates.values())
    if 2 * vb in per_block:
        verdict = "under-filled" if per_block[2 * vb] < UNDERFILLED_DOUBLING * per_block[vb] else "saturated"
    else:
        verdict = "memory-bound" if (max_batch is not None and 2 * vb > max_batch) else "unresolved"
    return WalkProfile(walker_steps_per_s=rates, seconds_per_block={b: per_block[b] for b in sorted(per_block)},
                       plateau_walker_steps_per_s=plateau, batch_fraction_of_plateau=rates[vb] / plateau,
                       recommended_batch=int(_recommended(per_block)), stopped_by=stopped_by,
                       max_batch_memory=None if max_batch is None else int(max_batch),
                       bytes_per_walker=_device_bytes_per_walker(res, n_ch=n_ch, itemsize=itemsize, trial_bytes=trial_bytes),
                       memory_cap=("device free memory" if max_batch is not None
                                   else "unavailable: the device reports no memory statistics"),
                       verdict=verdict)


#: The timed calls of one pilot shape; the minimum of them is the shape's seconds.
PILOT_TIMED_CALLS = 3


def _pilot_seconds(call, clock=time.perf_counter):
    """Seconds of ``call()``: the minimum of ``PILOT_TIMED_CALLS`` timed calls made after one untimed call that holds
    the compile. The garbage collector is disabled around the timed calls and left in the state it was found in; a stall
    adds to a timing and never subtracts, so the minimum is the timing nearest the undisturbed call."""
    call()
    was_enabled = gc.isenabled()
    gc.disable()
    samples = []
    try:
        for _ in range(PILOT_TIMED_CALLS):
            t0 = clock()
            call()
            samples.append(clock() - t0)
    finally:
        if was_enabled:
            gc.enable()
    return min(samples)


def _fit_blocks(seconds, batch, max_blocks, *, min_blocks=1):
    """``(seconds_per_block, fixed_seconds_per_call, (n1, n2))`` of a ``batch`` from ``seconds(batch, blocks)``, the
    minimum of ``PILOT_TIMED_CALLS`` timed calls of each shape after one untimed call that holds the compile. The
    shortest valid length is ``min_blocks``. The second starts at twice that length and doubles until
    ``t(n2) >= 2 t(n1)``, at most ``max_blocks``."""
    n1 = min_blocks
    t1 = seconds(batch, n1)
    if max_blocks == n1:
        return t1 / n1, 0.0, (n1, n1)
    n2 = min(2 * n1, max_blocks)
    t2 = seconds(batch, n2)
    while t2 < 2 * t1 and n2 < max_blocks:
        n2 = min(2 * n2, max_blocks)
        t2 = seconds(batch, n2)
    per = (t2 - t1) / (n2 - n1)
    if per <= 0:                                  # the blocks were lost in the timing noise: the longer call is the bound
        per = t2 / n2
    return per, max(t1 - n1 * per, 0.0), (n1, n2)


def _walk_cost_batch_kwargs(walk_kwargs, n_walkers, batch):
    """Return keywords for the first ``batch`` walkers and whether the caller supplied walker rows."""
    kwargs = dict(walk_kwargs)
    has_rows = False

    def prefix(name, values):
        nonlocal has_rows
        if not isinstance(values, (np.ndarray, jax.Array)):
            values = np.asarray(values)
        if not values.ndim or values.shape[0] != n_walkers:
            raise ValueError(f"walk_cost_per_walker_length: {name} requires {n_walkers} walker rows, "
                             f"got shape {values.shape}")
        has_rows = True
        return values[:batch]

    def prefix_nodes(name, nodes):
        from .physics import ObjectNodes
        if not isinstance(nodes, ObjectNodes):
            raise TypeError("object_nodes_type: object_nodes must be an ObjectNodes")
        return ObjectNodes(nodes.factors, nodes.fractions, nodes.seed, prefix(f"{name}.walkers", nodes.walkers))

    for name in ("r0", "permeability_factor", "field_mask", "start_voxel"):
        if kwargs.get(name) is not None:
            kwargs[name] = prefix(name, kwargs[name])
    if kwargs.get("object_nodes") is not None:
        kwargs["object_nodes"] = prefix_nodes("object_nodes", kwargs["object_nodes"])
    if kwargs.get("_pilot_only") is not None:
        request, keys, checks = kwargs["_pilot_only"]
        keys = prefix("_pilot_only.keys", keys)
        rows = {}
        for name in ("dwell0", "object_node_index", "permeability_factor"):
            values = getattr(request, name)
            if values is not None:
                rows[name] = prefix(f"_pilot_only.request.{name}", values)
        if request.object_nodes is not None:
            rows["object_nodes"] = prefix_nodes("_pilot_only.request.object_nodes", request.object_nodes)
        kwargs["_pilot_only"] = (request._replace(**rows), keys, checks)
    return kwargs, has_rows


def walk_cost(n_walkers, diffusivity, geometry, T_max, block_h=None, *, walker_batch_size=DEFAULT_WALKER_BATCH,
              backend=None, measure=False, **walk_kwargs):
    """What a trajectory walk costs, stated before it runs: a :class:`WalkCost`.

    It takes the arguments of :func:`_walk_geometry`, with its names and defaults, and costs that call: the
    request is resolved exactly as the walk resolves it (one code path: ``walk.sub_steps`` equals
    ``walk_cost(...).sub_steps``) and refused where the walk refuses. ``walk_kwargs`` are the walk's other keywords
    (``K``, ``block_order``, ``tiers``, ``sub_steps``, ``f_band``, ``kappa_MT``, ``dwell_time``, ``seed``,
    ``bounce_budget``, ``field_basis``, ``K_c3``, ``field_read_interval``, ``events_capacity``, ``r0``, ...); a keyword
    the walk does not take is refused. Per-walker inputs must have ``n_walkers`` rows
    (``walk_cost_per_walker_length``). A band the walk would derive by a pilot (``K_c3``), a buffer it would size by
    one (``events_capacity``) or a trial record whose slots it would size by one (``record_trials`` with ``slots=None``,
    :attr:`WalkCost.trial_record_bytes_per_walker`) is reported as None: the cost of a walk with those is stated once
    they are given. A stated record is counted in the dtype the walk holds it in (the accumulation dtype on the JAX
    kernels, the dtype a backend states).

    Parameters
    ----------
    n_walkers, diffusivity, geometry, T_max, block_h
        As :func:`_walk_geometry`. ``T_max`` scales the walker-steps linearly; the bands ``K`` set the
        accumulators' bytes per walker and the memory-limited batch, and, without ``f_band``, the band the step law
        resolves; ``block_h`` is the block when the band's own is not wanted.
    walker_batch_size : int or None
        Walkers per batch, default the walk's own. ``None`` finds the batch: with ``measure="profile"`` the pilot is
        timed at 4096 * 2^k walkers below ``min(n_walkers, the memory-limited batch)`` and at that cap, stopping at the
        first batch whose walker-steps per second is below the best so far; the batch is the one with the highest
        rate (:attr:`WalkProfile.recommended_batch`), which for a fixed walker count minimises the total time.
        Otherwise it is ``n_walkers`` capped by the memory-limited batch (one batch where it fits).
        ``WalkCost.walker_batch_rule`` says which. The memory-limited batch is the device's free memory over
        ``bytes_per_walker`` (no cap where the device reports no memory statistics).
    backend : str or Backend, optional
        The backend that would walk it (default the JAX kernels).
    measure : {False, True, "profile"}
        ``True`` walks the real batch (``min(walker_batch_size, n_walkers)`` walkers) on the real device and backend and
        times it at two pilot lengths, each the minimum of ``PILOT_TIMED_CALLS`` timed calls of its shape after one untimed
        call that holds the compile; the collector is collected once before the pilot and held off around the timed calls:
        :attr:`WalkCost.measured`. The walk is the production program, with every per-walker input sliced
        to the same prefix of the caller's walkers. A timed call includes seeding, setup, the walk and the transfer
        to the host. Only the walk grows with the blocks; the rest is paid once per call, so one pilot
        length would multiply that fixed part by every block of the walk and flatten the rate curve. The pilot is
        therefore timed at the shortest valid length n1 (usually one block) and at n2 blocks, starting at twice n1 and
        doubling until ``t(n2) >= 2 t(n1)``, at most the walk's own blocks. Both pilots keep the block, stated bands
        and step. Any band or cadence left to a field pilot is derived on the timed shape.
        For multi-window walks and inputs tied to the duration (field calibration, trial records or segments), the
        pilot times the full duration and reports the time per block including setup. Otherwise the seconds per
        block are ``(t(n2) - t(n1)) / (n2 - n1)``, and the fixed part is ``t(n1) - n1 * seconds_per_block``.
        The projection is ``walker_batches * (fixed + seconds_per_block * n_blocks)``.
        ``"profile"`` also times the pilot over the batch sizes above -- the sweep for a batch not given, else
        B/2, B, 2B and 4B for the given B (the larger sizes only where memory and supplied walker rows permit) -- and
        rates every batch by its seconds per block: :attr:`WalkCost.profile`. Its verdict asks whether more walkers
        are nearly free at the walk's batch B, with seconds per block at 2B under :data:`UNDERFILLED_DOUBLING`
        = 1.2 x those of B. The doubling is timed when memory and supplied walker rows permit.

    Returns
    -------
    WalkCost
    """
    import inspect
    unknown = set(walk_kwargs) - set(inspect.signature(_walk_geometry).parameters)
    if unknown:
        raise TypeError(f"walk_cost got keywords _walk_geometry does not take: {sorted(unknown)}")
    n_walkers = int(n_walkers)
    kw, has_rows = _walk_cost_batch_kwargs(walk_kwargs, n_walkers, n_walkers)
    walk_defaults = {k: p.default for k, p in inspect.signature(_walk_geometry).parameters.items()}
    arg = lambda k: kw[k] if k in kw else walk_defaults[k]                 # the walk's own default: one copy of it
    be = resolve_backend(backend)
    name = JAX if be is None else str(be.name)
    acc = _refuse_accumulation_dtype(arg("accumulation_dtype"), be, name)
    itemsize = acc.itemsize
    trial_bytes = _trial_record_bytes(arg("record_trials"), _trial_record_dtype(arg("record_trials"), acc, be, name))
    from ..spec.build import as_geometry
    from ..fields.hollow_cylinder import HollowCylinderField
    with _bounce_budget_override(geometry, arg("bounce_budget")):
        geometry = as_geometry(geometry)
        fb = arg("field_basis")
        res = _resolve_walk(geometry, diffusivity, T_max, block_h, tiers=arg("tiers"),
                            sub_steps=arg("sub_steps"), kappa_MT=arg("kappa_MT"),
                            dwell_time=arg("dwell_time"), f_band=arg("f_band"), seed=arg("seed"),
                            enforce_compartment=arg("enforce_compartment"),
                            field_basis=fb, K=arg("K"), block_order=arg("block_order"),
                            window_T=arg("window_T"), K_c3=arg("K_c3"), field_read_interval=arg("field_read_interval"),
                            events_capacity=arg("events_capacity"), raw_subset=arg("raw_subset"), envelope=arg("envelope"),
                            segments=arg("segments"))
        read = fb.read if isinstance(fb, HollowCylinderField) else None
        weighted_columns, signed_partition = None, False
        if arg("field_weights") is not None:
            from ..fields.weighted import weight_matrix, partition_weights

            matrix = weight_matrix(arg("field_weights"))
            partition = arg("field_partition")
            unsigned = partition_weights(matrix, partition)
            weighted_columns = matrix.shape[1]
            signed_partition = unsigned is not None and np.any(matrix[:, partition] < 0)
        n_ch = _cost_field_channels(0 if fb is None else len(fb.channel_names), weighted_columns, signed_partition, be,
                                    hybrid_field=read == "near_far")
        if be is not None:
            res = res._replace(request=res.request._replace(field=fb))          # the basis the walk reads, as handed to it
            refusal = None if weighted_columns is None else weighted_field_refusal(
                be, name, weighted_columns, signed_partition=signed_partition, hybrid=read == "near_far")
            if refusal is None:
                refusal = _backend_refusal(be, name, res, geometry)
            if refusal:
                raise ValueError(refusal)
        free = _free_device_bytes()
        max_batch = None if free is None else max(1, free // _device_bytes_per_walker(res, n_ch=n_ch, itemsize=itemsize, trial_bytes=trial_bytes))
        given = walker_batch_size is not None
        batch = int(walker_batch_size) if given else min(int(n_walkers), max_batch or int(n_walkers))
        cost = _cost_of(res, geometry, n_walkers, batch, name,
                        batch_rule="given" if given else "n_walkers capped by memory", n_ch=n_ch, itemsize=itemsize,
                        trial_bytes=trial_bytes, weighted_columns=weighted_columns, signed_partition=signed_partition,
                        hybrid_field=read == "near_far")
        cost = dataclasses.replace(cost, field_source_read=read)
    if measure:
        gc.collect()
        max_blocks = cost.n_blocks
        min_blocks = max(res.K + 1 if res.block_order == 0 else 1, res.K_c3 if res.K_c3 is not None else 1)
        if res.n_windows > 1 or any(arg(k) is not None for k in ("field_calibration", "record_trials", "segments")):
            min_blocks = max_blocks
        if min_blocks > max_blocks:
            raise ValueError(f"K_c3={res.K_c3} exceeds the walk's {max_blocks} blocks")
        kw.update(sub_steps=res.sub_steps, f_band=res.f_band, K=res.K, block_order=res.block_order)

        def seconds(b, blocks):
            """Seconds of this shape: the minimum of ``PILOT_TIMED_CALLS`` timed calls after one untimed call that holds the compile."""
            k, _ = _walk_cost_batch_kwargs(kw, n_walkers, b)
            duration = T_max if blocks == max_blocks else blocks * res.block_h
            walk = lambda: _walk_geometry(b, diffusivity, geometry, duration, res.block_h,
                                                 walker_batch_size=b, backend=backend, **k)
            return _pilot_seconds(walk)

        fits = {}

        def fit(b):
            if b not in fits:
                fits[b] = _fit_blocks(seconds, b, max_blocks, min_blocks=min_blocks)
            return fits[b]

        per_block_of = lambda b: fit(b)[0]
        available = n_walkers if has_rows else None
        profile = None
        if measure == "profile" and not given:
            limits = {"memory": max_batch, "n_walkers": n_walkers}
            limit = min((k for k, v in limits.items() if v is not None), key=lambda k: limits[k])
            per, stopped = _sweep(per_block_of, limits[limit], limit)
            B = _recommended(per)
            if 2 * B not in per and (max_batch is None or 2 * B <= max_batch) and (available is None or 2 * B <= available):
                per[2 * B] = per_block_of(2 * B)
            profile = _profile(per, B, res, max_batch, stopped, n_ch=n_ch, itemsize=itemsize, trial_bytes=trial_bytes)
            cost = dataclasses.replace(cost, walker_batch_size=int(B), walker_batch_rule="recommended by the sweep",
                                       walker_batches=-(-int(n_walkers) // int(B)))
        else:
            B = cost.walker_batch_size
            per_block_of(B)
            if measure == "profile":
                per = {B: per_block_of(B)}
                if B // 2 >= 1:
                    per[B // 2] = per_block_of(B // 2)
                for m in (2, 4):
                    if (max_batch is not None and m * B > max_batch) or (available is not None and m * B > available):
                        break
                    per[m * B] = per_block_of(m * B)
                profile = _profile(per, B, res, max_batch, "given", n_ch=n_ch, itemsize=itemsize,
                                   trial_bytes=trial_bytes)
        ps, fixed, pilot = fit(B)
        measured = WalkMeasured(batch=int(B), pilot_blocks=pilot, seconds_per_block=ps, fixed_seconds_per_call=fixed,
                                seconds_per_walker_step=ps / (B * res.sub_steps),
                                projected_s=cost.walker_batches * (fixed + ps * max_blocks))
        cost = dataclasses.replace(cost, measured=measured, profile=profile)
    return cost


def _domain_bound_fractions(geometry, kappa_MT, dwell_time, r0):
    """``(n,)`` float32: the equilibrium bound fraction of each walker's water domain at its start ``r0``
    (:func:`~dmipy_sim.engine.mt.equilibrium_domains`), the domain read from ``classify_position``: the lumen of the
    cylinder that holds it when that lumen is a domain of its own, else the exterior. A walker that starts in a
    sheath or in a domain holding no seeded water is refused by name."""
    from . import mt as _mt
    table = _mt.equilibrium_domains(geometry, kappa_MT, dwell_time)
    if table.domains is None:
        raise ValueError(f"equilibrate_binding='fast': {table.reason}")
    n_ids = 2 * int(geometry.N_max) + 1
    lookup = np.full(n_ids, np.nan)                       # encoded id -> P of its domain; NaN: no domain
    for d in table.domains:
        if "extra" in d["pools"]:
            lookup[0] = d["p_eq"]
        for k in d["cylinders"]:
            lookup[k + 1] = d["p_eq"]
    enc = np.asarray(jax.vmap(geometry.classify_position)(jnp.asarray(r0)))
    P = lookup[enc]
    if np.any(np.isnan(P)):
        bad = np.unique(enc[np.isnan(P)])
        raise ValueError(f"equilibrate_binding='fast': {int(np.isnan(P).sum())} walkers start in compartments "
                         f"{bad.tolist()} (encoded ids), which are not in a water domain of the seeded walkers "
                         f"(a sheath, or a lumen of an unseeded pool): their equilibrium is not stated; use 'burnin'")
    return jnp.asarray(P.astype(np.float32))


def _compact_events(n, steps, labels, dt_sim):
    """One batch's events buffers ``(n (nb,), steps (nb, cap), labels (nb, cap))`` as the host's list: ``(counts,
    t (float64, seconds), label (int8))`` of the first ``n`` entries per walker, exact in time (``step x dt_sim``)."""
    n = np.asarray(n, np.int64); steps = np.asarray(steps); labels = np.asarray(labels)
    cap = steps.shape[1] if steps.ndim == 2 else 0
    keep = np.minimum(n, cap)
    mask = np.arange(cap)[None, :] < keep[:, None]
    return keep, np.asarray(steps[mask], np.float64) * float(dt_sim), np.asarray(labels[mask], np.int8)


def _jax_field_pilot(call, indices, checks, dt_sim, keep_means):
    """Per-walker fine-read QV and trapezoid checks from the JAX walk kernels."""
    got, _, _, _ = call(indices, None, keep_means, 0, None, (1, float(dt_sim), checks, False))
    return got


def _jax_field_pilot_for_request(request, checks, r0=None, keys=None, *, call=None, indices=None, keep_means=True):
    """Run the JAX field pilot on the request's block grid, using its prepared kernel when supplied.

    Given explicit starts and keys, return the three arrays of the backend pilot interface.
    """
    if call is not None:
        return _jax_field_pilot(call, indices, checks, request.dt_sim, keep_means)
    got = _walk_geometry(
        len(r0), request.diffusivity, request.geometry, request.T, request.block_h,
        tiers="all" if request.record else (), sub_steps=request.sub_steps, K=request.K,
        block_order=request.m, window_T=request.T_window, field_basis=request.field,
        seed=request.seed, r0=r0, require_gpu=False, walker_batch_size=len(r0),
        kappa_MT=request.kappa_MT_over_D * request.diffusivity, dwell_time=request.dwell_time,
        permeability_factor=request.permeability_factor, object_nodes=request.object_nodes, coin_bits=request.coin_bits,
        _pilot_only=(request, keys, checks),
    )
    return dict(fs=got["fs"].astype(np.float32), qv_d=got["qv_d"].astype(np.float64),
                chk=got["chk"].astype(np.float64).reshape(
                    len(r0), request.n_windows, 2, len(checks), len(request.field.channel_names)))


def field_pilot_on_backend(backend, request, r0, keys, checks):
    """Return the backend's fixed-step pilot arrays after checking the shapes and dtypes."""
    name = str(backend.name)
    pilot = getattr(backend, "field_pilot", None)
    if not callable(pilot):
        raise ValueError(f"backend {name!r} must implement field_pilot(request, r0, keys, checks)")
    stats = pilot(request, r0, keys, checks)
    if not isinstance(stats, Mapping):
        raise ValueError(f"backend {name!r} field_pilot must return a mapping with fs, qv_d and chk")
    n, n_win, n_ch = len(r0), request.n_windows, len(request.field.channel_names)
    expected = {
        "fs": ((n, request.n_blocks + 1, n_ch), np.dtype("float32")),
        "qv_d": ((n, n_win, n_ch), np.dtype("float64")),
        "chk": ((n, n_win, 2, len(checks), n_ch), np.dtype("float64")),
    }
    arrays = {}
    for key, (shape, dtype) in expected.items():
        if key not in stats:
            raise ValueError(f"backend {name!r} field_pilot returned no {key!r} array")
        try:
            arr = np.asarray(stats[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"backend {name!r} field_pilot returned an invalid {key!r} array") from exc
        if arr.shape != shape or arr.dtype != dtype:
            raise ValueError(f"backend {name!r} field_pilot returned {key!r} with shape {arr.shape} and dtype "
                             f"{arr.dtype}; expected shape {shape} and dtype {dtype}")
        arrays[key] = arr
    return arrays


def _permeability_factor(factor, n_walkers, geometry, kappa_MT, backend_name, capabilities):
    """``(values, record)`` of a walk's ``permeability_factor``: the float32 ``(n_walkers,)`` device array and the
    record the walk states, or ``(None, None)`` for ``None``; refused by name where the walk cannot take it, a backend
    whose ``capabilities`` do not include :data:`~.backends.PERMEABILITY_FACTOR`."""
    if factor is None:
        return None, None
    if PERMEABILITY_FACTOR not in capabilities:
        raise ValueError(f"permeability_factor: the backend {backend_name!r} does not declare that it walks a "
                         f"permeability per walker (capability {PERMEABILITY_FACTOR!r}); it walks every walker at the "
                         f"geometry's stated permeability")
    if kappa_MT > 0.0:
        raise ValueError("permeability_factor: a permeability per walker is not walked with MT binding (kappa_MT > 0)")
    gap = geometry.permeability_factor_gap()
    if gap is not None:
        raise ValueError(f"permeability_factor: {gap}")
    given = np.asarray(factor)
    if given.dtype.kind != "f":
        raise TypeError(f"permeability_factor is a float array of one factor per walker, got dtype {given.dtype}")
    if given.shape != (int(n_walkers),):
        raise ValueError(f"permeability_factor holds one factor per walker: shape ({int(n_walkers)},), got {given.shape}")
    values = given.astype(np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("permeability_factor: every factor is finite; got a NaN or an infinite value")
    if np.any(values < 0.0):
        raise ValueError(f"permeability_factor: a factor is a fraction of the stated permeability, in [0, 1]; got "
                         f"{float(values.min())!r}")
    if np.any(values > 1.0):
        raise ValueError(f"permeability_factor: a factor is at most 1, got {float(values.max())!r}: the walk's step and "
                         f"its event capacity are sized at the geometry's stated permeability, the largest a walker can "
                         f"have; state the largest permeability in the geometry and the others as factors below 1")
    record = dict(rule=geometry.permeability_factor_rule(), values="CoefficientWalk.permeability_factor",
                  dtype="float32", n=int(n_walkers), given_dtype=given.dtype.name)
    return jnp.asarray(values), record


class _NodesResolved(NamedTuple):
    """A walk's object nodes as the walk reads them (:func:`_object_nodes`)."""
    table: object        #: the :class:`~.physics.ObjectNodeTable` the wall kernel closes over
    mask: np.ndarray     #: ``(n_walkers,)`` bool, the walkers that draw a node per object
    keys: np.ndarray     #: ``(n_walkers, 4)`` uint32 each walker's node key (:func:`~.physics.object_node_keys`)
    echo: object         #: the :class:`~.physics.ObjectNodes` the walk returns
    record: dict         #: ``work["object_nodes"]``


def _object_nodes(object_nodes, n_walkers, geometry, kappa_MT, backend_name, capabilities, factor, first_walker):
    """The walk's object nodes (:class:`_NodesResolved`), or None for ``None``; refused by name (``object_nodes_*``)
    where the walk cannot take them, before any walk. ``factor`` is the caller's ``permeability_factor`` as given (None,
    or the array), which must be exactly 1.0 on every walker under the mask, compared before any cast."""
    from .physics import ObjectNodes, OBJECT_NODES_MAX, check_object_node_fractions, object_node_keys, object_node_table
    if object_nodes is None:
        return None
    if not isinstance(object_nodes, ObjectNodes):
        raise TypeError(f"object_nodes_type: object_nodes is an ObjectNodes(factors, fractions, seed, walkers) "
                        f"(dmipy_sim.engine.physics.ObjectNodes); got {type(object_nodes).__name__}")
    if OBJECT_NODES not in capabilities:
        raise ValueError(f"object_nodes_backend: the backend {backend_name!r} does not declare that it walks a "
                         f"permeability node per (walker, object) (capability {OBJECT_NODES!r})")
    if kappa_MT > 0.0:
        raise ValueError("object_nodes_mt_binding: object nodes are not walked with MT binding (kappa_MT > 0)")
    gap = geometry.permeability_factor_gap()
    if gap is not None:
        raise ValueError(f"object_nodes_geometry: {gap}")
    fac = np.asarray(object_nodes.factors)
    if fac.dtype != np.float32 or fac.ndim != 1 or not 1 <= fac.shape[0] <= OBJECT_NODES_MAX:
        raise ValueError(f"object_nodes_factors: factors is a (K,) float32 array, K in 1..{OBJECT_NODES_MAX}; got "
                         f"{fac.dtype} of shape {fac.shape}")
    if not np.all(np.isfinite(fac)) or np.any(fac < 0.0) or np.any(fac > 1.0):
        raise ValueError(f"object_nodes_factors: every factor is a fraction of the stated permeability, finite and in "
                         f"[0, 1] (the walk's step and event capacity are sized at the stated permeability); got "
                         f"[{float(np.nanmin(fac))!r}, {float(np.nanmax(fac))!r}]")
    K = int(fac.shape[0])
    frac = np.asarray(object_nodes.fractions)
    if frac.dtype != np.float64 or frac.shape != (K,):
        raise ValueError(f"object_nodes_fractions: fractions is a ({K},) float64 array, one per factor; got "
                         f"{frac.dtype} of shape {frac.shape}")
    check_object_node_fractions(frac)            # the one rule (physics.OBJECT_NODE_FRACTIONS_RULE)
    seed = object_nodes.seed
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2 ** 64:
        raise ValueError(f"object_nodes_seed: seed is an integer in [0, 2^64); got {seed!r}")
    mask = np.asarray(object_nodes.walkers)
    if mask.dtype != np.bool_ or mask.shape != (int(n_walkers),):
        raise ValueError(f"object_nodes_walkers: walkers is a ({int(n_walkers)},) bool array, one per walker; got "
                         f"{mask.dtype} of shape {mask.shape}")
    if factor is not None:                       # the caller's values, before any cast
        on_fac = np.asarray(factor)[mask]
        if np.any(on_fac != 1.0):
            raise ValueError(f"object_nodes_factor_conflict: a walker under the object nodes' mask has the "
                             f"permeability_factor 1.0 exactly (its node's factor is its permeability); "
                             f"{int(np.sum(on_fac != 1.0))} of them have another")
    seed = int(seed)
    echo = ObjectNodes(factors=fac.copy(), fractions=frac.copy(), seed=seed, walkers=mask.copy())
    record = dict(rule=geometry.object_nodes_rule(), seed=seed, K=K, n=int(n_walkers),
                  n_per_object=int(mask.sum()), realised_fractions=[float(x) for x in echo.realised_fractions])
    return _NodesResolved(object_node_table(fac, frac), mask.copy(), object_node_keys(seed, first_walker, n_walkers),
                          echo, record)


def _merge_halves(lo, hi, *, optional=()):
    """Join the results of the two halves of an out-of-memory batch, every column both produced and in walker order.

    Each result is ``(got, illegal, work, n_dev)``. A column is joined by its kind: an array is concatenated along the
    walkers, a tuple (the compacted events) member by member, an ``ev_max_*`` count by its maximum. A column one half
    has and the other lacks is refused by name -- except the ``optional`` keys (a selection group holding no walker of
    a half has no rows there), which join the halves that hold them. A column of another kind is refused, never
    dropped."""
    (got_lo, bad_lo, work_lo, dev_lo), (got_hi, bad_hi, work_hi, dev_hi) = lo, hi
    optional = set(optional)
    missing = sorted(map(str, (set(got_lo) ^ set(got_hi)) - optional))
    if missing:
        raise ValueError(f"the halves of an out-of-memory batch returned different columns: {missing} "
                         f"is in only one of them; the merge carries every column both halves produce and drops none")
    got: dict = {}
    for key in (*got_lo, *(k for k in got_hi if k not in got_lo)):
        pieces: list = [part[key] for part in (got_lo, got_hi) if key in part]
        if isinstance(key, str) and key.startswith("ev_max_"):
            got[key] = max(int(x) for x in pieces)
        elif all(isinstance(x, tuple) for x in pieces):
            got[key] = tuple(np.concatenate(members, axis=0) for members in zip(*pieces))
        elif all(isinstance(x, np.ndarray) for x in pieces):
            got[key] = np.concatenate(pieces, axis=0)
        else:
            raise ValueError(f"the halves of an out-of-memory batch returned a column {key!r} of kind "
                             f"{sorted({type(x).__name__ for x in pieces})} that the merge cannot join")
    if (work_lo is None) != (work_hi is None):
        raise ValueError("the halves of an out-of-memory batch returned a work record in only one of them")
    work = None
    if work_lo is not None:
        # the counts the walk sums (hits, crossings, exhausted steps): a half's total is added to the other's
        counts = []
        for x, y in zip(work_lo[:3], work_hi[:3]):
            if (x is None) != (y is None):
                raise ValueError("the halves of an out-of-memory batch counted a work column in only one of them")
            counts.append(None if x is None else np.asarray(int(np.asarray(x, np.int64).sum()) + int(np.asarray(y, np.int64).sum())))
        work = tuple(counts)
    return got, bad_lo + bad_hi, work, dev_lo + dev_hi


def _step_length_float32(diffusivity, dt_sim):
    """``sqrt(6 D dt)`` as the float32 the walk's step scale is, in host arithmetic (numpy), with no JAX call.

    Bitwise the float32 ``jnp.float32(jnp.sqrt(6.0 * D * dt))`` it replaces: the product is a Python float, which JAX
    turns into a float32 before the square root (an IEEE correctly rounded operation on both sides)."""
    return np.float32(np.sqrt(np.float32(6.0 * diffusivity * dt_sim)))


def _walk_geometry(
    n_walkers: int,
    diffusivity: float,
    geometry,
    T_max: float,
    block_h: float = None,
    seed: int = 42,
    walker_batch_size: int = DEFAULT_WALKER_BATCH,
    tiers="all",
    sub_steps: int = None,
    require_gpu=None,
    r0=None,
    kappa_MT: float = 0.0,
    dwell_time: float = 0.0,
    equilibrate_binding="burnin",
    K: int = None,
    block_order: int = None,
    window_T: float = None,
    raw_subset: int = 0,
    enforce_compartment: bool = False,
    field_basis=None,
    K_c3: int = None,
    field_read_interval: float = None,
    events_capacity: int = None,
    envelope=None,
    bounce_budget: int = None,
    f_band: float = None,
    backend="jax",
    field_target_floor: float = None,
    drop_pool_changes: bool = False,
    field_pilot: str = None,
    first_walker: int = 0,
    accumulation_dtype: str = "float32",
    record_trials=None,
    coin_bits=32,
    segments=None,
    permeability_factor=None,
    object_nodes=None,
    _trial_device=None,
    field_calibration=None,
    walker_rule=None,
    field_weights=None,
    field_partition=None,
    field_mask=None,
    field_voxel_thresholds=None,
    field_selections=None,
    field_sketch=None,
    field_sketch_table=None,
    start_voxel=None,
    _measure_read=False,
    _measure_pilot_walkers=None,
    _calibration_spec=None,
    _pilot_only=None,
):
    """Walk the spins ONCE and keep, per walker, the bands a replay pack stores: the producer of the replay path.

    Unlike :func:`simulate`, this applies NO gradient waveform: it keeps every walker's path as its exact start and
    end and the ``K`` sine bands of the bridge between them (the cumulative boundary local time in the same form, the
    field read along the path as cosine modes), accumulated while the walk runs (:mod:`dmipy_sim.engine.accumulate`),
    so any waveform / relaxation hypothesis is applied afterwards from the coefficients
    (:func:`~dmipy_sim.replay.bank.build_replay_pack`). This is the walk-once half of the replay invariant (the bands
    depend only on ``geometry, diffusivity, seed``).

    The walk runs in blocks of ``h``: the band's own (:func:`~dmipy_sim.engine.accumulate.block_length`: ``omega_K h =
    0.8`` at the top band ``omega_K = pi K / T``, a whole number of blocks of one step count each; 100 us at K = 256
    over 100 ms) unless ``block_h`` gives one. Inside a block the steps add the moments of their increments about the
    block's centre (order :data:`~dmipy_sim.engine.accumulate.BLOCK_ORDER` = 3 by default) and every ring of blocks is
    projected onto the cosine basis (:func:`~dmipy_sim.replay.compression.block_table`) into a level-2 accumulator of
    ``accumulation_dtype``; at the end of a window the projections become the bridge's bands by integration by parts
    (:func:`~dmipy_sim.replay.compression.cosine_band_scale`). Nothing is stored per block but the ``raw_subset``; a
    walker's device and host bytes do not grow with the block count. A walk longer than one storage window
    (``window_T``, 100 ms) is accumulated window by window (RPK.md 4.3).

    A walk whose walkers can change pool (a permeable wall, MT binding) keeps the occupancy as EVENTS, ``(t, label)``
    at every change, exact in the walk's own time, in a per-walker buffer of ``events_capacity`` entries sized by a
    pilot of :data:`~dmipy_sim.engine.accumulate.PILOT_WALKERS` walkers (the largest count reached, with
    :data:`~dmipy_sim.engine.accumulate.EVENTS_MARGIN`) unless given, and refused by name on overflow; an impermeable
    walk keeps one label per walker. The MT bound column keeps its bind / unbind events the same way.

    Sub-stepping: :func:`dmipy_sim.engine.physics.resolve_sub_steps` chooses the steps per block from the geometry's
    length scales, the channels recorded (the surface criterion when the surface channel is recorded, the binding
    criterion when ``kappa_MT > 0``) and the band ``K / (2 T)`` (``f_band`` overrides it), the same dispatch the fused
    engine uses. The walk states its cost before it starts: :func:`walk_cost` states the same resolution as a
    :class:`WalkCost`, and the walk writes it as the ``cost`` row of its run.

    Parameters
    ----------
    n_walkers : int
        Total number of walkers.
    diffusivity : float
        Diffusion coefficient in m²/s.
    geometry : Geometry
        Boundary geometry (a :class:`~dmipy_replay.spec.substrate.SubstrateSpec` too).
    T_max : float
        Total simulation duration in seconds.
    block_h : float, optional
        The block length (s) in place of the band's own.
    seed : int
        The seed whose walkers are walked: walker ``i`` of a seed is a function of the seed and ``i`` alone
        (:func:`~dmipy_sim.engine.physics.seed_walkers`).
    first_walker : int
        The index of the walk's first walker in its seed (0): the walk is the walkers ``first_walker ..
        first_walker + n_walkers - 1``, so walks of contiguous ranges joined in order
        (:func:`~dmipy_sim.coefficient_walk.join_walks`) are the walk of their union. What a walk derives from its own
        walkers -- the events buffer's and the field's pilots, the MT burn-in's length -- is the walk's: a walk
        partitioned into pieces states them (``events_capacity``, ``K_c3``, ``field_read_interval``), and an MT
        burn-in is refused for a walk that does not start at the seed's first walker.
    walker_batch_size : int
        Number of walkers per batch.  Reduce if OOM (the batch loop also auto-halves on an OOM exception).
    tiers : {"all", ()}
        Which replay tiers the walk records beyond the positions. ``"all"`` (default) records every
        channel the geometry supports -- the boundary local time (surface relaxivity, rho/D = 1) and
        the compartment occupancy (per-compartment T2/T1); with ``kappa_MT > 0`` also the bound
        column. ``()`` records positions only, a cheaper walk (no surface sub-step criterion) for a
        gradient-only replay.
    require_gpu : {None, True, False}
        GPU guard against a silent CPU fallback.  ``True`` raises if no GPU is
        visible; ``False`` opts out; ``None`` (default) warns for large CPU runs.
    r0 : array-like of shape (n_walkers, 3), optional
        Caller-supplied seed positions in metres, in the geometry's own frame;
        ``geometry.init_positions()`` is skipped. Starts that contradict the pool the geometry declares
        are refused by name before the walk (:func:`dmipy_sim.geometry.initial_positions`).
    kappa_MT : float
        Magnetization-transfer surface reactivity (m/s): ``> 0`` binds free water at the walls (the myelin walls of a
        ``PackedMyelinatedCylinders``, the wall of any geometry with ``has_walls``) and records the bound column's
        bind / unbind events. At ``kappa_MT = 0`` the walk is the plain one.
    dwell_time : float
        Mean bound-pool residence time (s); must be ``> 0`` when ``kappa_MT > 0``.
    equilibrate_binding : {'burnin', 'fast', 'off'}
        How the bound pool reaches thermal-equilibrium occupancy before t=0 (MT only);
        see :func:`dmipy_sim.engine.mt.resolve_equilibrate_mode`.
    K : int, optional
        The bands per axis and channel per window; the storage band by default
        (:data:`~dmipy_sim.engine.accumulate.STORAGE_BAND_HZ`, K = 256 per 100 ms).
    block_order : int, optional
        The order ``m`` of the block table, 0..3 (:data:`~dmipy_sim.engine.accumulate.BLOCK_ORDER` = 3): the
        quadrature error :func:`~dmipy_sim.replay.compression.quadrature_rel` (at the derived block 1.3e-7 of the top
        band's phase variance; at ``m = 0`` the block ends' DST-I read in the continuous normalisation).
    window_T : float, optional
        The storage window (s) a longer walk is accumulated in; :data:`~dmipy_sim.replay.bank.WINDOW_T` by default.
    raw_subset : int
        Keep the first ``raw_subset`` walkers' positions, contact, pool label and bound state at every block end and
        their field reads at the walk's read instants beside the coefficients, as plain arrays
        (``CoefficientWalk.raw_positions``, ``raw_boundary``, ``raw_compartment``, ``raw_bound``, ``raw_field``):
        the opt-in raw output, for a measured certificate, a visualisation or a dense oracle.
    field_basis : FieldGrid or HollowCylinderField, optional
        A susceptibility field basis the walk reads on the device (``device_read``): a raster
        (:class:`~dmipy_sim.fields.susceptibility_field.FieldGrid`) or the closed form of parallel hollow cylinders
        (:class:`~dmipy_sim.fields.hollow_cylinder.HollowCylinderField`), which the walk
        reads itself at the kernel's position (a periodic grid wraps) every ``field_read_interval`` seconds, the
        trapezoid of consecutive reads accumulated onto ``K_c3 + 1`` cosine modes per window
        (``CoefficientWalk.field_coeffs``), what the pack's field channel stores. A strand basis is read by
        :func:`~dmipy_sim.engine.adaptive.simulate_trajectories_adaptive`.
    field_weights : (n_sources, C) float array, optional
        Signed weights in hollow-cylinder source order. For the selected connected walkers the kernel stores
        the field's real and imaginary cosine modes in the same pass as the ordinary field. Supported by CPU JAX
        and backends declaring :data:`~dmipy_sim.engine.backends.WEIGHTED_FIELD` for the exact read. CPU JAX
        also reads fixed columns near/far with the ordinary field and evaluates key-dependent columns exactly.
    field_partition : sequence of int, optional
        Weight columns forming a partition by magnitude (exactly one entry of magnitude one per source).
        Their unsigned sum is checked against the ordinary field before encoding.
    field_mask : (n_walkers,) bool array, optional
        Explicit selection in input walker order for every weight column.
    field_voxel_thresholds : sequence of int, optional
        Select by the domain-separated SHA-256 prefix of the walker key against its start-voxel threshold.
        See :func:`dmipy_sim.fields.weighted.voxel_mask` for the byte format.
    field_selections : list of dict, optional
        Ordered groups with ``columns`` and a ``selector`` of ``"all"`` or ``{"g-subset/1": thresholds}``.
        Groups cover every weight column once. The magnitude-one partition lies in one group.
        Supply one of ``field_selections``, ``field_mask`` and ``field_voxel_thresholds`` with a weight matrix.
    field_sketch : dict, optional
        ``rule="salted-hash/1"``, ``G`` (1 to 64) and ordered bucket ``columns``. These columns must be zero
        in ``field_weights``, share a selection group and lie outside ``field_partition``. Their weights depend
        on the original walker key and source index. The remaining columns are fixed moments in P1, P2, ... order.
        ``rule="salted-hash/2"`` is one sketch per outer-radius quartile: ``G`` buckets per group, ``4 G`` ordered
        ``columns`` (group ``q``'s block ``columns[q G:(q + 1) G]``) and the three quartile ``edges``; every column
        of a block carries its group's 0/1 mask in ``field_weights`` (the blocks partition the sources), and the
        walk multiplies it by the walker's salted sign where the source's bucket is the column's. The masks and
        edges are checked against the field sources' outer radii. ``rule="salted-hash/3"`` uses the same
        source quartiles and applies the sign and bucket of the walker's salt group at every read. It
        requires ``S`` salt groups (1 to 256). See :mod:`dmipy_sim.fields.salted`.
    field_sketch_table : complex128 array, optional
        The plan's dimensionless far series with axes (cell, salt group, sketch column, power),
        in C order and little endian. Required for a routed ``salted-hash/3`` near/far read, along
        with ``group_rule`` and ``far_table_sha256`` in ``field_sketch``. The producer checks the dtype,
        shape and contiguity. The backend checks the bytes against the SHA-256 before walking.
    start_voxel : (n_walkers,) int array, optional
        C-order start-voxel labels for threshold selection.
    K_c3 : int, optional
        The field's band (modes per window). None derives it on a pilot of
        :data:`~dmipy_sim.engine.accumulate.PILOT_WALKERS` walkers that keeps its block means
        (:func:`~dmipy_sim.replay.bank.derive_field_band`: the first band whose codec error on the certificate's
        battery is within its floor); a fill inherits the certifying pack's.
    field_target_floor : float, optional
        The numerical error budget the derived field band is held to (the ``sigma_star`` of the pack the walk is
        built into, :func:`~dmipy_sim.replay.bank.build_replay_pack`): the band is the first whose codec error is
        within this budget whatever the walker count, and a budget no band reaches is refused
        (:func:`~dmipy_sim.replay.bank.derive_field_band`). None holds the band to the pilot's split-half floor
        scaled to the walk's walker count. It goes with a derived band: ``field_basis=`` given and ``K_c3`` None.
        ``CoefficientWalk.block["field_band"]["target_floor"]`` records it.
    drop_pool_changes : bool
        Ask the backend for the walkers of this IMPERMEABLE walk whose label changed (a walker that crossed a wall no
        crossing was granted at) instead of refusing the walk: they come back as ``CoefficientWalk.pool_changed`` and
        every other walker's coefficients are the walk's. The caller decides what to do with them
        (:func:`~dmipy_sim.walk` excludes them and records it). A permeable walk records its crossings as
        events and is refused this; the JAX kernels refuse it (they carry the label).
    field_read_interval : float, optional
        The interval (s) between the walk's reads of the field. None derives it from a pilot of
        :data:`~dmipy_sim.engine.accumulate.PILOT_WALKERS` walkers that reads every step
        (:func:`~dmipy_sim.engine.accumulate.field_read_of_pilot`: per pool the measured quadratic variation of the
        read series, the term ``v_read / 2`` at the floor at the envelope's ``B0`` and the spec's ``chi``, the finest
        over the pools; the trapezoid's constant measured per channel and the field band per pool on the same pilot);
        the walk reads every ``n`` steps within it and at every block end, the step itself when the rule asks for less
        (``CoefficientWalk.block["field_read"]`` records the rule, the pools and the constants, and the pack's
        certificate charges the term from the walk's own quadratic variation).
    field_pilot : str, optional
        The engine the field's pilot walks on: None the walk's own backend, ``"jax"`` the JAX kernels whatever the
        backend. Both accumulate the block means, the read series' quadratic variation and the trapezoid checks
        at the walk's own field read position every step. A native pilot requires the backend's
        :data:`~dmipy_sim.engine.backends.FIELD_PILOT` capability. A stated calibration reuses its measurements
        without running a pilot.
        ``CoefficientWalk.block["field_read"]["pilot_backend"]`` records which engine walked it.
    events_capacity : int, optional
        The events buffer per walker and column, in place of the pilot's.
    envelope : dict, optional
        The certificate settings (:func:`~dmipy_sim.replay.compression.certificate_settings`) the field read's ``B0``
        and the field band's pilot are derived at; the defaults otherwise.

    Returns
    -------
    CoefficientWalk
        The coefficients per window, the contact, the occupancy (one label per walker, with the events of a walk
        whose walkers change pool), the field modes, the quadratic variation per channel, the block record ``(h, m,
        rule, ...)``, the raw subset when asked, ``illegal_crossings`` and the work record.
    bounce_budget : int, optional
        The bounce budget of this walk in place of the geometry's derived one (``geometry.bounce_loop.budget``),
        set on the geometry for the walk and restored after it. The derived budget is the worst case a step can
        need; a smaller one is certified by the walk itself: ``work["exhausted_steps"]`` is the number of
        walker-steps whose budget ran out with path untested, zero meaning the trajectories of any larger budget
        bit for bit. :func:`certify_bounce_budget` sizes one from a pilot walk. Reported on every walk, counting
        or not; a walk with exhausted steps warns and :func:`~dmipy_sim.replay.bank.build_replay_pack` refuses it.
    backend : str or Backend
        Which execution of the physics walks: ``"jax"`` (the default, the kernels of this module), the name of
        an installed backend (the ``dmipy_sim.backends`` entry point), or a backend object. An unknown name is
        refused naming what is installed; a backend that does not implement this walk (an engine class, a
        tier, a wall) refuses by name, and the paths only the JAX kernels implement (the isolated myelinated
        cylinder, MT binding on a mesh's binding side or without the recorded channels, the compartment guard) are refused for any other
        backend rather than fallen back from, as are a walk of several storage windows, the packed myelinated class,
        a closed-form field read in the walk and the record of the membrane trials on a backend that does not declare
        :data:`~dmipy_sim.engine.backends.STORAGE_WINDOWS`, :data:`~dmipy_sim.engine.backends.PACKED_MYELINATED`,
        :data:`~dmipy_sim.engine.backends.FIELD_IN_WALK` or :data:`~dmipy_sim.engine.backends.TRIAL_RECORD`. A backend walks each batch in the coefficient form
        (:class:`~dmipy_sim.engine.backends.CoefficientBatch`: the bands it accumulated, its events, the raw
        subset's block ends) and the walk takes it as it takes its own, converting nothing; a backend that returns
        a walk of saves is refused by name. ``work["backend"]`` and the run record say which backend walked. See
        :mod:`dmipy_sim.engine.backends`.
    accumulation_dtype : {"float32", "float64"}
        The floating-point type the walk accumulates in: the moments of each block, their projection onto the cosine
        modes, the level-2 accumulator and each channel's quadratic variation (positions, contact and field), and so
        the dtype of ``position_coeffs``, ``qv_positions``, ``boundary_endpoint``, ``boundary_bands``,
        ``qv_boundary``, ``field_coeffs``, ``qv_field`` and ``qv_field_increments``. ``"float32"`` (the default) is
        the production precision; ``"float64"`` the reference precision of the SAME walk: the draws, the steps, the
        positions and the wall interaction stay float32, the same walkers to the bit, and each increment is formed in
        float64 from two float32 values, so the difference of the two calls is the float32 accumulation's rounding.
        ``"float64"`` needs JAX's x64 mode on in the calling process and is refused by name when it is off
        (:func:`~dmipy_sim.engine.accumulate.accumulation_dtype`), and on any backend but the JAX kernels.
        ``block["precision"]`` is the accumulators' dtype as the walk returned them; ``block["projection_precision"]`` is
        the dtype the projection product of a ring is formed in
        (:func:`~dmipy_sim.engine.accumulate.projection_precision`); a consumer reads the precision of the projection
        from it, not from ``accumulation``.
    coin_bits : int
        Membrane coin width, 32 by default or 64 for the packed and plain myelinated walls.
        JAX requires float64 for 64. The coin is independent of whether trial recording is enabled.
    record_trials : TrialRecordSpec, optional
        Record the walk's membrane trials at its plain walls (:mod:`dmipy_sim.trial_record`): per walker and per
        (object, time band) pair it met the trials, the granted trials and ``modes`` Chebyshev sums of the trials'
        overshoots, in the spec's ``slots`` per walker or the capacity a pilot of :data:`~dmipy_sim.engine.accumulate.PILOT_WALKERS`
        of the walk's walkers states (:func:`~dmipy_sim.trial_record.pilot_capacity`, stated in ``work["trial_slots"]``),
        returned as ``CoefficientWalk.trial_record``. None (the default) records nothing and the walk is
        the same program as before; with it, at the same counting (which the record turns on, ``Geometry.count_walls``),
        each step is the same arithmetic and the whole walk the same bits on the recording build (another JAX build may
        compile the two programs to positions that differ in the last bits: two valid walks of one law). The stated bytes
        per walker are those of the record returned: in the walk's accumulation dtype on the JAX kernels, in the dtype
        a backend declares otherwise. Refused by name: a geometry with no plain wall, a backend that
        does not declare :data:`~dmipy_sim.engine.backends.TRIAL_RECORD`, a backend that declares it but states no
        ``Backend.trial_sum_dtype`` or one other than ``'float32'`` or ``'float64'`` (before the run starts), the MT
        burn-in (``equilibrate_binding='burnin'``: a recorded walk's start is common to
        every reweighted read), a field channel whose ``K_c3`` or ``field_read_interval`` a pilot of this walk would
        choose, band edges that do not run from 0 to ``T_max`` or miss a storage window's boundary, slots above
        :data:`~dmipy_sim.trial_record.MAX_BYTES_PER_WALKER` bytes per walker (with the record's own item size, before
        any batch is walked), a walker that met more (object, band)
        pairs than the slots (after the walk, with the largest count and a suggested capacity; no trial is dropped),
        a batch whose ``S`` is of another dtype than the backend declared (on every batch), and a walk in which a
        trial's overshoot exceeded its object's bound (after the walk, never clipped).
    segments : sequence of (a, b), optional
        Time segments (s, on the walk's clock from its first step) whose rows the walk accumulates beside the bands:
        per walker and segment ``int_a^b (x(t) - x(0)) dt`` per axis (m s), ``x(0)`` the walker's start, as the sum
        ``sum_i w(t_i) dx_i`` over the walk's own steps with the weight ``w(t) = (b - max(a, t))_+`` at each step's
        midpoint (:func:`~dmipy_sim.engine.accumulate.segment_table`, projected by its own
        :func:`~dmipy_sim.engine.accumulate.ring_projection`; in a window after the first, the earlier windows'
        displacement enters through the weight's constant ``b - a``). By parts this is the trapezoid of the walker's
        positions at every step over the segment, ``x`` linear between steps: no band enters it, so the rows carry no
        band truncation and no block quadrature. They are the integral of the walk as stepped, not of continuous
        Brownian motion: the step's own quadrature (the bridge between two steps, ``Var int (x - chord) dt = 2 D dt^3 /
        12`` per axis and step) and the step law at the walls remain biases of the walk, and float32 accumulation adds
        its rounding. Returned as ``CoefficientWalk.segment_rows`` ``(n_walkers, n_seg, 3)`` in the accumulation dtype,
        the declaration as ``CoefficientWalk.segments``. None (the default) accumulates no rows and the walk is the
        same program as without the keyword; with it the bands, and every other array, are the same bits. Refused by
        name before any step (:func:`~dmipy_sim.engine.accumulate.segment_blocks`): an edge off the walk's block grid
        (give a ``block_h`` that divides every edge), a segment across a storage window's boundary, an empty or
        reversed segment, edges that are not increasing, a segment outside the walk, ``block_order=0``; and on any
        backend but the JAX kernels.
    permeability_factor : array of shape (n_walkers,), optional
        Each walker's own membrane permeability, as a factor ``f_w`` in ``[0, 1]`` of the permeability the geometry
        states: row ``w`` is walker ``first_walker + w`` of the seed (the order of every per-walker array of the walk).
        The product is formed in float32, and where depends on the cell (each cell's rule,
        ``Geometry.permeability_factor_rule()``, is the walk's ``work["permeability_factor"]["rule"]``):

        - :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders`: the walker meets plain cylinder ``k``'s wall at
          ``kappa_w = float32(float32(kappa_outer_k) * f_w)`` (m/s), and the trial's ``kappa / D`` is
          ``float32(kappa_w / D)``, ``D`` the float32 diffusivity of the pool it leaves; a sheathed cylinder's two
          walls stay at their stated values.
        - :class:`~dmipy_sim.geometry.PackedCylinders`: the walker reads ``float32(float32(kappa / D) * f_w)`` (1/m)
          where the walk reads ``float32(kappa / D)`` (one number or one per cylinder;
          :func:`~dmipy_sim.engine.physics.walker_kappa_over_D`).

        The two differ in the last bit for a factor that is not a power of two; a reader recomputes a trial's
        threshold by the cell's own rule. The ratios between the walls are kept and a wall stated sealed stays
        sealed. Every trial is the walk's own: the same 32-bit word or uniform decides it at the walker's probability
        ``x / (1 + x)``, ``x = 2 (kappa / D) d_perp`` at the walker's own ``kappa / D``, and no draw depends on the
        factor; a factor of 1 is the stated permeability, so an array of ones is the walk without the argument, bit
        for bit. Finite and in
        ``[0, 1]``: the walk's step and its event capacity are sized at the stated permeability, the largest a walker
        can have. A float array of another precision is cast to float32 (the walk's record states the dtype it was
        given). The walk returns it as ``CoefficientWalk.permeability_factor`` (float32, walker order) and states in
        ``work["permeability_factor"]`` the cell's rule, the array's dtype and length ``n`` and the dtype it was given;
        a reader recomputes any trial's threshold from the walker's own ``kappa / D`` by that rule
        (:func:`~dmipy_sim.geometry._boundary.realised_acceptance`). None (the default) is the walk
        at the stated permeability and the same program as without the keyword. Refused by name: a geometry that
        does not take it (:meth:`~dmipy_sim.geometry.base.Geometry.permeability_factor_gap`: every geometry but the
        two cells, a cell with nothing to scale, a schedule in time), a shape other than ``(n_walkers,)``, a
        non-float array, a value that is negative, above 1 or not finite, MT binding (``kappa_MT > 0``), and any
        backend that does not declare ``PERMEABILITY_FACTOR`` (:data:`~dmipy_sim.engine.backends.PERMEABILITY_FACTOR`);
        a backend that declares it is handed each batch's own rows (``WalkRequest.permeability_factor``).
    object_nodes : ObjectNodes, optional
        A permeability node per (walker, object) (:class:`~dmipy_sim.engine.physics.ObjectNodes`: ``factors`` (K,)
        float32 in ``[0, 1]``, ``1 <= K <= 4096``; ``fractions`` (K,) float64, positive, summing to 1 within 1e-9;
        ``seed`` an integer in ``[0, 2^64)``; ``walkers`` (n_walkers,) bool). A walker with ``walkers[w]`` True meets
        object ``k``'s permeable wall (``k`` the object's index as the trial record states it, ``obj``) at the factor
        ``factors[node]`` of the node ``node = node(seed, first_walker + w, k)``: the hash of
        :data:`~dmipy_sim.engine.physics.OBJECT_NODE_HASH` on the seed, the walker's stable index and the object's
        index, exact on uint32 pairs whatever JAX's 64-bit mode, so the node never depends on a position, a step,
        the walk's keys or the batch or piece a walker is in. The nodes are drawn with the realised masses
        ``ObjectNodes.realised_fractions`` (the thresholds' differences times ``2^-53``), not the float64
        ``fractions`` themselves; two objects' nodes are a mixing hash's, not exactly independent draws. The threshold is formed by the cell's factor rule with the node's factor in place of the
        walker's (``Geometry.object_nodes_rule()``, the walk's ``work["object_nodes"]["rule"]``):
        :class:`~dmipy_sim.geometry.PackedCylinders` ``float32(float32(kappa[k] / D) * factors[node])``;
        :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders` ``float32(float32(kappa_outer[k]) * factors[node])``
        on the plain walls before the division by ``D``, the sheathed walls as stated. A walker with ``walkers[w]``
        False walks as without the keyword (its ``permeability_factor[w]``, or the stated permeability), the same
        threshold bit for bit. No draw is added and the trial record is the walk's own. The node is computed where
        the candidate objects of a step are gathered, once per candidate per wall call. The walk returns
        ``CoefficientWalk.object_nodes`` (the factors, fractions, seed and mask, float32 / float64 / int / bool),
        ``CoefficientWalk.object_node_index`` (int64, each walker's stable index, which the node hash reads, kept
        through ``take``, ``join_walks`` and the walk file), and states ``work["object_nodes"] = {rule, seed, K, n,
        n_per_object, realised_fractions}`` (``n`` the walkers of the walk, ``n_per_object`` those under the mask,
        each drawing one node at every object; a mask that selects none of the walk's walkers is a walk with object
        nodes all the same, so the pieces of one masked walk join). The seed, the realised masses and the stable
        index of each walker recompute every node from the walk's record alone. None (the default) is the walk
        without it, the same program. Refused by name before any walk: a geometry that does not take a
        permeability per walker (``object_nodes_geometry``, :meth:`~dmipy_sim.geometry.base.Geometry.permeability_factor_gap`),
        MT binding (``object_nodes_mt_binding``), a backend that does not declare
        :data:`~dmipy_sim.engine.backends.OBJECT_NODES` (``object_nodes_backend``), a malformed ``factors``,
        ``fractions``, ``seed`` or ``walkers`` (``object_nodes_factors`` / ``_fractions`` / ``_seed`` /
        ``_walkers``), and a walker under the mask whose ``permeability_factor``, as given and before any cast, is
        not exactly 1.0 (``object_nodes_factor_conflict``). A backend that declares the capability is handed the
        whole walk's in the request its ``refuses`` reads, and each batch's rows (``WalkRequest.object_nodes``, ``WalkRequest.object_node_index``).
    """
    _backend = resolve_backend(backend)
    _backend_name = JAX if _backend is None else str(_backend.name)
    salt_group_sketch = isinstance(field_sketch, dict) and field_sketch.get("rule") == RULE_SALT_GROUP
    if field_sketch_table is not None:
        if not salt_group_sketch:
            raise ValueError(f"field_sketch_table requires field_sketch.rule {RULE_SALT_GROUP!r}")
        if _backend is None:
            raise ValueError("field_sketch_table requires a routed backend: the JAX weighted reader uses no salt table")
    if field_weights is not None and _backend is None and jax.default_backend() != "cpu":
        raise ValueError("field_weights requires the CPU JAX producer")
    _acc = _refuse_accumulation_dtype(accumulation_dtype, _backend, _backend_name)
    if field_pilot is not None and field_pilot not in (JAX, _backend_name):
        raise ValueError(f"field_pilot is the engine the field's pilot walks on: None (the walk's backend, {_backend_name!r}) "
                         f"or 'jax'; got {field_pilot!r}")
    _pilot_name = _backend_name if field_pilot is None else str(field_pilot)
    if drop_pool_changes and _backend is None:
        raise ValueError("drop_pool_changes asks a backend for the walkers of an impermeable walk that changed pool; the "
                         "JAX kernels carry each walker's label and report deviations (work['label_deviations']) instead")
    if isinstance(coin_bits, (bool, np.bool_)) or not isinstance(coin_bits, (int, np.integer)) or coin_bits not in (32, 64):
        raise ValueError("coin_bits must be 32 or 64")
    if coin_bits == 64:
        if _backend is None or _pilot_name == JAX:
            require_coin64()
        if kappa_MT > 0.0:
            raise ValueError("coin_bits=64 is unavailable with magnetisation transfer")
        if _backend is not None and "membrane_coin64" not in getattr(_backend, "capabilities", ()):
            raise ValueError(f"coin_bits=64 is unavailable on backend {_backend_name!r}")
    _trial_objects = None
    # the record's item size, held once for the whole walk and read before any batch
    _trial_dtype = _trial_record_dtype(record_trials, _acc, _backend, _backend_name)
    if record_trials is not None:
        if kappa_MT > 0.0 and equilibrate_binding == "burnin":
            raise ValueError("trial_record: the start of a recorded walk is common to every reweighted read: use "
                             "equilibrate_binding='fast' or 'off'")
        if field_basis is not None:
            for _name, _given in (("K_c3", K_c3), ("field_read_interval", field_read_interval)):
                if _given is None:
                    raise ValueError(f"trial_record: {_name} is stated, not chosen by a pilot of this walk's own walkers")
    with Run("_walk_geometry", params=dict(n_walkers=n_walkers, diffusivity=diffusivity, geometry=type(geometry).__name__, T_max=T_max, block_h=block_h, backend=_backend_name, K=K)) as run, _bounce_budget_override(geometry, bounce_budget), contextlib.ExitStack() as _flags:
        from ..spec.build import as_geometry
        geometry = as_geometry(geometry)  # a SubstrateSpec or a Geometry
        if coin_bits == 64 and geometry.trial_objects(diffusivity) is None:
            raise ValueError(f"coin_bits=64 requires plain recorded walls, got {type(geometry).__name__}")
        _caps = JAX_CAPABILITIES if _backend is None else getattr(_backend, "capabilities", ())
        _fac_all, _fac_record = _permeability_factor(permeability_factor, n_walkers, geometry, kappa_MT, _backend_name,
                                                      _caps)
        _nodes = _object_nodes(object_nodes, n_walkers, geometry, kappa_MT, _backend_name, _caps,
                               None if _fac_all is None else permeability_factor, first_walker)
        if _nodes is not None:
            _flags.enter_context(_object_node_table(geometry, _nodes.table))
        if record_trials is not None:
            _trial_objects = geometry.trial_objects(diffusivity)
            if _trial_objects is None:
                raise ValueError(f"trial_record: {type(geometry).__name__} has no plain wall whose trials a walk records")
            _flags.enter_context(_trial_logging(geometry))
        # GPU guard — never silently fall back to CPU for a heavy walk (CLAUDE rule).
        # (a backend other than the JAX kernels runs on its own device: JAX is not asked what it sees, nor imported)
        if _backend is None:
            from .gpu import check_gpu
            check_gpu(n_walkers, require_gpu, what="_walk_geometry")
        if kappa_MT > 0.0 and dwell_time <= 0.0:
            raise ValueError("dwell_time must be > 0 when kappa_MT > 0.")
        res = _resolve_walk(geometry, diffusivity, T_max, block_h, tiers=tiers, sub_steps=sub_steps, kappa_MT=kappa_MT,
                            dwell_time=dwell_time, f_band=f_band, seed=seed, enforce_compartment=enforce_compartment,
                            field_basis=field_basis, K=K, block_order=block_order, window_T=window_T, K_c3=K_c3,
                            field_read_interval=field_read_interval, events_capacity=events_capacity, raw_subset=raw_subset,
                            envelope=envelope, segments=segments)
        if _pilot_only is not None:
            pilot_request, pilot_keys, pilot_checks = _pilot_only
            res = res._replace(block_h=pilot_request.block_h, dt_sim=pilot_request.dt_sim)
        if drop_pool_changes and (res.crossing or res.binding_mt):
            raise ValueError("drop_pool_changes is for an impermeable walk; this walk's walkers may change pool, and every "
                             "change is an event of its occupancy (RPK.md 9.5.7)")
        if _backend is not None and res.binding_mt and equilibrate_binding == "burnin":
            raise ValueError(f"equilibrate_binding='burnin' walks the burn-in on the JAX kernels before the walk; a walk on "
                             f"the backend {_backend_name!r} takes its walkers' bound state at the start from 'fast' (each "
                             f"walker's equilibrium draw, a known S/V) or 'off' (every walker free)")
        record, n_blocks, dt_actual, sub_steps, dt_sim, step_rule = res.record, res.n_blocks, res.block_h, res.sub_steps, res.dt_sim, res.step_rule
        R_geom = res.length_scales.min_feature
        step_l_sim = _step_length_float32(diffusivity, dt_sim)

        log.info(f"  sub_steps={sub_steps}, dt_sim={dt_sim*1e6:.3f} µs, "
              f"step_l={float(step_l_sim)*1e6:.4f} µm"
              + (f", step_l/R={float(step_l_sim)/float(R_geom):.4f}" if R_geom else ""))

        # ── In-walk field read: the basis read at the kernel's position (a grid, or the closed form), its arrays passed
        # to the walk as arguments
        _sampling = field_basis is not None
        from ..fields.hollow_cylinder import HollowCylinderField
        cylinder_field = isinstance(field_basis, HollowCylinderField)
        # the JAX platform is asked only by a walk that can take the CPU reference read: a request the native backend
        # walks (and pilots) itself never reaches the probe
        cpu_cylinder_read = (cylinder_field
                             and (_backend is None or (_pilot_name == JAX and field_calibration is None))
                             and jax.default_backend() == "cpu")
        source_labels = field_basis.walk_labels(geometry) if cylinder_field and record else None
        if source_labels is not None:
            source_labels = tuple(map(int, source_labels))
        counted_wall_band = cylinder_field and source_labels is None
        if cylinder_field:
            if r0 is not None:
                field_basis.check_walk_positions(r0)
            if n_blocks * sub_steps >= np.iinfo(np.int32).max:
                raise ValueError("field_read_count_overflow: the closed-form walk needs fewer steps")
            cylinder_diagnostics = field_basis.walk_read_diagnostics(counted=counted_wall_band)
        if field_target_floor is not None:
            if not _sampling or K_c3 is not None:
                raise ValueError("field_target_floor is the numerical budget of a field band the walk derives: it goes with field_basis= "
                                 "and without K_c3 (a given band is held to nothing)")
            if not np.isfinite(field_target_floor) or field_target_floor <= 0:
                raise ValueError(f"field_target_floor is a positive error budget, got {field_target_floor!r}")
        weighted = field_weights is not None
        if field_selections is not None and (field_mask is not None or field_voxel_thresholds is not None):
            raise ValueError("field_selections cannot be combined with field_mask or field_voxel_thresholds")
        if field_selections is not None and not weighted:
            raise ValueError("field_selections requires field_weights")
        if field_sketch is not None and not weighted:
            raise ValueError("field_sketch requires field_weights")
        hybrid_field = False
        sketch_rule, sketch_G, sketch_grouped = None, None, False
        sketch_S = None
        far_table_sha256 = None
        if weighted:
            from functools import lru_cache
            from ..fields.salted import (RULE_GROUPED, SALT_GROUP_RULE, salt_groups, signed_buckets,
                                         sketch_record, validate_sketch)
            from ..fields.selections import SUBSET, bind_group_rows, check_group_rows, selection_groups, selections_digest
            from ..fields.weighted import (MAP_SAMPLE_WALKERS, check_modes, hybrid_device_read, partition_weights, voxel_mask,
                                           weight_digest, weight_matrix, weighted_device_read)
            if _pilot_only is not None or _measure_read:
                raise ValueError("field_weights requires a production walk")
            if field_selections is None and (field_mask is None) == (field_voxel_thresholds is None):
                raise ValueError("field_weights requires exactly one of field_mask and field_voxel_thresholds")
            if kappa_MT > 0 or tiers != "all":
                raise ValueError("field_weights requires a connected walk with tiers='all' and no MT binding")
            matrix = weight_matrix(field_weights)
            hybrid_field = isinstance(field_basis, HollowCylinderField) and field_basis.read == "near_far"
            n_channels = matrix.shape[1]
            unsigned = partition_weights(matrix, field_partition)
            partition = None if unsigned is None else np.array(field_partition, np.int32, copy=True)
            signed_partition = partition is not None and np.any(matrix[:, partition] < 0)
            if _backend is not None:
                if salt_group_sketch:
                    if WEIGHTED_SALT_GROUP not in _caps:
                        raise ValueError(f"field_sketch.rule {RULE_SALT_GROUP!r}: backend {_backend_name!r} "
                                         f"does not declare {WEIGHTED_SALT_GROUP!r}")
                    if field_sketch_table is None:
                        raise ValueError(f"field_sketch_table is required for a routed {RULE_SALT_GROUP!r} walk")
                reason = weighted_field_refusal(_backend, _backend_name, n_channels, signed_partition=signed_partition,
                                                hybrid=hybrid_field)
                if reason:
                    raise ValueError(reason)
            sketch_cols = () if field_sketch is None else validate_sketch(
                field_sketch, matrix, field_partition,
                outer_radii=field_basis.outer_radii if isinstance(field_basis, HollowCylinderField) else None)
            if sketch_cols:
                sketch_rule, sketch_G = field_sketch["rule"], int(field_sketch["G"])
                sketch_grouped = sketch_rule in (RULE_GROUPED, RULE_SALT_GROUP)
                if sketch_rule == RULE_SALT_GROUP:
                    sketch_S = int(field_sketch["S"])
            if field_sketch_table is not None:
                if not hybrid_field:
                    raise ValueError("field_sketch_table requires a hollow-cylinder near_far read")
                if "group_rule" not in field_sketch:
                    raise ValueError(f"field_sketch.group_rule is required for a routed {RULE_SALT_GROUP!r} walk")
                far_table_sha256 = field_sketch.get("far_table_sha256")
                if (not isinstance(far_table_sha256, str)
                        or re.fullmatch(r"[0-9a-f]{64}", far_table_sha256) is None):
                    raise ValueError("field_sketch.far_table_sha256 requires a lowercase SHA-256 hex digest")
                if (not isinstance(field_sketch_table, np.ndarray) or field_sketch_table.dtype != np.dtype("<c16")
                        or not field_sketch_table.flags.c_contiguous):
                    raise ValueError("field_sketch_table requires a C-contiguous little-endian complex128 array")
                grid = field_basis.near_far()
                shape = (grid["cells_per_side"] ** 2, sketch_S, len(sketch_cols), grid["order"] + 1)
                if field_sketch_table.shape != shape:
                    raise ValueError(f"field_sketch_table requires shape {shape} (cell, salt group, sketch column, "
                                     f"power), got {field_sketch_table.shape}")
            if field_selections is None:
                # The legacy explicit mask is a single selection in input walker order.
                selector = "field_mask" if field_mask is not None else {SUBSET: tuple(field_voxel_thresholds)}
                groups = [dict(columns=list(range(n_channels)), selector=selector)]
            else:
                groups = selection_groups(field_selections, n_channels, partition=partition)
            if sketch_cols and not any(set(sketch_cols).issubset(group["columns"]) for group in groups):
                raise ValueError("field_sketch.columns must lie inside one field_selections group")
            legacy_weighted = len(groups) == 1
            matrix_digest = weight_digest(matrix, sketch_columns=() if sketch_grouped else sketch_cols)
            groups_digest = None if field_selections is None else selections_digest(groups)
            sketch_meta = {}
            if sketch_grouped:
                sketch_meta = sketch_record(sketch_cols, n_channels, rule=sketch_rule, G=sketch_G,
                                            edges=field_sketch["edges"], S=sketch_S,
                                            group_rule=SALT_GROUP_RULE if sketch_rule == RULE_SALT_GROUP else None)
            elif sketch_cols:
                sketch_meta = sketch_record(sketch_cols, n_channels)
            if hybrid_field:
                if not np.all(np.abs(matrix) <= np.finfo(np.float32).max):
                    raise ValueError("field_weights must be representable in the field read's float32 precision")
                hybrid_tables = field_basis.weighted_near_far(matrix, sketch=sketch_cols)

            @lru_cache(maxsize=32)
            def weighted_kernel(active_groups):
                columns = [col for g in active_groups for col in groups[g]["columns"]]
                active_partition = partition if partition is not None and partition[0] in columns else None
                with_unsigned = signed_partition and active_partition is not None
                active_sketch = sketch_cols if sketch_cols and sketch_cols[0] in columns else ()
                if hybrid_field:
                    arrays, read, key = hybrid_device_read(field_basis, matrix, hybrid_tables, columns, with_unsigned,
                                                           sketch=active_sketch, sketch_rule=sketch_rule, sketch_G=sketch_G,
                                                           sketch_S=sketch_S, walk=True)
                    return arrays, read, key, active_partition, with_unsigned, active_sketch
                # Keep the legacy read and projection layout even when only one column is active. Zero weights
                # make the inactive channels accumulate zero and leave the active ones in their original lanes.
                active_weights = matrix
                if len(active_groups) != len(groups):
                    active_weights = np.zeros_like(matrix)
                    active_weights[:, columns] = matrix[:, columns]
                arrays, read, key = weighted_device_read(field_basis, active_weights,
                                                        unsigned if with_unsigned else None, sketch=active_sketch,
                                                        sketch_rule=sketch_rule, sketch_G=sketch_G, sketch_S=sketch_S,
                                                        absolute=True, walk=True)
                return arrays, read, key, active_partition, with_unsigned, active_sketch

            # Validate the source even if no walker is selected.
            weighted_kernel(tuple(range(len(groups))))
        elif any(value is not None for value in (field_partition, field_mask, field_voxel_thresholds)):
            raise ValueError("field_partition and subset selection require field_weights")

        # A native backend reads the field basis itself (the request carries it): the JAX read is built only for a JAX
        # pilot and for the calibration's fingerprint of it, which is what a measured or stated calibration keys on.
        _jax_needed = _backend is None or _measure_read or field_calibration is not None or _pilot_name == JAX
        if _sampling and not _jax_needed:
            _f_arrays, _f_read, _f_key = (), None, None
            _n_ch = len(field_basis.channel_names)
        elif _sampling:
            if not hasattr(field_basis, "device_read"):
                raise TypeError(f"field_basis must be read on the device in the walk (a FieldGrid or a HollowCylinderField, "
                                f"device_read), got {type(field_basis).__name__}; a strand basis is read by "
                                f"simulate_trajectories_adaptive")
            if cylinder_field:
                if cpu_cylinder_read:
                    with jax.enable_x64(True):
                        _f_arrays, _f_read, _f_key = field_basis.cpu_walk_read()
                else:
                    _f_arrays, _f_read, _f_key = field_basis.device_read(walk=True)
                _f_key += (source_labels,)
            else:
                _f_arrays, _f_read, _f_key = field_basis.device_read()
            _n_ch = len(field_basis.channel_names)
        else:
            if K_c3 is not None or field_read_interval is not None:
                raise ValueError("K_c3 and field_read_interval are the field channel's band and read interval: they go with field_basis=")
            _f_arrays, _f_read, _f_key, _n_ch = (), None, None, 0
        calibration_scope = None
        if _measure_read or field_calibration is not None:
            from .accumulate import read_checks
            from .calibration import array_fingerprint, code_fingerprint, fingerprint, fixed_step_engine
            from ..fields.susceptibility_field import FieldGrid

            if walker_rule is None and (_fac_record is not None or _nodes is not None):
                raise ValueError("field_calibration requires walker_rule with permeability_factor or object_nodes")
            try:
                walker_rule_digest = None if walker_rule is None else fingerprint(walker_rule)
            except (TypeError, ValueError) as exc:
                raise ValueError("walker_rule must be a string or canonical JSON value") from exc

            engine = fixed_step_engine(None if _measure_read and _pilot_name == JAX else _backend, _acc.name)
            spec_doc = _calibration_spec.to_dict()
            # A native pilot reads the raster on its own backend. Hash its source values as well as the
            # device arguments to cover that read's inputs.
            field_arrays = [array_fingerprint(a) for a in jax.tree.leaves(_f_arrays)]
            if isinstance(field_basis, FieldGrid) and engine["name"] != JAX:
                field_arrays.extend(array_fingerprint(a) for a in (field_basis.origin, field_basis.basis["voxel_size"]))
                field_arrays.extend(array_fingerprint(field_basis.basis[key])
                                    for key in ("iso_local", "iso_P", "aniso_G")
                                    if field_basis.basis.get(key) is not None)
            fr = res.field_read
            calibration_scope = dict(
                spec=fingerprint(spec_doc), diffusivity=float(diffusivity), dt_sim=float(dt_sim), sub_steps=int(sub_steps),
                block_h=float(dt_actual), n_blocks=int(n_blocks), K=int(res.K), block_order=int(res.block_order),
                window_T=float(fr["T_e"]), n_windows=int(res.n_windows), K_c3=int(res.K_c3),
                channels=list(field_basis.channel_names),
                field_basis=fingerprint(dict(read=_f_key, arrays=field_arrays)),
                field_read_interval=fr["dt_f_rule"], n_read=fr["n_read"], dt_f=fr["dt_f"],
                checks=list(read_checks(sub_steps)), B0=fr["B0"], chi=fr["chi"], floor=fr["floor"],
                start_rule=spec_doc["seeding"], record=bool(record), bounce_budget=geometry.bounce_budget,
                walker_rule=walker_rule_digest,
                permeability_factor=None if _fac_record is None else _fac_record["rule"],
                object_nodes=None if _nodes is None else dict(rule=_nodes.record["rule"],
                    factors=_nodes.echo.factors.tolist(), realised_fractions=_nodes.record["realised_fractions"]),
                backend=engine, code=code_fingerprint())
            if field_calibration is not None:
                stated = field_calibration.for_scope(calibration_scope)
                read = {key: value for key, value in fr.items() if key != "pools"}
                read.update(constants=stated["constants"], constants_measured=stated["rung"] is not None,
                            channels=calibration_scope["channels"], reused=True, calibration_digest=stated["digest"])
                res = res._replace(field_read=read)
            n_bw = n_blocks // int(res.n_windows)
            if not 1 <= res.K_c3 <= n_bw:
                raise ValueError(f"K_c3 is the field's modes per window, 1..{n_bw} (the blocks of a window); got {res.K_c3}")

        def _reader(arrays):
            if cpu_cylinder_read:
                return lambda arg: _f_read(arrays, *arg).astype(_acc)
            if cylinder_field:
                return lambda arg: _f_read(arrays, *arg)
            return (lambda r: _f_read(arrays, r)) if _sampling else None

        # the cost: what this walk costs and which rule sized it, in the run's record before the walk starts
        cost_walkers = n_walkers if _measure_pilot_walkers is None else _measure_pilot_walkers
        # Price the largest per-lane state, including the bounded map sample when weights are present.
        columns = n_channels if weighted else None
        signed = signed_partition if weighted else False
        cost = _cost_of(res, geometry, cost_walkers, walker_batch_size, _backend_name,
                        n_ch=_cost_field_channels(_n_ch, columns, signed, _backend, hybrid_field=hybrid_field),
                        itemsize=_acc.itemsize,
                        trial_bytes=_trial_record_bytes(record_trials, _trial_dtype),
                        weighted_columns=columns, hybrid_field=hybrid_field, signed_partition=signed)
        _announce_cost(run, cost)

        permeability = geometry.permeability
        has_permeability = permeability is not None
        has_reflect_with_log_weight = geometry.has_walls
        from .accumulate import (Kind, Events, events_init, moment_scan as _moment_scan, ring_scan, coefficient_form,
                                 field_mode_form, accumulation_record, projection_precision, RING, PILOT_WALKERS, EVENTS_MARGIN)

        # ── The walk's work: wall encounters, crossings and budget exhaustions, summed per walker in the
        # carry and over the batches on the host, only when the geometry counts (`Geometry.count_walls`);
        # a walk that does not count carries nothing and is the same program as before.
        _counting = bool(geometry.count_walls)
        _work = [0, 0, 0, False]                    # hits, crossings, exhausted steps; whether a kernel reported them

        # ── The record of the membrane trials (record_trials): carried as the work's fourth entry, per walker, and
        # added at every step from the wall's trial log in the band of the step's end
        _trial = None
        _trial_names = ()
        if record_trials is not None:
            from .. import trial_record as _tr
            _n_steps = int(res.n_blocks) * int(res.sub_steps)
            from .accumulate import window_count
            _steps = _tr.edge_steps(record_trials, T_max, float(res.dt_sim), _n_steps,
                                    (int(res.n_blocks) // int(res.n_windows)) * int(res.sub_steps),
                                    window_count(T_max, window_T)[1])
            _radii, _D_obj = _trial_objects
            _u_max = _tr.u_max_of(_radii, _D_obj, float(res.dt_sim))
            _trial_dev = (_tr.device_record if _trial_device is None else _trial_device)(
                _steps, _u_max, record_trials.modes, _acc)
            _trial_init, _trial_add = _trial_dev.init, _trial_dev.add
            # the slots each walker carries: the spec's, or set by the pilot below (a pilot walks at its own)
            _slots0 = record_trials.slots if record_trials.slots is not None else min(
                _tr.PILOT_SLOTS, len(_radii) * record_trials.n_bands)
            _tr.check_bytes(_slots0, record_trials.modes, _trial_dtype.itemsize)
            _trial = dict(radii=_radii, u_max=_u_max, slots=int(_slots0),
                          key=(tuple(int(x) for x in _steps), int(record_trials.modes), tuple(float(x) for x in _u_max),
                               _trial_device is not None))
            _trial_names = (("tr_key", "tr_n", "tr_N", "tr_S", "tr_c", "tr_x") if _trial_device is None else
                            tuple(f"tr_{i}" for i in range(len(jax.tree_util.tree_leaves(
                                jax.eval_shape(lambda: _trial_init(_slots0)))))))

        def _work0():
            # hits and crossings only when counting; the budget's exhaustion on every walk (it is the AND of two
            # values the loop already holds, and one integer add per sub-step here)
            zero = jnp.int32(0)
            w = (zero if _counting else None, zero if _counting else None, zero)
            return w if _trial is None else w + (_trial_init(_trial["slots"]),)

        def _work_add(w, hit, step_index=None):
            exh = w[2] + hit.exhausted.astype(jnp.int32)
            if not _counting:
                return (None, None, exh)
            n = hit.n_hits if hit.n_hits is not None else jnp.int32(0)
            out = (w[0] + n, w[1] + hit.crossed.astype(jnp.int32), exh)
            return out if _trial is None else out + (_trial_add(w[3], hit.trials, step_index),)

        def _work_acc(w):
            if w is not None:
                for i in range(3):
                    if w[i] is not None:
                        _work[i] += int(np.asarray(w[i], np.int64).sum())
                _work[3] = True

        # ── Standard path (position-only) ─────────────────────────────────────────
        _carries_side = False   # set below only where the geometry accepts a carried side
        # an interior walker among overlapping tubes keeps the tube it started in: the label rides the same per-walker
        # slot as a carried side (``side``), fixed for the walk, drawn from the walker's own key at its start
        _carries_tube = geometry.carries_tube
        # the permeability each step reads: one number, one per object, or the schedule's at the step's midpoint
        # (physics.membrane_kappa); the walk records a stated table in its work record
        from .physics import membrane_kappa, walker_kappa_over_D
        bits = coin_bits if _jax_needed else 32
        if bits == 64:
            require_coin64()
        kappa_at, _perm_record = membrane_kappa(geometry, diffusivity, dt_sim, coin_bits=bits)

        def coin_operands(walker, step, factor):
            return {} if walker is None else dict(
                coin=trial_coin_key(np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF), walker, step), factor=factor)

        if has_permeability:
            permeate = geometry.permeate

            # Does this geometry support carried-compartment bookkeeping? If so the walker OWNS its
            # side and only a granted crossing changes it. Deriving the compartment from the position
            # each step is what allows a walker whose step merely ROUNDS onto the surface to change
            # compartment without moving -- measured at 0.675% of intra walkers per 30k steps on a
            # dense packing at kappa = 0, and ~10% over a production walk. The sentinel inside
            # `permeate` ejects such a walker back to its own side; this carries the label.
            # Modelled on MC/DC's deportation check, which compares the final position against the
            # walker's `initial_location` and re-runs it (dynamicsSimulation.finalPositionCheck).
            _carries_side = geometry.carries_side
            interact = geometry.interact

            def inner_step(carry, step_index, factor=None, node=None, *, walker=None):
                r, key, side, bad, work = carry
                kappa_over_D = kappa_at(step_index)
                if factor is not None and walker is None:                  # the walker's own permeability (permeability_factor)
                    kappa_over_D = walker_kappa_over_D(kappa_over_D, factor)
                nodes = {} if node is None else dict(node_key=node[0], node_on=node[1])   # its object nodes
                coin = coin_operands(walker, step_index, factor)
                key, step_key, perm_key = jax.random.split(key, 3)
                unit_noise = pair_step(step_key)
                step = unit_noise * step_l_sim
                if _carries_side:
                    hit = permeate(r, step, kappa_over_D, jnp.float32(0.0), perm_key, side, **nodes, **coin)
                    # a granted crossing is the ONLY thing that flips the carried side
                    side = jnp.where(hit.crossed, -side, side)
                else:
                    # `interact`, not `permeate`: a geometry that reports its own refusal returns it on the
                    # WallHit, and a mesh does (#479), so a step held still is counted here rather than lost.
                    hit = interact(r, step, kappa_over_D=kappa_over_D, key=perm_key, **nodes, **coin)
                bad = bad + hit.illegal.astype(jnp.int32)
                return (hit.r, key, side, bad, _work_add(work, hit, step_index)), None
        else:
            # `interact`, not `reflect`: the same function at kappa = 0 (`Geometry.interact`), and the WallHit
            # carries the refusal and the work that `reflect` drops
            interact = geometry.interact

            def inner_step(carry, step_index):
                r, key, side, bad, work = carry
                key, subkey = jax.random.split(key)
                unit_noise = pair_step(subkey)
                step = unit_noise * step_l_sim
                hit = interact(r, step, side=side) if _carries_tube else interact(r, step)
                bad = bad + hit.illegal.astype(jnp.int32)
                return (hit.r, key, side, bad, _work_add(work, hit, step_index)), None

        # ── Universal compartment sentinel ───────────────────────────────────────
        # `permeate(..., side=)` gives PackedCylinders an exact ejection, but every other
        # geometry re-derives the compartment from the position and shares the same defect: an
        # adversarial probe that steps walkers EXACTLY onto a wall (bisecting to the boundary
        # with the geometry's own classifier) flips 23-81% of them on every analytic geometry,
        # against 0% once a side is carried.
        #
        # At kappa <= 0 the rule needs no geometry knowledge: an impermeable wall grants no
        # crossings, so ANY change of compartment label is illegal and the move that caused it
        # can be rejected outright. One check therefore covers spheres, cylinders, ellipsoids,
        # packed spheres, slabs, shells and meshes alike. At kappa > 0 a label change may be a
        # genuine crossing, so there a geometry must opt in through the `side` API instead.
        #
        # Rejecting rather than ejecting costs a walker one step of displacement, at a measured
        # rate of ~1e-7 per walker-step -- unmeasurable against the walk, and strictly better
        # than silently relabelling the walker.
        # Cost is why this is opt-in rather than the default: a classify_position per sub-step
        # roughly DOUBLES the walk (+88% measured on Sphere, +69% on PackedCylinders), and walk
        # time is the entire cost of the engine. The geometries that carry the largest risk --
        # dense packings, where the rate scales with surface-to-volume -- instead get an exact
        # O(1) sentinel inside their own step for +0.8%, so they are protected by default and
        # do not need this. Use it to validate a geometry that has no in-step sentinel yet.
        _cls_fn = geometry.classify_position
        _use_guard = (bool(enforce_compartment) and not _carries_side
                      and (not has_permeability or float(permeability) <= 0.0))
        if _use_guard:
            _inner_raw = inner_step

            def inner_step(carry, _):
                r_old = carry[0]
                carry, out = _inner_raw(carry, _)
                r_new = carry[0]
                keep = _cls_fn(r_new) == _cls_fn(r_old)
                bad = carry[3] + jnp.where(keep, 0, 1)
                return (jnp.where(keep, r_new, r_old),) + carry[1:3] + (bad,) + carry[4:], out

        # ── Compartment channel (relaxation path only) ────────────────────────────
        # The geometry's own pool id, collapsed to two pools (0 extra, 1 enclosed): relaxation is
        # per pool, and an object id would overflow int8 above 127 objects. The label is CARRIED:
        # seeded once from the exact classifier and updated per sub-step through
        # `classify_position_carry`, so a geometry whose per-step classifier is undecidable away
        # from its walls (a mesh) keeps the label it had, and recorded as an event at every change (exact in time).
        def _pool2(comp):
            return jnp.minimum(comp, 1).astype(jnp.int8)

        # ── Relaxation-data path (position + boundary log-weight with rho/D=1) ────
        is_packed_myelin_geom = geometry._is_packed_myelinated
        is_myelin_geom = geometry._is_myelinated
        # Both concentric-cylinder geometries (one axon in an open domain, or a periodic pack)
        # share the one trajectory step below -- make_myelin_traj_step_fn / make_packed_myelin_
        # traj_step_fn, both built on physics.make_myelin_substep -- which carries the compartment
        # id the generic position-only walk cannot express.
        uses_myelin_traj = is_packed_myelin_geom or is_myelin_geom

        # kappa_MT binds free water into a bound pool: PackedMyelinatedCylinders' trajectory step
        # (make_packed_myelin_traj_step_fn) carries it at the myelin walls; any geometry with walls binds at its
        # wall through the impact-angle rule (the former mt_walk producer, now the "mt" kind below). The isolated
        # MyelinatedCylinder's step has no such state and is refused here, before any device work (#536).
        if kappa_MT > 0.0 and not is_packed_myelin_geom and (is_myelin_geom or not has_reflect_with_log_weight):
            raise NotImplementedError(
                f"_walk_geometry: kappa_MT > 0 (magnetization transfer) is carried by PackedMyelinatedCylinders' "
                f"trajectory step (make_packed_myelin_traj_step_fn) and by the walls of a geometry with has_walls; "
                f"{type(geometry).__name__} has no bound pool to bind into. Pass kappa_MT=0.0 (the default), or walk a "
                f"PackedMyelinatedCylinders or a walled geometry.")
        _mt_on = kappa_MT > 0.0 and record
        _mt_walls = _mt_on and not is_packed_myelin_geom            # the "mt" kind: binding at a walled geometry's wall
        if _carries_tube and _mt_walls:
            raise NotImplementedError(
                f"_walk_geometry: {type(geometry).__name__} keeps an interior walker to the tube it started in, and the "
                f"MT binding walk does not carry that tube; pass kappa_MT=0.0")

        step_fn_traj_pm = None       # set below when the myelin trajectory step runs; read by the work record
        _pm_budget = None            # the budget of a native backend's myelinated walk, which builds no step function
        if record and uses_myelin_traj:
            # (Packed or isolated) myelinated cylinder: use the stripped trajectory step fn
            # (geometry + permeability only, rho/D=1 at all walls).  comp_id is the encoded id
            # (0=extra, 1..N_max=intra, >N_max=myelin); map to the spec's pools at save.
            # The walk steps the in-cell position and records the continuous (unwrapped) one,
            # as every other periodic substrate's trajectory does (the isolated cylinder has no
            # cell to unwrap: the two are the same position).
            # Magnetization transfer (kappa_MT > 0, PackedMyelinatedCylinders only -- refused above
            # for every other geometry): the step fn binds free water at the myelin walls.
            # kappa_MT == 0 keeps the pre-MT walk bit-for-bit (RNG stream + positions unchanged).
            _mt_on_pm = kappa_MT > 0.0
            if not _jax_needed and is_packed_myelin_geom:
                _pm_budget = geometry.derived_bounce_budget(dt_sim)     # a native backend walks it: no JAX kernel is built
            else:
                step_fn_traj_pm = (make_packed_myelin_traj_step_fn(
                                       geometry, dt_sim, kappa_MT=kappa_MT, dwell_time=dwell_time,
                                       trial_add=(None if _trial is None else _trial_add), coin_bits=bits)
                                   if is_packed_myelin_geom else make_myelin_traj_step_fn(geometry, dt_sim))

            def _compress_comp_pm(comp_id):
                pool = geometry.pool_of(comp_id)
                return pool.astype(np.int8 if isinstance(pool, np.ndarray) else jnp.int8)

            def _inner_pm(carry, step_index, factor=None, node=None, *, walker=None):
                if walker is not None:
                    coin = trial_coin_key(np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF), walker, step_index)
                    return step_fn_traj_pm(carry, step_index, factor, node, coin=coin)
                if factor is None and node is None:
                    return step_fn_traj_pm(carry, step_index)
                return step_fn_traj_pm(carry, step_index, factor, node)

        if record and not uses_myelin_traj and not _mt_walls:
            if has_permeability:
                permeate_relax = geometry.permeate
                interact_relax = geometry.interact

                def inner_step_relax(carry, step_index, factor=None, node=None, *, walker=None):
                    r, key, dlog_cum, side, bad, comp, work = carry
                    kappa_over_D_relax = kappa_at(step_index)
                    if factor is not None and walker is None:              # the walker's own permeability (permeability_factor)
                        kappa_over_D_relax = walker_kappa_over_D(kappa_over_D_relax, factor)
                    nodes = {} if node is None else dict(node_key=node[0], node_on=node[1])   # its object nodes
                    coin = coin_operands(walker, step_index, factor)
                    key, step_key, perm_key = jax.random.split(key, 3)
                    unit_noise = pair_step(step_key)
                    step = unit_noise * step_l_sim
                    if _carries_side:
                        hit = permeate_relax(r, step, kappa_over_D_relax, jnp.float32(1.0), perm_key, side, **nodes, **coin)
                        r_new, dlog_w_unit = hit.r, hit.dlog_w
                        side = jnp.where(hit.crossed, -side, side)
                        bad = bad + hit.illegal.astype(jnp.int32)
                        # Label from the CARRIED side, not from the position. This is the
                        # channel the events are read from, so re-deriving it here would put
                        # the relabelling straight back in even with the sentinel correcting
                        # the coordinate. 0 = extra, 1 = intra, as `_get_comp_id`.
                        comp = jnp.where(side < 0, jnp.int32(1), jnp.int32(0))
                    else:
                        hit = interact_relax(r, step, kappa_over_D=kappa_over_D_relax,
                                             rho_over_D=jnp.float32(1.0), key=perm_key, **nodes, **coin)
                        r_new, dlog_w_unit = hit.r, hit.dlog_w
                        bad = bad + hit.illegal.astype(jnp.int32)
                        comp = geometry.classify_position_carry(r_new, comp)
                    return (r_new, key, dlog_cum + dlog_w_unit, side, bad, comp, _work_add(work, hit, step_index)), None

            elif has_reflect_with_log_weight:
                # `interact`, not `reflect_with_log_weight`: for an impermeable wall the two are the
                # same function at the same arguments (`Geometry.interact`), but the WallHit also
                # carries `illegal`, so a geometry that REFUSES a step -- a voxel wall's reject-escape,
                # where the walker is held still -- is counted here instead of being invisible.
                interact = geometry.interact

                def inner_step_relax(carry, step_index):
                    r, key, dlog_cum, side, bad, comp, work = carry
                    key, subkey = jax.random.split(key)
                    unit_noise = pair_step(subkey)
                    step = unit_noise * step_l_sim
                    hit = (interact(r, step, rho_over_D=jnp.float32(1.0), side=side) if _carries_tube
                           else interact(r, step, rho_over_D=jnp.float32(1.0)))
                    r_new, dlog_w_unit = hit.r, hit.dlog_w
                    bad = bad + hit.illegal.astype(jnp.int32)
                    comp = geometry.classify_position_carry(r_new, comp)
                    return (r_new, key, dlog_cum + dlog_w_unit, side, bad, comp, _work_add(work, hit, step_index)), None

            else:
                # FreeDiffusion: no boundaries → dlog_boundary_unit is always 0.
                reflect_free = geometry.reflect

                def inner_step_relax(carry, _):
                    r, key, dlog_cum, side, bad, comp, work = carry
                    key, subkey = jax.random.split(key)
                    unit_noise = pair_step(subkey)
                    step = unit_noise * step_l_sim
                    r_new = reflect_free(r, step)
                    comp = geometry.classify_position_carry(r_new, comp)
                    return (r_new, key, dlog_cum, side, bad, comp, work), None

        if _mt_walls:
            # ── MT binding at a walled geometry's wall (the former mt_walk producer): the binding clock on the local time,
            # p = 1 - exp(-(kappa_MT / D) local_time), on the same local time the surface channel records; a stuck
            # walker freezes for an exponential dwell of mean dwell_time and is released. A binding encounter
            # contributes nothing to the free pool's local time (the spin left the free pool), so rho stays a pure
            # replay knob. Carry (r, key, bound_rem, dlog_cum, bad, work); the walk's carry adds the position it is
            # seen at (``inner_step_mt_seen``).
            from ..geometry._boundary import NEAR_FACE_SHARE, bind_probability, dwell_left, dwell_scale
            _kappa_over_D_mt = jnp.float32(float(kappa_MT) / float(diffusivity))
            _dwell_steps_mean = jnp.float32(float(dwell_time) / dt_sim)
            if hasattr(geometry, "reflect_with_binding"):
                _reflect_bind = geometry.reflect_with_binding

                def _move_mt(r, step):
                    r_free, dlog_free, blt = _reflect_bind(r, step, jnp.float32(1.0))
                    return r_free, dlog_free, blt, None
            else:
                _interact_mt = geometry.interact

                def _move_mt(r, step, kappa_over_D=None, perm_key=None, side=None):
                    if kappa_over_D is None:
                        hit = _interact_mt(r, step, rho_over_D=jnp.float32(1.0))
                    elif side is None:     # a permeable wall: the crossing is decided here, before the binding is
                        hit = _interact_mt(r, step, kappa_over_D=kappa_over_D, rho_over_D=jnp.float32(1.0), key=perm_key)
                    else:                  # a geometry that carries the walker's side: only a granted crossing flips it
                        hit = _interact_mt(r, step, kappa_over_D=kappa_over_D, rho_over_D=jnp.float32(1.0), key=perm_key,
                                           side=side)
                    return hit.r, hit.dlog_w, -hit.dlog_w, hit          # symmetric: the binding local time is -dlog

            _mt_perm = (not hasattr(geometry, "reflect_with_binding")) and has_permeability
            _mt_side = _mt_perm and _carries_side         # the carry holds the walker's side before its work record

            def _mt_step(carry, step_index):
                """One step of the MT walk: the carry after it, and whether the walker bound in it on the face it came
                from (a bind at an encounter it crossed, on the near face: :data:`NEAR_FACE_SHARE`)."""
                if _mt_side:
                    r, key, bound_rem, dlog_cum, bad, side, work = carry
                else:
                    r, key, bound_rem, dlog_cum, bad, work = carry
                # ``bound_rem`` is the dwell left at the step's start, in steps: a walker with at least a step left is
                # frozen through it; one with less is released ``bound_rem`` into it and walks the rest of the step
                # (its Gaussian step scaled by the root of that fraction)
                still = bound_rem >= jnp.float32(1.0)
                moving = jnp.where(bound_rem > jnp.float32(0.0), jnp.float32(1.0) - bound_rem, jnp.float32(1.0))
                scale = jnp.where(still, jnp.float32(1.0), jnp.sqrt(jnp.maximum(moving, jnp.float32(0.0))))
                if _mt_perm:
                    key, step_key, stick_key, dwell_key, perm_key = jax.random.split(key, 5)
                    r_free, dlog_free, local_time, hit = _move_mt(r, pair_step(step_key) * step_l_sim * scale,
                                                                  kappa_at(step_index), perm_key,
                                                                  side if _mt_side else None)
                else:
                    key, step_key, stick_key, dwell_key = jax.random.split(key, 4)
                    r_free, dlog_free, local_time, hit = _move_mt(r, pair_step(step_key) * step_l_sim * scale)
                # cross first, bind second: the binding draw is on the encounter's local time after the crossing is
                # decided, for a transmitted and a reflected encounter alike, and the walker freezes at the step's end
                p_stick = bind_probability(_kappa_over_D_mt, local_time)
                newly = (~still) & (jax.random.uniform(stick_key, dtype=jnp.float32) < p_stick)
                u_dwell, u_when = jax.random.uniform(dwell_key, (2,), dtype=jnp.float32)
                # the dwell carries the encounter's geminate rebinds (``dwell_scale``)
                dwell_draw = (-jnp.log(jnp.maximum(u_dwell, jnp.float32(1e-20))) * _dwell_steps_mean
                              * dwell_scale(_kappa_over_D_mt, local_time))
                # the encounter falls uniformly in the part of the step the walker moves, so the dwell left at the
                # step's end is the draw less the time from the encounter to the end; a dwell shorter than that
                # is over within the step
                left = dwell_left(dwell_draw, moving, u_when)
                # the face: a reflected encounter's bind is on the face the walker stays on; a transmitted one shares
                # its local time between the two faces, so its bind is on the near face (before the crossing) or the
                # far face (after it) with NEAR_FACE_SHARE. Either way the crossing stands and the walker resumes from
                # the step's end: the rest of the encounter is spent after the release. ``near``: bound on the near
                # face at the step's end
                if _mt_perm:                # the face's draw of its own: the walk's other draws are as without it
                    u_face = jax.random.uniform(jax.random.fold_in(dwell_key, 1), dtype=jnp.float32)
                    near = newly & hit.crossed & (u_face < jnp.float32(NEAR_FACE_SHARE)) & (left > jnp.float32(0.0))
                else:
                    near = jnp.zeros((), bool)
                r_next = jnp.where(still, r, r_free)
                bound_next = jnp.where(still, bound_rem - jnp.float32(1.0), jnp.where(newly, left, jnp.float32(0.0)))
                dlog_cum = dlog_cum + jnp.where(still | newly, jnp.float32(0.0), dlog_free)
                if hit is not None:         # a held walker's move is discarded: its encounters are not walked
                    bad = bad + (hit.illegal & ~still).astype(jnp.int32)
                    work = jax.tree_util.tree_map(lambda a, b: jnp.where(still, a, b), work, _work_add(work, hit, step_index))
                if _mt_side:
                    # the side follows the crossing that was decided, whether or not the walker is then held at the end
                    # of its step: a held walker has not moved, so only a walker that moved can have crossed
                    side = jnp.where(hit.crossed & ~still, -side, side)
                    return (r_next, key, bound_next, dlog_cum, bad, side, work), near
                return (r_next, key, bound_next, dlog_cum, bad, work), near

            def inner_step_mt(carry, step_index):
                """The MT walk's step on its own carry (the burn-in's): where the walker is and resumes from."""
                return _mt_step(carry, step_index)[0], None

            def _mt_resume_pool(nxt, comp):
                """The compartment of the position a walker resumes from after its step (``nxt``, the MT carry after
                it), from its compartment before the step ``comp``: the carried side's where the geometry carries one
                (only a granted crossing flips it), else the geometry's carried classification of the position."""
                if _mt_side:
                    return jnp.where(nxt[5] < 0, jnp.int32(1), jnp.int32(0))
                return geometry.classify_position_carry(nxt[0], comp)

            def inner_step_mt_seen(carry, step_index):
                """The MT walk's step on the walk's carry, which adds what the walker is seen as, ``(r_seen, comp,
                label)``: the position it is seen at -- where it is, except while it is bound on the near face of an
                encounter it crossed, when it is seen at the start of the step it bound in, on that face's side, so a
                bound walker's position tells its face; released, it is seen where it resumes -- the compartment of the
                position it resumes from, and the pool label of the position it is seen at (``_pool2``: 0 extra, 1
                enclosed). The label is carried with the seen position, never classified from it: it is the near
                face's pool (the compartment at the start of the step) while the walker is bound there and the resume
                position's pool otherwise, so it holds the seen position's pool at every step, bound, at the release
                and free."""
                r_seen, comp, label = carry[-1]
                r, bound_rem = carry[0], carry[2]
                still = bound_rem >= jnp.float32(1.0)
                nxt, near = _mt_step(carry[:-1], step_index)
                comp_next = jnp.where(still, comp, _mt_resume_pool(nxt, comp))      # a held walker has not moved
                r_seen = jnp.where(still, r_seen, jnp.where(near, r, nxt[0]))
                label = jnp.where(still, label, jnp.where(near, _pool2(comp), _pool2(comp_next)))
                return nxt + ((r_seen, comp_next, label),), None

        # Seed each walker's carried compartment ONCE, from its t=0 position, and let only a
        # granted crossing change it thereafter (MC/DC's `initial_location`).
        _illegal_crossings = [0]
        _tube_exits = [0]                 # interior walkers that end outside the tube they started in (a carried tube)

        if _carries_side:
            _cls = geometry.classify_position

            def _side0(r_b, keys_b):
                # -1 = intra (inside some object), +1 = extra. Matches `side < 0 == intra`.
                ids = jax.vmap(_cls)(r_b)
                return jnp.where(ids > 0, jnp.int8(-1), jnp.int8(1))
        elif _carries_tube:
            def _side0(r_b, keys_b):
                # the tube each walker keeps to, from its start and its own key (`start_tube`: the one holding tube, else
                # one drawn by `fold_in`, which leaves the walker's stream where it was)
                return geometry.start_tubes(r_b, keys_b)
        else:
            def _side0(r_b, keys_b):
                return jnp.zeros((r_b.shape[0],), dtype=jnp.int8)

        if _backend is not None:
            # another execution of the same physics (#635): the paths only the JAX kernels implement are refused,
            # never fallen back from; a backend walks each batch in the coefficient form (#747). It is handed the field
            # basis the walk reads (a raster, or a closed form for a backend that declares FIELD_IN_WALK) and the
            # resolved trial record (a backend that declares TRIAL_RECORD)
            res = res._replace(request=res.request._replace(
                field=field_basis,
                field_source_labels=source_labels, coin_bits=coin_bits,
                **({} if _nodes is None else dict(
                    object_nodes=_nodes.echo,
                    object_node_index=np.int64(first_walker) + np.arange(int(n_walkers), dtype=np.int64))),
                **({} if _trial is None else dict(trial_record=record_trials, trial_steps=np.asarray(_steps, np.int64),
                                                  trial_radii=np.asarray(_trial["radii"], np.float64),
                                                  trial_u_max=np.asarray(_trial["u_max"], np.float64),
                                                  trial_slots=int(_trial["slots"])))))
            reason = _backend_refusal(
                _backend, _backend_name, res, geometry,
                field_pilot=_sampling and field_calibration is None and _pilot_name != JAX)
            if reason:
                raise ValueError(reason)

        # a backend other than the JAX kernels takes the walk's starts and keys as host arrays (the same words JAX
        # computes, derived in NumPy): the walk stages nothing on a device and imports no JAX for them
        _host_stage = _backend is not None
        if _pilot_only is None:
            master_key, r0_all, walker_keys_all, labels0 = seed_walkers(
                geometry, n_walkers, seed, r0, first_walker=first_walker, host=_host_stage)
        elif _host_stage:
            r0_all, walker_keys_all, labels0 = np.asarray(r0, np.float32), np.asarray(pilot_keys, np.uint32), None
        else:
            r0_all, walker_keys_all, labels0 = jnp.asarray(r0), jnp.asarray(pilot_keys), None
            if _nodes is not None:
                from .physics import object_node_key_rows
                _nodes = _nodes._replace(keys=object_node_key_rows(
                    pilot_request.object_nodes.seed, pilot_request.object_node_index))
        # whether the walkers start at spatial equilibrium (work["start"]); a start out of it across a permeable wall is
        # served with the step law's transient term and a flag, and said so now
        _start_rec = _start_record(geometry, r0 is not None, diffusivity, dt_sim)
        if _start_rec["transient_coefficient"] is not None and _start_rec["spatial_equilibrium"] is not True:
            import warnings
            _tail = [(f, _transient_error(diffusivity, dt_sim, f * float(T_max))) for f in (0.1, 1.0)]
            warnings.warn(f"the walkers do not start at spatial equilibrium across the permeable walls "
                          f"({_start_rec['reason']}): a read at t s after the start carries, beyond the step law, up to "
                          f"{_start_rec['transient_coefficient']} h^2 / (D t) on its exchange and each face's pool "
                          f"(h = sqrt(6 D dt) = {float(np.sqrt(6.0 * float(diffusivity) * dt_sim)):.3g} m: "
                          + ", ".join(f"{e:.2g} at {f:g} T_max" for f, e in _tail)
                          + "). The walk records it (work['start']); CoefficientWalk.start_error states it per read.",
                          UserWarning, stacklevel=3)

        # the myelinated kernels' start compartments: the seeding's own, or the given starts' classified (the seeding
        # leaves its labels on the geometry, which describe the seeding's positions, not a caller's)
        comp0_all = None
        if record and uses_myelin_traj:
            comp0_all = ((np.asarray(labels0, np.int32) if _host_stage else jnp.asarray(labels0)) if r0 is None
                         else jax.vmap(geometry.classify_position)(jnp.asarray(r0_all)).astype(jnp.int32))

        if weighted:
            geometry.check_connected_field_starts(comp0_all)
            if any(isinstance(group["selector"], dict) for group in groups):
                start_voxel = np.array(start_voxel, copy=True)
            masks = []
            for group in groups:
                selector = group["selector"]
                if selector == "all":
                    mask = np.ones(n_walkers, dtype=bool)
                elif selector == "field_mask":
                    mask = np.asarray(field_mask)
                    if mask.dtype != np.bool_ or mask.shape != (n_walkers,):
                        raise ValueError("field_mask requires one boolean per walker")
                else:
                    mask = voxel_mask(walker_keys_all, start_voxel, selector[SUBSET])
                masks.append(mask)
            membership = np.stack(masks, axis=1)
            # the walkers that read each weighted column: the columns of every group the walker belongs to
            active_columns = np.zeros((n_walkers, n_channels), bool)
            for g, group in enumerate(groups):
                active_columns[np.ix_(membership[:, g], group["columns"])] = True
            selected_rows = [np.flatnonzero(mask) for mask in membership.T]
            sample_rows = [selected[:MAP_SAMPLE_WALKERS] for selected in selected_rows]

        # ── MT bound-pool equilibration (kappa_MT > 0) ──
        # An all-free start under-fills the macromolecular pool and biases the transfer;
        # equilibrate the bound occupancy (and spatial state) to f_b BEFORE t=0 and discard
        # the preamble.  kappa_MT == 0 leaves brem0_all at zero and skips this entirely.
        brem0_all = np.zeros((n_walkers,), np.float32) if _host_stage else jnp.zeros((n_walkers,), dtype=jnp.float32)
        _eq_record = None                       # the burn-in's criterion and outcome (work["mt_equilibration"])
        if _mt_on and _pilot_only is not None:
            brem0_all = np.asarray(pilot_request.dwell0) if _host_stage else jnp.asarray(pilot_request.dwell0)
        elif _mt_on:
            from . import mt as _mt
            _mode = _mt.resolve_equilibrate_mode(equilibrate_binding, geometry)
            if _mode == "fast":                 # seed f_b walkers bound with a residual dwell (a known S/V)
                S_V = _mt.surface_to_volume(geometry)
                if S_V is not None:
                    from dmipy_analytic.relaxation import bound_fraction
                    P_eq = bound_fraction(kappa_MT, dwell_time, S_V)
                else:                           # a cell's walkers: each its start domain's equilibrium
                    P_eq = _domain_bound_fractions(geometry, kappa_MT, dwell_time, r0_all)
                from .physics import walker_keys as _walker_keys    # each walker's own draw: a function of its index
                ek = _walker_keys(jax.random.fold_in(master_key, 0xB0117E), first_walker, n_walkers)
                u_state, u_dwell = jax.vmap(lambda k: jax.random.uniform(k, (2,), dtype=jnp.float32))(ek).T
                brem0_all = jnp.where(u_state < jnp.float32(P_eq),
                                      -jnp.log(jnp.maximum(u_dwell, jnp.float32(1e-20))) * jnp.float32(float(dwell_time) / dt_sim),
                                      jnp.float32(0.0))
            elif _mode == "burnin":
                if int(first_walker):
                    raise ValueError("equilibrate_binding='burnin' decides the burn-in's length on the walk's own walkers, "
                                     "so a walk from first_walker > 0 is not a range of one walk; equilibrate 'fast' (each "
                                     "walker's own draw) for a walk partitioned into pieces")
                _n_chunk = max(4, int(round(float(dwell_time) / float(dt_sim))))
                if _mt_walls:
                    def _burn_walker(r_w, key_w, comp_w, brem_w):
                        # the steps are indexed 0: a permeability over time is read at the first interval's value
                        # (the burn-in equilibrates the bound pool before t = 0); a side, if carried, is the position's
                        if _mt_side:
                            side0 = jnp.where(geometry.classify_position(r_w) > 0, jnp.int8(-1), jnp.int8(1))
                            init = (r_w, key_w, brem_w, jnp.float32(0.0), jnp.int32(0), side0, _work0())
                        else:
                            init = (r_w, key_w, brem_w, jnp.float32(0.0), jnp.int32(0), _work0())
                        fin, _ = jax.lax.scan(inner_step_mt, init, jnp.zeros((_n_chunk,), jnp.int32))
                        r_f, key_f, brem_f = fin[0], fin[1], fin[2]
                        return r_f, key_f, comp_w, brem_f, (brem_f > 0).astype(jnp.float32)
                else:
                    def _burn_walker(r_w, key_w, comp_w, brem_w):
                        (r_f, _r_uw, key_f, _da, comp_f, brem_f, bacc, _w), _ = jax.lax.scan(
                            _inner_pm, (r_w, r_w, key_w, jnp.float32(0.0), comp_w, brem_w,
                                        jnp.float32(0.0), _work0()), None, length=_n_chunk)
                        return r_f, key_f, comp_f, brem_f, bacc / jnp.float32(_n_chunk)
                _burn = jax.jit(jax.vmap(_burn_walker, in_axes=(0, 0, 0, 0)), compiler_options=walk_compiler_options())

                _comp = [comp0_all if comp0_all is not None else jnp.zeros((n_walkers,), jnp.int32)]   # the compartment state rides along the chunks

                def _chunk(r, k, brem):
                    r, k, _comp[0], brem, bf = _burn(r, k, _comp[0], brem)
                    return r, k, brem, bf
                _criterion = _mt.burnin_criterion(geometry, kappa_MT, dwell_time, diffusivity, _n_chunk * float(dt_sim))
                r0_all, walker_keys_all, brem0_all, _eq_record = _mt.equilibrate_burnin_plateau(
                    _chunk, r0_all, walker_keys_all, brem0_all, _criterion)
                if comp0_all is not None:
                    comp0_all = _comp[0]
                log.info(f"  [mt] equilibrate 'burnin' ({_criterion.kind}): <bound>={_eq_record['occupancy']:.4f}"
                         f" after {_eq_record['chunks_run']} chunks")
                if _criterion.p_eq_reason is not None:
                    log.info(f"  [mt] no equilibrium bound fraction: {_criterion.p_eq_reason}")
                if not _eq_record["converged"]:
                    import warnings
                    warnings.warn(f"equilibrate_binding: the burn-in's {_criterion.kind} criterion did not hold within "
                                  f"the cap of {_criterion.max_chunks} chunks (bound fraction {_eq_record['occupancy']:.4f}, "
                                  f"equilibrium {_criterion.p_eq}); the saved walk may be under-equilibrated.",
                                  stacklevel=2)

        # A recorded myelinated trajectory builds its loop for this walk's step size.
        facade_loop = geometry.bounce_loop
        if facade_loop is None and step_fn_traj_pm is not None:
            facade_loop = step_fn_traj_pm.bounce_loop
        facade_budget = None if facade_loop is None else int(facade_loop.budget)
        device_budget = None

        def _work_record():
            """The refused-step count and the work record of the walk, with their warnings."""
            # ── Refused-step report ─────────────────────────────────────────────────
            # A step that leaves the walker in another pool WITHOUT a granted crossing is illegal by
            # definition, and a geometry that detects one holds the walker still instead. So this is a
            # diagnostic rather than a loss -- but a nonzero count is the engine refusing part of the
            # walk, and the number belongs in the open where it can be seen.
            illegal = int(_illegal_crossings[0])
            if illegal:
                import warnings
                warnings.warn(
                    f"{illegal} walker-steps were refused because they ended in another pool without a "
                    f"granted crossing (permeability={permeability!r}); each walker was held at its own "
                    f"position for that step. See CoefficientWalk.illegal_crossings.",
                    RuntimeWarning, stacklevel=3)

            # ── The work record: what the walk cost in wall encounters, for a cost model per substrate class
            # and for sizing the bounce budget.
            _counted = _counting and _work[3]
            work = dict(walker_steps=int(n_walkers) * int(n_blocks) * int(sub_steps),
                        backend=_backend_name,
                        permeability=_perm_record,
                        local_time_rule=LOCAL_TIME_RULE,
                        step_rule=dict(step_rule, dt_p=float(dt_sim), sub_steps=int(sub_steps)),
                        bounce_budget=(facade_budget if _backend is None else device_budget),
                        start=dict(_start_rec),
                        n_hits=(int(_work[0]) if _counted else None),
                        n_crossings=(int(_work[1]) if _counted else None),
                        exhausted_steps=(int(_work[2]) if _work[3] else None))
            if _carries_tube:                         # interior walkers that end outside the tube they started in
                work["tube_exits"] = int(_tube_exits[0])
            if _backend is None:
                work["platform"] = jax.default_backend()
            if coin_bits == 64:
                work["coin_bits"] = 64
            if _fac_record is not None:           # the walkers' own permeability: the rule (the values are a walker array)
                work["permeability_factor"] = _fac_record
            if _nodes is not None:                # the object nodes: the rule, the seed and the counts
                work["object_nodes"] = dict(_nodes.record)
            if _mt_on:                            # the MT burn-in's stopping rule and where it stopped
                work["mt_equilibration"] = _eq_record if _eq_record is not None else dict(kind=_mode)
            if _work[3] and _work[2]:
                import warnings
                warnings.warn(
                    f"{_work[2]} walker-steps exhausted the bounce budget of {work['bounce_budget']} with path left "
                    f"untested; the budget is too small for this substrate at this step. See CoefficientWalk.work.",
                    RuntimeWarning, stacklevel=3)

            return illegal, work

        from dmipy_replay.replay.compression import cosine_band_scale
        from ..coefficient_walk import CoefficientWalk
        from dmipy_replay.replay.events import EventList
        K, m = int(res.K), int(res.block_order)
        n_win = int(res.n_windows)
        n_bw = n_blocks // n_win                                  # blocks per window
        T_win = n_bw * float(dt_actual)
        # (read only by the JAX program; a native backend's walk holds them as host values)
        h_f32 = jnp.float32(dt_actual) if _backend is None else np.float32(dt_actual)
        scale = (jnp.asarray(cosine_band_scale(K, T_win), _acc) if _backend is None
                 else np.asarray(cosine_band_scale(K, T_win), _acc))
        n_raw = int(min(max(int(raw_subset), 0), n_walkers))
        crossing, binding = bool(res.crossing), bool(res.binding_mt)
        _seg = res.segments                                       # the declared segments' block edges (A, B), or None
        # the kind: what the accumulation reads off the physics step
        if record and uses_myelin_traj:
            kind_name = "pm"
            pos_of = (lambda c: c[1])
            kind = Kind(inner=_inner_pm, pos_of=pos_of, read_pos_of=(lambda c: c[0]), blt_of=(lambda c: c[3]),
                        label_of=(lambda c: _compress_comp_pm(c[4])),
                        bound_of=((lambda c: (c[5] > 0).astype(jnp.int8)) if _mt_on else None))
        elif _mt_walls:
            kind_name = "mt"
            # the walk records the position a walker is seen at, its bound face's side while it is bound, and the pool
            # label carried with it (inner_step_mt_seen)
            kind = Kind(inner=inner_step_mt_seen, pos_of=(lambda c: c[-1][0]), read_pos_of=(lambda c: c[-1][0]),
                        blt_of=(lambda c: c[3]), label_of=(lambda c: c[-1][2]), bound_of=(lambda c: (c[2] > 0).astype(jnp.int8)))
        elif record:
            kind_name = "relax"
            kind = Kind(inner=inner_step_relax, pos_of=(lambda c: c[0]), read_pos_of=(lambda c: c[0]), blt_of=(lambda c: c[2]),
                        label_of=(lambda c: _pool2(c[5])), bound_of=None)
        else:
            kind_name = "gen"
            kind = Kind(inner=inner_step, pos_of=(lambda c: c[0]), read_pos_of=(lambda c: c[0]))
        read_diagnostics = None
        if cylinder_field:
            read_position = kind.read_pos_of
            if source_labels is None:
                kind = kind._replace(read_pos_of=lambda c: (read_position(c), None))
            else:

                def _signed_labels():
                    # the label table as a constant of the program that reads it (built where the JAX program traces)
                    return jnp.asarray(source_labels, dtype=jnp.int32)
                kind = kind._replace(read_pos_of=lambda c: (read_position(c), _signed_labels()[c[4]]))
            read_diagnostics = lambda arg: cylinder_diagnostics(arg[0])
        has_blt = kind.blt_of is not None
        has_lab = kind.label_of is not None
        ev_comp_on = has_lab and crossing
        ev_bound_on = kind.bound_of is not None and binding

        exact_constant_checks = _measure_read or _pilot_only is not None

        def _walker(raw, cap, K_c3, rd, width, reference, weighted_read, sketch):
            """One walker's walk, window by window: per window its coefficients, contact, field modes, quadratic
            variation and the accumulation chain's residual; the events of its label and bound state (a buffer of
            ``cap`` entries each, counted past it); for the raw subset its positions, contact, label and bound state
            at every block end and its field reads. ``K_c3`` is the field's band (``None``: the field is read for the
            pilot alone); ``rd = (n_read, dt_f, checks, reads)`` the read every ``n_read`` steps of ``dt_f`` seconds
            in all, the trapezoid's ``checks`` of a pilot that reads every step, and whether the raw subset keeps the
            reads at their instants (``reads``) or each block's mean (a pilot's, for the field band)."""
            _n_read, _dt_f, _checks, _keep_reads = rd
            def one(r0_w, key_w, side_w, comp0_w, brem0_w, *rest):
                rest = list(rest)
                # the walker's permeability factor and its object nodes (key, mask): operands of its steps
                fac_w = None if _fac_all is None else rest.pop(0)
                node_w = None if _nodes is None else (rest.pop(0), rest.pop(0))
                codes = rest.pop() if sketch else None
                (f_arrays,) = rest
                combined = bool(width and hybrid_field)
                if width:
                    f_arrays, w_arrays = f_arrays
                    unit_columns = w_arrays[2] if combined else w_arrays[7]
                    if sketch and not combined:
                        row = codes if sketch_S is None else w_arrays[-3][codes]
                        unit_bucket = jnp.all(row == row[0]) & (row[0] > 0)
                        unit_sketch = unit_bucket & (w_arrays[-1] == row[0])
                        if sketch_grouped:                     # The source quartile mask must hold every source too.
                            unit_sketch = unit_sketch & w_arrays[-2]
                        unit_columns = unit_columns | unit_sketch
                if bits == 64 and (kind_name == "pm" or has_permeability):
                    kind_w = kind._replace(inner=(lambda c, s: kind.inner(c, s, fac_w, node_w, walker=key_w)))
                elif fac_w is None and node_w is None:
                    kind_w = kind
                else:
                    kind_w = kind._replace(inner=(lambda c, s: kind.inner(c, s, fac_w, node_w)))
                read = _reader(f_arrays)
                read_weighted = (lambda arg: weighted_read(w_arrays, arg[0], reference, codes, arg[1])) if width else None
                if combined:
                    if cpu_cylinder_read:
                        ordinary, columns = read, read_weighted
                        read = lambda arg: (ordinary(arg), columns(arg)[1])
                    else:
                        read = read_weighted
                    read_weighted = None
                if kind_name == "gen":
                    phys0 = (r0_w, key_w, side_w, jnp.int32(0), _work0())
                    lab0 = jnp.int8(0)
                elif kind_name == "relax":
                    phys0 = (r0_w, key_w, jnp.float32(0.0), side_w, jnp.int32(0), comp0_w, _work0())
                    lab0 = _pool2(comp0_w)
                elif kind_name == "mt":
                    # a walker bound at the start is seen where it is: one the burn-in leaves bound on the near face
                    # of a crossing is seen on the far side until its release; the burn-in ends at equilibrium, where
                    # the crossings each way are as many and alike, so as many are seen across the other way. Its
                    # compartment is its carried side's where the geometry carries one (the side the walk flips), else
                    # the exact classification of its start
                    comp0_mt = jnp.where(side_w < 0, jnp.int32(1), jnp.int32(0)) if _mt_side else comp0_w
                    lab0 = _pool2(comp0_mt)
                    seen0 = (r0_w, comp0_mt, lab0)
                    phys0 = ((r0_w, key_w, brem0_w, jnp.float32(0.0), jnp.int32(0), side_w, _work0(), seen0) if _mt_side
                             else (r0_w, key_w, brem0_w, jnp.float32(0.0), jnp.int32(0), _work0(), seen0))
                else:
                    phys0 = ((r0_w, r0_w, key_w, jnp.float32(0.0), comp0_w, brem0_w, jnp.float32(0.0), _work0()) if _mt_on
                             else (r0_w, r0_w, key_w, jnp.float32(0.0), comp0_w, _work0()))
                    lab0 = _compress_comp_pm(comp0_w)
                bnd0 = (brem0_w > 0).astype(jnp.int8)
                start_read = read(kind.read_pos_of(phys0)) if read is not None else None
                if combined:
                    b_prev0, bg_prev0 = start_read
                else:
                    b_prev0 = start_read
                    if width:
                        bg_prev0 = read_weighted(kind.read_pos_of(phys0))
                ev_c0 = events_init(lab0, cap) if ev_comp_on else None
                ev_b0 = events_init(bnd0, cap) if ev_bound_on else None
                carry0 = (phys0, b_prev0, ev_c0, ev_b0)
                if width:
                    carry0 = carry0 + (bg_prev0,)
                if read_diagnostics is not None:
                    carry0 += (jnp.zeros(2, jnp.int32),)

                def interval(c, b):
                    phys_a = c[0]
                    blt_a = kind.blt_of(phys_a) if has_blt else None
                    c, mom = _moment_scan(kind_w, c, sub_steps, m, dtype=_acc, read=read, n_ch=_n_ch, n_read=_n_read, dt_f=_dt_f,
                                          step0=b * sub_steps, checks=_checks, keep_reads=(raw and _keep_reads),
                                          exact_constant_checks=exact_constant_checks, weighted_read=read_weighted,
                                          combined_read=combined, read_diagnostics=read_diagnostics)
                    phys = c[0]
                    ys = (kind.pos_of(phys), (kind.blt_of(phys) - blt_a) if has_blt else None,
                          kind.label_of(phys) if has_lab else None, kind.bound_of(phys) if kind.bound_of is not None else None,
                          (None if read is None else mom[8] if _keep_reads else mom[4][0] / h_f32))
                    return c, ys, mom

                emit = (lambda ys: ys) if raw else None
                count = None if (not has_lab or crossing) else (lambda ys: ys[2] != lab0)

                def window(c, w):
                    r_start = kind.pos_of(c[0])
                    if read_diagnostics is not None:
                        # The shared endpoint belongs to both adjacent trapezoid windows.
                        c = c[:-1] + (read_diagnostics(kind.read_pos_of(c[0])).astype(jnp.int32),)
                    rs = ring_scan(interval, c, n_bw, K, m, has_blt=has_blt, dtype=_acc, K_c3=K_c3,
                                   n_ch=_n_ch, emit=emit, count=count, offset=w * n_bw,
                                   n_checks=len(_checks), segments=_seg, weighted_width=width)
                    c, ap, ab, af, e, n, (qp, qb, qf, qd, ec), asg = rs[:8]
                    C, resid = coefficient_form(r_start, kind.pos_of(c[0]), ap, scale)
                    blt = (jnp.zeros((0,), _acc), jnp.zeros((), _acc)) if not has_blt else (scale * ab[1:], ab[0])
                    fc = jnp.zeros((0, 0), _acc) if af is None else field_mode_form(af, T_win)
                    out_w = (C, resid, blt, qp, (jnp.zeros((), _acc) if qb is None else qb), fc,
                             (jnp.zeros((0,), _acc) if qf is None else qf), (jnp.zeros((0,), _acc) if qd is None else qd),
                             (jnp.zeros((2, 0, 0), _acc) if ec is None else ec), (jnp.int32(0) if n is None else n), e, asg,
                             c[-1] if read_diagnostics is not None else None)
                    if width:
                        modes = field_mode_form(rs[8], T_win)
                        compact = modes[:, :2 * n_channels].reshape(K_c3, n_channels, 2)
                        total = jnp.stack((-2 * fc[:, 1], 2 * fc[:, 3]), axis=-1)
                        # A unit weight at every source is the ordinary field in compact coordinates.
                        # Use its projection directly to preserve the ordinary reduction's float32 bits.
                        compact = jnp.where(unit_columns[None, :, None], total[:, None, :], compact)
                        modes = jnp.concatenate((compact.reshape(K_c3, -1), modes[:, 2 * n_channels:]), axis=1)
                        out_w += (modes,)
                    return c, out_w

                c, outs = jax.lax.scan(window, carry0, jnp.arange(n_win, dtype=jnp.int32))
                (C, resid, blt, qp, qb, fc, qf, qd, ec, n, e, asg, read_counts), grp_out = outs[:13], outs[13:]
                seg_out = ()
                if _seg is not None:                       # the windows' rows in window order, then the block length
                    acc_s = asg[0]
                    for i in range(1, n_win):
                        acc_s = acc_s + asg[i]
                    seg_out = (jnp.asarray(dt_actual, _acc) * acc_s,)
                flat = lambda a: None if a is None else a.reshape((n_win * n_bw,) + a.shape[2:])
                e = (None,) * 5 if e is None else tuple(flat(x) for x in e)
                z = jnp.zeros((0,), jnp.float32)
                pos = jnp.concatenate([r0_w[None], e[0]], axis=0).astype(jnp.float32) if raw else z     # stored float32
                dlog = jnp.concatenate([jnp.zeros((1,), jnp.float32), e[1]]).astype(jnp.float32) if (raw and has_blt) else z
                occ = jnp.concatenate([lab0[None], e[2]]) if (raw and e[2] is not None) else jnp.zeros((0,), jnp.int8)
                bnd = jnp.concatenate([bnd0[None], e[3]]) if (raw and e[3] is not None) else jnp.zeros((0,), jnp.int8)
                fs = (jnp.concatenate([b_prev0[None], e[4].reshape((-1, _n_ch))], axis=0) if (raw and e[4] is not None)
                      else jnp.zeros((0, 0), jnp.float32))         # the reads at their instants, or each block's mean
                phys, _bp, ev_c, ev_b = c[:4]
                evz = (jnp.int32(0), jnp.zeros((0,), jnp.int32), jnp.zeros((0,), jnp.int8))
                ev_c_out = evz if ev_c is None else (ev_c.n, ev_c.steps, ev_c.labels)
                ev_b_out = evz if ev_b is None else (ev_b.n, ev_b.steps, ev_b.labels)
                work_f = phys[-2] if kind_name == "mt" else phys[-1]          # the MT carry ends in what the walker is seen as
                bad = phys[3] if kind_name == "gen" else (phys[4] if kind_name in ("relax", "mt") else jnp.int32(0))
                if _carries_tube:                  # beside the refused steps: whether the walker ends outside its own tube
                    bad = jnp.stack([bad, (~geometry.holds_tube(kind.pos_of(phys), side_w)).astype(jnp.int32)])
                trial = ()
                if _trial is not None:                                         # the record leaves the work as its own arrays
                    trial, work_f = tuple(jax.tree_util.tree_leaves(work_f[3])), work_f[:3]
                read_out = () if read_counts is None else (read_counts,)
                return (C, resid, blt[1], blt[0], lab0, bnd0, fc, qf, qd, ec, occ, bnd, fs, pos, dlog, qp, qb, *seg_out, *trial, *read_out,
                        *grp_out, ev_c_out, ev_b_out, n.sum(), bad, work_f)
            return one

        def _batch_fn(raw, cap, K_c3, rd, width, reference, weighted_read, weighted_key, sketch):
            return cached_batch(geometry, ("coefficient walk", kind_name, raw, cap, K_c3, crossing, binding, n_blocks, n_win,
                                           sub_steps, float(dt_sim), diffusivity, K, m, kappa_MT, dwell_time, _counting,
                                           _f_key, rd, _acc.name) + (() if bits == 32 else (bits, int(seed))) + (() if _trial is None else (("trial record", _trial["slots"]) + _trial["key"],))
                                + (() if _seg is None else (("segments", tuple(int(x) for x in _seg[0]), tuple(int(x) for x in _seg[1])),))
                                + (() if _fac_all is None else (("permeability factor",),))
                                + (("exact constant checks",) if exact_constant_checks else ())
                                + (() if _nodes is None else (("object nodes",) + _nodes.table.key,))
                                + (() if not width else ((weighted_key, reference),)),
                                lambda: jax.jit(jax.vmap(_walker(raw, cap, K_c3, rd, width, reference,
                                                               weighted_read, sketch),
                                                         in_axes=(0, 0, 0, 0, 0) + (() if _fac_all is None else (0,))
                                                         + (() if _nodes is None else (0, 0)) + (None,)
                                                         + ((0,) if sketch else ())),
                                                    compiler_options=walk_compiler_options()))

        names = ("C", "resid", "blt_end", "blt_bands", "lab", "bnd", "fc", "qv_f", "qv_d", "chk", "occ", "bound", "fs", "pos", "dlog",
                 "qv_pos", "qv_blt") + (() if _seg is None else ("seg",)) + (() if _trial is None else _trial_names)
        if cylinder_field:
            names += ("field_read_counts",)
        dev = [0]
        _rd = [(1, float(dt_sim), (), True)]                # the read the batches take: the step's, then the walk's

        def _device_batch(sel, raw, cap, K_c3, rd, kernel=None, reference=False):
            r0_b = r0_all[sel]
            comp0_b = (comp0_all[sel] if kind_name == "pm" else
                       jnp.asarray(geometry.classify_positions_exact(r0_b), jnp.int32) if kind_name in ("relax", "mt")
                       else jnp.zeros((r0_b.shape[0],), jnp.int32))
            n_b = int(r0_b.shape[0])
            pad = (lambda x: x) if n_b % WALKER_LANES == 0 else \
                (lambda x: jnp.concatenate([x, jnp.repeat(x[-1:], WALKER_LANES - n_b % WALKER_LANES, axis=0)]))
            fac_b = () if _fac_all is None else (pad(_fac_all[sel]),)
            node_b = () if _nodes is None else (pad(jnp.asarray(_nodes.keys[sel])), pad(jnp.asarray(_nodes.mask[sel])))
            arrays, width, read, key, sketch = _f_arrays, 0, None, None, ()
            sketch_args = ()
            keys_b = pad(walker_keys_all[sel])
            if kernel is not None:
                w_arrays, read, key, _, with_unsigned, sketch = kernel
                if sketch:
                    key_words = np.asarray(keys_b)
                    salt_input = (signed_buckets(key_words, matrix.shape[0], sketch_G, sketch_rule)
                                  if sketch_S is None else salt_groups(key_words, sketch_S))
                    sketch_args = (jnp.asarray(salt_input),)
                arrays = (_f_arrays, w_arrays)
                width = _cost_field_channels(0, n_channels, with_unsigned, None, hybrid_field=hybrid_field,
                                             reference=reference)
            precision = jax.enable_x64(True) if cpu_cylinder_read else contextlib.nullcontext()
            with precision:
                out = _batch_fn(raw, cap, K_c3, rd, width, reference, read, key, sketch)(
                    pad(r0_b), keys_b, pad(_side0(r0_b, keys_b[:n_b])),
                    pad(comp0_b), pad(brem0_all[sel]), *fac_b, *node_b, arrays, *sketch_args)
            return jax.tree_util.tree_map(lambda x: x[:n_b], out)

        def _call(a, b, raw, cap, K_c3, rd=None, production=False):
            sel = slice(a, b) if b is not None else np.asarray(a)
            rd = _rd[0] if rd is None else rd
            extra = {}
            if production and weighted and membership[a:b].any():
                # Each walker takes one set of steps with exactly the weighted columns it selected.
                patterns, labels = np.unique(membership[a:b], axis=0, return_inverse=True)
                parts = []
                absolute_parts = []
                group_parts = [[] for _ in groups]
                reference_parts = [[] for _ in groups]
                for pattern_id, pattern in enumerate(patterns):
                    indices = np.flatnonzero(labels == pattern_id)
                    active_groups = tuple(np.flatnonzero(pattern))
                    kernel = weighted_kernel(active_groups) if active_groups else None
                    last_sample = max((sample_rows[g][-1] for g in active_groups if len(sample_rows[g])), default=-1)
                    n_sample = np.searchsorted(indices, last_sample - a, side="right")
                    batches = ((indices[:n_sample], True), (indices[n_sample:], False))
                    for batch, reference in batches:
                        if not len(batch):
                            continue
                        out = jax.tree_util.tree_map(
                            np.asarray, _device_batch(a + batch, raw, cap, K_c3, rd, kernel, reference))
                        if kernel is not None:
                            _, _, _, active_partition, with_unsigned, _ = kernel
                            modes = out[len(names)]
                            out = out[:len(names)] + out[len(names) + 1:]
                            compact = modes[..., :2 * n_channels]
                            end = 2 * n_channels + 2 * with_unsigned
                            if not hybrid_field:
                                # the column's absolute-term integral: mode 0 of the block after the reference's
                                start = end + (12 * n_channels if reference else 0)
                                absolute_parts.append((batch, modes[..., 0, start:start + 2 * n_channels]))
                            columns = compact.reshape(*compact.shape[:-1], n_channels, 2)
                            if active_partition is not None:
                                partition_modes = (modes[..., 2 * n_channels:end] if with_unsigned else
                                                   columns[..., active_partition, :].sum(axis=-2, dtype=np.float64))
                                total = out[names.index("fc")]
                                host_pair = np.stack((-2 * total[..., 1], 2 * total[..., 3]), axis=-2)
                                check_modes(partition_modes.swapaxes(-2, -1), host_pair, "field_partition")
                            for g in active_groups:
                                modes_g = columns[..., groups[g]["columns"], :]
                                group_parts[g].append((batch, modes_g.reshape(*compact.shape[:-1], -1)))
                                if reference and len(sample_rows[g]):
                                    count = np.searchsorted(batch, sample_rows[g][-1] - a, side="right")
                                    if count:
                                        host_modes = modes[:count, ..., end:end + 12 * n_channels].reshape(count, *compact.shape[1:-1], n_channels, 12)
                                        columns_g = list(range(n_channels)) if legacy_weighted else groups[g]["columns"]
                                        host_modes = host_modes[..., columns_g, :]
                                        reference_parts[g].append((batch[:count], host_modes.reshape(*host_modes.shape[:-2], -1)))
                        parts.append((batch, out))
                for key, pieces in zip((*group_keys, *reference_keys), (*group_parts, *reference_parts)):
                    if len(pieces) == 1:
                        extra[key] = pieces[0][1]
                    elif pieces:
                        row_order = np.argsort(np.concatenate([batch for batch, _ in pieces]))
                        extra[key] = np.concatenate([modes for _, modes in pieces])[row_order]
                if len(parts) == 1:
                    out = parts[0][1]
                else:
                    def restore_rows(*arrays):
                        restored = np.empty((b - a,) + arrays[0].shape[1:], dtype=arrays[0].dtype)
                        for (indices, _), array in zip(parts, arrays):
                            restored[indices] = array
                        return restored

                    out = jax.tree_util.tree_map(restore_rows, *(part for _, part in parts))
                if absolute_parts:
                    # (walkers, windows, 2 * columns) in the batch's row order; a walker no group selected reads none
                    absolute = np.zeros((b - a,) + absolute_parts[0][1].shape[1:], np.float64)
                    for rows_, values in absolute_parts:
                        absolute[rows_] = values
                    extra["weighted_absolute"] = absolute
            else:
                out = _device_batch(sel, raw, cap, K_c3, rd)
            *arrs, ev_c, ev_b, n_dev, bad_f, work_f = out
            got = {k: np.asarray(v) for k, v in zip(names, arrs)}
            if _carries_tube:                                    # (walkers, 2): refused steps, ended outside the own tube
                bad_f = np.asarray(bad_f)
                got["tube_exit"] = bad_f[..., 1].astype(np.int8)
                bad_f = bad_f[..., 0]
            if cylinder_field and np.any(got["field_read_counts"][..., 1]):
                raise ValueError("field_read_outside_cell: expected finite positions within one cell translation")
            got.update(extra)
            for key, ev in (("c", ev_c), ("b", ev_b)):                      # the events compacted per batch: (counts, t, label)
                n_ev, steps_ev, labs_ev = (np.asarray(x) for x in ev)
                got["ev_" + key] = _compact_events(n_ev, steps_ev, labs_ev, dt_sim)
                got["ev_max_" + key] = int(n_ev.max()) if n_ev.size else 0  # the count reached, buffer or no buffer
            return got, int(np.asarray(bad_f, np.int64).sum()), work_f, int(np.asarray(n_dev, np.int64).sum())

        if _pilot_only is not None:
            return _jax_field_pilot(_call, np.arange(n_walkers), pilot_checks, pilot_request.dt_sim, True)

        _backend_block = {}                                                  # how the backend accumulated: precision, window, summation

        def _node_rows(sel):
            """The request's object nodes for the walkers ``sel`` (a slice or indices): their mask rows and their
            stable indices ``first_walker + row``; nothing for a walk without them."""
            if _nodes is None:
                return {}
            rows = np.arange(int(n_walkers), dtype=np.int64)[sel]
            return dict(object_nodes=_nodes.echo._replace(walkers=_nodes.mask[sel].copy()),
                        object_node_index=np.int64(first_walker) + rows)

        transport_ids = (geometry.transport_to_spec_pools()
                         if _backend is not None and geometry._is_packed_myelinated and geometry.split_lumens else None)
        if transport_ids is not None and r0 is not None and comp0_all is not None:
            explicit_lumens = np.asarray(geometry.transport_pool_of(comp0_all)) == 1
            start_pool_ids = np.asarray(geometry.pool_of(comp0_all))
            if np.any(explicit_lumens & (start_pool_ids != transport_ids[1])):
                raise ValueError(f"backend {_backend_name!r}: explicit starts seed intra_sealed in a split lumen cell")

        def spec_pool_labels(labels):
            if np.any((labels < 0) | (labels >= len(transport_ids))) or np.any(transport_ids[labels] < 0):
                raise ValueError(f"backend {_backend_name!r} returned invalid transport pool labels for the split lumen cell")
            return transport_ids[labels]

        def _backend_weighted_modes(result, sel, req, keys, field_bands):
            """Check a weighted batch's layout and binding before storing its modes in walk order."""
            prefix = f"field_weights: backend {_backend_name!r}"
            if result is None:
                raise ValueError(f"{prefix} returned no weighted result")
            if result.digest != matrix_digest:
                raise ValueError(f"{prefix} returned a weight digest different from the request")
            if tuple(result.shape) != matrix.shape:
                raise ValueError(f"{prefix} returned a weight shape different from the request")
            if result.selections_digest != groups_digest:
                raise ValueError(f"{prefix} returned a different selections_digest")
            if any(result.metadata.get(key) != value for key, value in sketch_meta.items()):
                raise ValueError(f"{prefix} did not return the requested sketch digest and layout")
            if field_selections is None:
                returned = [dict(rows=result.rows, coeffs=result.coeffs,
                                 reference=getattr(result, "reference", None))]
            else:
                returned = result.weighted_groups
                if returned is None or len(returned) != len(groups):
                    raise ValueError(f"{prefix} returned a different number of selection groups")
            output = {}
            for g, (group, got) in enumerate(zip(groups, returned)):
                columns = group["columns"]
                selected = np.flatnonzero(membership[sel, g])
                if not np.array_equal(got["rows"], selected):
                    raise ValueError(f"{prefix} returned different rows for selection group {g}")
                if field_selections is not None:
                    check_group_rows(got, len(keys))
                    if (got["columns"] != columns or got["selector"] != group["selector"]
                            or got["dense"] != (group["selector"] == "all")
                            or not np.array_equal(got["indices"], selected)
                            or not np.array_equal(got["keys"], keys[selected])):
                        raise ValueError(f"{prefix} returned a different binding for selection group {g}")
                coeffs = np.asarray(got["coeffs"])
                shape = (len(selected), n_win, len(columns), 2, req.K_c3)
                if coeffs.shape != shape or coeffs.dtype.kind != "f":
                    raise ValueError(f"{prefix} returned weighted coefficients of shape {coeffs.shape} and "
                                     f"dtype {coeffs.dtype} for group {g}, expected floating-point {shape}")
                reference = got.get("reference")
                if reference is not None:
                    reference = np.asarray(reference)
                    reference_shape = (min(len(selected), MAP_SAMPLE_WALKERS), n_win, len(columns), 12, req.K_c3)
                    if reference.shape != reference_shape or reference.dtype != np.dtype("float32"):
                        raise ValueError(f"{prefix} returned weighted reference of shape {reference.shape} and "
                                         f"dtype {reference.dtype} for group {g}, expected float32 {reference_shape}")
                    # The walk-wide sample takes a prefix of each batch in ordinary row order.
                    start, stop = np.searchsorted(sample_rows[g], [sel.start, sel.stop])
                    count = stop - start
                    output[reference_keys[g]] = reference[:count]
                if len(selected):
                    if partition is not None and partition[0] in columns:
                        lanes = [columns.index(col) for col in partition]
                        partition_modes = coeffs[:, :, lanes].sum(axis=2, dtype=np.float64)
                        total = field_bands[selected]
                        host_pair = np.stack((-2 * total[:, :, 1], 2 * total[:, :, 3]), axis=-2)
                        check_modes(partition_modes, host_pair, "field_partition")
                    output[group_keys[g]] = coeffs
            return output

        def _backend_call(a, b, raw, cap, K_c3, rd=None, production=False):
            """One batch through the backend (#747): its :class:`~dmipy_sim.engine.backends.CoefficientBatch` laid out
            under the names of the JAX batch, the walk converting nothing -- a backend that hands back a walk of saves
            is refused by name."""
            nonlocal device_budget
            from .backends import CoefficientBatch
            sel = slice(a, b) if b is not None else np.asarray(a)          # a range of walkers, or a pilot's indices
            n_b = int(r0_all[sel].shape[0])
            req = res.request._replace(raw_subset=(n_b if raw else 0), K_c3=(0 if K_c3 is None else int(K_c3)), drop_pool_changes=bool(drop_pool_changes),
                                       events=(int(cap) if cap else res.request.events),
                                       **({} if _trial is None else dict(trial_slots=int(_trial["slots"]))),
                                       field_read_interval=(float(res.field_read["dt_f"]) if res.field_read is not None else 0.0),
                                       permeability_factor=(None if _fac_all is None else np.asarray(_fac_all[sel], np.float32)),
                                       **_node_rows(sel))
            r0_b = np.ascontiguousarray(np.asarray(r0_all[sel]), np.float32)
            keys_b = np.ascontiguousarray(np.asarray(walker_keys_all[sel]), np.uint32)
            brem_b = np.ascontiguousarray(np.asarray(brem0_all[sel]), np.float32) if binding else None
            roundoff_kw = {}
            if production and req.K_c3:
                method = _backend.walk_weighted if weighted else _backend.walk_batch
                roundoff_kw = backend_roundoff_kwargs(method, n_b, None if start_voxel is None else start_voxel[sel])
            if production and weighted:
                batch, weighted_result = _backend.walk_weighted(
                    req, r0_b, keys_b, mask=membership[sel, 0] if field_selections is None else None,
                    selections=groups if field_selections is not None else None, weights=matrix,
                    digest=matrix_digest, start_voxel=None if start_voxel is None else start_voxel[sel],
                    sketch=field_sketch, partition=partition,
                    **({"near_far_tables": hybrid_tables} if hybrid_field else {}),
                    **({"salt_table": field_sketch_table} if field_sketch_table is not None else {}),
                    **roundoff_kw)
            else:
                batch = _backend.walk_batch(req, r0_b, keys_b, **({"dwell0": brem_b} if binding else {}), **roundoff_kw)
            if not isinstance(batch, CoefficientBatch):
                raise ValueError(f"backend {_backend_name!r} returned a {type(batch).__name__} for the coefficient walk; the "
                                 f"producer takes a CoefficientBatch (the bands accumulated in the walk) and converts "
                                 f"nothing: a walk of saves is refused (dmipy-sim#747)")
            echo = batch.bounce_budget
            if echo is None:
                raise ValueError(f"bounce_budget_missing: backend {_backend_name!r} did not echo its enforced budget")
            if isinstance(echo, (bool, np.bool_)) or not isinstance(echo, (int, np.integer)) or echo < 0:
                raise ValueError(f"bounce_budget_invalid: backend {_backend_name!r} echoed {echo!r}")
            if facade_budget is not None and echo != facade_budget:
                raise ValueError(f"bounce_budget_mismatch: facade {facade_budget}, device {echo}")
            if uses_myelin_traj and echo == 0:
                raise ValueError(f"bounce_budget_invalid: backend {_backend_name!r} echoed zero for a myelinated walk")
            if production:
                if device_budget is not None and echo != device_budget:
                    raise ValueError(f"bounce_budget_mismatch: prior device batch {device_budget}, device {echo}")
                device_budget = int(echo)
            if field_calibration is not None and batch.precision != calibration_scope["backend"]["precision"]:
                raise ValueError(f"field_calibration: backend {_backend_name!r} returned precision {batch.precision!r} "
                                 f"after declaring {calibration_scope['backend']['precision']!r}")
            if (int(batch.K), int(batch.m), int(batch.sub_steps)) != (K, m, int(sub_steps)):
                raise ValueError(f"backend {_backend_name!r} accumulated (K, m, sub_steps) = {(batch.K, batch.m, batch.sub_steps)} "
                                 f"for a request of {(K, m, int(sub_steps))}")
            if int(batch.n_windows) != n_win:
                raise ValueError(f"backend {_backend_name!r} accumulated {batch.n_windows} storage windows for a walk of {n_win}")
            C = np.asarray(batch.position_coeffs, np.float64)
            if C.shape != (n_b, n_win, K + 2, 3):
                raise ValueError(f"backend {_backend_name!r} returned position coefficients of shape {C.shape}; "
                                 f"the batch of {n_b} walkers in {n_win} windows at K = {K} has {(n_b, n_win, K + 2, 3)}")
            _backend_block.update(precision=str(batch.precision), ring=batch.ring, accumulation=batch.accumulation,
                                  projection_precision=batch.projection_precision,
                                  resid_known=batch.k0_residual is not None)
            if req.K_c3 and (batch.field_bands is None or np.asarray(batch.field_bands).shape != (n_b, n_win, _n_ch, int(req.K_c3))):
                raise ValueError(f"backend {_backend_name!r} returned field modes of shape "
                                 f"{None if batch.field_bands is None else np.asarray(batch.field_bands).shape} for a walk that reads "
                                 f"the {_n_ch} channels of its {type(field_basis).__name__} at K_c3 = {req.K_c3} in {n_win} windows: "
                                 f"{(n_b, n_win, _n_ch, int(req.K_c3))}")
            if req.K_c3 and not (batch.dt_f is not None and abs(float(batch.dt_f) - float(req.field_read_interval)) <= 1e-9 * float(req.field_read_interval)):
                raise ValueError(f"backend {_backend_name!r} read the field every {batch.dt_f!r} s; the walk reads it every "
                                 f"{req.field_read_interval!r} s")
            zw = np.zeros((n_b, n_win), np.float32)
            # Weighted output rows are cast as they are written into the shard's storage.
            defer_cast = production and weighted
            got = {"C": C if defer_cast else C.astype(np.float32),
                   "resid": (np.zeros((n_b, n_win, 3), np.float32) if batch.k0_residual is None else np.asarray(batch.k0_residual, np.float32)),
                   "blt_end": (zw if batch.boundary_endpoint is None else np.asarray(batch.boundary_endpoint, np.float32)),
                   "blt_bands": (np.zeros((n_b, n_win, K), np.float32) if batch.boundary_bands is None else np.asarray(batch.boundary_bands, np.float32)),
                   "lab": (np.zeros((n_b,), np.int8) if batch.compartment is None else np.asarray(batch.compartment, np.int8)),
                   "bnd": ((brem_b > 0.0).astype(np.int8) if binding else np.zeros((n_b,), np.int8)),
                   "fc": (np.zeros((n_b, n_win, 0, 0), np.float32) if batch.field_bands is None
                          else np.transpose(np.asarray(batch.field_bands, None if defer_cast else np.float32), (0, 1, 3, 2))),
                   "qv_f": (np.zeros((n_b, n_win, 0), np.float32) if batch.field_qv is None else np.asarray(batch.field_qv, np.float32)),
                   "qv_d": (np.zeros((n_b, n_win, 0), np.float32) if batch.field_qv_increments is None
                            else np.asarray(batch.field_qv_increments, np.float32)),
                   "chk": np.zeros((n_b, n_win, 2, 0, 0), np.float32),
                   "qv_pos": (np.zeros((n_b, n_win, 3), np.float32) if batch.qv_positions is None else np.asarray(batch.qv_positions, np.float32)),
                   "qv_blt": (zw if batch.qv_boundary is None else np.asarray(batch.qv_boundary, np.float32))}
            if roundoff_kw:
                bound = backend_roundoff(batch, roundoff_kw["roundoff_voxel"])
                if bound is None:
                    raise ValueError("field_roundoff_missing: backend returned no requested roundoff evidence")
                got["field_roundoff"] = bound
                columns = backend_roundoff_columns(batch)
                if columns is not None:
                    got["field_roundoff_columns"], got["field_roundoff_active"] = columns
            if production and weighted:
                got.update(_backend_weighted_modes(weighted_result, sel, req, keys_b, batch.field_bands))
            sv = batch.saves
            got["pos"] = np.zeros((0,), np.float32) if sv is None else np.asarray(sv.positions, np.float32)
            got["dlog"] = np.zeros((0,), np.float32) if (sv is None or sv.boundary_local_time is None) else np.asarray(sv.boundary_local_time, np.float32)
            got["occ"] = np.zeros((0,), np.int8) if (sv is None or sv.compartment is None) else np.rint(np.asarray(sv.compartment)).astype(np.int8)
            got["bound"] = np.zeros((0,), np.int8); got["fs"] = np.zeros((0, 0), np.float32)
            for key, ev, on in (("c", batch.events, ev_comp_on), ("b", batch.bound_events, ev_bound_on)):
                if ev is None:
                    if on and key == "c":
                        raise ValueError(f"backend {_backend_name!r} returned no C1 event list for a walk whose walkers can change "
                                         f"pool; the event list is the walk's occupancy (RPK.md 9.5.7) and nothing is derived in its place")
                    if on and key == "b":
                        raise ValueError(f"backend {_backend_name!r} returned no bound events for a walk that binds; the event "
                                         f"list is the walk's bound column (RPK.md 9.5.7) and nothing is derived in its place")
                    got["ev_" + key] = (np.zeros((n_b,), np.int64), np.zeros((0,), np.float64), np.zeros((0,), np.int8))
                    got["ev_max_" + key] = 0
                    continue
                off, t, lab = (np.asarray(x) for x in ev)
                counts = np.diff(off.astype(np.int64))
                got["ev_" + key] = (counts, np.asarray(t, np.float64), np.asarray(lab, np.int8))
                got["ev_max_" + key] = int(counts.max()) if counts.size else 0
            if kind_name == "mt" and raw:
                # the MT walk's raw subset keeps the label and the bound state AT each block end, as its JAX kernel does:
                # read off the exact event lists at the block ends (the label a step ends on holds from the step's end)
                n_t = int(n_blocks) + 1
                t_b = np.arange(n_t) * float(dt_actual)
                def _at_block_ends(start, ev_c):
                    out = np.repeat(np.asarray(start, np.int8)[:, None], n_t, axis=1)
                    counts, t_ev, lab_ev = ev_c
                    off = np.concatenate([[0], np.cumsum(counts)])
                    for i in range(n_b):
                        for k in range(off[i], off[i + 1]):
                            out[i, t_b >= t_ev[k] - 0.5 * float(dt_sim)] = lab_ev[k]
                    return out
                got["occ"] = _at_block_ends(got["lab"], got["ev_c"]) if ev_comp_on else np.repeat(got["lab"][:, None], n_t, axis=1)
                got["bound"] = _at_block_ends(got["bnd"], got["ev_b"])
            if transport_ids is not None and has_lab:
                if batch.compartment is None:
                    raise ValueError(f"backend {_backend_name!r} returned no transport pool labels for the split lumen cell")
                got["lab"] = spec_pool_labels(got["lab"])
                got["occ"] = spec_pool_labels(got["occ"])
                counts, times, labels = got["ev_c"]
                got["ev_c"] = (counts, times, spec_pool_labels(labels))
            if _trial is not None:
                k, modes = int(_trial["slots"]), int(record_trials.modes)
                want = ((n_b, k), (n_b, k), (n_b, k), (n_b, k, modes), (n_b,), (n_b,))
                tr = batch.trial_record
                shapes = None if tr is None else tuple(np.shape(x) for x in tr)
                if shapes != want:
                    raise ValueError(f"backend {_backend_name!r} returned a trial record of shapes {shapes} for a walk that "
                                     f"records its membrane trials in {k} slots: (key, n, N, S, count, exceed) of shapes {want}")
                counts = {}
                n_keys = len(_trial["radii"]) * (len(_steps) - 1)
                for name, x, lo, hi in (("key", tr[0], -1, n_keys - 1), ("n", tr[1], 0, None), ("N", tr[2], 0, None),
                                        ("count", tr[4], 0, None), ("exceed", tr[5], 0, None)):
                    a = np.asarray(x)
                    hi = np.iinfo(np.int32).max if hi is None else hi
                    if not np.issubdtype(a.dtype, np.integer) or (a.size and (int(a.min()) < lo or int(a.max()) > hi)):
                        raise ValueError(f"backend {_backend_name!r} returned the trial record's {name} as {a.dtype} in "
                                         f"[{a.min() if a.size else None}, {a.max() if a.size else None}]: "
                                         + ("a key is an integer in [-1, n_objects * n_bands)" if name == "key"
                                            else "a count is an integer in [0, 2^31)"))
                    counts[name] = a.astype(np.int32)
                S_b = np.asarray(tr[3])
                if not np.issubdtype(S_b.dtype, np.floating):
                    raise ValueError(f"backend {_backend_name!r} returned the trial record's S as {S_b.dtype}: the sums are "
                                     f"floating point, in the backend's accumulation precision")
                if S_b.dtype != _trial_dtype:
                    raise ValueError(f"backend {_backend_name!r} returned the trial record's S as {S_b.dtype} where it declared "
                                     f"trial_sum_dtype '{_trial_dtype.name}': the sums of the record it returns are "
                                     f"{_trial_dtype}, on every batch")
                got.update(tr_key=counts["key"], tr_n=counts["n"], tr_N=counts["N"], tr_S=S_b, tr_c=counts["count"],
                           tr_x=counts["exceed"])
            work_b = tuple(None if w is None else np.asarray(w) for w in batch.work)
            if drop_pool_changes:
                if batch.pool_changed is None or np.asarray(batch.pool_changed).shape != (n_b,):
                    raise ValueError(f"backend {_backend_name!r} returned no per-walker pool-change mask for a walk that asked "
                                     f"for one (drop_pool_changes)")
                got["pc"] = np.asarray(batch.pool_changed, bool)
            return got, int(np.asarray(batch.illegal, np.int64).sum()), work_b, 0

        _walk_batch = _call if _backend is None else _backend_call

        def _backend_field_pilot(idx, checks, cap):
            """The field pilot on the backend (:func:`field_pilot_on_backend`) of the walkers ``idx``, with the
            pilot's start labels as the JAX pilot takes them."""
            idx = np.asarray(idx)
            req = res.request._replace(
                events=(int(cap) if cap else res.request.events), raw_subset=0,
                drop_pool_changes=bool(drop_pool_changes),
                permeability_factor=(None if _fac_all is None else np.asarray(_fac_all[idx], np.float32)),
                dwell0=(np.ascontiguousarray(brem0_all[idx], np.float32) if binding else None),
                **({} if _trial is None else dict(trial_slots=int(_trial["slots"]))),
                **_node_rows(idx))
            run.progress(0, idx.size)
            got = field_pilot_on_backend(_backend, req, np.ascontiguousarray(r0_all[idx], np.float32),
                                         np.ascontiguousarray(walker_keys_all[idx], np.uint32), checks)
            run.progress(idx.size, idx.size)
            if kind_name == "relax":
                lab = np.minimum(np.asarray(geometry.classify_positions_exact(r0_all[idx]), np.int64), 1).astype(np.int8)
            elif kind_name == "pm":
                lab = np.asarray(_compress_comp_pm(comp0_all[idx])).astype(np.int8)
            else:
                lab = np.zeros((idx.shape[0],), np.int8)
            return dict(got, lab=lab)

        def _read_pilot(indices, checks, cap):
            if _pilot_name == JAX:
                return _jax_field_pilot_for_request(res.request, checks, call=_call, indices=indices,
                                                    keep_means=res.K_c3 is None)
            return _backend_field_pilot(indices, checks, cap)

        from .accumulate import pilot_walkers
        if _measure_read:
            from .accumulate import READ_CONSTANT
            from .calibration import FieldReadCalibration, fixed_step_constants
            if _measure_pilot_walkers is None:
                indices = np.arange(n_walkers)
                spread_evidence = {}
            else:
                indices = pilot_walkers(n_walkers, _measure_pilot_walkers)
                spread_evidence = dict(walk_walkers=int(n_walkers), pilot_rule="pilot_walkers")
            checks = tuple(calibration_scope["checks"])
            run.phase("field pilot", walkers=len(indices))
            got = _read_pilot(indices, checks, res.events_capacity)
            rung = next((d for d in checks if d >= calibration_scope["n_read"]), None)
            if rung is None:
                constants, errors = [READ_CONSTANT] * _n_ch, [None] * _n_ch
            else:
                constants, errors = fixed_step_constants(got["chk"][:, :, :, checks.index(rung), :],
                                                         float(dt_sim), rung, calibration_scope["channels"])
            return FieldReadCalibration.create(scope=calibration_scope, rung=rung, constants=constants,
                                               standard_error=errors, pilot_walkers=len(indices), seed=int(seed),
                                               **spread_evidence)

        # ── The pilots: the events buffer's capacity (the largest count a pilot walker reached, with a margin) and
        # the field's band (the ladder on the pilot's block means), each a walk of PILOT_WALKERS walkers spread over the walk (accumulate.pilot_walkers)
        # thrown away afterwards; the production program is compiled once they are known.
        pidx = pilot_walkers(n_walkers)                    # spread over the walk: its walkers are seeded pool by pool
        n_pilot = int(pidx.shape[0])
        cap = res.events_capacity
        events_record = None
        trial_slots_record = None
        got_trial_pilot = None                 # the trial record's pilot, walked at an events capacity of 0
        if _trial is not None and _trial_device is None:
            # the slots: the spec's, or the pilot's largest count of distinct (object, band) pairs with the margin. A
            # pilot walker that meets more pairs than it carries is an upper count; the pilot walks again at twice it
            # until its largest count fits, so the count the rule reads is exact
            n_pairs = len(_trial["radii"]) * (len(_steps) - 1)
            if record_trials.slots is None:
                run.phase("trial record pilot", walkers=n_pilot)
                while True:
                    got_trial_pilot, _, _, _ = _walk_batch(pidx, None, False, 0, None)
                    top_pairs = int(np.asarray(got_trial_pilot["tr_c"]).max())
                    if top_pairs <= _trial["slots"]:
                        break
                    _trial["slots"] = min(n_pairs, 2 * top_pairs)
                    _tr.check_bytes(_trial["slots"], record_trials.modes, _trial_dtype.itemsize)
                pilot_slots = int(_trial["slots"])
                _trial["slots"] = _tr.pilot_capacity(top_pairs, n_pairs)
                trial_slots_record = dict(rule="pilot", pilot_walkers=n_pilot, pilot_slots=pilot_slots,
                                          pilot_max_pairs=top_pairs, pairs=n_pairs,
                                          margin=dict(factor=float(_tr.SLOTS_MARGIN[0]), plus=int(_tr.SLOTS_MARGIN[1])))
            else:
                trial_slots_record = dict(rule="given", pairs=n_pairs)
            trial_slots_record.update(capacity=int(_trial["slots"]), bytes_per_walker=_tr.check_bytes(
                _trial["slots"], record_trials.modes, _trial_dtype.itemsize))
        if (ev_comp_on or ev_bound_on) and cap is None:
            if got_trial_pilot is not None:
                got = got_trial_pilot
            else:
                run.phase("events pilot", walkers=n_pilot)
                got, _, _, _ = _walk_batch(pidx, None, False, 0, None)
            top = max(got["ev_max_c"] if ev_comp_on else 0, got["ev_max_b"] if ev_bound_on else 0)
            cap = int(np.ceil(EVENTS_MARGIN[0] * top)) + int(EVENTS_MARGIN[1])
            events_record = dict(rule="pilot", pilot_walkers=n_pilot, pilot_max_changes=int(top), capacity=cap,
                                 margin=dict(factor=float(EVENTS_MARGIN[0]), plus=int(EVENTS_MARGIN[1])))
        elif ev_comp_on or ev_bound_on:
            cap = int(cap)
            events_record = dict(rule="given", capacity=cap)
        else:
            cap = 0
        K_c3_ = res.K_c3
        field_band = None
        if _sampling and field_calibration is None:
            # the field's pilot reads every step: the read series' quadratic variation per pool (the read's rule), the
            # trapezoid's constant at every coarser read the block allows (what the walk's read is charged at, given
            # or derived), and the block means (the field band's ladder)
            from .accumulate import read_checks, field_read_of_pilot, field_rule_scale, FIELD_READ_FLOOR
            import time as _time
            checks = read_checks(sub_steps)
            run.phase("field pilot", walkers=n_pilot)
            _t0 = _time.time()
            got = _read_pilot(pidx, checks, cap)
            B0, chi = field_rule_scale(geometry.spec, envelope)
            qd = np.asarray(got["qv_d"], np.float64)                                   # (n_pilot, n_win, n_ch)
            chk = np.asarray(got["chk"], np.float64)                                   # (n_pilot, n_win, 2, n_checks, n_ch)
            labels = np.asarray(got["lab"]).astype(np.int64) if has_lab else np.zeros(qd.shape[0], np.int64)
            name_of = {int(p.id): p.name for p in (geometry.spec.pools if geometry.spec is not None else [])}
            pools = {name_of.get(int(l), str(int(l))): (qd[labels == l].mean(axis=(0, 1)), int((labels == l).sum()))
                     for l in np.unique(labels)}
            field_read = field_read_of_pilot(pools, B0=B0, chi=chi, step_s=float(dt_sim), steps=int(sub_steps), T_e=float(T_win),
                                             floor=FIELD_READ_FLOOR, given=field_read_interval, checks=checks,
                                             err_sq=(chk[:, :, 0] ** 2).mean(axis=(0, 1)) if checks else None,
                                             qv_checks=chk[:, :, 1].mean(axis=(0, 1)) if checks else None, qv_all=qd.mean(axis=(0, 1)),
                                             channels=list(field_basis.channel_names))
            field_read.update(pilot_walkers=int(n_pilot), pilot_seconds=float(_time.time() - _t0), pilot_backend=_pilot_name)
            res = res._replace(field_read=field_read)
            if K_c3_ is None:
                from ..replay.bank import derive_field_band_per_pool
                K_c3_, field_band = derive_field_band_per_pool(
                    np.asarray(got["fs"], np.float32)[:, 1:], {name_of.get(int(l), str(int(l))): np.flatnonzero(labels == l) for l in np.unique(labels)},
                    list(field_basis.channel_names), float(dt_actual), envelope, K_max=K, B0=B0, chi=chi,
                    **(dict(floor_scale=float(np.sqrt(n_pilot / float(n_walkers)))) if field_target_floor is None
                       else dict(target_floor=float(field_target_floor))))
                # The pilot's ladder counts modes over the whole walk; its top rung keeps every block mean, which a window
                # does with as many modes as it has blocks.
                if int(K_c3_) > n_bw:
                    field_band = dict(field_band, K=n_bw, K_of_the_walk=int(K_c3_))
                    K_c3_ = n_bw
                field_band = dict(field_band, pilot_walkers=n_pilot, production_walkers=int(n_walkers))
        if _sampling:
            K_c3_ = int(K_c3_)
            if K_c3_ < 1 or K_c3_ > n_bw:
                raise ValueError(f"K_c3 is the field's modes per window, 1..{n_bw} (the blocks of a window); got {K_c3_}")
            _n_read, _dt_f = int(res.field_read["n_read"]), float(res.field_read["dt_f"])
            _rd[0] = (_n_read, _dt_f, (), True)                                        # the walk's read; the raw subset keeps the reads
        else:
            K_c3_ = None

        rows = {k: _Rows(n_walkers) for k in names}
        if weighted and _backend is not None:
            rows.update(C=_Rows(n_walkers, np.float32), fc=_Rows(n_walkers, np.float32))
        column_cast = column_ordinary = None
        if weighted and _backend is None:
            # a column's weights as the device holds them (float32): salted sketch columns carry signs, exact
            column_cast = float32_cast_error(matrix)
            column_ordinary = np.all(matrix == 1, axis=0)
            if sketch_cols:
                column_cast[list(sketch_cols)] = 0.0
                column_ordinary[list(sketch_cols)] = True      # a walker whose sources all share the bucket reads the ordinary field
        roundoff_rows = _Rows(n_walkers)
        roundoff_column_rows, roundoff_active_rows = _Rows(n_walkers), _Rows(n_walkers)
        group_keys, reference_keys = [], []
        if weighted:
            group_keys = [("weighted_field", g) for g in range(len(groups))]
            weighted_rows = [_Rows(len(selected)) for selected in selected_rows]
            reference_keys = [("weighted_reference", g) for g in range(len(groups))]
            reference_rows = [_Rows(len(selected)) for selected in sample_rows]
        raw_rows = {k: _Rows(n_raw) for k in ("pos", "dlog", "occ", "bound", "fs")} if n_raw else None
        ev_parts = dict(c=[], b=[])
        pc_parts = []                                                     # the walkers that changed pool (drop_pool_changes)
        ev_overflow = dict(c=0, b=0)

        def _run(a, b, raw):
            try:
                return _walk_batch(a, b, raw, cap, K_c3_, production=True)
            except Exception as e:
                if not is_out_of_memory(e) or b - a < 2000:
                    raise
                mid = (a + b) // 2
                log.info(f"  OOM: halving the batch to {mid - a}")
                lo, hi = _run(a, mid, raw), _run(mid, b, raw)
                return _merge_halves(lo, hi, optional=(*group_keys, *reference_keys))

        run.phase("walk")
        fr_model = None
        if _sampling and _backend is None:
            # the version 2 record's pack-level part: one model for the whole walk, computed on the host from the
            # field basis, the block table's mode basis and the read cadence (the sup form: the walk accumulates no
            # per-walker sum_t |M_t| |r_t|)
            _read_count = n_bw * ((sub_steps + _n_read - 1) // _n_read)
            fr_model = field_roundoff_model(field_basis, T_win=T_win, n_blocks=n_bw, K_c3=K_c3_, m=m,
                                            sub_steps=sub_steps, n_read=_n_read, read_count=_read_count,
                                            n_windows=n_win, acc_dtype=_acc, fixed_step=True, backend="jax",
                                            counted_wall_band=counted_wall_band,
                                            cpu_cylinder_read=cpu_cylinder_read)
            if counted_wall_band:
                max_read_weight = float(np.abs(window_read_weights(T_win, n_bw, K_c3_, m, sub_steps, _n_read)).max())
            if weighted and not hybrid_field:
                column_weight = np.abs(matrix).max(axis=0)
                if sketch_cols and not sketch_grouped:
                    column_weight[list(sketch_cols)] = 1.0
                coord = closed_form_coordinate_roundoff(field_basis, ("iso_P_xx",))[0]
                column_coord = 2 * column_weight * coord * max(map(max, fr_model["l1_M"].values()))
        for start, end in run.batches(n_walkers, walker_batch_size):
            pieces = ([(start, min(end, n_raw), True)] if start < n_raw else []) + \
                     ([(max(start, n_raw), end, False)] if end > n_raw else [])
            for a, b, raw in pieces:
                got, bad, work_f, n_dev = _run(a, b, raw)
                if weighted:
                    for key, store in zip((*group_keys, *reference_keys), (*weighted_rows, *reference_rows)):
                        if key in got:
                            store.append(got[key])
                if drop_pool_changes:
                    pc_parts.append(got["pc"])
                _illegal_crossings[0] += bad
                if _carries_tube:
                    _tube_exits[0] += int(got["tube_exit"].sum())
                _work_acc(work_f)
                dev[0] += n_dev
                for k in names:
                    if k in ("pos", "dlog", "occ", "bound", "fs"):
                        continue
                    if k in ("chk", "field_read_counts") or (k in ("fc", "qv_f", "qv_d") and not _sampling):
                        continue
                    rows[k].append(got[k])
                if _sampling and _backend is None:
                    read_count = n_bw * ((sub_steps + _n_read - 1) // _n_read)
                    band = (dict(wall_band_counts=got["field_read_counts"][..., 0], max_read_weight=max_read_weight)
                            if counted_wall_band else {})
                    ordinary_bound = field_roundoff_v2(got["qv_f"], read_count, field_basis.channel_names, fr_model,
                                                       counted_wall_band=counted_wall_band, **band)
                    roundoff_rows.append(ordinary_bound)
                    if weighted and not hybrid_field:
                        absolute = got.get("weighted_absolute", np.zeros((b - a, n_win, 2 * n_channels)))
                        column_extra = column_coord[None, None, :]
                        if counted_wall_band:
                            F = fr_model["components"]["projection"]["F"]["iso_P_xx"]
                            column_extra = column_extra + band["wall_band_counts"][..., None] * (4 * F * max_read_weight * column_weight)
                        column_bound = weighted_column_roundoff(
                            absolute, T=T_win, n_reads=read_count, n_sources=int(matrix.shape[0]),
                            periodic=field_basis.L is not None, cast_error=column_cast, acc_dtype=_acc,
                            served_by_ordinary=column_ordinary, ordinary=ordinary_bound, read_error=column_extra)
                        roundoff_column_rows.append(np.where(active_columns[a:b, :, None], column_bound, 0.0))
                        roundoff_active_rows.append(active_columns[a:b])
                elif "field_roundoff" in got:
                    roundoff_rows.append(got["field_roundoff"])
                    if "field_roundoff_columns" in got:
                        roundoff_column_rows.append(got["field_roundoff_columns"])
                        roundoff_active_rows.append(got["field_roundoff_active"])
                if raw:
                    raw_rows["pos"].append(np.asarray(got["pos"], np.float32))
                    raw_rows["dlog"].append(np.asarray(got["dlog"], np.float32))
                    raw_rows["occ"].append(np.asarray(got["occ"], np.int8))
                    raw_rows["bound"].append(np.asarray(got["bound"], np.int8))
                    raw_rows["fs"].append(np.asarray(got["fs"], np.float32))
                for key, on in (("c", ev_comp_on), ("b", ev_bound_on)):
                    if on:
                        ev_overflow[key] = max(ev_overflow[key], int(got["ev_max_" + key]))
                        ev_parts[key].append(got["ev_" + key])
        for key, on, what in (("c", ev_comp_on, "pool crossings"), ("b", ev_bound_on, "bind / unbind events")):
            if on and ev_overflow[key] > cap:
                raise ValueError(f"a walker recorded {ev_overflow[key]} {what} where the events buffer holds {cap}: the walk is "
                                 f"refused rather than an event dropped (RPK.md 9.5.7). Walk again with events_capacity={int(np.ceil(1.5 * ev_overflow[key])) + 8} "
                                 f"(the pilot of {n_pilot} walkers saw at most {events_record.get('pilot_max_changes', '?')})")
        illegal, work = _work_record()
        trial_record = None
        if _trial is not None and _trial_device is not None:
            trial_record = tuple(rows[k].array() for k in _trial_names)
        elif _trial is not None:
            top_pairs = int(np.asarray(rows["tr_c"].array(), np.int64).max(initial=0))
            if top_pairs > _trial["slots"]:
                raise ValueError(f"trial_record: a walker met at least {top_pairs} (object, band) pairs where the record holds "
                                 f"{_trial['slots']} slots: the walk is refused rather than a trial dropped. Walk again with "
                                 f"TrialRecordSpec(slots={_tr.suggested_capacity(top_pairs)}) (the record's slots: "
                                 f"{trial_slots_record})")
            exceed = int(np.asarray(rows["tr_x"].array(), np.int64).sum())
            if exceed:
                raise ValueError(f"trial_record: {exceed} trials exceed u_max = {[float(x) for x in _trial['u_max']]}")
            trial_record = _tr.TrialRecord.from_slots(
                rows["tr_key"].array(), rows["tr_n"].array(), rows["tr_N"].array(), rows["tr_S"].array(),
                rows["tr_c"].array(), u_max=np.asarray(_trial["u_max"], np.float64),
                band_edges=tuple(record_trials.band_edges), modes=int(record_trials.modes),
                object_radii=np.asarray(_trial["radii"], np.float64), coin_bits=coin_bits)
            work["trial_slots"] = dict(trial_slots_record)
        resid = rows["resid"].array()
        n_dev = int(dev[0])
        if n_dev:
            import warnings
            warnings.warn(f"{n_dev} walker-blocks ended on a pool label other than the walker's own on a substrate no walker "
                          f"leaves its pool in; the walk records each walker's start label (CoefficientWalk.compartment)",
                          RuntimeWarning, stacklevel=2)
        records_surface = record and (has_reflect_with_log_weight or geometry._is_myelinated or geometry._is_packed_myelinated)
        qv_p = rows["qv_pos"].array()
        if _backend is None:                          # the accumulators' own dtype, as the walk returned them
            acc_dtype = np.dtype(resid.dtype)
            precision, ring, accumulation, resid_known = acc_dtype.name, int(RING), accumulation_record(acc_dtype), True
            projection = projection_precision(acc_dtype, int(K), int(m))
        else:                                         # the backend's own accumulation, as it reported it
            precision = _backend_block.get("precision", "?"); ring = _backend_block.get("ring")
            accumulation = _backend_block.get("accumulation") or f"accumulated by the {_backend_name} backend"
            resid_known = bool(_backend_block.get("resid_known", False))
            projection = _backend_block.get("projection_precision")
        from ..coefficient_walk import ensemble_block_stats
        pos_c = rows["C"].array()                                     # the stats of the arrays the walk stores
        qv_b = rows["qv_blt"].array() if records_surface else None
        block = dict(h=float(dt_actual), m=m, precision=precision, projection_precision=projection, n_blocks=n_blocks,
                     rule=res.block_rule, ring=ring,
                     accumulation=accumulation,
                     **ensemble_block_stats(pos_c, qv_p, qv_b,
                                            ((float(np.abs(resid).max()) if resid.size else 0.0) if resid_known else None),
                                            diffusivity, T_max))
        if _sampling:
            block["field_read"] = dict(res.field_read)
            block["field_band"] = dict(field_band) if field_band is not None else dict(rule="given", K=int(K_c3_))
        if events_record is not None:
            block["events"] = events_record
        work = dict(work, block=block, label_deviations=n_dev)

        def _events(key):
            parts = ev_parts[key]
            counts = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64)
            return EventList(np.concatenate([[0], np.cumsum(counts)]), np.concatenate([p[1] for p in parts]) if parts else np.zeros(0),
                             np.concatenate([p[2] for p in parts]) if parts else np.zeros(0, np.int8))

        comp = rows["lab"].array().astype(np.int8) if has_lab else None
        comp_events = _events("c") if ev_comp_on else None
        bound_start = rows["bnd"].array().astype(np.int8) if ev_bound_on else None
        bound_events = _events("b") if ev_bound_on else None
        raw_comp = raw_bound = raw_field = None
        if n_raw:
            raw_comp = raw_rows["occ"].array() if has_lab else None
            raw_bound = raw_rows["bound"].array() if ev_bound_on else None
            raw_field = raw_rows["fs"].array() if _sampling else None
        weighted_record = {}
        if weighted:
            def weighted_array(store, count, n_columns, components):
                if not count:
                    return np.empty((0, n_win, n_columns, components, K_c3_), dtype=_acc.name)
                arr = store.array()
                if _backend is not None:
                    return arr
                return arr.reshape(count, n_win, K_c3_, n_columns, components).transpose(0, 1, 3, 4, 2)

            keys = np.asarray(walker_keys_all, np.uint32)
            weighted_groups = []
            references = []
            for g, (group, selected, store, ref_store) in enumerate(zip(groups, selected_rows, weighted_rows, reference_rows)):
                selector = group["selector"]
                if isinstance(selector, dict):
                    selector = {SUBSET: [int(t) for t in selector[SUBSET]]}
                indices = selected + int(first_walker)
                selected_keys = keys[selected]
                descriptor = dict(columns=group["columns"], selector=selector, dense=selector == "all")
                coeffs = weighted_array(store, len(selected), len(group["columns"]), 2)
                bound = bind_group_rows(descriptor, selected, indices, selected_keys, coeffs)
                count = len(sample_rows[g])
                reference = None
                if _backend is None or (ref_store.array_ is not None and ref_store.filled == count):
                    reference = weighted_array(ref_store, count, len(group["columns"]), 12)
                if not legacy_weighted or (_backend is not None and reference is not None):
                    bound["sample"] = coeffs[:count].copy()
                    if reference is not None:
                        bound["reference"] = reference
                references.append(reference)
                weighted_groups.append(bound)
            weighted_record["weighted_groups"] = weighted_groups
            if legacy_weighted:
                group = weighted_groups[0]
                coeffs = group["coeffs"]
                reference = references[0]
                if group["columns"] != list(range(n_channels)):
                    order = np.argsort(group["columns"])
                    coeffs = coeffs[:, :, order]
                    if _backend is not None and reference is not None:
                        reference = reference[:, :, order]
                weighted_record.update(weighted_field_coeffs=coeffs, weighted_field_rows=group["rows"],
                                       weighted_field_indices=(group["rows"] + int(first_walker) if group["dense"]
                                                               else group["indices"]),
                                       weighted_field_keys=group["keys"],
                                       weighted_field_sample=coeffs[:len(sample_rows[0])].copy(),
                                       weighted_field_reference=reference)
            work["weighted_field"] = dict(sha256=matrix_digest,
                                          shape=list(matrix.shape),
                                          partition=None if partition is None else partition.tolist(), **sketch_meta)
            if far_table_sha256 is not None:
                work["far_table_sha256"] = far_table_sha256
            if _backend is not None:
                work["weighted_field_map"] = {"reference_available": all(ref is not None for ref in references)}
            if legacy_weighted:
                selector = group["selector"]
                if isinstance(selector, dict):
                    selector = dict(kind="voxel_thresholds", hash="sha256", thresholds=selector[SUBSET])
                else:
                    selector = dict(kind="mask" if selector == "field_mask" else "all")
                work["weighted_field"]["selector"] = selector
            if groups_digest is not None:
                work["weighted_field"]["selections_digest"] = groups_digest
        if _sampling:
            # the in-process CPU walk records version 2 (the complete three-component record, fr_model above); an
            # external backend's own evidence is recorded at its own version, which its producer states
            block["field_roundoff_version"] = (FIELD_ROUNDOFF_VERSION if _backend is None else BACKEND_ROUNDOFF_VERSION)
        cw = CoefficientWalk(
            position_coeffs=pos_c, T=float(T_max), K=K, m=m, block=block,
            n_windows=n_win, dt_sim=float(dt_sim), sub_steps=int(sub_steps),
            boundary_endpoint=(rows["blt_end"].array() if records_surface else None),
            boundary_bands=(rows["blt_bands"].array() if records_surface else None),
            compartment=comp, comp_events=comp_events, bound_start=bound_start, bound_events=bound_events,
            field_basis=(field_basis if _sampling else None),
            field_coeffs=(rows["fc"].array() if _sampling else None),
            field_roundoff=(roundoff_rows.array() if roundoff_rows.filled == n_walkers else None),
            field_roundoff_model=fr_model,
            field_roundoff_columns=(roundoff_column_rows.array() if roundoff_column_rows.filled == n_walkers else None),
            field_roundoff_active=(roundoff_active_rows.array() if roundoff_column_rows.filled == n_walkers
                                   else active_columns if weighted and _sampling and _backend is None else None),
            field_roundoff_absent=(WEIGHTED_COLUMN_ABSENT_NEAR_FAR if weighted and hybrid_field and _backend is None else None),
            K_c3=K_c3_, field_read_interval=(float(_dt_f) if _sampling else None),
            qv_field=(rows["qv_f"].array() if _sampling else None),
            qv_field_increments=(rows["qv_d"].array() if _sampling else None),
            raw_positions=(None if not n_raw else np.asarray(raw_rows["pos"].array(), np.float32)),
            raw_boundary=(None if not (n_raw and records_surface) else raw_rows["dlog"].array()),
            raw_compartment=raw_comp, raw_bound=raw_bound, raw_field=raw_field,
            qv_positions=qv_p,
            qv_boundary=qv_b,
            illegal_crossings=illegal, label_deviations=n_dev, seed=int(seed), first_walker=int(first_walker), diffusivity=(None if diffusivity is None else float(diffusivity)),
            pool_changed=(np.concatenate(pc_parts) if drop_pool_changes else None),
            trial_record=trial_record, geometry=geometry, work=work,
            permeability_factor=(None if _fac_all is None else np.asarray(_fac_all, np.float32)),
            object_nodes=(None if _nodes is None else _nodes.echo),
            object_node_index=(None if _nodes is None else
                               np.int64(first_walker) + np.arange(int(n_walkers), dtype=np.int64)),
            segment_rows=(None if _seg is None else rows["seg"].array()),
            start_voxel=start_voxel,
            segments=(None if _seg is None else dict(
                edges=[[float(a) * float(dt_actual), float(b) * float(dt_actual)] for a, b in zip(*_seg)],
                blocks=[[int(a), int(b)] for a, b in zip(*_seg)], h=float(dt_actual), step=float(dt_sim),
                weight="(b - max(a, t))_+ at each step's midpoint", row="int_a^b (x(t) - x(0)) dt per axis (m s), x linear between the walk's steps",
                precision=np.dtype(rows["seg"].array().dtype).name)), **weighted_record)
        object.__setattr__(cw, "run", run)
        return cw


def certify_bounce_budget(geometry, n_walkers, diffusivity, T_max, block_h=None, *, margin=1, seed=0, **walk_kwargs):
    """Size a bounce budget from a pilot walk: the smallest budget no walker-step of the pilot exhausted, plus
    ``margin`` collisions.

    The derived budget (``geometry.bounce_loop.budget``) is the worst case a step of the reflection rule can need
    and is paid by every lane of the fixed-length scan on every sub-step; a walk at a smaller budget that reports
    zero exhausted steps gives the same trajectories as any larger budget, by the loop's own rule. The pilot walks
    at the derived budget first (and refuses, naming the count, if even that is exhausted: the derivation does
    not cover this substrate at this step), then one budget lower at a time until a walker-step is exhausted.
    Measured on the L40S: the sphere's 7 against a certified 5 is 20 % of the walk, the icosphere mesh's 10
    against a certified 7 is 28 %.

    Returns ``dict(derived, smallest_certified, recommended, exhausted={budget: count}, seconds={budget: s})``;
    ``recommended`` is what to pass as ``bounce_budget=`` to the production walk, which certifies itself again.
    """
    import time
    if geometry.bounce_loop is None:
        raise ValueError(f"{type(geometry).__name__} has no bounce loop to size")
    derived = int(geometry.bounce_loop.budget)
    exhausted, seconds = {}, {}
    budget = derived
    while budget >= 1:
        t0 = time.perf_counter()
        w = _walk_geometry(n_walkers, diffusivity, geometry, T_max=T_max, block_h=block_h, seed=seed, tiers=(),
                                  bounce_budget=budget, **walk_kwargs)
        seconds[budget] = time.perf_counter() - t0
        exhausted[budget] = int(w.work["exhausted_steps"])
        if budget == derived and exhausted[budget]:
            raise ValueError(f"the derived bounce budget {derived} of {type(geometry).__name__} was exhausted on "
                             f"{exhausted[budget]} walker-steps of the pilot: the derivation does not cover this "
                             f"substrate at this step, and no smaller budget can")
        if exhausted[budget]:
            break
        budget -= 1
    smallest = min(b for b, n in exhausted.items() if n == 0)
    return dict(derived=derived, smallest_certified=smallest, recommended=min(derived, smallest + int(margin)),
                exhausted=exhausted, seconds=seconds)
