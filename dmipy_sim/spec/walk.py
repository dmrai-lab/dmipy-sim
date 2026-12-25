"""``walk``: the producer that reads a spec and nothing else.

A spec with a single geometry (any analytic family, one mesh surface) is walked by
``_walk_geometry`` on ``geometry_from_spec``, permeable walls included: the geometry carries the walls'
permeability per object and over time (``permeability_table``), a walker's label is the pool it was seeded in and
a granted crossing is an event of its occupancy (:data:`PERMEABLE_POOL_RULE`). A multi-surface mesh spec -- a bundle
of fibres, each an inner and an outer closed surface -- is walked pool by pool: the intra pool inside the inner
surfaces, the extra pool outside the outer ones with the domain's faces as walls, a stuck myelin
pool (``D = 0``) frozen where it was seeded; seeding follows the spec's rule (uniform density by
measured volume, weights by water fraction or thinning) and the pools are joined into one
:class:`~dmipy_sim.coefficient_walk.CoefficientWalk` whose compartment channel carries the spec's ids. Its pools do
not exchange, so a bundle with a permeable wall is refused (:func:`_refuse_permeable_bundle`). The field
basis of a field-source pool is computed on the domain grid (or the strands' closed form) and READ by the walk.
"""
import logging
import math
from typing import NamedTuple

import numpy as np

from ..run import Run, current
from dmipy_sim._lazy_jax import jnp

from dmipy_replay.spec.substrate import SubstrateSpec, SpecError, susceptibility_field_of
from .build import file_unit_scale, geometry_from_spec
from .validation import validate
from .surface_pool import DEFAULT_BASIS_ORDER, SURFACE_SEEDING_RULE, surface_instances_of


def _spec_of_door(substrate):
    """The :class:`SubstrateSpec` the producer walks: a spec as is, a Geometry reduced to its spec at the door. A spec dict,
    a ``str`` / path and an object that merely carries a ``.spec`` are refused by name."""
    from .build import as_geometry, refuse_spec_spelling
    refuse_spec_spelling(substrate, "walk")
    if isinstance(substrate, SubstrateSpec):
        return substrate
    if substrate is None:
        raise TypeError("walk takes a SubstrateSpec or a Geometry, got None")
    return as_geometry(substrate).spec


def walk(spec, n_walkers=None, T_max=None, block_h=None, *, envelope=None, diffusivity=None,
              seed=0, n_probe=200_000, field_res=None, field_budget=None, field_cutoff_m=25e-6,
              field_cutoff_tol=0.02, field_cutoff_max_m=50e-6, require_gpu=None, walker_batch_size=50_000, tiers="all",
              seeding=None, adaptive_steps=False, field_read_interval=None, K_c3=None, field_far=None, field_gather_every=4,
              run_dir=None, spool=False, context=None, bounce_budget=None, backend="jax", K=None, block_order=None,
              window_T=None, raw_subset=0, battery=None, field_calibration=None, calibration_floor=None, query_scope=None,
              field_target_floor=None, field_cache=None, drop_pool_changes=None, pool_checkpoint=None,
              field_pilot=None, first_walker=0, sub_steps=None, accumulation_dtype="float32", record_trials=None, coin_bits=32,
              permeability_factor=None, object_nodes=None, events_capacity=None, walker_rule=None,
              field_weights=None, field_partition=None, field_mask=None, field_voxel_thresholds=None, field_selections=None,
              field_source_read=None, field_sketch=None, field_sketch_table=None, position_integrals=None,
              surface_basis_order=None, walkers_per_instance=None):
    """Walk ``spec`` and return a :class:`~dmipy_sim.coefficient_walk.CoefficientWalk` carrying the spec.

    ``envelope`` (an :class:`~dmipy_replay.replay.envelope.Envelope`; required, there is no default) is what the walk is
    walked for and what a pack built from it is certified for: :func:`dmipy_replay.envelope_of` of a scanner class, or
    an ``Envelope`` stated directly. The walk carries it (``CoefficientWalk.envelope``). A spec with a susceptibility
    field needs the envelope's ``chi_max`` and its one maximum field strength (``B0_list`` of one entry), which the field tier is certified at. A spec that states a ``limits`` block
    (:class:`~dmipy_replay.spec.substrate.Limits`) takes that part of its envelope from them
    (:func:`dmipy_replay.replay.envelope.envelope_part_of`): the field limit as the one maximum field strength with
    the pools' largest susceptibility, the relaxivity limit as ``rho2_max`` -- and an envelope given separately that
    differs in that part is refused by name, one that agrees accepted. The limits are not part of the walk's
    identity: two specs that differ only in a limit give the same walkers at the same seeds. ``battery`` is where
    the field pilot and a pack's certificate read their floors (:func:`~dmipy_sim.replay.compression.default_battery`
    when None).

    The walk accumulates the envelope's band (#643): ``K`` per storage window (``window_T``) ``ceil(2 band_hz T)``
    (:meth:`~dmipy_replay.replay.envelope.Envelope.mode_count`) unless given, the step law resolving the same band; its block is the band's own (``block_order``, ``block_h`` as in
    :func:`~dmipy_sim.engine.core._walk_geometry`), with adaptive steps too
    (:func:`~dmipy_sim.engine.adaptive.simulate_trajectories_adaptive`: a block a whole number of rounds).

    ``context`` is a :class:`WalkContext` of the spec (its pool tests, boundaries, walking geometries and the
    strand-field basis with its far grid), kept by a producer across the walks of one spec so that none of it is
    built or compiled again; it carries the far grid, so ``field_far`` is not passed with it.

    ``field_far`` is a :class:`~dmipy_sim.fields.strand_field.FarGrid` (or its ``.npy`` path) built for the strand
    substrate: the closed form is then summed over the few strands within its ``near_m`` of a point and the grid read
    beyond, the cutoff being the grid's (no doubling; the grid records what it summed to). A one-off per substrate
    (``StrandFieldBasis.build_far_grid``), the lever that makes a dense substrate's field affordable in the walk.

    ``diffusivity`` is the SINGLE-surface path's reference D: that walk has one diffusivity, the intra pool's when
    the spec declares one, else the seeded pool's, and this argument when the pool declares none or in place of it.
    A multi-surface spec carries a D per pool and walks each pool at its own, so the argument is refused there --
    the D belongs in the pools (:meth:`~dmipy_replay.spec.substrate.SubstrateSpec.replace`, or the producer's own argument).

    ``field_gather_every`` is how many blocks the adaptive walk reuses a walker's list of strands in reach (gathered
    with the margin the walker can travel in between; 4 by default): with a far grid the reach is the switch's
    15 um and the gather is the field's main cost, so 16 halves the field's share of the walk.

    ``field_read_interval`` is the interval (s) between the walk's reads of the field, DERIVED per pool from its
    pilot unless given (:func:`~dmipy_sim.engine.accumulate.field_read_of_pilot`: the read series' measured quadratic
    variation; a read is never finer than the walk's step or round), and ``K_c3`` the field channel's band (modes per window), derived on a
    pilot unless given (:func:`~dmipy_sim.replay.bank.derive_field_band`; a fill passes the certifying pack's).

    ``field_target_floor`` is the numerical error budget the derived field band of a gridded field is held to (the
    ``sigma_star`` of the pack the walk is built into; :func:`~dmipy_sim.engine.core._walk_geometry`): it
    goes with a gridded field source whose band is derived (``K_c3`` None), and is the budget of the fixed-step
    walk's pilot as ``calibration_floor`` is of the adaptive strand walk's.

    For a fixed-step field walk of one geometry with both ``K_c3`` and ``field_read_interval`` given,
    ``field_calibration`` takes a :class:`~dmipy_sim.engine.calibration.FieldReadCalibration` from
    :func:`measure_field_read_calibration`. The walk checks its scope before stepping, skips the field pilot
    and records the stated constants and their digest. With ``permeability_factor`` or ``object_nodes``,
    give the same ``walker_rule`` used to measure the calibration. This string or canonical JSON value
    identifies the assignment rule and its parameters across walker ranges and seeds.

    For an adaptive walk, ``field_calibration`` maps every diffusing seeded pool name to its validated
    :class:`~dmipy_sim.engine.calibration.FieldCalibration`. Reuse checks physical, numerical,
    query and backend scope before walking; records never cross pools. ``query_scope`` states
    the scanner-capability/tissue identity, absolute complex-signal target and confidence.
    ``calibration_floor`` sets the numerical field budget independently of walker count.
    The adaptive calibration is described in ``docs/field-calibration.md``.

    ``adaptive_steps`` walks every pool whose geometry offers ``wall_scales`` (the curved tubes) with the adaptive
    producer (:func:`dmipy_sim.engine.adaptive.simulate_trajectories_adaptive`): free steps away from every
    wall, the R/6 step of the walker's own nearest tube near one, the same channels accumulated per round; the walk
    records how it stepped (``CoefficientWalk.stepping``).

    ``seeding`` sets the number of walkers per seeded pool and voxel with
    :class:`~dmipy_sim.spec.seeding.StratifiedByVoxel` or its pre-drawn seeds. Each walker's weight is the
    pool's share of the voxel's volume times its water fraction, divided by its count there. Packed
    myelinated cells use exact periodic disc and annulus areas. Their grid covers the primary cell
    in-plane and the open axis in one layer. The walk carries ``start_voxel`` in walker order and records
    the original draw's positions digest under ``work["seeding"]``. Omit ``n_walkers`` for a stratified walk.

    The spec decides whether there is a susceptibility field to walk, through its pools alone
    (:func:`~dmipy_sim.spec.substrate.susceptibility_field_of`: some pool magnetic), whatever its surface kinds;
    every walk of such a spec READS its basis in the walk (:func:`field_source_kind`), certified before the walk
    starts, and a magnetic pool whose surfaces no field route computes is refused before anything is walked. A
    strand substrate (sheathed swept polylines) takes the per-segment closed form
    (:class:`~dmipy_sim.fields.strand_field.StrandFieldBasis`): every segment within ``field_cutoff_m`` of a point
    contributes its exact finite-segment field (a strand's own term, within its gate, is its nearest segment's
    cylinder), and the cutoff doubles until the channels at a sample of the walk's start positions change by less
    than ``field_cutoff_tol`` (relative rms) when it doubles again, up to ``field_cutoff_max_m`` -- the certificate
    the basis records, with the change the last doubling still made when the bound stopped it (``converged:
    False``). With ``field_far`` the part beyond the grid's ``near_m`` is read from that grid instead of summed, and
    the cutoff is the grid's. A strand source needs ``adaptive_steps=True`` (the reads are the adaptive producer's)
    and is refused otherwise. A myelinated cylinder and a packed myelinated cell take the closed form of their sheaths
    (:meth:`~dmipy_sim.fields.hollow_cylinder.HollowCylinderField.of`: read at the walker's position, a cell's summed over
    its lattice or, from 512 sheaths, read near and far), which has no node spacing: ``field_res`` is refused for them, and ``field_budget`` and
    ``field_cache`` are a raster's settings, without effect on a closed form. Every other
    field-source substrate rasterises the field basis on the domain grid at the
    node spacing the field source's thinnest shell sets (:func:`~dmipy_sim.fields.susceptibility_field.field_resolution`
    of ``spec.validity.thinnest_shell``: :data:`~dmipy_sim.fields.susceptibility_field.FIELD_NODES_ACROSS` nodes
    across it, measured; ``field_res`` in metres overrides it, and a spec that records no shell needs it) within
    ``field_budget`` nodes (default the host's, :func:`~dmipy_sim.fields.susceptibility_field.field_node_budget`:
    half the memory ceiling at the build's measured bytes per node); a basis beyond the budget is refused, never
    coarsened (as is a raster beyond the memory JAX may use on the device it is walked on,
    :func:`check_field_raster`); ``field_cache`` is a directory the raster is loaded from and written to
    (:func:`~dmipy_sim.fields.raster_cache.cached_field_grid`); the grid is read inside the step (:func:`~dmipy_sim.engine.core._walk_geometry` with
    ``field_basis=``). A frozen pool (``D = 0``) holds its seat: its field modes are the channels there (the ``k =
    0`` mode alone).

    ``drop_pool_changes`` (a fraction, or None: the refusal) is the largest fraction of a diffusing pool's walkers a
    multi-surface bundle walk may EXCLUDE when they change pool in an impermeable walk, the backend returning them
    (:func:`~dmipy_sim.engine.core._walk_geometry` ``drop_pool_changes``): they are taken out of the walk, the
    pool's remaining weights renormalised to its total, and the walk's ``work["dropped_pool_change"]`` records the
    rule (:data:`DROP_POOL_CHANGE_RULE`), the bound, the count and fraction, per pool -- which the pack's certificate
    carries (``fidelity["dropped_pool_change"]``). A pool past the bound, or a raw walker among the excluded, is refused.
    A single-geometry walk refuses it: an impermeable one keeps every walker in its pool, and in a permeable one a
    pool change is a granted crossing, an event of the walker's occupancy, which excludes no walker.

    Every walk states the rule its walkers' pools followed, ``work["pool_rule"]`` (and a pack's
    ``provenance.walk.pool_rule``): :data:`PERMEABLE_POOL_RULE` for a spec with a permeable wall (walked as a
    single geometry; a permeable multi-surface bundle is refused, :func:`_refuse_permeable_bundle`),
    :data:`DROP_POOL_CHANGE_RULE` for a bundle walked with ``drop_pool_changes``, :data:`IMPERMEABLE_POOL_RULE`
    otherwise.

    ``field_pilot`` is the engine a fixed-step walk's field pilot walks on (:func:`~dmipy_sim.engine.core._walk_geometry`
    ``field_pilot``: None the walk's backend, ``"jax"`` the JAX kernels); the adaptive walk has its own and refuses it.

    ``first_walker`` is the index of the walk's first walker in its ``seed``: the walk of a single geometry is the
    seed's walkers ``first_walker .. first_walker + n_walkers - 1``, each a function of the seed and its index alone
    (:func:`~dmipy_sim.engine.physics.seed_walkers`). For :func:`~dmipy_sim.coefficient_walk.join_walks`, walk
    contiguous ranges in order with the same seed, ``K``, envelope, spec and other walk settings. State
    ``events_capacity``, ``K_c3`` and ``field_read_interval`` for the channels that need them and reuse the same measured
    ``field_calibration`` for a sampled field. Keep any raw subset on the first piece alone.
    The pool-by-pool walk of a multi-surface spec seeds its pools from the walk's count and is refused with
    ``first_walker`` > 0. With ``context`` the single geometry is the context's
    (:meth:`WalkContext.geometry`: built and compiled once) and its walkers may be placed ahead
    (:meth:`WalkContext.place`).

    ``events_capacity`` sets the buffer size per walker and per event column for a single-geometry walk that
    records crossings or binding events. Give a positive integer (Python or NumPy), or None to size the buffer
    with a pilot. With recording enabled, a stated capacity appears in ``block["events"]`` under the
    ``"given"`` rule. The walk refuses an overflow. With sealed walls and no binding, or with ``tiers=()`` even
    on permeable walls, JAX uses capacity zero and omits ``block["events"]``. A compute backend still receives
    the supplied capacity in its request. A pool-by-pool walk accepts an explicit None and refuses a stated
    capacity. The existing refusal of a permeable bundle takes precedence.

    ``accumulation_dtype`` (``"float32"``, the production precision, or ``"float64"``, the reference precision) is the
    dtype the walk accumulates its coefficients and quadratic variations in, for the same float32 walk
    (:func:`~dmipy_sim.engine.core._walk_geometry`; ``"float64"`` needs JAX's x64 mode on in the calling process); a
    multi-surface spec's pools are each accumulated in it and joined in it, and the adaptive walk refuses
    ``"float64"`` by name.

    ``coin_bits`` selects the membrane coin of the walk (32 by default, or 64 for packed and plain myelinated walls).
    The finer coin requires JAX float64 when JAX walks it and applies whether or not the trials are recorded.

    ``record_trials`` (a :class:`~dmipy_sim.trial_record.TrialRecordSpec`, or None) records the membrane trials of a
    spec of one geometry with plain walls (:func:`~dmipy_sim.engine.core._walk_geometry`'s ``record_trials``); a
    multi-surface bundle refuses it by name.

    ``permeability_factor`` (an array of shape ``(n_walkers,)``, or None) is each walker's own membrane permeability, a
    factor in ``[0, 1]`` of the permeability the spec's geometry states for the walls it scales, in walker order
    (:func:`~dmipy_sim.engine.core._walk_geometry`'s ``permeability_factor``: the plain cylinders of a packed cell of
    sheathed and plain cylinders, the walls of a packed-cylinder cell); a multi-surface bundle and the adaptive walk
    refuse it by name.

    ``object_nodes`` (an :class:`~dmipy_sim.engine.physics.ObjectNodes`, or None) is a permeability node per (walker,
    object) on the walls ``permeability_factor`` scales, drawn by a keyed hash of the seed, the walker's stable index
    and the object's index (:func:`~dmipy_sim.engine.core._walk_geometry`'s ``object_nodes``); a multi-surface bundle
    and the adaptive walk refuse it by name (``object_nodes_geometry``).

    ``sub_steps`` (None: the step law's count) pins the physics steps per block, so the walk steps at
    ``dt_sim = block / sub_steps`` seconds (:func:`~dmipy_sim.engine.core.walk_cost` states the step law's own count and
    the bound a pinned one is held to, ``sub_step_rules``). It is the lever of a walk matched to another walk's step: a
    pinned count may be finer than the step law's, never coarser (refused by name, so the walk's step certificate
    holds); the law is the walked geometry's, a permeable wall's membrane term included
    (:data:`~dmipy_sim.engine.physics.MEMBRANE_COEFFICIENT`). The adaptive producer sizes its own steps and refuses
    it; a multi-surface bundle, which steps each pool at its own D, refuses it too.

    ``field_weights``, ``field_partition``, ``field_mask``, ``field_voxel_thresholds`` and ``field_selections`` select native weighted
    susceptibility channels as in :func:`~dmipy_sim.engine.core._walk_geometry`. Mask order is input walker order,
    with explicit draws concatenated by pool name. Per-voxel thresholds require stratified start labels.
    ``field_selections`` assigns disjoint weight columns to all walkers or to a per-voxel subset.
    ``field_sketch`` supplies per-walker ``salted-hash/1`` weights for ordered zero columns in a single selection group,
    or ``salted-hash/2`` weights (one sketch per outer-radius quartile) on ordered columns that carry the group masks.
    ``salted-hash/3`` uses the same source quartile masks and also requires ``S`` (1 to 256 salt groups).
    :func:`~dmipy_sim.fields.salted.g_channel_layout` supplies these masks and the salt group rule.
    The weighted JAX walk derives each walker's salt group from its original key and holds it for the entire walk.
    ``field_source_read`` selects the exact or near/far closed-form cylinder read. On JAX, the near/far read
    uses a far series for each fixed-weight column and reads the key-dependent sketch columns exactly.
    A backend that declares the weighted capability accepts these inputs through
    :meth:`~dmipy_sim.engine.backends.Backend.walk_weighted`, within its declared ``weighted_capacity``.
    A routed ``salted-hash/3`` walk requires the near/far read (``field_source_read="near_far"``) and a backend declaring
    :data:`~dmipy_sim.engine.backends.WEIGHTED_SALT_GROUP`. Supply the plan's C-contiguous little-endian
    complex128 ``field_sketch_table`` with axes (cell, salt group, sketch column, power) and put its
    ``far_table_sha256`` in ``field_sketch``. The producer checks the array's dtype, shape and contiguity.
    The receiving backend verifies the supplied bytes against the digest, which the returned walk records
    in ``work["far_table_sha256"]``. The JAX reader and rules ``salted-hash/1`` and ``salted-hash/2`` refuse
    a supplied table.
    The CPU JAX producer supports signed ``field_partition`` checks and supplies the independent map reference
    required by the weighted replay writer. A weighted backend may supply the same reference for each group.

    ``run_dir`` is where the walk's record goes (:mod:`dmipy_sim.run`; the default root otherwise); with ``spool``
    every finished walker batch is written into it at once, and a call with the same arguments and the same
    ``run_dir`` resumes: the batches found there are read back, the rest walked -- a killed walk costs the batch
    in progress, not the walk.

    A spec seeded by area on a cylinder uses exact arc-length and axial Gaussian steps. The
    temporal bands set the default block grid. A given ``block_h`` can put pulse edges on that grid.
    ``surface_basis_order`` is the number of angular orders stored (16 by default) and is independent
    of substrate identity; 0 walks the positions alone, a pack of which is an ordinary pack of positions.
    ``walkers_per_instance`` (a list as long as the surface pool's instances) walks that many walkers on each instance
    instead of seeding by area; the walk carries the weights that restore the area mean (a shard is a range of the
    list's walkers, ``first_walker`` and ``n_walkers``).

    :func:`walk_cost` estimates or profiles this walk's resolved fixed-step request on a single geometry.

    ``position_integrals`` declares idealised reads on a sealed substrate. Its ``entries`` contain instant times or
    stretch edges in seconds, and one instant is the declared ``anchor_s``. An explicit ``envelope`` adds bands on
    the same steps. See the README for the limits and precision parameters.
    """
    if position_integrals is not None:
        if coin_bits != 32:
            raise ValueError("coin_bits is unavailable with position_integrals")
        from ..engine.position_integrals import walk_integrals
        if backend != "jax" or adaptive_steps or seeding is not None or raw_subset:
            raise ValueError("position_integrals: this walk requires fixed JAX steps and the substrate's own seeding")
        if field_read_interval is not None or K_c3 is not None or field_weights is not None or field_far is not None:
            raise ValueError("field_instants: magnetic fields with idealised reads are unavailable")
        for name, value in (("block_h", block_h), ("sub_steps", sub_steps), ("K", K), ("window_T", window_T),
                            ("diffusivity", diffusivity), ("permeability_factor", permeability_factor),
                            ("object_nodes", object_nodes), ("record_trials", record_trials), ("context", context)):
            if value is not None:
                raise ValueError(f"position_integrals: {name} is unavailable on this route")
        if spool:
            raise ValueError("position_integrals: spool is unavailable on this route")
        stated = _spec_of_door(spec)
        if stated.seeding.rule == SURFACE_SEEDING_RULE or surface_basis_order is not None:
            raise SpecError("surface_pool_options: position_integrals and surface basis storage are separate routes")
        params = dict(spec=stated.id, n_walkers=n_walkers, T_max=str(T_max), seed=seed,
                      first_walker=first_walker, position_integrals=position_integrals, bounce_budget=bounce_budget,
                      band_hz=envelope.band_hz if envelope is not None else None)
        with Run("walk", params=params, run_dir=run_dir) as run:
            return walk_integrals(stated, n_walkers, T_max, position_integrals, seed=seed,
                                  first_walker=first_walker, require_gpu=require_gpu, batch_size=walker_batch_size,
                                  bounce_budget=bounce_budget, envelope=envelope, run=run)
    settings = locals().copy()
    settings.pop("position_integrals")
    settings.pop("run_dir")
    with Run("walk", params=dict(spec=getattr(spec, "id", None), n_walkers=n_walkers, T_max=T_max, block_h=block_h,
                                 adaptive_steps=adaptive_steps, seed=seed, first_walker=first_walker,
                                 **({} if coin_bits == 32 else dict(coin_bits=coin_bits))), run_dir=run_dir):
        return _walk_spec(**settings)


def plan_position_integrals(spec, T_max, position_integrals):
    """Plan a sealed idealised walk without stepping walkers.

    Give the substrate, duration in seconds and the same position declaration as for
    :func:`walk`. The plan states the exact step and its count per walker. For water
    outside packed objects it also proposes an exact grid at half a neck or finer,
    gives the step cost, and states the estimated exterior diffusivity loss where measured.
    """
    from ..engine.position_integrals import plan_integral_clock

    return plan_integral_clock(_spec_of_door(spec), T_max, position_integrals)


def walk_cost(spec, n_walkers=None, T_max=None, block_h=None, *, envelope, measure=False, **walk_settings):
    """Return a :class:`~dmipy_sim.engine.core.WalkCost` for a fixed-step :func:`walk` on one geometry.

    Give the same spec, envelope, optional battery, and either the walker count or the seeding.
    ``T_max`` and ``block_h`` are in seconds. As in :func:`~dmipy_sim.engine.core.walk_cost`, ``measure=True`` times
    pilots and ``measure="profile"`` also compares batch sizes. The pilots use prefixes of the resolved walker rows.
    The cost records the seeding and the resolved closed-form field read, if present. Spec preparation, including
    drawing stratified starts, precedes the timing. A surface spec returns a
    ``SurfaceWalkCost`` with the exact increment count and zero wall hits; timing pilots are unavailable. Adaptive stepping, pool-by-pool walks, ``run_dir`` and spooling
    are refused.
    """
    from inspect import signature

    signature(walk).bind(spec, n_walkers, T_max, block_h, envelope=envelope, **walk_settings)
    if "run_dir" in walk_settings or walk_settings.get("spool"):
        raise TypeError("spec walk_cost refuses run_dir and spool for timing pilots")
    if measure not in (False, True, "profile"):
        raise ValueError(f"spec walk_cost measure must be False, True or 'profile'; got {measure!r}")
    return _walk_spec(spec, n_walkers, T_max, block_h, envelope=envelope, _cost_measure=measure, **walk_settings)


def measure_field_read_calibration(spec, T_max, block_h=None, *, envelope, seed, K_c3=None,
                                   field_read_interval=None, pilot_walkers=None, n_walkers=None,
                                   walker_rule=None, seeding=None, first_walker=0, **walk_settings):
    """Measure a fixed-step field read on one geometry and return its FieldReadCalibration.

    Give the walk's envelope, K_c3 and field_read_interval (s) along with its geometry,
    physics and backend settings, including ``field_source_read`` for a closed-form cylinder field. The pilot
    compares fine and coarse trapezoids of the same ordinary read, including for a weighted production walk.
    For near/far this measures cadence error, with the spatial remainder bounded separately by the field
    tables. The field pilot runs on the selected field_pilot engine
    over T_max seconds. ``pilot_walkers`` defaults to the walk's pilot cap and must be at least two.
    With neither ``n_walkers`` nor ``seeding``, the pilot is a walk of that many walkers from ``first_walker``
    of ``seed``.
    Give an integer ``n_walkers`` at least as large as ``pilot_walkers`` to spread the pilot evenly
    over an unseeded walk from ``first_walker``. With ``seeding``, give the same stratified
    design or pre-drawn seeds as to :func:`walk`. The draw provides the walker count, which
    must be at least two. An explicit ``n_walkers`` must agree with the draw.
    The pilot takes up to ``pilot_walkers`` rows at evenly spaced indices from the first to the
    last row, in pool-name order. A fresh draw orders each pool by voxel, and pre-drawn seeds
    keep their within-pool order. Selection is deterministic for a given draw or seeding and seed.
    Small strata can fall between selected indices. Only the selected walkers take steps.
    Supply the full walk's ``permeability_factor`` and ``object_nodes`` as to :func:`walk`.
    Per-walker and per-object permeability designs require a ``walker_rule``
    (a string or canonical JSON value) describing the assignment over the entire walk,
    including any voxel-dependent design parameters. Changing that rule changes the calibration scope.
    Standard errors are dimensionless, one per channel.
    The walk's walker count and the pilot's selection rule are recorded as evidence, not as
    scope: a walk of another size under the same ``walker_rule`` accepts the calibration, which
    is right for equal pieces of one population and is the caller's statement otherwise.
    """
    from ..engine.accumulate import PILOT_WALKERS
    count = PILOT_WALKERS if pilot_walkers is None else pilot_walkers
    if (not isinstance(count, (int, np.integer)) or isinstance(count, (bool, np.timedelta64)) or count < 2):
        raise ValueError("pilot_walkers must be an integer of at least two")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.timedelta64)):
        raise ValueError("field calibration pilot seed must be an integer")
    count, seed = int(count), int(seed)
    spread = n_walkers is not None or seeding is not None
    if n_walkers is not None:
        minimum = count if seeding is None else 2
        if (not isinstance(n_walkers, (int, np.integer)) or isinstance(n_walkers, (bool, np.timedelta64))
                or n_walkers < minimum):
            requirement = f"pilot_walkers ({count})" if seeding is None else "two with seeding"
            raise ValueError(f"n_walkers must be an integer of at least {requirement}")
        n_walkers = int(n_walkers)
    elif seeding is None:
        n_walkers = count
    run_dir = walk_settings.pop("run_dir", None)
    with Run("measure_field_read_calibration",
             params=dict(spec=getattr(spec, "id", None), n_walkers=n_walkers, T_max=T_max, block_h=block_h,
                         adaptive_steps=walk_settings.get("adaptive_steps", False), seed=seed, first_walker=int(first_walker),
                         **({"pilot_walkers": count} if spread else {})),
             run_dir=run_dir):
        return _walk_spec(spec, n_walkers, T_max, block_h, envelope=envelope, seed=seed, seeding=seeding,
                          first_walker=first_walker,
                          K_c3=K_c3, field_read_interval=field_read_interval, walker_rule=walker_rule,
                          _measure_read=True, _measure_pilot_walkers=count if spread else None, **walk_settings)


def _bound_agrees(a, b):
    """Whether two stated bound values agree to rounding (a pack header states ``rho2_over_D_max`` and reads it back
    times the walk's diffusivity, which is not bit-exact)."""
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)


def _envelope_with_spec_limits(spec, envelope):
    """The walk's envelope when the spec states a ``limits`` block: the part that follows from the spec
    (:func:`dmipy_replay.replay.envelope.envelope_part_of` -- the field limit as the one maximum field strength with
    the pools' largest susceptibility, the relaxivity limit) is taken from the spec. An envelope that says nothing of
    that part, as :func:`dmipy_replay.envelope_of` leaves it, is completed; one that states something else is refused
    by name. A spec without the block keeps the envelope it was given, as before."""
    limits = spec.get("limits") if isinstance(spec, dict) else getattr(spec, "limits", None)
    if limits is None:
        return envelope
    from dmipy_replay.replay.envelope import envelope_part_of
    part = envelope_part_of(spec)
    sid = spec.get("id") if isinstance(spec, dict) else spec.id
    if part.B0_list:
        if ((envelope.B0_list and not _bound_agrees(envelope.B0_max, part.B0_list[0]))
                or (envelope.chi_max is not None and not _bound_agrees(envelope.chi_max, part.chi_max))):
            raise SpecError(f"spec {sid!r} states limits.max_field_T = {part.B0_list[0]!r} T with its pools' "
                            f"largest susceptibility chi_max = {part.chi_max!r}, and the envelope given states "
                            f"B0_list = {tuple(float(b) for b in envelope.B0_list)!r} and chi_max = "
                            f"{envelope.chi_max!r}: an envelope given separately must agree in the part the spec's "
                            "limits state (the walk takes that part from the spec)")
        envelope = envelope.replace(B0_list=part.B0_list, chi_max=part.chi_max)
    if part.rho2_max is not None:
        if envelope.rho2_max is not None and not _bound_agrees(envelope.rho2_max, part.rho2_max):
            raise SpecError(f"spec {sid!r} states limits.max_surface_relaxivity_m_per_s = {part.rho2_max!r} m/s "
                            f"and the envelope given states rho2_max = {envelope.rho2_max!r}: an envelope given "
                            "separately must agree in the part the spec's limits state (the walk takes that part "
                            "from the spec)")
        envelope = envelope.replace(rho2_max=part.rho2_max)
    return envelope


def _walk_seeded_surface(spec, options, *, measure, calibrate):
    """Plan or walk the sole cylinder-surface pool in a validated spec."""
    from inspect import signature
    from ..engine.gpu import check_gpu
    from ..engine.surface_pool import surface_walk_cost, walk_surface_pool

    supplied = {"spec", "n_walkers", "T_max", "block_h", "envelope", "seed", "require_gpu", "K", "window_T",
                "raw_subset", "K_c3", "first_walker", "sub_steps", "accumulation_dtype", "surface_basis_order",
                "walkers_per_instance"}
    for name, parameter in signature(walk).parameters.items():
        if name in supplied or name not in options:
            continue
        value, default = options[name], parameter.default
        if value is not default and not (type(value) is type(default) and value == default):
            raise SpecError(f"surface_pool_options: {name} is unavailable on a surface walk")
    if measure or calibrate:
        raise SpecError("surface_pool_options: timing pilots and field calibration require a volume walk")
    envelope = options["envelope"]
    if spec.domain.surface_relaxivity or envelope.rho2_max or any(
            w.surface_relaxivity.inside or w.surface_relaxivity.outside for w in spec.walls):
        raise SpecError("surface_pool_relaxivity: the surface walk carries no surface relaxation")
    if _permeable_walls(spec):
        raise SpecError("surface_pool_permeability: the surface walk requires sealed walls")
    if any(w.mt_reactivity.inside or w.mt_reactivity.outside for w in spec.walls):
        raise SpecError("surface_pool_mt: the surface walk carries no magnetisation transfer")
    if spec.field_source_pools:
        raise SpecError("surface_pool_field: supply angular field coefficients at replay")
    if any(w.surface.kind != "cylinder" or w.surface.length is not None for w in spec.walls):
        raise SpecError("surface_pool_kind: the surface walk requires straight cylinders without end caps")

    n, duration = options["n_walkers"], options["T_max"]
    order = options["surface_basis_order"]
    order = DEFAULT_BASIS_ORDER if order is None else order
    pool = spec.seeding.pools[0]
    surface_instances_of(spec, pool, order=1 if order == 0 else order)
    K = options["K"]
    if K is None:
        K = envelope.mode_count(float(duration if options["window_T"] is None else options["window_T"]))
    resolution = dict(K=K, block_h=options["block_h"], sub_steps=options["sub_steps"],
                      window_T=options["window_T"], K_c3=options["K_c3"], order=order)
    if measure is not None:
        return surface_walk_cost(n, duration, **resolution)
    check_gpu(n, options["require_gpu"], what="surface pool walk")
    return walk_surface_pool(spec, n, duration, pool=pool, **resolution, seed=options["seed"],
                             first_walker=options["first_walker"], raw_subset=options["raw_subset"],
                             accumulation=options["accumulation_dtype"],
                             envelope=envelope, walkers_per_instance=options["walkers_per_instance"])


def _walk_spec(spec, n_walkers=None, T_max=None, block_h=None, *, envelope, diffusivity=None,
              seed=0, n_probe=200_000, field_res=None, field_budget=None, field_cutoff_m=25e-6,
              field_cutoff_tol=0.02, field_cutoff_max_m=50e-6, require_gpu=None, walker_batch_size=50_000, tiers="all",
              seeding=None, adaptive_steps=False, field_read_interval=None, K_c3=None, field_far=None, field_gather_every=4,
              spool=False, context=None, bounce_budget=None, backend="jax", K=None, block_order=None,
              window_T=None, raw_subset=0, battery=None, field_calibration=None, calibration_floor=None, query_scope=None,
              field_target_floor=None, field_cache=None, drop_pool_changes=None, pool_checkpoint=None,
              field_pilot=None, first_walker=0, sub_steps=None, accumulation_dtype="float32", record_trials=None, coin_bits=32,
              permeability_factor=None, object_nodes=None, events_capacity=None, walker_rule=None,
              field_weights=None, field_partition=None, field_mask=None, field_voxel_thresholds=None, field_selections=None,
              field_source_read=None, field_sketch=None, field_sketch_table=None, surface_basis_order=None, walkers_per_instance=None, _measure_read=False,
              _measure_pilot_walkers=None, _cost_measure=None):
    import dataclasses
    from ..engine.core import _walk_geometry, walk_cost as geometry_cost
    from ..engine.accumulate import accumulation_dtype as _accumulation_dtype
    from dmipy_replay.replay.envelope import Envelope
    from ..replay.compression import certificate_settings
    _accumulation_dtype(accumulation_dtype)            # refused by name before anything is walked or read back
    if not isinstance(envelope, Envelope):
        raise TypeError(f"walk(spec, ..., envelope=) takes an Envelope: dmipy_replay.envelope_of(scanner, ...) for a "
                        f"scanner class, or dmipy_replay.Envelope(...); got {type(envelope).__name__}")
    spec = _spec_of_door(spec)
    if spec.seeding.rule == SURFACE_SEEDING_RULE:
        spec.validate()
        if T_max is None:
            raise TypeError("walk needs T_max (seconds)")
        return _walk_seeded_surface(spec, locals(), measure=_cost_measure, calibrate=_measure_read)
    if surface_basis_order is not None or walkers_per_instance is not None:
        raise SpecError("surface_pool_options: surface_basis_order and walkers_per_instance require a surface walk")
    validate(spec)
    envelope = _envelope_with_spec_limits(spec, envelope)
    settings = certificate_settings(envelope, battery)
    _refuse_permeable_bundle(spec)
    if events_capacity is not None:
        if _needs_bundle_walk(spec):
            raise SpecError("events_capacity requires a single geometry. This spec is walked pool by pool")
        if (not isinstance(events_capacity, (int, np.integer))
                or isinstance(events_capacity, (bool, np.timedelta64)) or events_capacity < 1):
            raise ValueError(f"events_capacity must be a positive integer; got {events_capacity!r}")
    if int(first_walker) and _needs_bundle_walk(spec):
        raise SpecError("first_walker is a range of a single geometry's walk; the pool-by-pool walk of a multi-surface "
                        "spec deals its walkers to the pools from the walk's own count, so a range of it is not a "
                        "range of one walk")
    if T_max is None:
        raise TypeError("walk needs T_max (seconds)")
    kind = field_source_kind(spec)
    bundle = _needs_bundle_walk(spec)
    if _cost_measure is not None and (bundle or adaptive_steps):
        raise SpecError("spec walk_cost requires a fixed-step single geometry; pool-by-pool walks and adaptive_steps are refused")
    if field_selections is not None and (field_mask is not None or field_voxel_thresholds is not None):
        raise SpecError("field_selections cannot be combined with field_mask or field_voxel_thresholds")
    if field_selections is not None and field_weights is None:
        raise SpecError("field_selections requires field_weights")
    if field_sketch is not None and field_weights is None:
        raise SpecError("field_sketch requires field_weights")
    if field_sketch_table is not None and field_weights is None:
        raise SpecError("field_sketch_table requires field_weights")
    weighted_options = (field_weights, field_partition, field_mask, field_voxel_thresholds, field_selections,
                        field_sketch, field_sketch_table)
    if any(v is not None for v in (*weighted_options, field_source_read)):
        if kind != "grid" or _needs_bundle_walk(spec) or adaptive_steps:
            raise SpecError("weighted field options require a fixed-step cylinder field")
        if field_weights is None and any(v is not None for v in weighted_options[1:]):
            raise SpecError("weighted field subset and partition require field_weights")
    if kind is not None and (envelope.chi_max is None or envelope.B0_max is None):
        raise SpecError(f"spec {spec.id!r} has a susceptibility field, and the envelope states no "
                        + ("chi_max" if envelope.chi_max is None else "B0_list")
                        + ": the field tier is certified at a stated susceptibility scale and field strengths "
                          "(envelope_of(..., chi_max=..., B0_list=(B0_max,)))")
    fixed_read = _measure_read or (field_calibration is not None and not adaptive_steps)
    if fixed_read:
        from ..engine.calibration import FieldReadCalibration
        if adaptive_steps or kind != "grid" or _needs_bundle_walk(spec):
            raise SpecError("field_calibration requires a fixed-step walk with a sampled field on one geometry")
        if K_c3 is None or field_read_interval is None:
            raise SpecError("field_calibration requires both K_c3 and field_read_interval")
        if _measure_read and field_calibration is not None:
            raise SpecError("measure_field_read_calibration needs a fresh field pilot")
        if not _measure_read and not isinstance(field_calibration, FieldReadCalibration):
            raise TypeError("fixed-step field_calibration needs a FieldReadCalibration")
    if ((field_calibration is not None and not fixed_read) or calibration_floor is not None or query_scope is not None):
        if not adaptive_steps or kind != "strands":
            raise SpecError("scoped field calibration requires an adaptive strand-field walk")
        from collections.abc import Mapping
        from ..engine.calibration import FieldCalibration
        if field_calibration is not None:
            if not isinstance(field_calibration, Mapping):
                raise TypeError("walk field_calibration maps pool names to FieldCalibration records")
            expected = {p.name for p in spec.pools if p.id in spec.seeding.pools and p.D}
            if set(field_calibration) != expected:
                raise ValueError(f"field calibration must cover exactly the diffusing seeded pools: {sorted(expected)}")
            if not all(isinstance(c, FieldCalibration) for c in field_calibration.values()):
                raise TypeError("each pool needs a validated FieldCalibration")
            bands = {c.record["band"]["K"] for c in field_calibration.values()}
            if len(bands) != 1:
                raise ValueError("pool calibrations need a common field band; regenerate their evidence at that band")
    if field_target_floor is not None:
        if kind != "grid" or adaptive_steps:
            raise SpecError("field_target_floor is the numerical budget of a gridded field's band in the fixed-step walk "
                            "(the adaptive strand walk takes calibration_floor)")
        if K_c3 is not None:
            raise SpecError("field_target_floor is the budget of a field band the walk derives; K_c3 was given")
    if kind == "strands" and not adaptive_steps:
        raise SpecError(f"spec {spec.id!r} has a strand field source, which the adaptive producer reads along the walk: "
                        "pass adaptive_steps=True (a fixed-step walk of a strand substrate carries no field)")
    if context is not None:
        if not isinstance(context, WalkContext):
            raise TypeError(f"context must be a WalkContext, got {type(context).__name__}")
        if field_far is not None:
            raise TypeError("the context carries the far grid: give context= or field_far=, not both")
        context.check(spec)
    if seeding is not None:
        from .seeding import DrawnSeeds, StratifiedByVoxel
        if not isinstance(seeding, (StratifiedByVoxel, DrawnSeeds)):
            raise TypeError(f"seeding must be a StratifiedByVoxel or the DrawnSeeds of one, got {type(seeding).__name__}")
        if n_walkers is not None and not _measure_read:
            raise TypeError("n_walkers is what a stratified seeding produces: give seeding= or n_walkers=, not both")
        if bundle:
            n_walkers = (int(seeding.n_walkers) if isinstance(seeding, DrawnSeeds)
                         else int(sum(seeding.count_for(p.name).sum() for p in spec.pools if p.id in spec.seeding.pools)))
    elif n_walkers is None:
        raise TypeError("walk needs n_walkers, or a seeding= that sets the count per voxel")
    if diffusivity is not None and _needs_bundle_walk(spec):
        # one number has nothing to mean for a walk that steps each pool at that pool's own D
        stepped = [spec.pool(i).name for i in spec.seeding.pools if spec.pool(i).D]     # a D = 0 pool is frozen
        stepped = stepped or [spec.pool(i).name for i in spec.seeding.pools]
        raise SpecError(
            f"walk: diffusivity={diffusivity!r} was given for a multi-surface spec, which walks each pool "
            f"at its own D (" + ", ".join(f"{p.name}={p.D!r}" for p in spec.pools) + "). Set the D of the pools "
            f"in the spec -- the producer's own argument, or SubstrateSpec.replace, e.g. "
            f"spec.replace(D={{{', '.join(f'{n!r}: {diffusivity!r}' for n in stepped)}}}) -- rather than beside "
            f"it; a number here reaches the walk's resolution and nothing else.")
    if K is None:                                        # the envelope's band per storage window (#643)
        from ..engine.accumulate import window_count
        K = envelope.mode_count(window_count(T_max, window_T)[1])
    walk_kw = dict(K=K, block_order=block_order, window_T=window_T, raw_subset=raw_subset, envelope=settings, bounce_budget=bounce_budget,
                   backend=backend, require_gpu=require_gpu, walker_batch_size=walker_batch_size, f_band=float(envelope.band_hz),
                   accumulation_dtype=accumulation_dtype)
    if events_capacity is not None:
        walk_kw["events_capacity"] = int(events_capacity)
    if sub_steps is not None:
        if adaptive_steps:
            raise SpecError("sub_steps pins the fixed-step walk's physics step; the adaptive producer sizes its own steps")
        if not (isinstance(sub_steps, (int, np.integer)) and not isinstance(sub_steps, bool) and sub_steps >= 1):
            raise SpecError(f"sub_steps is a whole number of physics steps per block, at least 1; got {sub_steps!r}")
        walk_kw["sub_steps"] = int(sub_steps)
    if field_pilot is not None:
        if adaptive_steps:
            raise SpecError("field_pilot is the engine the fixed-step walk's field pilot walks on; the adaptive walk "
                            "calibrates its field reads on its own backend")
        walk_kw["field_pilot"] = field_pilot
    if isinstance(coin_bits, (bool, np.bool_)) or not isinstance(coin_bits, (int, np.integer)) or coin_bits not in (32, 64):
        raise ValueError("coin_bits must be 32 or 64")
    if coin_bits == 64:
        if adaptive_steps or _needs_bundle_walk(spec):
            raise ValueError("coin_bits=64 requires a fixed-step walk of one geometry with plain walls")
        walk_kw["coin_bits"] = coin_bits
    if record_trials is not None:
        if _needs_bundle_walk(spec):
            raise ValueError("trial_record: the membrane trials are recorded on a spec of one geometry with plain "
                             "walls; a multi-surface bundle walks its pools one by one and records none")
        walk_kw["record_trials"] = record_trials
    if permeability_factor is not None:
        if _needs_bundle_walk(spec) or adaptive_steps:
            raise ValueError("permeability_factor: a permeability per walker is walked on a spec of one geometry with "
                             "the fixed-step walk; a multi-surface bundle and the adaptive walk walk every walker at "
                             "the spec's stated permeability")
        walk_kw["permeability_factor"] = permeability_factor
    if object_nodes is not None:
        if _needs_bundle_walk(spec) or adaptive_steps:
            raise ValueError("object_nodes_geometry: a permeability node per (walker, object) is walked on a spec of "
                             "one geometry with the fixed-step walk; a multi-surface bundle and the adaptive walk walk "
                             "every walker at the spec's stated permeability")
        walk_kw["object_nodes"] = object_nodes
    if not bundle:
        permeable = bool(_permeable_walls(spec))
        if drop_pool_changes is not None:
            raise SpecError("drop_pool_changes excludes the walkers of a multi-surface bundle walk; this spec walks one "
                            "geometry, " + ("whose walkers cross its permeable walls: a pool change is an event of "
                                            "the walker's occupancy and excludes no walker" if permeable else
                                            "which refuses a walker that changes pool"))
        g = context.geometry() if context is not None else geometry_from_spec(spec)
        drawn = None
        if seeding is not None:
            from ..geometry.myelin import PackedMyelinatedCylinders
            from .packed_seeding import draw_packed_seeds
            if not isinstance(g, PackedMyelinatedCylinders):
                raise SpecError("stratified seeding requires PackedMyelinatedCylinders or a multi-surface spec")
            drawn = seeding if isinstance(seeding, DrawnSeeds) else draw_packed_seeds(spec, g, seeding, seed)
            if drawn.voxel_by_pool is None:
                raise SpecError("packed stratified DrawnSeeds require start_voxel labels")
            seeded = {spec.pool(pid).name for pid in spec.seeding.pools}
            for name in drawn.positions.keys() - seeded:
                if len(drawn.positions[name]):
                    raise SpecError(f"pool {name!r} is not in spec.seeding.pools")
            names = sorted(drawn.positions)
            if _measure_read:
                if n_walkers is not None and n_walkers != drawn.n_walkers:
                    raise ValueError(f"n_walkers={n_walkers} conflicts with seeding, which draws {drawn.n_walkers} walkers")
                if drawn.n_walkers < 2:
                    raise ValueError("seeding must draw at least two walkers for field calibration")
                if _measure_pilot_walkers is not None:
                    _measure_pilot_walkers = min(_measure_pilot_walkers, drawn.n_walkers)
            n_walkers = drawn.n_walkers
            if not n_walkers:
                raise SpecError("the seeding holds no seed of any pool; nothing to walk")
            walk_kw["r0"] = np.concatenate([drawn.positions[name] for name in names])
        gap = g.trajectory_walk_gap()
        if gap is not None:
            raise SpecError(f"walk cannot walk spec {getattr(spec, 'id', None)!r}: its "
                            f"geometry ({type(g).__name__}) has no persistent walk -- {gap}")
        D = diffusivity
        if D is None:                         # reference D of the lumens, else of the first seeded pool
            lumen_names = ("intra", "intra_sealed", "intra_exchanging")
            pool = next((p for p in spec.pools if p.name in lumen_names and p.D is not None),
                        spec.pool(spec.seeding.pools[0]))
            D = pool.D
        if D is None:
            raise SpecError("the spec's seeded pool has no D and no diffusivity= was given")
        fb = None
        if kind == "grid":
            fb = _single_geometry_field(spec, g, field_res, field_budget, field_cache, read=field_source_read)
        if field_weights is not None:
            walk_kw.update(field_weights=field_weights, field_partition=field_partition, field_mask=field_mask,
                           field_voxel_thresholds=field_voxel_thresholds, field_selections=field_selections, field_sketch=field_sketch,
                           field_sketch_table=field_sketch_table,
                           start_voxel=None if drawn is None else drawn.start_voxel)
        if adaptive_steps:
            raise SpecError(f"adaptive_steps=True: adaptive stepping is for a bundle of curved tubes, and this spec "
                            f"walks one {type(g).__name__} (fused steps)")
        field_kw = {} if fb is None else dict(K_c3=K_c3, field_read_interval=field_read_interval,
                                              field_target_floor=field_target_floor)
        if sub_steps is not None:
            excluded = {"sub_steps", "record_trials", "r0", "permeability_factor", "object_nodes",
                        "field_weights", "field_partition", "field_mask", "field_voxel_thresholds", "field_selections",
                        "field_sketch", "field_sketch_table", "start_voxel"}
            law = geometry_cost(1, float(D), g, T_max, block_h, tiers=tiers, field_basis=fb,
                                **field_kw, **{k: v for k, v in walk_kw.items() if k not in excluded}).sub_steps
            if int(sub_steps) < int(law):
                raise SpecError(f"sub_steps={int(sub_steps)} is coarser than the step law's {int(law)} physics steps per "
                                f"block for this walk; a pinned step may be finer, never coarser")
        if fixed_read:
            walk_kw.update(field_calibration=field_calibration, _measure_read=_measure_read,
                           _calibration_spec=spec, walker_rule=walker_rule,
                           _measure_pilot_walkers=_measure_pilot_walkers)
        walk_kw.update(seed=seed, tiers=tiers, first_walker=int(first_walker), field_basis=fb, **field_kw)
        args = (int(n_walkers), float(D), g, T_max, block_h)
        if _cost_measure is not None:
            cost = geometry_cost(*args, measure=_cost_measure, **walk_kw)
            resolved_seeding = spec.to_dict()["seeding"] if drawn is None else drawn.metadata()
            return dataclasses.replace(cost, seeding=resolved_seeding)
        w = _walk_geometry(*args, **walk_kw)
        if _measure_read:
            return w
        rule = PERMEABLE_POOL_RULE if permeable else IMPERMEABLE_POOL_RULE
        work = dict(w.work or {}, pool_rule=rule)
        if drawn is not None:
            w = dataclasses.replace(w, weights=np.concatenate([drawn.weights[name] for name in names]),
                                    start_voxel=drawn.start_voxel)
            work["seeding"] = drawn.metadata()
        return dataclasses.replace(w, geometry=g, spec=spec, envelope=envelope, work=work)
    if sub_steps is not None:
        raise SpecError("sub_steps pins one geometry's physics step; a multi-surface bundle steps each pool at its own D")
    return _walk_bundle(spec, int(n_walkers), float(T_max), (None if block_h is None else float(block_h)), seed, n_probe, field_res,
                        field_budget=field_budget, envelope=envelope, field_cutoff_m=field_cutoff_m, field_cutoff_tol=field_cutoff_tol, seeding=seeding,
                        field_cutoff_max_m=field_cutoff_max_m, adaptive_steps=adaptive_steps, field_read_interval=field_read_interval, K_c3=K_c3,
                        field_far=field_far, field_gather_every=int(field_gather_every), context=context, spool=bool(spool), walk_kw=walk_kw,
                        field_calibration=field_calibration, calibration_floor=calibration_floor, query_scope=query_scope,
                        field_target_floor=field_target_floor, field_cache=field_cache,
                        drop_pool_changes=drop_pool_changes, pool_checkpoint=pool_checkpoint)


#: The rule a walk states when it excludes the walkers that changed pool (``walk(drop_pool_changes=)``).
DROP_POOL_CHANGE_RULE = ("walkers whose label changed in an impermeable walk are excluded; the substrate's geometry is "
                         "contradictory where they crossed")

#: The rule a walk of a spec with a permeable wall states (``work["pool_rule"]``): no walker is excluded.
PERMEABLE_POOL_RULE = ("a walker's label is the pool it was seeded in; a change of pool is a granted crossing of a "
                       "permeable wall, recorded as an event of the walker's occupancy, and excludes no walker")

#: The rule a walk of a spec with no permeable wall states (``work["pool_rule"]``) when it excludes no walker.
IMPERMEABLE_POOL_RULE = "a walker's label is the pool it was seeded in; no wall is permeable, and a walker keeps its pool"


def _permeable_walls(spec):
    """The names of ``spec``'s walls a walker can cross: a permeability above zero in either direction (a wall's
    ``permeability`` is the largest of its ``permeability_table``)."""
    return [w.name for w in spec.walls if w.permeability.in_to_out > 0 or w.permeability.out_to_in > 0]


def _refuse_permeable_bundle(spec):
    """Refuse, by name, a spec walked pool by pool (:func:`_needs_bundle_walk`) with a permeable wall. Each pool of
    that walk is walked on a geometry of its own, the interior of its inside-walls or the exterior of its
    outside-walls, so no walker can pass into another pool: the walls would be walked as reflecting ones. A
    permeable spec is walked as a single geometry (:func:`~dmipy_sim.spec.build.geometry_from_spec`)."""
    names = _permeable_walls(spec)
    if names and _needs_bundle_walk(spec):
        n = len(spec.walls)
        raise SpecError(
            f"spec {spec.id!r}: wall{'s' if len(names) > 1 else ''} {names} {'are' if len(names) > 1 else 'is'} "
            f"permeable, and the spec is walked pool by pool (closed surfaces -- meshes, sphere unions, strand packs "
            f"-- in {n} wall{'s' if n > 1 else ''}, seeded pools {list(spec.seeding.pools)}), each pool on a geometry "
            f"of its own with no exchange between them; a permeable multi-surface walk is not implemented")


#: The surface kinds a field raster is made from (:func:`field_grid_of_spec`): their membership tests are exact.
RASTERISED_KINDS = ("mesh", "sphere_union", "swept_polyline")


def field_source_kind(spec):
    """How ``spec``'s susceptibility field is computed for a walk: ``None`` when the substrate has none (no pool is
    magnetic, :func:`~dmipy_sim.spec.substrate.susceptibility_field_of`); ``"strands"`` when the magnetic pool lies
    between two swept-polyline walls (the per-segment closed form,
    :class:`~dmipy_sim.fields.strand_field.StrandFieldBasis`); ``"grid"`` when it is a shell between two cylinder
    walls (the closed form, :class:`~dmipy_sim.fields.hollow_cylinder.HollowCylinderField`) or is bounded by
    surfaces of :data:`RASTERISED_KINDS` (the spec's own raster, :func:`field_grid_of_spec`); either is read by the fixed-step walk once per field
    read interval (``field_read_interval`` where given, else the interval the field pilot's rule derives). Any other magnetic
    pool is refused, naming its surfaces: a field the walk cannot compute is never left out of the pack. So is a
    second magnetic pool, since a walk computes the field of one."""
    if susceptibility_field_of(spec) == "absent":
        return None
    src = spec.field_source_pools
    if len(src) > 1:
        raise SpecError(f"spec {spec.id!r}: the pools {[p.name for p in src]} are all magnetic, and a walk computes the "
                        "field of one magnetic pool")
    pid = src[0].id
    outer = [w for w in spec.walls if w.inside_pool == pid]; inner = [w for w in spec.walls if w.outside_pool == pid]
    k_out, k_in = {w.surface.kind for w in outer}, {w.surface.kind for w in inner}
    if outer and inner and k_out == k_in == {"swept_polyline"}:
        return "strands"
    if outer and inner and k_out == k_in == {"cylinder"}:
        return "grid"
    if outer and (k_out | k_in) <= set(RASTERISED_KINDS) and len(k_out) == 1 and len(k_in) <= 1:
        return "grid"
    raise SpecError(
        f"spec {spec.id!r}: pool {src[0].name!r} is magnetic (a susceptibility block) and is "
        + (f"inside {sorted(k_out)} walls" if outer else "inside no wall")
        + (f" and outside {sorted(k_in)} walls" if inner else "")
        + ": no field route computes the field of that geometry -- a walk computes it for a shell between two "
          "swept polylines or two cylinders, or for a pool bounded by "
        + "/".join(RASTERISED_KINDS) + " surfaces. Remove the susceptibility block (the substrate then has no field) "
          "or describe the magnetic pool with surfaces a field route computes")


def _single_geometry_field(spec, g, field_res, field_budget, field_cache=None, *, read=None):
    """The field basis a single-geometry walk of ``spec`` reads in the walk: the closed form of a
    :class:`~dmipy_sim.geometry.MyelinatedCylinder` or :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders`
    (:meth:`~dmipy_sim.fields.hollow_cylinder.HollowCylinderField.of`; a packed cell's over every image of its
    lattice), else the spec's own raster (:func:`field_grid_of_spec`, a
    :class:`~dmipy_sim.fields.susceptibility_field.FieldGrid`). ``field_res`` is a raster's node spacing: given for a
    geometry read in closed form it is refused by name."""
    from ..geometry.myelin import MyelinatedCylinder, PackedMyelinatedCylinders
    from ..fields.hollow_cylinder import HollowCylinderField
    if isinstance(g, (MyelinatedCylinder, PackedMyelinatedCylinders)):
        if field_res is not None:
            raise SpecError(f"field_res={field_res!r} is the node spacing of a field raster; the field of a "
                            f"{type(g).__name__} is read in closed form (HollowCylinderField.of), which has no nodes")
        return HollowCylinderField.of(g, read=read)
    if read is not None:
        raise SpecError("field_source_read requires a closed-form cylinder field")
    return field_grid_of_spec(spec, field_res=field_res, field_budget=field_budget, cache_dir=field_cache)


class FieldRasterPlan(NamedTuple):
    """What the field raster of a spec is, before it is built: the box ``lo .. hi`` it spans (metres), its node spacing
    ``res`` and the text that says where that came from, its nodes per axis ``shape`` and total ``n_nodes``, the
    ``channels`` it stores on the device, the bytes the build takes on the host and the bytes the walk takes on the
    device."""
    lo: np.ndarray
    hi: np.ndarray
    res: float
    spacing: str
    shape: tuple
    n_nodes: int
    channels: int
    host_bytes: int
    device_bytes: int
    strands: bool


def field_raster_plan(spec, *, field_res=None, context=None):
    """The :class:`FieldRasterPlan` of ``spec``'s field raster: the box, the node spacing (``field_res`` in metres, else
    :func:`~dmipy_sim.fields.susceptibility_field.field_resolution` of ``spec.validity.thinnest_shell``), the nodes
    and the bytes -- from the spec's membership tests alone, no raster built. The host bytes are the build's
    (:data:`~dmipy_sim.fields.susceptibility_field.FIELD_BYTES_PER_NODE` per node), the device bytes the walk's
    (:func:`~dmipy_sim.fields.susceptibility_field.field_device_bytes`). Refused for a spec with no field or whose
    magnetic pool is not bounded by surfaces the spec rasterises."""
    from ..fields.susceptibility_field import (FIELD_BYTES_PER_NODE, FIELD_DEVICE_CHANNELS, FIELD_NODES_ACROSS,
                                               field_device_bytes, field_raster_shape, field_resolution)
    if field_source_kind(spec) is None:
        raise SpecError(f"spec {spec.id!r} has no magnetic pool (no pool carries a susceptibility block); there is no "
                        "field to rasterise")
    bounding = {w.surface.kind for w in spec.walls if spec.field_source_pools[0].id in (w.inside_pool, w.outside_pool)}
    if not bounding <= set(RASTERISED_KINDS):
        raise SpecError(f"spec {spec.id!r}: the magnetic pool is bounded by {sorted(bounding)} surfaces, and the spec's "
                        f"own raster is made from {list(RASTERISED_KINDS)} surfaces (a shell between two cylinders is "
                        "rasterised from its geometry, fields.susceptibility_field.field_grid_of)")
    g = context.tests if context is not None else _PoolTests(spec)
    src = spec.field_source_pools[0].id
    outer_b = g.boundary(g.inside_w[src]) if g.inside_w[src] else None
    inner_b = g.boundary(g.outside_w[src]) if g.outside_w[src] else None
    if outer_b is None:
        raise SpecError(f"field-source pool {g.pools[src].name!r} is bounded by no wall; its occupancy cannot be rasterised")
    lo, hi = g.lo, g.hi
    strands = outer_b.kind == "swept_polyline" and inner_b is not None and inner_b.kind == "swept_polyline"
    shell = spec.validity.thinnest_shell
    if field_res is None:
        if shell is None:
            raise SpecError(f"the field basis's node spacing follows the field source's thinnest shell, and spec "
                            f"{spec.id!r} records none (validity.thinnest_shell); pass field_res= (metres) or record it")
        field_res = field_resolution(shell)
        spacing = f"{field_res * 1e6:.3f} um, {FIELD_NODES_ACROSS:g} nodes across its thinnest shell of {shell * 1e6:.3f} um"
    else:
        spacing = f"the given field_res of {field_res * 1e6:.3f} um"
    shape = tuple(int(n) for n in field_raster_shape(lo, hi, field_res))
    n_nodes = int(np.prod(shape, dtype=np.int64))
    return FieldRasterPlan(lo=np.asarray(lo, float), hi=np.asarray(hi, float), res=float(field_res), spacing=spacing,
                           shape=shape, n_nodes=n_nodes, channels=FIELD_DEVICE_CHANNELS,
                           host_bytes=n_nodes * FIELD_BYTES_PER_NODE, device_bytes=field_device_bytes(n_nodes),
                           strands=bool(strands))


def check_field_raster(spec, plan, *, field_budget=None, device_limit=None):
    """Refuse, by name and before any allocation, a raster the machine cannot hold: the host build against
    ``field_budget`` nodes (default the host's, :func:`~dmipy_sim.fields.susceptibility_field.field_node_budget`) and
    the walk's device bytes against ``device_limit`` -- bytes, or a ``(bytes, source)`` pair; ``None`` reads the device
    JAX will run on (:func:`~dmipy_sim.fields.susceptibility_field.field_device_limit`; on a CPU device no device limit
    applies, the host budget being the memory). The raster is never coarsened to fit."""
    from ..fields.susceptibility_field import field_device_limit, field_node_budget
    budget = float(field_budget) if field_budget is not None else field_node_budget()
    box = np.round((plan.hi - plan.lo) * 1e6, 1).tolist()
    what = (f"the field raster of spec {spec.id!r}: {plan.n_nodes:.2e} nodes ({'x'.join(str(n) for n in plan.shape)}) x "
            f"{plan.channels} channels at {plan.spacing} over its {box} um domain")
    if plan.n_nodes > budget:
        raise SpecError(f"{what} takes {plan.host_bytes / 2 ** 30:.2f} GiB to build on the host, beyond the voxel budget "
                        f"of {budget:.1e} nodes "
                        + ("(field_budget=)" if field_budget is not None else
                           "(half this host's memory ceiling at the build's measured bytes per node)")
                        + ". Raise field_budget= on a host with the memory"
                        + (", or walk a strand source at all: its default is the per-segment closed form, which "
                           "needs no grid" if plan.strands else "")
                        + "; a coarser field_res= is a choice to under-resolve the sheath, never the default")
    if isinstance(device_limit, tuple):
        limit, where = device_limit
    elif device_limit is not None:
        limit, where = int(device_limit), "device_limit="
    else:
        limit, where = field_device_limit()
    if limit is not None and plan.device_bytes > limit:
        raise SpecError(f"{what} takes {plan.device_bytes / 2 ** 30:.2f} GiB on the device in the walk "
                        f"({plan.channels} float32 channels, two copies in the compiled walk), beyond the "
                        f"{limit / 2 ** 30:.2f} GiB JAX may use there ({where}). Walk on a device with the memory or "
                        "raise XLA_PYTHON_CLIENT_MEM_FRACTION; a coarser field_res= is a choice to under-resolve the "
                        "sheath, never the default")


def field_grid_of_spec(spec, *, field_res=None, field_budget=None, context=None, n_check=400_000, seed=0,
                       device_limit=None, cache_dir=None):
    """The rasterised field basis of ``spec``'s field source, a :class:`~dmipy_sim.fields.susceptibility_field.FieldGrid`:
    the one raster a walk reads (:func:`walk`; a mesh/sphere-union/myelinated-cylinder source, or the grid
    cross-check of a strand source). The shell pool's occupancy comes from the
    spec's own membership tests on the domain grid, the directors from its inner surface, at the node spacing the
    thinnest shell sets (:func:`~dmipy_sim.fields.susceptibility_field.field_resolution` of
    ``spec.validity.thinnest_shell``; ``field_res`` in metres overrides it, and a spec that records no shell needs
    it). A raster the machine cannot hold is refused before anything is allocated (:func:`check_field_raster`: the
    host's ``field_budget`` nodes for the build, the ``device_limit`` bytes of the device for the walk), naming the
    substrate, the nodes and channels, the bytes and the limit with where it was read; it is never coarsened. The raster is checked before it is returned: the shell fraction it holds
    against the fraction of ``n_check`` uniform points the spec's exact membership tests put in the shell, recorded
    in the grid's ``certificate`` and refused past one percent of the shell (a raster that has lost its sheath's
    volume has lost its field). The raster spans the domain box exactly (its nodes the box's side over a whole
    number of spacings) and its field is the box's periodic convolution, so an axis the domain declares periodic is
    one period of the field and the grid states it ``periodic``: a walker that has left the cell reads its image's
    field, never the grid's clamped edge. ``context`` is a :class:`WalkContext` of the spec whose tests are reused.
    ``cache_dir`` names a raster cache (:func:`~dmipy_sim.fields.susceptibility_field.FieldGrid.cached`): the raster is
    loaded from ``<cache_dir>/<key>.safetensors`` when it is there and written there when it is built."""
    plan = field_raster_plan(spec, field_res=field_res, context=context)
    check_field_raster(spec, plan, field_budget=field_budget, device_limit=device_limit)
    g = context.tests if context is not None else _PoolTests(spec)
    if cache_dir is None:
        return _rasterise(spec, plan, g, n_check, seed)
    from ..fields.raster_cache import cached_field_grid
    return cached_field_grid(spec, plan, cache_dir, lambda: _rasterise(spec, plan, g, n_check, seed))


def _rasterise(spec, plan, g, n_check, seed):
    """The :class:`~dmipy_sim.fields.susceptibility_field.FieldGrid` of ``plan`` built from the membership tests ``g``
    of ``spec`` (:func:`field_grid_of_spec` without its refusals and cache)."""
    from ..fields.susceptibility_field import FieldGrid, mesh_field_basis, predicate_field_basis
    spacing, field_res, lo, hi = plan.spacing, plan.res, plan.lo, plan.hi
    shell = spec.validity.thinnest_shell
    src = spec.field_source_pools[0].id
    outer_b = g.boundary(g.inside_w[src]) if g.inside_w[src] else None
    inner_b = g.boundary(g.outside_w[src]) if g.outside_w[src] else None
    if inner_b is not None and inner_b.kind == "mesh" and outer_b.kind == "mesh":
        basis, origin, _ = mesh_field_basis(inner_b.bodies, outer_b.bodies, lo, hi, res=field_res, include_aniso=True)
    else:
        ref_b = inner_b if inner_b is not None else outer_b
        director = ref_b.director if ref_b.kind == "swept_polyline" else None
        basis, origin, _ = predicate_field_basis(inner_b.contains if inner_b is not None else None, outer_b.contains,
                                                 lo, hi, res=field_res, include_aniso=True, director=director)
    frac_raster = float(basis["shell_fraction"])                  # the raster against the membership it was made from
    q = lo + np.random.default_rng(int(seed)).random((int(n_check), 3)) * (hi - lo)
    member = outer_b.contains(q) & ~(inner_b.contains(q) if inner_b is not None else np.zeros(len(q), bool))
    frac = float(member.mean()); se = float(np.sqrt(max(frac * (1.0 - frac), 1e-12) / len(q)))
    cert = dict(res_m=float(field_res), nodes_across_thinnest_shell=(None if shell is None else float(shell / field_res)),
                shape=[int(s) for s in basis["shape"]], shell_fraction_raster=frac_raster, shell_fraction_sampled=frac,
                shell_fraction_se=se, n_sampled=int(n_check))
    if abs(frac_raster - frac) > max(0.01 * frac, 4.0 * se):
        raise SpecError(f"the field raster at {spacing} holds {frac_raster:.4f} of the domain as shell where the spec's "
                        f"membership puts {frac:.4f} +- {se:.4f}: the grid does not resolve the shell")
    side = np.asarray(basis["shape"], float) * np.asarray(basis["voxel_size"], float)
    if not np.allclose(np.asarray(origin, float), lo, rtol=0.0, atol=1e-9 * float(np.max(hi - lo))) or \
            not np.allclose(side, hi - lo, rtol=1e-9, atol=0.0):
        raise SpecError(f"the field raster spans {np.asarray(origin).tolist()} + {side.tolist()}, not the domain box "
                        f"{lo.tolist()} .. {hi.tolist()}: its periodic axes would not be one period")
    return FieldGrid(basis, np.asarray(origin, float), cert, periodic=tuple(bool(p) for p in g.periodic))


def _needs_bundle_walk(spec):
    """A spec whose walls are closed surfaces (meshes, sphere unions, strand packs) with more than one wall or
    more than one seeded pool has no single Geometry: it is walked pool by pool."""
    def bundle_kind(w):
        k = w.surface.kind
        return k in ("mesh", "sphere_union") or (k == "swept_polyline" and bool(w.surface.instances))
    return bool(spec.walls) and all(bundle_kind(w) for w in spec.walls) \
        and (len(spec.walls) > 1 or len(spec.seeding.pools) > 1)


class _Boundary:
    """The closed surfaces of a set of walls as ONE boundary: membership on the host and the Geometry that walks
    the pool inside (``"intra"``) or outside (``"extra"``) it. One surface family per boundary."""

    def __init__(self, walls, backend="jax"):
        kinds = {w.surface.kind for w in walls}
        if len(kinds) != 1:
            raise SpecError(f"walls {[w.name for w in walls]} mix surface kinds {sorted(kinds)}; one pool's boundary "
                            f"must be one kind")
        self.kind = kinds.pop()
        self.walls = walls
        #: which arithmetic a ``swept_polyline`` boundary's `PackedCurvedCylinders` runs its host-side
        #: membership on (`PackedCurvedCylinders.backend`); a mesh or sphere-union boundary is numpy already
        self.backend = backend
        self._geom = {}
        if self.kind == "mesh":
            from ..geometry.mesh import load_ply
            from ..fields.susceptibility_field import MeshBodies
            from .build import mesh_surface_file
            self.bodies = MeshBodies([load_ply(mesh_surface_file(w.surface), scale=file_unit_scale(w.surface.scale))
                                      for w in walls])
            self.V, self.F = self.bodies.V, self.bodies.F
        elif self.kind == "sphere_union":
            from .build import sphere_union_arrays
            parts = [sphere_union_arrays(w.surface) for w in walls]
            self.centers = np.concatenate([p[0] for p in parts]); self.radii = np.concatenate([p[1] for p in parts])
        else:
            from .build import polyline_arrays
            parts = [polyline_arrays(w.surface) for w in walls]
            self.centerlines = [c for p in parts for c in p[0]]; self.radii = np.concatenate([p[1] for p in parts])

    def segments(self):
        """The swept polylines as segments ``(A, B, r)``."""
        if self.kind != "swept_polyline":
            raise SpecError("segments is the swept-polyline decomposition")
        A = np.vstack([c[:-1] for c in self.centerlines]); B = np.vstack([c[1:] for c in self.centerlines])
        r = np.concatenate([np.full(len(c) - 1, rr) for c, rr in zip(self.centerlines, self.radii)])
        return A, B, r

    def sample_inside(self, n, rng):
        """``n`` points uniform by volume inside the swept polylines (by segment volume, then a disc, then the
        segment's length): the exact intra draw, no rejection. A point sits at least the family's representable
        nudge inside its wall (:func:`~dmipy_sim.geometry._boundary.representable_nudge`), so a float32
        classification at the strands' coordinates reads it as inside."""
        from ..geometry._boundary import representable_nudge
        A, B, r = self.segments()
        margin = representable_nudge(1e-4 * float(r.min()), float(np.abs(np.concatenate([A, B])).max() + r.max()))
        L = np.linalg.norm(B - A, axis=1); w = np.pi * r ** 2 * L
        k = rng.choice(len(w), size=int(n), p=w / w.sum())
        t = rng.uniform(0.0, 1.0, int(n))[:, None]
        C = A[k] + (B[k] - A[k]) * t
        T = (B[k] - A[k]) / np.maximum(L[k], 1e-30)[:, None]
        ref = np.tile([0.0, 0.0, 1.0], (int(n), 1)); ref[np.abs((T * ref).sum(1)) > 0.9] = [1.0, 0.0, 0.0]
        e1 = np.cross(T, ref); e1 /= np.linalg.norm(e1, axis=1, keepdims=True); e2 = np.cross(T, e1)
        rr = np.maximum(r[k] - margin, 0.0) * np.sqrt(rng.uniform(0.0, 1.0, int(n))); th = rng.uniform(0.0, 2 * np.pi, int(n))
        return C + rr[:, None] * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)

    def volume(self):
        """The volume of the swept polylines (segments summed; overlaps counted twice)."""
        if self.kind != "swept_polyline":
            raise SpecError("volume is the swept-polyline volume")
        return float(sum(np.pi * rr ** 2 * np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
                         for c, rr in zip(self.centerlines, self.radii)))

    def director(self, pts):
        """The radial director at ``pts`` from the geometry itself, or ``None`` when this surface family has none
        to give (a mesh, a sphere union: the field basis then takes the mask gradient, dmipy-sim#213)."""
        if self.kind != "swept_polyline":
            return None
        return self.geometry("extra", None, None, None, False, None).radial_directors(pts)

    def contains(self, pts):
        pts = np.asarray(pts, float)
        if self.kind == "mesh":
            return self.bodies.contains(pts)
        if self.kind == "sphere_union":
            from ..io.caterpillar import points_inside_union
            return points_inside_union(self.centers, self.radii, pts)
        return np.asarray(self.geometry("extra", None, None, None, False, None).inside_any(pts), bool)

    def geometry(self, pool, lo, hi, periodic, reflect, feature):
        key = (pool, reflect)
        if key not in self._geom:
            if self.kind == "mesh":
                from ..geometry.mesh import Mesh
                g = Mesh(self.V, self.F, periodic=periodic, voxel_min=lo, voxel_max=hi, feature_radius=feature, pool=pool,
                         box_reflect=reflect)
            elif self.kind == "sphere_union":
                from ..geometry.sphere_union import SphereUnion
                g = SphereUnion(self.centers, self.radii, pool=pool, feature_radius=feature,
                                box=((lo, hi) if reflect else None))
            else:
                from ..geometry.curved_cylinder import PackedCurvedCylinders
                g = PackedCurvedCylinders(self.centerlines, self.radii, interior=(pool == "intra"),
                                      box=((lo, hi) if reflect else None), backend=self.backend)
            self._geom[key] = g
        return self._geom[key]


def _strand_field(outer_b, inner_b, lo, hi, traj, cutoff_m, tol, seed, segments_max=4096, cutoff_max=50e-6):
    """The per-segment field basis of a strand substrate (its sheath between ``inner_b`` and ``outer_b``), the
    cutoff doubled until the channels at a sample of the walk's start positions move by less than ``tol``."""
    from ..fields.strand_field import StrandFieldBasis
    if len(outer_b.centerlines) != len(inner_b.centerlines):
        raise SpecError("the sheath's inner and outer walls list different numbers of strands")
    sf = StrandFieldBasis(outer_b.centerlines, inner_b.radii, outer_b.radii, cutoff_m=cutoff_m, domain=(lo, hi),
                          segments_max=segments_max)
    rng = np.random.default_rng(int(seed) + 7)
    sample = traj[rng.choice(traj.shape[0], size=min(traj.shape[0], 2000), replace=False), 0]
    extent = float(np.max(np.asarray(hi) - np.asarray(lo)))
    log = logging.getLogger("dmipy_sim")
    while True:
        err = sf.cutoff_error(sample)
        log.info("walk: strand field cutoff %.0f um -> %.0f um changes the channels by iso %.4f, aniso %.4f (tol %.3f)",
                 sf.cutoff_m * 1e6, 2 * sf.cutoff_m * 1e6, err["iso"], err["aniso"], tol)
        converged = max(err.values()) <= tol
        if converged or 2.0 * sf.cutoff_m > cutoff_max or 2.0 * sf.cutoff_m >= extent:   # the bound, or the whole domain
            break
        sf = sf.with_cutoff(2.0 * sf.cutoff_m)
    if not converged:
        log.warning("walk: the strand field's cutoff stopped at %.0f um (bound %.0f um) with the next doubling still "
                    "changing the channels by iso %.3f, aniso %.3f: the pack records it (converged: False)",
                    sf.cutoff_m * 1e6, cutoff_max * 1e6, err["iso"], err["aniso"])
    return sf.with_cutoff(sf.cutoff_m, certificate=dict(cutoff_error=err, tol=float(tol), n_sample=int(len(sample)),
                                                       cutoff_max_m=float(cutoff_max), converged=bool(converged)))


class _PoolTests:
    """A spec's pools as membership tests: the walls each pool is inside and outside, their boundaries built once,
    the domain box, the water fractions -- what seeding and walking share. Membership is the walls' surfaces alone,
    whatever their permeability."""

    def __init__(self, spec, backend="jax"):
        self.pools = {p.id: p for p in spec.pools}
        self.inside_w = {p: [w for w in spec.walls if w.inside_pool == p] for p in self.pools}
        self.outside_w = {p: [w for w in spec.walls if w.outside_pool == p] for p in self.pools}
        self._bounds = {}
        self.lo, self.hi = np.asarray(spec.domain.box_min, float), np.asarray(spec.domain.box_max, float)
        self.periodic = [b == "periodic" for b in spec.domain.boundary]
        self.reflect = "reflect" in spec.domain.boundary
        self.seeded = list(spec.seeding.pools)
        self.wf = {pid: self.pools[pid].water_fraction for pid in self.pools}
        #: ``"numpy"`` for a draw with no JAX, or asked for explicitly (`PackedCurvedCylinders.backend`);
        #: a mesh / sphere-union boundary ignores it, already being plain numpy
        self.backend = backend

    def boundary(self, walls):
        key = tuple(w.name for w in walls)
        if key not in self._bounds:
            self._bounds[key] = _Boundary(walls, backend=self.backend)
        return self._bounds[key]

    def member(self, pid):
        def pred(pts):
            m = np.ones(len(pts), bool)
            if self.inside_w[pid]:
                m &= self.boundary(self.inside_w[pid]).contains(pts)
            if self.outside_w[pid]:
                m &= ~self.boundary(self.outside_w[pid]).contains(pts)
            return m
        return pred

    def by_volume(self, pid):
        """Whether the pool is the inside of swept polylines only: seeds are then drawn by segment volume, exactly."""
        return bool(self.inside_w[pid]) and not self.outside_w[pid] and all(w.surface.kind == "swept_polyline" for w in self.inside_w[pid])

    def sampler(self, pid):
        """``(n, rng) -> (points, accepted)``: the pool's own draw -- inside its swept polylines by segment volume
        (exact, no rejection), else uniform in the box and rejected by membership."""
        pred = self.member(pid); lo, hi = self.lo, self.hi
        if self.by_volume(pid):
            b = self.boundary(self.inside_w[pid])          # strands may leave the box: a draw outside it is rejected
            return lambda n, rng: (lambda P: (P, np.all((P >= lo) & (P <= hi), axis=1)))(b.sample_inside(n, rng))
        return lambda n, rng: (lambda P: (P, pred(P)))(rng.uniform(lo, hi, (n, 3)))


class WalkContext:
    """What a walk of ``spec`` builds before its first step, kept by a producer that walks block after block of one
    spec (the DiSCo fill: 1399 blocks, nothing but the seeds changing): the pool membership tests and boundaries,
    each pool's walking geometry once it is built (its segment tables on the device, its kernels compiled), and
    the strand-field basis with its far grid (the grid on the device once). Keyed by what determines it -- the
    spec's dict and the far grid's sha256 -- so a producer keeps one across blocks and builds another only when
    the key changes; :func:`walk` and :func:`draw_seeds` refuse a context of another key. A spec walked as one
    geometry may have permeable walls; a permeable multi-surface bundle has no walk and is refused
    (:func:`_refuse_permeable_bundle`)."""

    def __init__(self, spec, *, field_far=None):
        from ..fields.strand_field import FarGrid
        _refuse_permeable_bundle(spec)
        self.spec = spec
        self.far = None if field_far is None else (field_far if isinstance(field_far, FarGrid) else FarGrid.load(field_far))
        self.key = self.key_of(spec, self.far)
        self.tests = _PoolTests(spec)
        self._basis = None
        self._geometry = None

    def geometry(self):
        """The single geometry a spec without a multi-surface bundle is walked as, built once
        (:func:`~dmipy_sim.spec.geometry_from_spec`): its device tables and compiled kernels serve every walk of the
        context. A bundle spec has no single geometry and is refused."""
        if _needs_bundle_walk(self.spec):
            raise SpecError("a multi-surface spec is walked pool by pool and has no single geometry")
        if self._geometry is None:
            self._geometry = geometry_from_spec(self.spec)
        return self._geometry

    def place(self, n_walkers, seed, first_walker=0):
        """Place the walkers ``first_walker .. first_walker + n_walkers - 1`` of ``seed`` on the context's geometry
        (:func:`~dmipy_sim.geometry.base.placement`), which keeps them for the walk of exactly that range: a producer
        calls this in a thread for its next walk while the device walks the current one. Returns the starts."""
        from ..engine.physics import seed_keys
        from ..geometry.base import placement
        return placement(self.geometry(), int(n_walkers), seed_keys(seed)[1], int(first_walker))[0]

    @staticmethod
    def key_of(spec, far):
        import hashlib, json
        h = hashlib.sha256(json.dumps(spec.to_dict(), sort_keys=True, default=str).encode()).hexdigest()
        return (h, None if far is None else far.meta.get("sha256"))

    def check(self, spec, far=None):
        """Raise unless this context was built for ``spec`` (and for ``far`` when one is named)."""
        if self.key[0] != self.key_of(spec, None)[0]:
            raise ValueError("the walk context was built for another spec")
        if far is not None and self.key[1] != self.key_of(spec, far)[1]:
            raise ValueError("the walk context carries another far grid")

    def field_basis(self, *, starts=None, cutoff_m=25e-6, tol=0.02, seed=0, cutoff_max=50e-6):
        """The strand-field basis of the spec's field source, built once and cached for every later call (it is the
        substrate's, not a block's -- the fill's whole point in keeping this context): with a far grid, directly at
        its cutoff (the particle-mesh split, no doubling); without one, the per-segment closed form of
        :func:`_strand_field`, whose cutoff is doubled against ``starts`` (the FIRST call's own walk start
        positions) until it stops changing by more than ``tol``. ``None`` when the source is not a pair of
        swept-polyline walls, OR when it is and there is no far grid and no ``starts`` yet -- a bare query before
        any walk is answered, not refused; only a caller that actually needs the basis and gives no ``starts``
        (:func:`_walk_bundle`, which always does) would have nothing to build it from, and there is nothing to
        refuse here that walking itself would not also need. Every call after the first ignores ``starts`` --
        the cached basis answers for every block."""
        if self._basis is not None:
            return self._basis
        if field_source_kind(self.spec) != "strands":
            return None
        from ..fields.strand_field import StrandFieldBasis
        g = self.tests; src0 = self.spec.field_source_pools[0].id
        ob, ib = g.boundary(g.inside_w[src0]), g.boundary(g.outside_w[src0])
        if len(ob.centerlines) != len(ib.centerlines):
            raise SpecError("the sheath's inner and outer walls list different numbers of strands")
        if self.far is not None:
            self._basis = StrandFieldBasis(ob.centerlines, ib.radii, ob.radii, cutoff_m=self.far.cutoff_m, domain=(g.lo, g.hi),
                                           certificate=dict(cutoff_m=float(self.far.cutoff_m), far_grid=self.far.meta,
                                                            note="the cutoff the far grid summed to; not doubled here")).with_far(self.far)
        elif starts is not None:
            self._basis = _strand_field(ob, ib, g.lo, g.hi, starts, cutoff_m, tol, seed, cutoff_max=cutoff_max)
        return self._basis


def _explicit_seeds(spec, pid, n, member=None):
    """``(positions, weights)`` for a pool whose spec seeds it from a CITED list of start positions.

    The list is read from ``spec.seeding.positions`` -- resolved and sha256-checked like any other file a spec
    cites -- and consumed by the rule the citation states. ``read: "cyclic"`` is MC/DC's
    ``DynamicsSimulation::initWalkerPosition``: walker ``i`` starts at line ``i mod n``, so a run of more
    walkers than the file has lines repeats it. Every position is checked to be inside the pool it seeds; one
    that is not is refused rather than walked from the wrong side.
    """
    from .build import resolve_surface_file, _sha256
    pos = spec.seeding.positions
    path = resolve_surface_file(pos["file"])
    if pos.get("sha256") and _sha256(path) != pos["sha256"]:
        raise SpecError(f"{path} does not match the sha256 seeding.positions cites")
    fmt = (pos.get("format") or "xyz").lower()
    if fmt != "xyz":
        raise SpecError(f"seeding.positions.format {fmt!r} is not a format this reads; 'xyz' is three numbers "
                        f"per line")
    A = np.loadtxt(path, dtype=np.float64) * file_unit_scale(pos.get("scale"))
    if A.ndim != 2 or A.shape[1] != 3:
        raise SpecError(f"{path}: {A.shape} is not (n, 3) start positions")
    read = (pos.get("read") or "cyclic").lower()
    if read != "cyclic":
        raise SpecError(f"seeding.positions.read {read!r} is not a rule this knows; 'cyclic' is i mod n")
    if member is not None:
        # chunked: a membership test is a device kernel compiled for its batch shape, and the file may hold
        # more rows than one batch
        inside = np.concatenate([np.asarray(member(A[i:i + 512]), bool).ravel()
                                 for i in range(0, len(A), 512)])
        if not inside.all():
            bad = np.flatnonzero(~inside)
            raise SpecError(
                f"{path}: {bad.size} of {len(A)} cited start positions are not inside pool {pid} -- lines "
                f"{(bad[:8] + 1).tolist()}{' ...' if bad.size > 8 else ''}, e.g. "
                f"{np.round(A[bad[0]] * 1e6, 4).tolist()} um. A walker started on the wrong side of a wall "
                f"walks a different substrate, so the list is refused rather than used")
    r0 = A[np.arange(int(n)) % len(A)]
    return r0, np.ones(len(r0))


def draw_seeds(spec, seeding, seed, *, context=None, backend="jax"):
    """The stratified seeds of ``spec`` drawn on the CPU: every seeded pool's start positions and weights on
    ``seeding``'s grid, as a :class:`~dmipy_sim.spec.seeding.DrawnSeeds` that :func:`walk` takes in place
    of the :class:`~dmipy_sim.spec.seeding.StratifiedByVoxel` they were drawn from, with the same result to the
    bit. The draw includes int32 start-voxel labels and a digest over positions and labels. Packed myelinated
    cells draw independently in each voxel and use exact periodic cross-sectional volume fractions.
    ``context`` is a :class:`WalkContext` of the spec whose pool tests the draw uses. A pool the seeding
    wants nowhere is drawn empty, and the walk leaves it out (a round of a pass may hold none of a sparse pool);
    a pool wanted somewhere that no draw lands in is refused. What a producer draws for its next block while the device walks this one (dmipy-sim#258): the draw of
    a DiSCo block is 20 s of CPU the walk otherwise waits for. Pool ``pid`` is drawn from ``seed + 13 pid``.
    ``backend="numpy"`` draws a strand substrate's extra pool (the one membership test this draw runs,
    :class:`~dmipy_sim.geometry.curved_cylinder.PackedCurvedCylinders`'s `inside_any`) off its numpy classifier
    rather than JAX's -- for a node without it, or asked for explicitly; the seeds are identical either way
    (:meth:`~dmipy_sim.geometry.curved_cylinder.PackedCurvedCylinders.classify_positions_exact_np` agrees with
    the JAX one element for element). No effect on a mesh or sphere-union substrate, already plain numpy here.
    Given a ``context``, its pool tests were already built at the context's own backend and ``backend`` must
    agree (a context built once and drawn from repeatedly carries one backend, like it carries one spec)."""
    from .seeding import DrawnSeeds, StratifiedByVoxel, fill_per_voxel, fill_swept_by_voxel
    from ..run import Run
    if not isinstance(seeding, StratifiedByVoxel):
        raise TypeError(f"draw_seeds draws a StratifiedByVoxel, got {type(seeding).__name__}")
    log = logging.getLogger("dmipy_sim")
    if context is not None:
        context.check(spec)
        if backend != context.tests.backend:
            raise ValueError(f"draw_seeds(backend={backend!r}) does not match the context's "
                             f"backend={context.tests.backend!r}")
    if not _needs_bundle_walk(spec):
        from ..geometry.myelin import PackedMyelinatedCylinders
        from .packed_seeding import draw_packed_seeds
        geom = context.geometry() if context is not None else geometry_from_spec(spec)
        if not isinstance(geom, PackedMyelinatedCylinders):
            raise SpecError("stratified seeding requires PackedMyelinatedCylinders or a multi-surface spec")
        return draw_packed_seeds(spec, geom, seeding, seed)
    g = context.tests if context is not None else _PoolTests(spec, backend=backend)
    grid = seeding.grid
    positions, weights, labels = {}, {}, {}
    with Run("draw_seeds", params=dict(seed=int(seed), n_voxels=int(grid.n_voxels))) as run:
        for pid in g.seeded:
            name = g.pools[pid].name; s = int(seed) + 13 * pid
            want = seeding.count_for(name)
            log.info("walk: seeding pool %s per voxel (%d wanted)", name, int(want.sum()))
            run.phase(f"seeding {name}", wanted=int(want.sum()))
            if g.by_volume(pid):                           # inside swept polylines: drawn per voxel from the segments
                A_, B_, r_ = g.boundary(g.inside_w[pid]).segments()   # that meet it, the census their clipped volume
                P, v, f, n_drawn = fill_swept_by_voxel(A_, B_, r_, grid, want, seed=s, census_draws=int(seeding.census_draws))
            else:                                          # drawn in each wanted voxel, kept by membership
                P, v, f, trials, n_drawn = fill_per_voxel(g.member(pid), grid, want, trials_max=int(seeding.trials_per_voxel_max),
                                                          census_draws=int(seeding.census_draws), seed=s)
            inb = np.all((P >= g.lo) & (P <= g.hi), axis=1)  # strands may leave the box; the grid may reach beyond it
            P, v = P[inb], v[inb]
            if len(P) == 0 and int(want.sum()) > 0:
                raise SpecError(f"pool {name!r}: no seed landed in it")
            log.info("walk: %d seeds in %d voxels from %d draws", len(P), int(np.bincount(v, minlength=grid.n_voxels).astype(bool).sum()), n_drawn)
            n_have = np.bincount(v, minlength=grid.n_voxels)
            positions[name] = P
            labels[name] = v.astype(np.int32)
            weights[name] = f[v] * g.wf[pid] / np.maximum(n_have[v], 1)  # f_pool,v x water fraction / n_pool,v: volume-correct per voxel
    return DrawnSeeds(positions=positions, weights=weights, grid=grid, seed=int(seed), drawn_from=seeding,
                      voxel_by_pool=labels)


def _frozen_channels(field, p0):
    """The field basis's channels ``(n, n_ch)`` at the frozen walkers' seats ``p0``."""
    p0 = jnp.asarray(np.asarray(p0, np.float32))
    if hasattr(field, "within_device"):
        seg, keep, _ = field.within_device()(p0)
        return np.asarray(field.channels_at_device()(p0, seg, keep)) - field.mean[None, :]
    return np.asarray(field.channels_at_device()(p0))


def _raw_allocation(counts, n_raw):
    """The raw subset ``n_raw`` split over the pools in proportion to their walker counts ``{pool id: n}`` (largest
    remainder, ties to the lower id): ``{pool id: raw walkers}``, summing to ``min(n_raw, sum(counts))``, none above
    its pool's count."""
    total = sum(counts.values())
    n_raw = min(max(int(n_raw), 0), total)
    exact = {pid: n_raw * n / total for pid, n in counts.items()} if total else {}
    got = {pid: int(np.floor(x)) for pid, x in exact.items()}
    for pid in sorted(exact, key=lambda i: (-(exact[i] - got[i]), i))[:n_raw - sum(got.values())]:
        got[pid] += 1
    return got


def _join_pool_walks(parts, weights_of, seed, spec, field, works, envelope, raw_counts=None, voxel_of=None, *, fixed_step):
    """The pools' coefficient walks of a bundle as one :class:`~dmipy_sim.coefficient_walk.CoefficientWalk`:
    ``parts`` is ``(pool id, walk or seats)`` per pool, a frozen pool (``D = 0``) its seats ``(n, 3)``, held there
    over every window (its displacement and bands zero, no contact, the field at its seat: the ``k = 0`` mode alone,
    ``sqrt(T) b(seat)``); the compartment is the pool id per walker (static: a bundle's walls are impermeable).

    The walker order is a uniform shuffle with the raw walkers first, so any prefix is a fair subsample and the first
    ``n_raw`` walkers are the walk's raw subset, as on a single-pool walk. ``raw_counts`` is ``{pool id: raw walkers}``
    (:func:`_raw_allocation`): a pool's raw walkers are its first ``raw_counts[pid]`` walkers, its walk's own raw
    subset, or for a frozen pool its seats held at every block end (the seat as position, contact 0, the field read
    at the seat); the raw compartment is the pool id. A pool walk that lacks a raw array it was asked for is refused.
    The coefficients and quadratic variations are joined in the pools' accumulation dtype (``block["precision"]``,
    one for every pool, else refused); ``block["projection_precision"]`` is the pools' common value when every pool states one and they
    agree, ``"mixed"`` when every pool states one and they differ, ``None`` when any pool states none; the raw arrays are the walk's float32."""
    import dataclasses
    from ..coefficient_walk import merge_work
    from ..engine.field_roundoff import (FIELD_ROUNDOFF_VERSION, field_roundoff_model, field_roundoff_v2)
    walks = [w for _, w in parts if not isinstance(w, np.ndarray)]
    w0 = walks[0]
    acc = {np.asarray(w.position_coeffs).dtype for w in walks}
    if len(acc) != 1:
        raise SpecError(f"the pools of a bundle are accumulated in one dtype; their walks hold {sorted(a.name for a in acc)}")
    acc = acc.pop()
    for w in walks[1:]:
        if (w.K, w.m, w.n_windows, w.n_blocks) != (w0.K, w0.m, w0.n_windows, w0.n_blocks) or abs(w.h - w0.h) > 1e-12 * w0.h:
            raise SpecError("the pools of a bundle are walked on one band and block; two walks disagree")
    n_win, Kc = int(w0.n_windows), int(w0.position_coeffs.shape[2])
    T_w = float(w0.T_window)
    surface = all(w.boundary_bands is not None for w in walks)
    sampled = field is not None and all(w.field_coeffs is not None for w in walks)
    w_read = w0
    if sampled:
        K_f, n_ch = int(w0.K_c3), int(w0.field_coeffs.shape[3])
        for w in walks[1:]:
            if int(w.K_c3) != K_f:
                raise SpecError("the pools of a bundle read the field at one band; two walks disagree")
        # every pool reads at its own interval (its pilot's, snapped to a whole number of ITS steps per block): the pack
        # records the coarsest read, and its certificate charges the term at it on every pool's read series
        w_read = max(walks, key=lambda w: float(w.field_read_interval))
    fr_model = None
    read_count = None
    versions = {w.block.get("field_roundoff_version") for w in walks if w.block.get("field_roundoff_version") is not None}
    if sampled and versions == {FIELD_ROUNDOFF_VERSION}:
        # the version 2 pack-level record of the bundle, at the coarsest pool's read: the certificate charges every
        # pool's read series at it
        _n_bw = int(w0.n_blocks) // int(n_win)
        read_count = _n_bw * int(w_read.reads_per_block)
        fr_model = field_roundoff_model(field, T_win=T_w, n_blocks=_n_bw, K_c3=int(w0.K_c3), m=int(w0.m),
                                        sub_steps=int(w0.sub_steps), n_read=int(w_read.block["field_read"]["n_read"]),
                                        read_count=read_count, n_windows=int(n_win), acc_dtype=acc, fixed_step=fixed_step,
                                        backend="jax")
    pc, be, bb, ids, wts, fc, qf, qd, qp, qb = [], [], [], [], [], [], [], [], [], []
    raw_counts = {pid: int((raw_counts or {}).get(pid, 0)) for pid, _ in parts}
    n_raw = sum(raw_counts.values())
    nb1 = int(w0.n_blocks) + 1                                         # the block ends of a raw walker
    rp, rb, rc, rf = [], [], [], []
    field_bounds = []
    if n_raw and sampled:
        t_read = np.asarray(w_read.field_read_instants, np.float64)
    offset, raw_global = 0, []
    for pid, w in parts:
        n_r = raw_counts[pid]
        name = spec.pool(pid).name
        if isinstance(w, np.ndarray):                                  # a frozen shell: held at its seat
            n = len(w)
            c = np.zeros((n, n_win, Kc, 3), acc); c[:, :, 0, :] = w[:, None, :]
            pc.append(c); qp.append(np.zeros((n, n_win, 3), acc))
            if surface:
                be.append(np.zeros((n, n_win), acc)); bb.append(np.zeros((n, n_win, w0.boundary_bands.shape[2]), acc))
                qb.append(np.zeros((n, n_win), acc))
            if sampled:
                modes = np.zeros((n, n_win, K_f, n_ch), acc)
                values = _frozen_channels(field, w)
                modes[:, :, 0, :] = (np.sqrt(T_w) * values)[:, None, :]
                # A frozen walker integrates a single constant field value over the window.
                qv_constant = np.square(np.asarray(T_w * values, dtype=acc))
                if fr_model is not None:
                    bound = field_roundoff_v2(qv_constant, 1, field.channel_names, fr_model, counted_wall_band=False)
                else:
                    from ..engine.field_roundoff import accumulation_roundoff
                    bound = accumulation_roundoff(qv_constant, 1, field.channel_names)
                field_bounds.append(np.broadcast_to(bound[:, None, :], (n, n_win, 2)))
                fc.append(modes); qf.append(np.zeros((n, n_win, n_ch), acc))
                qd.append(np.zeros((n, n_win, n_ch), acc))                  # a frozen walker reads one value
            if n_r:
                rp.append(np.broadcast_to(w[:n_r, None, :], (n_r, nb1, 3)).astype(np.float32))
                if surface:
                    rb.append(np.zeros((n_r, nb1), np.float32))
                if sampled:
                    rf.append(np.broadcast_to(_frozen_channels(field, w[:n_r])[:, None, :], (n_r, len(t_read), n_ch)).astype(np.float32))
        else:
            n = w.n_walkers
            if n_r:
                missing = [k for k, need in (("raw_positions", True), ("raw_boundary", surface), ("raw_field", sampled))
                           if need and getattr(w, k) is None]
                if missing or np.asarray(w.raw_positions).shape[0] != n_r:
                    raise SpecError(f"pool {name!r}: its walk was asked for {n_r} raw walkers and holds "
                                    f"{missing or 'raw_positions of ' + str(np.asarray(w.raw_positions).shape[0])}; a bundle's raw "
                                    f"subset is the pools' own")
                rp.append(np.asarray(w.raw_positions, np.float32))
                if surface:
                    rb.append(np.asarray(w.raw_boundary, np.float32))
                if sampled:
                    own = np.asarray(w.field_read_instants, np.float64)
                    if own.shape != t_read.shape or not np.allclose(own, t_read, rtol=1e-9, atol=0.0):
                        gap = f"{np.abs(own - t_read).max():.3g} s apart at most" if own.shape == t_read.shape else f"{len(own)} reads against {len(t_read)}"
                        raise SpecError(f"pool {name!r} reads the field at instants other than the bundle's ({gap}); the pools' raw "
                                        f"field reads cannot be joined on one series")
                    rf.append(np.asarray(w.raw_field, np.float32))
            pc.append(np.asarray(w.position_coeffs, acc)); qp.append(np.asarray(w.qv_positions, acc))
            if surface:
                be.append(np.asarray(w.boundary_endpoint)); bb.append(np.asarray(w.boundary_bands)); qb.append(np.asarray(w.qv_boundary))
            if sampled:
                fc.append(np.asarray(w.field_coeffs, acc)); qf.append(np.asarray(w.qv_field, acc))
                qd.append(np.asarray(w.qv_field_increments, acc))
                if w.field_roundoff is not None:
                    if fr_model is not None:
                        # the pool's own walkers, charged at the bundle's coarsest read (read_count) on their own series
                        field_bounds.append(field_roundoff_v2(np.asarray(w.qv_field), read_count, field.channel_names,
                                                              fr_model, counted_wall_band=False))
                    else:
                        field_bounds.append(np.broadcast_to(w.field_roundoff, (n, n_win, 2)))
        ids.append(np.full(n, pid, np.int8))
        wts.append(np.asarray(weights_of[pid], float))
        rc.append(np.full((n_r, nb1), pid, np.int8))
        raw_global.append(offset + np.arange(n_r))
        offset += n
    n_tot = offset
    perm = np.random.default_rng(int(seed) + 991).permutation(n_tot)           # any prefix is a fair subsample
    raw_global = np.concatenate(raw_global)
    is_raw = np.zeros(n_tot, bool); is_raw[raw_global] = True
    order = np.concatenate([perm[is_raw[perm]], perm[~is_raw[perm]]])          # the raw walkers lead, each group shuffled
    cat = lambda xs: np.concatenate(xs, axis=0)[order]
    slot = np.full(n_tot, -1, np.int64); slot[raw_global] = np.arange(n_raw)    # a raw walker's row in the pools' concatenated raw arrays
    cat_raw = lambda xs: np.concatenate(xs, axis=0)[slot[order[:n_raw]]] if n_raw else None
    wts = cat(wts)
    by_name = {p.name: p for p in spec.pools}
    D_ref = by_name["intra"].D if ("intra" in by_name and by_name["intra"].D) else float(w0.diffusivity)
    block = dict(w0.block)
    from ..engine.adaptive import joined_projection_precision
    block["projection_precision"] = joined_projection_precision(w.block.get("projection_precision") for w in walks)
    # A joined walk is not the first pool's calibration. Preserve each pool's
    # provenance separately, including its own read and band measurements.
    block.pop("calibration_scope", None)
    calibration_pools = {
        spec.pool(pid).name: dict(calibration_scope=w.block["calibration_scope"],
                                  field_read=w.block["field_read"], field_band=w.block["field_band"])
        for pid, w in parts if not isinstance(w, np.ndarray) and "calibration_scope" in w.block}
    if calibration_pools:
        block["calibration_pools"] = calibration_pools
    if sampled:
        if any(w.block.get("field_roundoff_version") is not None for w in walks):
            if len(versions) != 1:
                raise SpecError("the pools of a bundle carry different field roundoff versions; two walks disagree")
            block["field_roundoff_version"] = versions.pop()
        # the coarsest pool's read; every pool's own record under ``pools``, and the largest trapezoid constant per
        # channel any pool's pilot charged
        reads = [w.block["field_read"] for w in walks]
        name_of_pool = {p.id: p.name for p in spec.pools}
        pools = {}
        for pid, w in parts:
            if not isinstance(w, np.ndarray):
                r = w.block["field_read"]
                own = (r.get("pools") or {}).get(name_of_pool[pid], {})
                pools[name_of_pool[pid]] = dict(own, dt_f=float(w.field_read_interval), n_read=int(r["n_read"]), rule=r["rule"],
                                                constants=r.get("constants"))
        block["field_read"] = dict(w_read.block["field_read"], pools=pools)
        consts = [r.get("constants") for r in reads if r.get("constants") is not None]
        if consts:
            block["field_read"]["constants"] = [float(x) for x in np.max(np.asarray(consts, np.float64), axis=0)]
    for key in ("k0_residual_m", "k0_residual_relative"):
        vals = [w.block.get(key) for w in walks if w.block.get(key) is not None]      # an engine that measures none states None
        block[key] = float(max(vals)) if vals else None
    name_of = {p.id: p.name for p in spec.pools}
    block["quadratic_variation"] = {name_of[pid]: w.block.get("quadratic_variation") for pid, w in parts
                                    if not isinstance(w, np.ndarray)}
    stepping = {name_of[pid]: w.stepping for pid, w in parts if not isinstance(w, np.ndarray) and w.stepping is not None} or None
    return dataclasses.replace(
        w0, position_coeffs=cat(pc), boundary_endpoint=(cat(be) if surface else None),
        boundary_bands=(cat(bb) if surface else None), compartment=cat(ids), comp_events=None, bound_start=None, bound_events=None,
        field_basis=(field if sampled else None), field_coeffs=(cat(fc) if sampled else None), qv_field=(cat(qf) if sampled else None),
        qv_field_increments=(cat(qd) if sampled else None),
        field_roundoff=(cat(field_bounds) if len(field_bounds) == len(parts) else None),
        field_roundoff_model=(fr_model if sampled else None),
        field_read_interval=(w_read.field_read_interval if sampled else w0.field_read_interval),
        raw_positions=cat_raw(rp), raw_boundary=(cat_raw(rb) if surface else None), raw_compartment=cat_raw(rc), raw_bound=None,
        raw_field=(cat_raw(rf) if sampled else None), qv_positions=cat(qp),
        qv_boundary=(cat(qb) if surface else None), seed=int(seed), diffusivity=D_ref, geometry=None, spec=spec,
        weights=(None if np.allclose(wts, 1.0) else wts), block=block, work=merge_work(works), envelope=envelope,
        start_voxel=None if voxel_of is None else cat([voxel_of[pid] for pid, _ in parts]),
        stepping=(dict(rule="adaptive", pools=stepping) if stepping else None),
        illegal_crossings=int(sum(w.illegal_crossings for w in walks)))


class _PoolCheckpoint:
    """One walked pool of a bundle walk kept on disk the moment it is walked: ``<dir>/pool-<name>.safetensors`` (the
    pool's :class:`~dmipy_sim.coefficient_walk.CoefficientWalk`, after its pool-change exclusion) and
    ``pool-<name>.json`` (its weights, its exclusion record and the key it was walked under: the sha256 of the spec
    without its provenance or local paths (the raster cache's identity), the pool's seed, walker count, duration and
    exclusion bound, and the largest field, susceptibility and relaxivity of the walk's envelope: the walkers do not
    depend on these, but the field's read rule and band do). A later run of the same walk reads the pool back instead
    of walking it; a file whose key differs, or whose pool was accumulated in another dtype than the walk asks for, is
    refused by name, never reused."""

    def __init__(self, directory, name, spec, seed, n, T_max, drop_bound, envelope, positions_sha256=None):
        import hashlib, json, os
        self.dir, self.name = str(directory), str(name)
        self.path = os.path.join(self.dir, f"pool-{self.name}.safetensors")
        self.side = os.path.join(self.dir, f"pool-{self.name}.json")
        from ..fields.raster_cache import _spec_identity              # the spec without its provenance or local paths
        spec_sha = hashlib.sha256(json.dumps(_spec_identity(spec), sort_keys=True, default=str).encode()).hexdigest()
        self.key = dict(spec_sha256=spec_sha, seed=int(seed), n_walkers=int(n), T_max=float(T_max),
                        drop_pool_changes=(None if drop_bound is None else float(drop_bound)),
                        limits=[max(envelope.B0_list, default=None), envelope.chi_max, envelope.rho2_max])
        if positions_sha256 is not None:
            self.key["positions_sha256"] = positions_sha256

    def load(self):
        """``(walk, weights, exclusion record)`` of the kept pool, ``None`` when none is kept."""
        import json, os
        from ..coefficient_walk import CoefficientWalk
        if not (os.path.exists(self.path) and os.path.exists(self.side)):
            return None
        side = json.load(open(self.side))
        if side.get("key") != self.key:
            raise SpecError(f"pool {self.name!r}: the checkpoint {self.path} was walked under {side.get('key')}, not this "
                            f"walk's {self.key}; move it aside to walk the pool again")
        return CoefficientWalk.load(self.path), np.asarray(side["weights"], np.float64), side.get("dropped")

    def save(self, walk, weights, dropped):
        import json, os
        os.makedirs(self.dir, exist_ok=True)
        walk.save(self.path + ".part")
        os.replace(self.path + ".part", self.path)
        with open(self.side + ".part", "w") as fh:
            json.dump(dict(key=self.key, weights=np.asarray(weights, np.float64).tolist(), dropped=dropped), fh, default=float)
        os.replace(self.side + ".part", self.side)


def _walk_bundle(spec, n_walkers, T_max, block_h, seed, n_probe, field_res, *, field_budget=None, envelope=None,
                 field_cutoff_m=25e-6, field_cutoff_tol=0.02, seeding=None, field_cutoff_max_m=50e-6, adaptive_steps=False,
                 field_read_interval=None, K_c3=None, field_far=None, field_gather_every=4, context=None, spool=False, walk_kw=None,
                 field_calibration=None, calibration_floor=None, query_scope=None, field_target_floor=None,
                 field_cache=None, drop_pool_changes=None, pool_checkpoint=None):
    """Walk a multi-surface spec pool by pool: every seeded pool is defined by the walls it is inside and the walls it
    is outside; a pool with D > 0 walks the interior of its inside-walls (intra, glia) or the exterior of its
    outside-walls (extra); a shell pool at D = 0 (myelin) is frozen where it was seeded; the field basis is
    rasterised from the same membership tests (or the strands' closed form), and READ by every pool's walk at one
    band and interval (the first walked pool's pilot sets them for the rest)."""
    import dataclasses
    from ..engine.core import _walk_geometry
    walk_kw = dict(walk_kw or {})
    log = logging.getLogger("dmipy_sim")
    current().phase("context", reused=(context is not None))
    ctx = context if context is not None else WalkContext(spec, field_far=field_far)
    g = ctx.tests
    pools, inside_w, outside_w, boundary, member, sampler = g.pools, g.inside_w, g.outside_w, g.boundary, g.member, g.sampler
    lo, hi, periodic, reflect, seeded, wf = g.lo, g.hi, g.periodic, g.reflect, g.seeded, g.wf
    voxel_of = None
    seeding_record = None
    if seeding is None and spec.seeding.rule == "explicit":
        def seeds(pid, s):                                 # the cited list, read for this pool: n_walkers of it
            return _explicit_seeds(spec, pid, int(n_walkers), member(pid))
    elif seeding is None:
        probe = np.random.default_rng(int(seed) + 99).uniform(lo, hi, (int(n_probe), 3))
        frac = {pid: float(member(pid)(probe).mean()) for pid in seeded}
        if spec.seeding.weights == "thin":                 # seed by volume x water fraction, every walker weight 1
            mass = {pid: frac[pid] * wf[pid] for pid in seeded}
        else:                                              # seed by volume, carry the water fraction as a weight
            mass = {pid: frac[pid] for pid in seeded}
        tot = sum(mass.values())
        if tot <= 0:
            raise SpecError("no probe point landed in any seeded pool; the domain box does not cover the substrate")
        counts = {pid: max(1, int(round(n_walkers * mass[pid] / tot))) for pid in seeded}

        def seeds(pid, s):
            out, need, draw = [], counts[pid], sampler(pid)
            rng = np.random.default_rng(s)
            while need > 0:
                pts, ok = draw(max(4 * need, 1024), rng)
                keep = pts[ok][:need]
                out.append(keep); need -= len(keep)
            return np.concatenate(out), np.full(len(np.concatenate(out)), 1.0 if spec.seeding.weights == "thin" else wf[pid])
    else:
        from .seeding import DrawnSeeds
        drawn = seeding if isinstance(seeding, DrawnSeeds) else draw_seeds(spec, seeding, seed, context=ctx)
        seeding_record = drawn.metadata()
        if drawn.voxel_by_pool is not None:
            voxel_of = {pid: drawn.voxel_by_pool[pools[pid].name] for pid in seeded}

        def seeds(pid, s):
            return drawn.positions[pools[pid].name], drawn.weights[pools[pid].name]
    feature = float(spec.validity.smallest_feature)
    parts, walked = [], None                               # (pid, walk or seats)
    weights_of = {}; seeds_of = {}
    for pid in seeded:
        seeds_of[pid], weights_of[pid] = seeds(pid, seed + 13 * pid)
        if len(seeds_of[pid]) == 0:
            if seeding is None:
                raise SpecError(f"pool {pools[pid].name!r}: no seed landed in it")
            log.info("walk: pool %s has no seed in this walk; not walked", pools[pid].name)
    seeded = tuple(pid for pid in seeded if len(seeds_of[pid]))  # a seeding may hold none of a pool: a round of a pass
    if not seeded:
        raise SpecError("the seeding holds no seed of any pool; nothing to walk")
    # the field basis is built before the walk and read by it: a strand field certified on the start positions (read
    # by the adaptive producer), a gridded one rasterised from the membership tests (read once per field read interval)
    current().phase("field basis")
    kind = field_source_kind(spec)                         # None when no pool is magnetic
    sf = fg = None
    if kind == "strands":
        starts = np.concatenate([np.asarray(seeds_of[pid], np.float32) for pid in seeded])
        # the basis is the substrate's, not this block's -- ctx.field_basis caches it (built from THIS block's
        # starts the first time, with or without a far grid; ignored on every call after)
        sf = ctx.field_basis(starts=starts[:, None, :], cutoff_m=field_cutoff_m, tol=field_cutoff_tol, seed=seed,
                             cutoff_max=field_cutoff_max_m)
    elif kind == "grid":
        if adaptive_steps:
            raise SpecError("adaptive_steps reads a strand field in the walk; this spec's field source is gridded, which "
                            "the fixed-step walk reads once per field read interval (adaptive_steps=False)")
        fg = field_grid_of_spec(spec, field_res=field_res, field_budget=field_budget, context=ctx, cache_dir=field_cache)
    works = []
    dropped = {}                                            # pool name -> its exclusion record (drop_pool_changes)
    if drop_pool_changes is not None:
        if not 0.0 <= float(drop_pool_changes) < 1.0:
            raise SpecError(f"drop_pool_changes is the largest fraction of a pool's walkers the walk may exclude, in [0, 1); "
                            f"got {drop_pool_changes!r}")
        if adaptive_steps:
            raise SpecError("drop_pool_changes is a request of the fixed-step walk's backend; the adaptive walk refuses a "
                            "walker that changes pool")
    raw_counts = _raw_allocation({pid: len(seeds_of[pid]) for pid in seeded}, walk_kw.get("raw_subset", 0))
    field_kw = dict(K_c3=K_c3, field_read_interval=field_read_interval)
    fixed_kw = dict(field_kw, field_target_floor=field_target_floor)       # the fixed-step walk's pilot also takes the band's budget
    for pid in seeded:
        pool = pools[pid]
        shell = bool(inside_w[pid]) and bool(outside_w[pid])
        r0 = seeds_of[pid]
        n = len(r0)
        walk_kw = dict(walk_kw, raw_subset=raw_counts[pid])               # this pool's share of the bundle's raw subset
        if pool.D in (None, 0.0):
            if not shell:
                raise SpecError(f"pool {pool.name!r} needs D to be walked")
            parts.append((pid, r0.astype(np.float32)))             # frozen shell
            continue
        if shell:
            raise SpecError(f"pool {pool.name!r} diffuses between two surfaces; a diffusing shell pool is not "
                            f"implemented (set D = 0 for a stuck pool)")
        ck = None if pool_checkpoint is None else _PoolCheckpoint(
            pool_checkpoint, pool.name, spec, seed + 13 * pid, n, T_max, drop_pool_changes, envelope,
            None if seeding_record is None else seeding_record["positions_sha256"])
        held = None if ck is None else ck.load()
        if held is not None:                                       # this pool was walked by an earlier run of the same walk
            w, weights_of[pid], kept_drop = held
            if voxel_of is not None:
                voxel_of[pid] = w.start_voxel
            if w.block.get("precision") != walk_kw["accumulation_dtype"]:
                raise SpecError(f"pool {pool.name!r}: the checkpoint {ck.path} was accumulated in "
                                f"{w.block.get('precision')!r}, not this walk's accumulation_dtype="
                                f"{walk_kw['accumulation_dtype']!r}; move it aside to walk the pool again")
            if drop_pool_changes is not None:
                dropped[pool.name] = kept_drop
            current().phase(f"walk {pool.name}", n_walkers=int(n), resumed=ck.path)
            if w.field_coeffs is not None and field_kw.get("K_c3") is None:
                field_kw = dict(field_kw, K_c3=int(w.K_c3))
                fixed_kw = dict(field_kw, field_target_floor=None)
            walked = w
            works.append(w.work)
            parts.append((pid, w))
            continue
        geo = (boundary(inside_w[pid]).geometry("intra", lo, hi, periodic, reflect, feature) if inside_w[pid]
               else boundary(outside_w[pid]).geometry("extra", lo, hi, periodic, reflect, feature))
        log.info("walk: walking pool %s, %d walkers%s", pool.name, n, " (adaptive steps)" if adaptive_steps else "")
        current().phase(f"walk {pool.name}", n_walkers=int(n), adaptive_steps=bool(adaptive_steps))
        if adaptive_steps:
            if not hasattr(geo, "wall_scales"):
                raise SpecError(f"pool {pool.name!r}: its {type(geo).__name__} offers no wall_scales; adaptive stepping "
                                f"is for the curved tubes")
            from ..engine.adaptive import simulate_trajectories_adaptive
            w = simulate_trajectories_adaptive(n, float(pool.D), geo, T_max, block_h, seed=seed + 13 * pid, r0=r0, spec=spec,
                                               field_basis=sf, field_reuse_intervals=int(field_gather_every),
                                               spool=(pool.name if spool else None),
                                               start_voxel=None if voxel_of is None else voxel_of[pid],
                                               **({} if sf is None else dict(field_kw,
                                                    field_calibration=(None if field_calibration is None else field_calibration[pool.name]),
                                                    calibration_floor=calibration_floor, query_scope=query_scope)),
                                               **{k: v for k, v in walk_kw.items() if k != "bounce_budget"})
        else:
            w = _walk_geometry(n, float(pool.D), geo, T_max=T_max, block_h=block_h, seed=seed + 13 * pid, r0=r0,
                                      field_basis=fg, **({} if fg is None else fixed_kw), **walk_kw,
                                      start_voxel=None if voxel_of is None else voxel_of[pid],
                                      **({} if drop_pool_changes is None else dict(drop_pool_changes=True)))
        if voxel_of is not None:
            w = dataclasses.replace(w, start_voxel=voxel_of[pid])
        if drop_pool_changes is not None:
            w, weights_of[pid], dropped[pool.name] = _drop_pool_changes(w, weights_of[pid], raw_counts[pid], pool.name,
                                                                        float(drop_pool_changes))
            if voxel_of is not None:
                voxel_of[pid] = w.start_voxel
        if ck is not None:
            ck.save(w, weights_of[pid], dropped.get(pool.name))
        if w.field_coeffs is not None and field_kw.get("K_c3") is None:
            # the first walked pool's pilot sets the band for the pools after it (one channel, one band); every pool's
            # own pilot sets its read
            field_kw = dict(field_kw, K_c3=int(w.K_c3))
            fixed_kw = dict(field_kw, field_target_floor=None)
        walked = w
        works.append(w.work)
        parts.append((pid, w))
    if walked is None:
        raise SpecError("no seeded pool diffuses; nothing to walk")
    current().phase("finalize")
    walk = _join_pool_walks(parts, weights_of, seed, spec, sf if sf is not None else fg, works, envelope, raw_counts,
                           voxel_of, fixed_step=not adaptive_steps)
    if seeding_record is not None:
        walk = dataclasses.replace(walk, work=dict(walk.work or {}, seeding=seeding_record))
    if drop_pool_changes is not None:
        n_drop = sum(r["n_dropped"] for r in dropped.values()); n_all = sum(r["n_walked"] for r in dropped.values())
        record = dict(rule=DROP_POOL_CHANGE_RULE, max_fraction=float(drop_pool_changes), n_dropped_pool_change=int(n_drop),
                      fraction=(n_drop / n_all if n_all else 0.0), pools=dropped)
        walk = dataclasses.replace(walk, work=dict(walk.work or {}, dropped_pool_change=record))
        log.info("walk: %d of %d diffusing walkers changed pool and are excluded (%s)", n_drop, n_all, dropped)
    walk = dataclasses.replace(walk, work=dict(walk.work or {}, pool_rule=(
        DROP_POOL_CHANGE_RULE if drop_pool_changes is not None else IMPERMEABLE_POOL_RULE)))
    object.__setattr__(walk, "run", current())
    return walk


def _drop_pool_changes(w, weights, n_raw, name, max_fraction):
    """``(walk, weights, record)``: the pool walk ``w`` without its walkers whose label changed
    (``w.pool_changed``), the pool's walker weights for the rest renormalised to the pool's total (the pool keeps
    its share of the water), and the exclusion's record. Refused when the excluded fraction exceeds
    ``max_fraction`` or an excluded walker is one of the pool's ``n_raw`` raw walkers (the raw subset is the walk's
    oracle and is kept whole)."""
    if w.pool_changed is None:
        raise SpecError(f"pool {name!r}: the walk returned no pool-change mask for a walk asked to exclude its pool changes")
    mask = np.asarray(w.pool_changed, bool)
    n, n_drop = int(mask.size), int(mask.sum())
    frac = n_drop / n if n else 0.0
    if frac > max_fraction:
        raise SpecError(f"pool {name!r}: {n_drop} of {n} walkers ({frac:.3%}) changed pool in an impermeable walk, more "
                        f"than the {max_fraction:.3%} the walk may exclude (drop_pool_changes)")
    if n_raw and mask[:n_raw].any():
        raise SpecError(f"pool {name!r}: {int(mask[:n_raw].sum())} of its {n_raw} raw walkers changed pool; the raw subset "
                        f"is kept whole, so the walk is refused rather than the subset cut")
    keep = np.flatnonzero(~mask)
    weights = np.asarray(weights, float)
    kept = weights[keep]
    kept = kept * (weights.sum() / kept.sum()) if n_drop else kept
    return w.take(keep), kept, dict(n_walked=n, n_dropped=n_drop, fraction=frac)
