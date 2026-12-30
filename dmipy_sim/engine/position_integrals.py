"""Positions and displacement integrals at declared times in the substrate frame."""
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, gcd, isfinite, pi

import numpy as np
from dmipy_analytic.constants import GAMMA
from dmipy_replay.spec.substrate import SubstrateSpec

from .._lazy_jax import jax, jnp
from ..coefficient_walk import CoefficientWalk
from ..math.step_law import LONGEST_STEP, band_step
from ..spec.build import geometry_from_spec, refuse_other_starts
from .physics import (EXTERIOR_STEP_ERROR, EXTERIOR_STEP_MODEL, MAX_SUB_STEPS, STEP_TOLERANCE, length_scales_of,
                      packed_exterior_step, pair_step, seed_walkers, sub_step_rules)

NOTICE = "Idealised pulses, not playable on a scanner"


@dataclass(frozen=True)
class Entry:
    """An instant or stretch on the exact clock (seconds from the walk start)."""

    kind: str
    left: Fraction
    right: Fraction

    @property
    def duration(self):
        return self.right - self.left

    def to_meta(self):
        if self.kind == "instant":
            return dict(kind=self.kind, time_s=str(self.left), units="m")
        return dict(kind=self.kind, from_s=str(self.left), to_s=str(self.right), units="m s")


@dataclass
class IntegralWalk:
    """A fixed-step walk carrying declared position rows and optional sine bands."""

    spec: SubstrateSpec
    n_walkers: int
    T: float
    diffusivity: float
    seed: int
    first_walker: int
    plan: dict
    rows: tuple[np.ndarray, ...]
    starts: np.ndarray
    compartment: np.ndarray
    work: dict
    bands: CoefficientWalk | None


def _time(value, name):
    """Parse decimal or rational seconds without a binary floating-point clock."""
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"position_integrals.{name}: state finite decimal or rational seconds") from exc


def _entries(plan, end):
    unsupported = plan.keys() - {"anchor_s", "entries", "step_s", "step_above_law", "q_rad_per_m_max",
                                 "gradient_t_per_m_max", "rounding_budget"}
    if unsupported:
        raise ValueError(f"position_integrals: unsupported parameters {', '.join(sorted(unsupported))}")
    anchor = _time(plan["anchor_s"], "anchor_s")
    entries = []
    for row in plan["entries"]:
        kind = row["kind"]
        if kind == "instant":
            time = _time(row["time_s"], "time_s")
            entry = Entry(kind, time, time)
        elif kind == "stretch":
            entry = Entry(kind, _time(row["from_s"], "from_s"), _time(row["to_s"], "to_s"))
            if entry.duration <= 0:
                raise ValueError("position_integrals.entries: stretch edges must increase")
        else:
            raise ValueError(f"position_integrals.entries: unknown kind {kind!r}")
        if entry.left < 0 or entry.right > end:
            raise ValueError(f"position_integrals.entries: times must be within 0 to {end} s")
        entries.append(entry)
    zero = Entry("instant", anchor, anchor)
    if zero not in entries or len(entries) < 2 or len(set(entries)) != len(entries):
        raise ValueError("position_integrals.entries: declare the anchor instant and distinct position entries")
    if Entry("instant", Fraction(0), Fraction(0)) not in entries:
        raise ValueError("position_integrals.entries: declare the start instant to recover the absolute anchor")
    return anchor, tuple(entries)


def _step_index(time, step):
    ratio = time / step
    if ratio.denominator != 1:
        lower = ratio.numerator // ratio.denominator
        raise ValueError(f"position_integrals.step_s: {time} s is off the step grid; "
                         f"nearest {lower * step} and {(lower + 1) * step} s")
    return ratio.numerator


def _clock(geometry, diffusion, end, entries, given_step, *, has_exterior, step_above_law):
    times = sorted({Fraction(0), end, *(e.left for e in entries), *(e.right for e in entries)})
    shortest = min(b - a for a, b in zip(times, times[1:]))
    denom = shortest.denominator
    for time in times:
        denom = denom * time.denominator // gcd(denom, time.denominator)
    tick = Fraction(gcd(*(int(t * denom) for t in times)), denom)
    gap_s = float(shortest)
    rules = sub_step_rules(geometry, diffusion, gap_s, f_band=0.0)
    # The bulk mode decaying on the shortest time scale has rate 1 / gap_s.
    rules["declared times"] = ceil(gap_s / band_step(1 / (2 * pi * gap_s), STEP_TOLERANCE))
    rule = max(rules, key=rules.__getitem__)
    count = rules[rule]
    if count > MAX_SUB_STEPS and not step_above_law:
        raise ValueError("position_integrals.step_s: the shortest interval needs too many sub-steps")
    limit = shortest / count
    step = tick / ceil(tick / limit) if given_step is None else _time(given_step, "step_s")
    if step <= 0:
        raise ValueError("position_integrals.step_s: state a positive step")
    if step_above_law and step <= limit:
        raise ValueError(f"position_integrals.step_above_law: step_s must exceed the step law limit {limit} s")
    indices = {t: _step_index(t, step) for t in times}
    if not step_above_law and step > limit:
        raise ValueError(f"position_integrals.step_s: {step} s exceeds the step law limit {limit} s. "
                         "Set position_integrals.step_above_law to true to walk this step.")
    if indices[end] > np.iinfo(np.int32).max:
        raise ValueError("position_integrals.step_s: the common grid exceeds the fixed-step index range")
    proposal = _half_neck(geometry, diffusion, end, tick, limit, indices[end]) if has_exterior else None
    return step, rules, shortest, proposal, limit, rule


def _half_neck(geometry, diffusion, end, tick, limit, selected_steps):
    neck = geometry.exterior_neck
    if neck is None or neck.length <= 0:
        return None
    half_neck_s = (neck.length / 2)**2 / (6 * diffusion)
    step = tick / max(ceil(tick / limit), ceil(tick / half_neck_s))
    steps = _step_index(end, step)
    target = packed_exterior_step(geometry, diffusion, half_neck_s, has_exterior=True, sealed_fixed=True)
    return dict(target_step_m=neck.length / 2, step_s=str(step), steps=steps,
                additional_steps_per_walker=steps - selected_steps, step_count_factor=steps / selected_steps,
                fits_index_range=steps <= np.iinfo(np.int32).max,
                target_diffusivity_loss_percent=(
                    [1.5, 2.0] if target is not None and target[EXTERIOR_STEP_ERROR] != "unmeasured"
                    else "unmeasured"))


def _advance(geometry, starts, keys, labels, schedule, diffusion, step, layout):
    """Walk the same unwrapped positions with every selection of output rows."""
    from dmipy_replay.replay.compression import cosine_band_scale
    from .accumulate import BLOCK_ORDER, coefficient_form, ring_scan

    instant_steps, stretch_left, stretch_right = schedule
    windows, steps, band_count = layout
    order = BLOCK_ORDER
    length = jnp.float32(np.sqrt(6 * diffusion * step))
    scale = jnp.asarray(cosine_band_scale(band_count, steps * step), dtype=jnp.float64) if band_count else None

    def one(start, key, label):
        def interval(carry, index):
            r, key, exhausted, instants, stretches = carry
            key, draw, wall = jax.random.split(key, 3)
            after, mean_move, ran_out = geometry.path_step(r, pair_step(draw) * length, wall, label)
            end = after.astype(jnp.float64) - start.astype(jnp.float64)
            instants = jnp.where((instant_steps == index + 1)[:, None], end, instants)
            mean = r.astype(jnp.float64) - start.astype(jnp.float64) + mean_move.astype(jnp.float64)
            active = (stretch_left <= index) & (index < stretch_right)
            stretches = stretches + jnp.where(active[:, None], step * mean, 0.0)
            carry = after, key, exhausted + ran_out.astype(jnp.int32), instants, stretches
            if band_count:
                # The single step is at the centre of its projection block.
                dx = after.astype(jnp.float64) - r.astype(jnp.float64)
                moments = jnp.zeros((order + 1, 3), dtype=jnp.float64).at[0].set(dx)
                return carry, None, (moments, None, dx**2, None, None, None, None, None, None)
            return carry, None, None

        initial = (start, key, jnp.int32(0), jnp.zeros((instant_steps.size, 3), dtype=jnp.float64),
                   jnp.zeros((stretch_left.size, 3), dtype=jnp.float64))
        bands: tuple = ()
        if band_count:
            def window(carry, index):
                position = carry[0]
                state, projected, _, _, _, _, qv, _ = ring_scan(
                    interval, carry, steps, band_count, order, has_blt=False, dtype=jnp.float64, offset=index * steps)
                coeffs, residual = coefficient_form(position, state[0], projected, scale)
                return state, (coeffs, residual, qv[0])

            state, bands = jax.lax.scan(window, initial, jnp.arange(windows))
        else:
            state = jax.lax.fori_loop(0, steps, lambda i, carry: interval(carry, i)[0], initial)
        return state[3], state[4], state[2], bands

    return jax.vmap(one)(starts, keys, labels)


def _refuse_physics(spec):
    if (spec.domain.surface_relaxivity or any(w.surface_relaxivity.inside or w.surface_relaxivity.outside
                                              for w in spec.walls)):
        raise ValueError("local_time_instants: surface relaxation with idealised reads is unavailable")
    if any(pool.susceptibility is not None for pool in spec.pools):
        raise ValueError("field_instants: magnetic fields with idealised reads are unavailable")
    if any(w.mt_reactivity.inside or w.mt_reactivity.outside for w in spec.walls):
        raise ValueError("position_integrals: magnetisation transfer is unavailable")
    # Spec validation checks that these are the maxima of any permeability table.
    if any(w.permeability.in_to_out or w.permeability.out_to_in for w in spec.walls):
        raise ValueError("permeability: idealised walks require sealed walls; volume relaxation needs residence times")


def _band_layout(end, step, envelope):
    from .accumulate import BLOCK_OMEGA_H, window_count

    if envelope is None:
        return 1, _step_index(end, step), 0
    windows, _ = window_count(float(end))
    window = end / windows
    steps = _step_index(window, step)
    count = envelope.mode_count(float(window))
    # Resolve a projection block independently of the already fixed physics grid.
    # A sub-step per block always divides that grid, including a prime step count.
    if pi * count * float(step / window) > BLOCK_OMEGA_H:
        raise ValueError("position_integrals.bands: the chosen step is too coarse for the requested projection band")
    return windows, steps, count


def _coefficients(storage, plan, geometry, spec, diffusion, duration, labels, envelope, seed, first_walker):
    from .accumulate import BLOCK_ORDER

    pos, residual, qv = (np.concatenate(part) for part in zip(*storage, strict=True))
    block = dict(h=float(Fraction(plan["step_s"])), n_blocks=plan["steps"], m=BLOCK_ORDER,
                 rule="given", precision="float64", projection_precision="float64",
                 k0_residual_m=float(np.max(np.abs(residual))),
                 quadratic_variation={"positions_mean_m2": qv.mean(axis=(0, 1)).tolist()})
    return CoefficientWalk(pos, duration, plan["bands_per_window"], BLOCK_ORDER, block, pos.shape[1],
                           block["h"], 1, compartment=labels, qv_positions=qv, seed=seed,
                           first_walker=first_walker, spec=spec, geometry=geometry, diffusivity=diffusion, envelope=envelope)


def _precision(plan, kind):
    key = "q_rad_per_m_max" if kind == "instant" else "gradient_t_per_m_max"
    limit = float(plan[key])
    budget = float(plan["rounding_budget"])
    if not isfinite(limit) or limit <= 0 or not isfinite(budget) or budget <= 0:
        raise ValueError(f"position_integrals.{key} and rounding_budget: state positive finite limits")
    sensitivity = limit if kind == "instant" else GAMMA * limit
    number_step = budget / (np.sqrt(3) * sensitivity)
    if not isfinite(number_step) or number_step <= 0:
        raise ValueError(f"position_integrals.{key}: no finite rounding step at the stated budget")
    return number_step, sensitivity


def _round_row(values, number_step, entry, seed, first_walker):
    """Stochastic rounding on the declared lattice, independent of walk keys and row selection."""
    identity = f"{entry.kind}:{entry.left}:{entry.right}".encode("ascii")
    counter = np.random.PCG64(np.random.SeedSequence([seed, *identity]))
    counter.advance(first_walker * 3)
    scaled = values / number_step
    lower = np.floor(scaled)
    rounded = lower + (np.random.Generator(counter).random(values.shape) < scaled - lower)
    if not np.isfinite(rounded).all() or np.max(np.abs(rounded)) >= (1 << 31):
        raise ValueError("position_integrals.rounding_budget: rounded position exceeds integer range")
    return rounded.astype(np.int32)


def _prepare_clock(spec, duration, plan):
    end = _time(duration, "T_max")
    if end <= 0:
        raise ValueError("position_integrals.T_max: state a positive duration")
    spec.validate()
    _refuse_physics(spec)
    if spec.seeding.rule != "uniform_by_volume":
        raise ValueError(f"position_integrals.seeding: {spec.seeding.rule!r} is unavailable")
    geometry = geometry_from_spec(spec)
    refuse_other_starts(spec, geometry)
    if not geometry.supports_path_step:
        raise ValueError(f"position_integrals: {type(geometry).__name__} cannot report reflected path pieces")
    diffusion = spec.pool(spec.seeding.pools[0]).D
    if diffusion is None or not isfinite(diffusion) or diffusion <= 0 or any(pool.D != diffusion for pool in spec.pools):
        raise ValueError("position_integrals: state a common positive pool diffusivity")
    anchor, entries = _entries(plan, end)
    step_above_law = "step_above_law" in plan
    given_step = plan.get("step_s")
    if step_above_law:
        if plan["step_above_law"] is not True:
            raise ValueError("position_integrals.step_above_law: state true or omit the key")
        if given_step is None:
            raise ValueError("position_integrals.step_above_law: this option requires a stated step_s")
    step, rules, shortest, proposal, limit, rule = _clock(
        geometry, diffusion, end, entries, given_step, has_exterior=0 in spec.seeding.pools,
        step_above_law=step_above_law)
    record = dict(anchor_s=str(anchor), duration_s=str(end), step_s=str(step), steps=_step_index(end, step),
                  diffusivity_m2_per_s=str(_time(diffusion, "diffusivity")), clock="seconds from walk start",
                  shortest_interval_s=str(shortest), step_rule_substeps=rules,
                  frame="substrate", unwrapped=True, notice=NOTICE, entries=[])
    if proposal is not None:
        record["half_neck"] = proposal
    if step_above_law:
        statement = dict(limit_s=str(limit), factor=float(step / limit), rule=rule, pools=list(spec.seeding.pools))
        min_gap = length_scales_of(geometry).min_gap
        if min_gap is not None and isfinite(min_gap):
            statement["min_gap_m"] = min_gap
        record["step_above_law"] = statement
    return geometry, diffusion, end, anchor, entries, step, record


def plan_integral_clock(spec, duration, plan):
    """Return the idealised walk's physics clock, entries, and exterior step proposal."""
    geometry, diffusion, _, _, entries, step, record = _prepare_clock(spec, duration, plan)
    record["entries"] = [entry.to_meta() for entry in entries]
    exterior = packed_exterior_step(geometry, diffusion, float(step), has_exterior=0 in spec.seeding.pools,
                                    sealed_fixed=True)
    if exterior is not None:
        record.update(exterior)
    return record


def walk_integrals(spec, n_walkers, duration, plan, *, seed, first_walker, require_gpu, batch_size, bounce_budget, envelope,
                   run):
    """Walk a sealed substrate and store anchored rows on its exact clock."""
    from dmipy_replay.replay.codec import MAX_BITS, lane_dtype

    if require_gpu and jax.devices()[0].platform != "gpu":
        raise RuntimeError("position_integrals: a GPU was required")
    if n_walkers is None or n_walkers <= 0 or batch_size <= 0 or first_walker < 0:
        raise ValueError("position_integrals: state positive n_walkers and walker_batch_size and nonnegative first_walker")
    geometry, diffusion, end, anchor, entries, step, record = _prepare_clock(spec, duration, plan)
    above_law = "step_above_law" in record
    step_s = float(step)
    longest_step = LONGEST_STEP * float(np.sqrt(6 * diffusion * step_s))
    if bounce_budget is not None:
        if (isinstance(bounce_budget, (bool, np.bool_))
                or not isinstance(bounce_budget, (int, np.integer)) or bounce_budget < 1):
            raise ValueError(f"bounce_budget must be a positive integer, got {bounce_budget!r}")
        if geometry.path_bounce_loop is None:
            raise ValueError("bounce_budget does not apply to a geometry without a bounce loop")
        geometry.bounce_budget = int(bounce_budget)
    elif 0 in spec.seeding.pools:
        geometry.bounce_budget = geometry.exterior_path_bounce_budget(longest_step)
    # Construct the selected kernel outside the JAX trace.
    loop = geometry.path_bounce_loop
    budget = None if loop is None else int(loop.budget)
    if above_law:
        if budget is not None and budget > np.iinfo(np.int32).max:
            raise ValueError(f"position_integrals.bounce_budget: {budget} exceeds the bounce index range; "
                             "use a shorter step_s or state a smaller bounce_budget")
        geometry.prepare_path_step(longest_step, budget)
    record["bounce_budget"] = budget

    layout = _band_layout(end, step, envelope)
    bands = layout[2]
    record["bands_per_window"] = bands
    record["band_hz"] = envelope.band_hz if envelope is not None else None
    instants = [e.left for e in entries if e.kind == "instant"]
    stretches = [e for e in entries if e.kind == "stretch"]
    anchor_index = instants.index(anchor)
    precisions = {kind: _precision(plan, kind) for kind in {e.kind for e in entries if e.duration or e.left != anchor}}
    for key in ("q_rad_per_m_max", "gradient_t_per_m_max"):
        record[key] = float(plan[key]) if key in plan else None
    record["rounding_budget"] = float(plan["rounding_budget"])

    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    parts: list[list[np.ndarray]] = [[] for _ in entries]
    rounding = np.zeros(len(entries))
    storage = []
    run.phase("walk idealised positions", steps=record["steps"], step_s=str(step),
              step_rule=record["step_rule_substeps"], bounce_budget=budget)
    with x64():
        schedule = tuple(jnp.asarray(values, dtype=jnp.int32) for values in (
            [_step_index(t, step) for t in instants], [_step_index(e.left, step) for e in stretches],
            [_step_index(e.right, step) for e in stretches]))
        _, starts, keys, _ = seed_walkers(geometry, n_walkers, seed, first_walker=first_walker)
        labels = jax.jit(jax.vmap(lambda r: geometry.pool_of(geometry.classify_position(r))))(starts)
        advance = jax.jit(lambda r, k, label: _advance(geometry, r, k, label, schedule, diffusion, step_s, layout))
        for first, last in run.batches(n_walkers, batch_size, what="idealised positions"):
            batch = slice(first, last)
            points, areas, exhausted, projected = advance(starts[batch], keys[batch], labels[batch])
            count = int(np.sum(np.asarray(exhausted), dtype=np.int64))
            if count:
                raise ValueError(f"position_integrals: {count} walker-steps exhausted bounce_budget={budget} "
                                 "in this batch. Increase bounce_budget or use a shorter step_s.")
            points, areas = np.asarray(points), np.asarray(areas)
            origin = points[:, anchor_index]
            if bands:
                storage.append(tuple(np.asarray(values) for values in projected))
            for i, entry in enumerate(entries):
                if entry.kind == "instant" and entry.left == anchor:
                    continue
                if entry.kind == "instant":
                    full = points[:, instants.index(entry.left)] - origin
                else:
                    full = areas[:, stretches.index(entry)] - float(entry.duration) * origin
                number_step, _ = precisions[entry.kind]
                rounded = _round_row(full, number_step, entry, seed, first_walker + first)
                rounding[i] = max(rounding[i], float(np.max(np.linalg.norm(rounded * number_step - full, axis=1))))
                parts[i].append(rounded)

    rows = []
    for i, entry in enumerate(entries):
        item = entry.to_meta()
        item.update(anchor_s=str(anchor), rounding_max=float(rounding[i]))
        if parts[i]:
            number_step, sensitivity = precisions[entry.kind]
            values = np.concatenate(parts[i])
            # Signed two's-complement depth, including the asymmetric negative limit.
            magnitude = max(int(values.max()), -1 - int(values.min()))
            bits = 1 + max(0, magnitude).bit_length()
            if bits > MAX_BITS:
                raise ValueError(f"position_integrals.rounding_budget: entry {i} requires {bits} bits; "
                                 f"the position codec holds at most {MAX_BITS}")
            item.update(number_step=number_step, rounding_phase_max=sensitivity * rounding[i], zero=False, bits=bits)
            rows.append(values.astype(lane_dtype(bits)))
        else:
            item.update(number_step=None, rounding_phase_max=0.0, zero=True, bits=0)
        record["entries"].append(item)
    labels = np.asarray(labels, dtype=np.int8)
    coefficients = (_coefficients(storage, record, geometry, spec, diffusion, float(end), labels, envelope,
                                  seed, first_walker) if storage else None)
    work = dict(backend="jax", step_rule=record["step_rule_substeps"], bounce_budget=budget,
                walker_steps=n_walkers * record["steps"], exhausted_steps=0)
    exterior = packed_exterior_step(geometry, diffusion, step_s, has_exterior=bool(np.any(labels == 0)),
                                    sealed_fixed=True)
    if exterior is not None:
        record["exterior_pools"] = [0]
        work.update(exterior)
    return IntegralWalk(spec, n_walkers, float(end), diffusion, seed, first_walker, record, tuple(rows), np.asarray(starts),
                        labels, work, coefficients)


def pack_integrals(walk, *, id, license, citation, out_path, provenance, pack_license, pack_license_url,
                   codec, chunk_walkers):
    """Write the position column as lossless chunks of the walk's rounded integers."""
    from dmipy_replay import ReplayPack
    from dmipy_replay.replay.codec import CODEC, encode_chunks
    from ..replay.bank import build_replay_pack, cell_grid
    from ..replay.container import write_rpk

    codec = CODEC if codec is None else codec
    chunk_walkers = 4096 if chunk_walkers is None else int(chunk_walkers)
    arrays = {"comp_static": walk.compartment}
    record = {**walk.plan, "entries": [], "codec": codec, "chunk_walkers": chunk_walkers,
              "rounding_rule": "stochastic rounding", "pool_at_start": "comp_static",
              "pool_at_instants": "comp_static", "permeability": "sealed",
              "reserved": ["local_time_instants", "field_instants"]}
    part = iter(walk.rows)
    for index, entry in enumerate(walk.plan["entries"]):
        item = dict(entry, stream=None, chunks=None)
        if not entry["zero"]:
            values = next(part)
            stream, chunks = f"position_integrals_{index}", f"position_integrals_{index}_chunks"
            arrays[stream], arrays[chunks] = encode_chunks(values, entry["bits"], chunk_walkers,
                                                           codec=codec)
            item.update(stream=stream, chunks=chunks)
        record["entries"].append(item)
    roundoff = float(sum(e["rounding_phase_max"] for e in record["entries"]))
    record["rounding_signal_bound"] = roundoff
    record["rounding_max_m"] = max((e["rounding_max"] for e in record["entries"] if e["kind"] == "instant"),
                                   default=0.0)  # lab: fallback-ok no instantaneous displacement
    record["rounding_max_m_s"] = max((e["rounding_max"] for e in record["entries"] if e["kind"] == "stretch"),
                                     default=0.0)  # lab: fallback-ok no stretch

    sub = walk.spec.to_dict()
    grid = cell_grid(sub["domain"]).to_meta()
    pools, counts = np.unique(walk.compartment, return_counts=True)
    floor = float(1 / np.sqrt(min(counts)))
    meta = dict(id=id, license=license, citation=citation, substrate=sub, requires=[],
                provenance={} if provenance is None else provenance, compression={"K": 0, "channels": {}},
                walk_params=dict(T_max=walk.T, diffusivity=walk.diffusivity, seed=walk.seed, first_walker=walk.first_walker,
                                 n_walkers=walk.n_walkers, block={"h": float(Fraction(record["step_s"])),
                                                                 "n_blocks": record["steps"]}),
                fidelity=dict(certified="rounding and variance bound", continuum_step_error="unmeasured",
                              err_max=roundoff, floor_max=floor,
                              per_voxel=dict(floor_median=floor, grid=grid),
                              pool_floors={str(p): float(1 / np.sqrt(n)) for p, n in zip(pools, counts, strict=True)}))
    if pack_license is not None:
        meta.update(pack_license=pack_license, pack_license_url=pack_license_url)
    if walk.bands is None:
        arrays["position_start"] = walk.starts
        record["start_position"] = "position_start"
    else:
        legacy = build_replay_pack(walk.bands, id=id, license=license, citation=citation, provenance=provenance,
                                   position_container=None, pack_license=pack_license, pack_license_url=pack_license_url)
        arrays = {**legacy.arrays, **arrays}
        meta = dict(legacy.meta)
        record["start_position"] = "window_endpoints"
    meta["requires"] = [*meta.get("requires", []), "position_integrals/2"]
    meta["walk_params"]["position_integrals"] = record
    meta["compression"]["channels"]["position_integrals"] = record
    if "exterior_pools" in record:
        meta["fidelity"].update({key: walk.work[key] for key in (EXTERIOR_STEP_ERROR, EXTERIOR_STEP_MODEL)})
    if out_path is not None:
        write_rpk(out_path, {name: values for name, values in arrays.items() if values is not None}, meta)
    return ReplayPack(arrays, meta, source=out_path)
