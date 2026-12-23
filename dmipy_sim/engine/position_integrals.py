"""Accumulate displacement integrals on the walk clock."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..spec.build import geometry_from_spec
from .physics import pair_step, seed_walkers, sub_step_rules


@dataclass
class IntegralWalk:
    spec: object
    n_walkers: int
    T: float
    diffusivity: float
    seed: int
    first_walker: int
    plan: dict
    integrals: np.ndarray
    compartment: np.ndarray
    work: dict
    bands: object = None

    @property
    def n_blocks(self):
        return round(self.T / self.plan["block_s"])

    @property
    def sub_steps(self):
        return self.plan["sub_steps"]

    @property
    def dt_sim(self):
        return self.plan["step_s"]


def _edge_steps(times, step, duration):
    edges = np.asarray(times, np.float64)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or edges[0] != 0
            or np.any(np.diff(edges) <= 0) or edges[-1] > duration):
        raise ValueError("position_integrals.edges_s: state increasing edges from zero within the walk")
    indices = np.rint(edges / step).astype(np.int64)
    off_grid = np.flatnonzero(np.abs(edges / step - indices) > 1e-8)
    if len(off_grid):
        edge = edges[off_grid[0]]
        near = np.array([np.floor(edge / step), np.ceil(edge / step)]) * step
        raise ValueError(f"position_integrals.edges_s: edge {edge:g} s is off the step grid; nearest {near} s")
    return indices


def _advance(geometry, starts, keys, labels, indices, diffusion, step, end):
    length = jnp.float32(np.sqrt(6 * diffusion * step))
    step_s = jnp.float64(step)
    path_step = geometry.path_step

    def one(start, key, label):
        def stretch(carry, interval):
            def move(_, state):
                r, key, exhausted, total = state
                key, draw, wall = jax.random.split(key, 3)
                after, mean_move, ran_out = path_step(r, pair_step(draw) * length, wall, label)
                mean = r.astype(jnp.float64) - start.astype(jnp.float64) + mean_move.astype(jnp.float64)
                return after, key, exhausted | ran_out, total + step_s * mean

            r, key, exhausted = carry
            r, key, exhausted, value = jax.lax.fori_loop(
                interval[0], interval[1], move, (r, key, exhausted, jnp.zeros(3, dtype=jnp.float64)))
            return (r, key, exhausted), value

        state, rows = jax.lax.scan(stretch, (start, key, jnp.bool_(False)),
                                   jnp.stack((indices[:-1], indices[1:]), axis=1))
        # Advance the echo padding too. It has no stored integral.
        state, _ = stretch(state, (indices[-1], end))
        return rows, state[2]

    return jax.vmap(one)(starts, keys, labels)


def _advance_with_bands(geometry, starts, keys, labels, indices, diffusion, plan, n_windows, n_bw):
    """Use the ordinary block moments and ring projection on the same steps as the integrals."""
    from dmipy_replay.replay.compression import cosine_band_scale
    from .accumulate import BLOCK_ORDER, coefficient_form, ring_scan

    count, K, m = plan["sub_steps"], plan["bands_per_window"], BLOCK_ORDER
    step, block = plan["step_s"], plan["block_s"]
    length = jnp.float32(np.sqrt(6 * diffusion * step))
    scale = jnp.asarray(cosine_band_scale(K, n_bw * block), dtype=jnp.float64)
    powers = ((jnp.arange(count, dtype=jnp.float64) + 0.5) / count - 0.5)[:, None] ** jnp.arange(m + 1)

    def one(start, key, label):
        def interval(carry, block_index):
            def move(state, i):
                r, key, exhausted, rows, moments, qv = state
                key, draw, wall = jax.random.split(key, 3)
                after, mean_move, ran_out = geometry.path_step(r, pair_step(draw) * length, wall, label)
                index = block_index * count + i
                row = jnp.searchsorted(indices, index, side="right") - 1
                mean = r.astype(jnp.float64) - start.astype(jnp.float64) + mean_move.astype(jnp.float64)
                rows = rows.at[row].add(step * mean, mode="drop")
                dx = after.astype(jnp.float64) - r.astype(jnp.float64)
                return (after, key, exhausted | ran_out, rows, moments + powers[i, :, None] * dx,
                        qv + dx**2), None

            zero = (jnp.zeros((m + 1, 3), dtype=jnp.float64), jnp.zeros(3, dtype=jnp.float64))
            state, _ = jax.lax.scan(move, (*carry, *zero), jnp.arange(count))
            return state[:4], None, (state[4], None, state[5], None, None, None, None, None, None)

        def window(carry, w):
            r_start = carry[0]
            carry, projected, _, _, _, _, qv, _ = ring_scan(
                interval, carry, n_bw, K, m, has_blt=False, dtype=jnp.float64, offset=w * n_bw)
            coeffs, residual = coefficient_form(r_start, carry[0], projected, scale)
            return carry, (coeffs, residual, qv[0])

        initial = (start, key, jnp.bool_(False), jnp.zeros((len(indices) - 1, 3), dtype=jnp.float64))
        state, storage = jax.lax.scan(window, initial, jnp.arange(n_windows))
        return state[3], state[2], storage

    return jax.vmap(one)(starts, keys, labels)


def _coefficients(storage, plan, geometry, spec, diffusion, duration, labels, envelope, seed, first_walker):
    from ..coefficient_walk import CoefficientWalk
    from .accumulate import BLOCK_ORDER, window_count

    pos, residual, qv = (np.concatenate(part) for part in zip(*storage, strict=True))
    block = dict(h=plan["block_s"], n_blocks=round(duration / plan["block_s"]), m=BLOCK_ORDER,
                 rule="given", precision="float64", projection_precision="float64",
                 k0_residual_m=float(np.max(np.abs(residual))), quadratic_variation={"positions_mean_m2": qv.mean(axis=(0, 1)).tolist()})
    return CoefficientWalk(pos, duration, plan["bands_per_window"], BLOCK_ORDER, block, window_count(duration)[0],
                           plan["step_s"], plan["sub_steps"], compartment=labels, qv_positions=qv, seed=seed,
                           first_walker=first_walker, spec=spec, geometry=geometry, diffusivity=diffusion, envelope=envelope)



def walk_integrals(spec, n_walkers, duration, plan, *, seed, first_walker, require_gpu, batch_size, bounce_budget, envelope):
    from dmipy_replay.replay.envelope import Envelope
    from .accumulate import window_count

    band = plan["band_hz"]
    if band is not None:
        if envelope is None:
            envelope = Envelope("ordered band", band, plan["gradient_t_per_m_max"], (), None, None, None)
        if envelope.band_hz != band:
            raise ValueError("position_integrals.band_hz: the plan and envelope disagree")
    elif envelope is not None:
        raise ValueError("position_integrals.band_hz: the plan stores no bands")
    if require_gpu and jax.devices()[0].platform != "gpu":
        raise RuntimeError("position_integrals: a GPU was required")
    spec.validate()
    geometry = geometry_from_spec(spec)
    if not hasattr(geometry, "path_step"):
        raise ValueError(f"position_integrals: {type(geometry).__name__} cannot report reflected path pieces")
    if (any(float(v) != 0.0 for wall in spec.to_dict()["walls"] for v in wall["permeability"].values())
            or any(pool.susceptibility is not None for pool in spec.pools)):
        raise ValueError("position_integrals: permeability and spatially varying field are unavailable")
    if bounce_budget is not None:
        geometry.bounce_budget = bounce_budget
    if geometry.has_walls:
        _ = geometry.bounce_loop  # construct the geometry's kernel outside the JAX trace
    diffusion = spec.pool(spec.seeding.pools[0]).D
    if diffusion is None or any(pool.D != diffusion for pool in spec.pools):
        raise ValueError("position_integrals: state a common pool diffusivity")
    step = float(plan["step_s"])
    count = int(plan["sub_steps"])
    block = float(plan["block_s"])
    rules = sub_step_rules(geometry, diffusion, block, f_band=(0.0 if band is None else band), surface=band is not None)
    if (not np.isfinite(step) or step <= 0 or count < max(rules.values())
            or not np.isclose(step * count, block, rtol=1e-12, atol=0)
            or abs(duration / step - round(duration / step)) > 1e-8):
        raise ValueError("position_integrals.step_s: the step must divide the walk and meet the step law")
    indices = _edge_steps(plan["edges_s"], step, duration)
    stop = round(duration / step)
    x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with x64():
        _, starts, keys, _ = seed_walkers(geometry, n_walkers, seed, first_walker=first_walker)
        labels = jax.jit(jax.vmap(geometry.classify_position))(starts) != 0
        # The geometry's binary labels are in the substrate's pool-ID namespace.
        results, stored_bands = [], []
        nw, window = window_count(duration)
        n_bw = round(window / block)
        if band is None:
            run = jax.jit(lambda r, k, label: _advance(geometry, r, k, label, jnp.asarray(indices), diffusion, step, stop))
        else:
            if envelope.mode_count(window) != plan["bands_per_window"] or n_bw * nw * count != stop:
                raise ValueError("position_integrals: the stored band or block grid disagrees with the walk")
            run = jax.jit(lambda r, k, label: _advance_with_bands(
                geometry, r, k, label, jnp.asarray(indices), diffusion, plan, nw, n_bw))
        for start in range(0, n_walkers, batch_size):
            rows, exhausted, *bands = run(starts[start:start + batch_size], keys[start:start + batch_size],
                                           labels[start:start + batch_size])
            if bands:
                stored_bands.append(tuple(np.asarray(part) for part in bands[0]))
            if np.any(np.asarray(exhausted)):
                raise ValueError("position_integrals: a reflected step exhausted the bounce budget")
            results.append(np.asarray(rows))
    labels = np.asarray(labels, dtype=np.int16 if band is None else np.int8)
    coefficients = (_coefficients(stored_bands, plan, geometry, spec, diffusion, duration, labels, envelope, seed, first_walker)
                    if stored_bands else None)
    return IntegralWalk(spec, n_walkers, duration, diffusion, seed, first_walker, plan, np.concatenate(results),
                        labels, {"backend": "jax", "step_rule": rules}, coefficients)


def _round_rows(walk):
    """Stochastic rounding to adjacent float32 values on an independent stream."""
    full = walk.integrals
    nearest = full.astype(np.float32)
    lower = np.where(nearest > full, np.nextafter(nearest, np.float32(-np.inf)), nearest)
    upper = np.where(nearest < full, np.nextafter(nearest, np.float32(np.inf)), nearest)
    spacing = upper.astype(np.float64) - lower.astype(np.float64)
    probability = np.divide(full - lower, spacing, out=np.zeros_like(full), where=spacing > 0)
    # This stream does not advance the placement or physics keys. Index it by
    # stable walker ID so partitioning a walk does not change rounded rows.
    counter = np.random.PCG64(np.random.SeedSequence([walk.seed, 0x729055]))
    counter.advance(walk.first_walker * full.shape[1] * full.shape[2])
    return np.where(np.random.Generator(counter).random(full.shape) < probability, upper, lower)


def pack_integrals(walk, *, id, license, citation, out_path, provenance, pack_license, pack_license_url):
    """Assemble the segment-only walk through the usual RPK container writer."""
    from dmipy_analytic.constants import GAMMA
    from ..replay.bank import cell_grid
    from ..replay.container import write_rpk

    rows = _round_rows(walk)
    plan = walk.plan
    G = plan["gradient_t_per_m_max"]
    # |exp(i(a+b)) - exp(ia)| <= |b| for any phase. Sum absolute
    # vector errors because each stored stretch can have a different direction.
    errors = np.linalg.norm(rows.astype(np.float64) - walk.integrals, axis=-1)
    roundoff = float(GAMMA * G * np.max(errors.sum(axis=1)))
    if not np.isfinite(roundoff) or roundoff > plan["rounding_budget"]:
        raise ValueError(f"position_integrals.rounding_budget: {roundoff:g} exceeds {plan['rounding_budget']:g}")
    sub = walk.spec.to_dict()
    grid = cell_grid(sub["domain"]).to_meta()
    pools, counts = np.unique(walk.compartment, return_counts=True)
    # This is the variance envelope for means of unit complex signals, including
    # every allowed direction and timing. It does not certify continuum step bias.
    floor = float(1 / np.sqrt(min(counts)))
    entries = [dict(kind="stretch", from_s=a, to_s=b, units="m s")
               for a, b in zip(plan["edges_s"], plan["edges_s"][1:])]
    record = {**plan, "rounding_signal_bound": roundoff, "clock": "seconds from walk start",
              "rounding_rule": "stochastic rounding to adjacent float32 values", "entries": entries,
              "anchor": "walker start position", "frame": "substrate", "kind": "stretch",
              "array": "position_integrals", "units": "m s", "field": "unavailable",
              "relaxation": "unavailable", "storage_dtype": "float32", "accumulation_dtype": "float64",
              "linear_ramp_extension": "a time-weighted position integral per stretch",
              "instant_extension": "a position displacement at an instant in m from a named anchor"}
    meta = dict(id=id, license=license, citation=citation, substrate=sub, requires=["position_integrals/1"],
                provenance=provenance or {}, compression={"channels": {"position_integrals": record}},
                walk_params=dict(T_max=walk.T, diffusivity=walk.diffusivity, seed=walk.seed, first_walker=walk.first_walker,
                                 n_walkers=walk.n_walkers, block={"h": plan["block_s"], "n_blocks": walk.n_blocks},
                                 position_integrals=record),
                fidelity=dict(certified="rounding and variance bound", continuum_step_error="unmeasured",
                              err_max=roundoff, floor_max=floor,
                              per_voxel=dict(floor_median=floor, grid=grid),
                              pool_floors={str(p): float(1 / np.sqrt(n)) for p, n in zip(pools, counts, strict=True)}))
    if pack_license is not None:
        meta.update(pack_license=pack_license, pack_license_url=pack_license_url)
    arrays = {"position_integrals": rows, "comp_static": walk.compartment}
    if walk.bands is not None:
        from ..replay.bank import build_replay_pack
        legacy = build_replay_pack(walk.bands, id=id, license=license, citation=citation, provenance=provenance,
                                   position_container=None, pack_license=pack_license, pack_license_url=pack_license_url)
        arrays = {**legacy.arrays, **arrays}
        meta = {**legacy.meta, "requires": [*legacy.meta.get("requires", []), "position_integrals/1"],
                "walk_params": {**legacy.meta["walk_params"], "position_integrals": record},
                "compression": {**legacy.meta["compression"], "channels": {**legacy.meta["compression"]["channels"],
                                                                           "position_integrals": record}}}
    if out_path is not None:
        write_rpk(out_path, {name: values for name, values in arrays.items() if values is not None}, meta)
    from dmipy_replay import ReplayPack
    return ReplayPack(arrays, meta, source=out_path)
