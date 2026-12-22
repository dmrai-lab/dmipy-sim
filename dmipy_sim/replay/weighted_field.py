"""Native weighted-field encoding for coefficient walks.

A grouped channel binds the weight rule, ordered selection groups and full step table once.
Each window holds one packed code tensor and an escape list per group. Dense codes follow ordinary row order
and use the shared ordinary counter runs. Sparse groups share their selected row identities
across windows. A single selection uses the original weighted field tensor names and record.
"""

from copy import deepcopy
from hashlib import sha256

import numpy as np

from ..fields.salted import RULE_GROUPED, RULE_SALT_GROUP, check_sketch_record, sketch_columns
from ..fields.selections import check_group_rows, check_selections, selection_groups
from ..fields.weighted import FLOAT_RTOL, check_modes, check_sealed_lumen_field, host_components, weight_digest, weight_matrix
from .compression import SLICE_BYTES, field_step, pack_bits


CHANNEL = "weighted_field"
ROWS = f"{CHANNEL}_rows"
INDICES = f"{CHANNEL}_indices"
KEYS = f"{CHANNEL}_keys"
SEEDS = f"{CHANNEL}_seeds"
SHARED = (ROWS, INDICES, KEYS, SEEDS)
CODES = f"{CHANNEL}_codes"
ESCAPE_INDEX = f"{CODES}_escape_index"
ESCAPE_VALUE = f"{CODES}_escape_value"
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _splitmix64(x):
    """SplitMix64's finaliser on uint64 (wrapping arithmetic), elementwise."""
    x = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15)) & _M64
        x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M64
        x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M64
        return x ^ (x >> np.uint64(31))


def dither(seed, walker_index, window, shape):
    """The dither ``d`` ``(n, *shape)`` uniform in ``[-1/2, 1/2)`` of walkers ``walker_index`` ``(n,)`` (each walker's
    index in the walk's seed: ``first_walker + row``) in window ``window``: element ``e`` (the row-major index into
    ``shape``, i.e. ``(weight column, component, mode)``) of walker ``i`` is ``h / 2^53 - 1/2`` with ``h`` the top 53 bits
    of ``m(m(m(seed) ^ i) ^ (window 2^32 + e))``, ``m`` SplitMix64's finaliser. A counter hash: any walker's dither is
    computed alone, on the host or a device, whatever batch it was walked in. The seed can be a scalar or
    one uint64 per selected row."""
    n_el = int(np.prod(shape))
    seeds = np.asarray(seed)
    if seeds.ndim == 0:
        seeds = np.uint64(int(seeds) & int(_M64))
    h0 = _splitmix64(seeds)
    hw = _splitmix64(h0 ^ np.asarray(walker_index, np.uint64))                     # (n,)
    ctr = (np.uint64(int(window)) << np.uint64(32)) + np.arange(n_el, dtype=np.uint64)
    h = _splitmix64(hw[:, None] ^ ctr[None, :])
    u = (h >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 - 0.5
    return u.reshape((-1,) + tuple(shape))


def dither_attenuation(steps, weights):
    """Return the multiplier of exp(i phi) from independent subtractive dither.

    The multiplier per read is prod_k sinc(weights_k * steps_k / 2), with
    sinc(x) = sin(x) / x and sinc(0) = 1. Each unclipped coefficient error
    is uniform on the interval of width steps_k centred at zero.

    Steps are quantisation widths in coefficient units. Weights convert
    coefficients to phase, so weights_k * steps_k is in radians. The inputs
    broadcast with coefficients on the last axis and reads on leading axes.
    """
    half_phase_width = np.asarray(weights, np.float64) * np.asarray(steps, np.float64) / 2
    return np.prod(np.sinc(half_phase_width / np.pi), axis=-1)


def _ranges(host):
    if host.get("container") is not None:
        return [dict(modes=list(r["modes"]), bits=int(r["bits"])) for r in host["container"]]
    if host.get("bits") in (8, 16):
        return [{"modes": [0, int(host["K"])], "bits": int(host["bits"])}]
    raise ValueError("weighted_field requires an integer host field codec")


def _dither_seed(seed, generation):
    """A distinct counter seed for each successive re-projection of a stored walk."""
    if generation == 0:
        return seed
    return _splitmix64(_splitmix64(seed) ^ _splitmix64(np.uint64(generation)))


def _steps_digest(steps):
    return sha256(np.asarray(steps, dtype="<f8", order="C").tobytes()).hexdigest()


def _check_ranges(ranges, K):
    end = 0
    for entry in ranges:
        k0, k1 = entry["modes"]
        if k0 != end or not k0 < k1 <= K or not 3 <= entry["bits"] <= 16:
            raise ValueError("weighted_field.bits requires contiguous host mode ranges at depths 3 to 16")
        end = k1
    if end != K or K < 1:
        raise ValueError("weighted_field.bits must cover the stored mode band")


def plan_weighted_field(pilot_coeffs, host, *, seed, headroom=1.25, a_max_source="pilot_max_abs", max_step=None):
    """Plan a shared float64 step per weight column, component and mode.

    The pilot has shape (walkers, columns, 2, modes) and covers the host band.
    A pilot representing several windows may supply each walker's maximum magnitude across them.
    The host ranges supply the bit depths. An optional positive ``max_step`` in coefficient units,
    broadcastable to (columns, 2, modes), states a precision limit at those depths.
    The record's ``steps`` is a float64 array of shape (columns, 2, modes). Its SHA-256 covers
    little-endian float64 bytes in row-major order. The record applies to every shard and
    window of the plan.
    """
    K = int(host["K"])
    coeffs = np.asarray(pilot_coeffs)
    if coeffs.ndim != 4 or not len(coeffs) or not coeffs.shape[1] or coeffs.shape[2] != 2 or coeffs.shape[3] < K:
        raise ValueError("weighted_field.pilot requires nonempty (walkers, C, 2, modes) covering the host band")
    a_max = np.max(np.abs(np.asarray(coeffs[..., :K], dtype=np.float64)), axis=0)
    headroom = float(headroom)
    if not np.isfinite(headroom) or headroom < 1:
        raise ValueError("weighted_field.pilot.headroom must be finite and at least 1")
    with np.errstate(over="ignore"):
        reach = a_max * headroom
    if not np.isfinite(reach).all():
        raise ValueError("weighted_field.pilot requires finite coefficient magnitudes including headroom")
    bits = _ranges(host)
    _check_ranges(bits, K)
    steps = np.empty(a_max.shape, np.float64)
    budget = None
    if max_step is not None:
        try:
            budget = np.broadcast_to(np.asarray(max_step, np.float64), a_max.shape)
        except ValueError as exc:
            raise ValueError("weighted_field.pilot.max_step must broadcast to (C, 2, K)") from exc
        if not np.isfinite(budget).all() or np.any(budget <= 0):
            raise ValueError("weighted_field.pilot.max_step requires positive finite steps")
    for entry in bits:
        k0, k1 = entry["modes"]
        mode_range = slice(k0, k1)
        step = field_step(reach[..., mode_range], entry["bits"])
        if budget is not None:
            too_wide = np.argwhere(step > budget[..., mode_range])
            if too_wide.size:
                column, component, mode = too_wide[0]
                raise ValueError(f"weighted_field_bits: column {column}, component {component}, mode {k0 + mode} "
                                 f"in mode range [{k0}, {k1}) needs more than the host's {entry['bits']} bits")
        steps[..., mode_range] = step
    if not isinstance(a_max_source, str) or not a_max_source:
        raise ValueError("weighted_field.pilot.a_max_source requires a source description")
    largest = steps.max(axis=(1, 2))
    with np.errstate(over="ignore"):
        variance = (largest / np.sqrt(12)) ** 2
    if not np.isfinite(variance).all():
        raise ValueError("weighted_field.pilot produces a nonfinite step variance")
    return dict(steps=steps, bits=bits, steps_sha256=_steps_digest(steps),
                pilot=dict(seed=int(seed), n_walkers=len(coeffs), headroom=headroom,
                           a_max_source=a_max_source, a_max=a_max.tolist()),
                error=dict(derivation="step = headroom * a_max / (2**(bits - 1) - 1), with float32 tiny for zero",
                           bound_steps=0.5, variance_steps_squared=1.0 / 12.0,
                           per_column=[dict(half_step_max=float(half), variance_max=float(var))
                                       for half, var in zip(largest / 2, variance)]))


def _plan_steps(plan, C, K):
    for field in ("steps", "steps_sha256", "bits"):
        if field not in plan:
            raise ValueError(f"weighted_field.{field} is required")
    steps = np.asarray(plan["steps"], np.float64)
    if steps.shape != (C, 2, K) or not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("weighted_field.steps must contain positive finite steps with shape (C, 2, K)")
    if _steps_digest(steps) != plan["steps_sha256"]:
        raise ValueError("weighted_field.steps_sha256 does not match the stored steps")
    _check_ranges(plan["bits"], K)
    return steps


def _code_ranges(plan, C):
    """Mode slice, depth and starting bit of each range in the walker payload.

    Offset-binary codes are MSB first, ordered by range, column, component and mode.
    A partial final byte has zero low bits.
    """
    offset = 0
    for entry in plan["bits"]:
        k0, k1 = entry["modes"]
        bits = entry["bits"]
        yield slice(k0, k1), bits, offset
        offset += 2 * C * (k1 - k0) * bits


def _code_bytes(plan, C):
    return (sum(2 * C * (r["modes"][1] - r["modes"][0]) * r["bits"] for r in plan["bits"]) + 7) // 8


def _insert_codes(payload, packed, offset):
    byte, shift = divmod(offset, 8)
    width = packed.shape[1]
    payload[:, byte:byte + width] |= packed >> shift
    if shift:
        tail = payload[:, byte + 1:byte + width + 1]
        tail |= packed[:, :tail.shape[1]] << (8 - shift)


def _extract_codes(payload, offset, width):
    byte, shift = divmod(offset, 8)
    packed = payload[:, byte:byte + width]
    if shift:
        packed = packed << shift
        tail = payload[:, byte + 1:byte + width + 1]
        packed[:, :tail.shape[1]] |= tail >> (8 - shift)
    return packed


def encode_weighted_field(coeffs, host, plan, *, seed, walker_index, window, sample, reference):
    """Encode selected (walkers, C, 2, modes) with the pilot's steps and subtractive dither.

    Check up to four selected walkers' compact modes against independent host-shape accumulation.
    Return packed codes, exact float64 escapes and the descriptor specific to this window.
    """
    if sample.shape[0] == 0 and len(coeffs):
        raise ValueError("weighted_field requires a sample for the write-time map check")
    check_modes(host_components(sample), reference, "weighted_field_map")
    arrays, meta = _encode_modes(coeffs, host, plan, seed=seed, walker_index=walker_index, window=window, generation=0)
    meta["map_check"] = dict(sample_rows=int(sample.shape[0]), relative_to_row_peak=FLOAT_RTOL)
    return arrays, meta


def _encode_modes(coeffs, host, plan, *, seed, walker_index, window, generation):
    K = int(host["K"])
    if coeffs.ndim != 4 or coeffs.shape[1] < 1 or coeffs.shape[-2] != 2 or not 1 <= K <= coeffs.shape[-1]:
        raise ValueError("weighted_field requires (selected, C, 2, modes) covering the host band")
    n, C = coeffs.shape[:2]
    walker_index = np.asarray(walker_index)
    if walker_index.shape != (n,) or np.shape(seed) not in ((), (n,)):
        raise ValueError("weighted_field requires original walker indices and seeds")
    host_ranges = _ranges(host)
    if len(plan["bits"]) != len(host_ranges) or any(
        p["modes"] != h["modes"] or p["bits"] > h["bits"] for p, h in zip(plan["bits"], host_ranges)
    ):
        raise ValueError("weighted_field_plan: a new plan is required for these host mode ranges and bits")
    steps = _plan_steps(plan, C, K)
    pilot = plan["pilot"]
    a_max = np.asarray(pilot["a_max"], np.float64)
    if (a_max.shape != steps.shape or not np.isfinite(a_max).all() or np.any(a_max < 0)
            or not np.isfinite(pilot["headroom"]) or pilot["headroom"] < 1):
        raise ValueError("weighted_field.pilot requires finite nonnegative maxima and finite headroom of at least 1")
    with np.errstate(over="ignore"):
        admitted = a_max * pilot["headroom"]
    if not np.isfinite(admitted).all():
        raise ValueError("weighted_field.pilot requires finite coefficient magnitudes including headroom")
    payload = np.zeros((n, _code_bytes(plan, C)), dtype=np.uint8)
    escape_indices, escape_values = [], []
    # Packing expands each code's bits in a uint32 temporary.
    chunk = max(1, SLICE_BYTES // (4 * max(r["bits"] for r in plan["bits"]) * C * 2 * K))
    counter_seed = _dither_seed(seed, generation)
    for a in range(0, n, chunk):
        rows = slice(a, a + chunk)
        x = np.asarray(coeffs[rows, ..., :K], dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("weighted_field coefficients must be finite")
        u = dither(counter_seed if np.ndim(counter_seed) == 0 else counter_seed[rows], walker_index[rows], window, (C, 2, K))
        for modes, bits, offset in _code_ranges(plan, C):
            lim = 2 ** (bits - 1) - 1
            values = x[..., modes]
            step = steps[..., modes]
            maximum = admitted[..., modes]
            maximum = np.where(maximum == 0, step * lim, maximum)
            with np.errstate(over="ignore"):
                q = np.rint(values / step + u[..., modes])
            overflow = (np.abs(q) > lim) | (np.abs(values) > maximum)
            if np.any(overflow):
                keys = np.argwhere(overflow).astype(np.int64, copy=False)
                keys[:, 0] += a
                keys[:, 3] += modes.start
                escape_indices.append(keys)
                escape_values.append(values[overflow])
                q[overflow] = -2 ** (bits - 1)
            codes = q.astype(np.int32) + 2 ** (bits - 1)
            _insert_codes(payload[rows], pack_bits(codes.reshape(len(x), -1), bits), offset)
    indices = np.empty((0, 4), np.int64)
    exact = np.empty(0, np.float64)
    if escape_indices:
        indices = np.concatenate(escape_indices)
        order = np.lexsort(indices.T[::-1])
        indices = indices[order]
        exact = np.concatenate(escape_values)[order]
    counter = dict(kind="subtractive_rpdf", window=int(window), hash="splitmix64", generation=int(generation))
    if np.ndim(seed) == 0:
        counter["seed"] = int(seed)
    return {CODES: payload, ESCAPE_INDEX: indices, ESCAPE_VALUE: exact}, dict(
        C=C, K=K, T=host["T"], components=["real", "imag"], dither=counter, escapes=len(exact))


def encode_walk_field(walk, host, plan, *, window):
    """Encode one window's weighted code tensors and return its descriptor."""
    if len(walk.weighted_groups) > 1:
        arrays, channel = encode_walk_groups(walk.window(window), host, plan)
        return {k: v for k, v in arrays.items() if not is_weighted_shared(k)}, channel["windows"][0]
    if walk.weighted_field_sample is None or walk.weighted_field_reference is None:
        raise ValueError("weighted_field_map: weighted field requires a write-time sample and reference")
    weights = walk.work[CHANNEL]
    _check_sketch(weights)
    counter_window = int(walk.block["window"]["index"]) if "window" in walk.block else window
    arrays, meta = encode_weighted_field(walk.weighted_field_coeffs[:, window], host, plan,
                                         seed=walk_seeds(walk), walker_index=walk.weighted_field_indices, window=counter_window,
                                         sample=walk.weighted_field_sample[:, window],
                                         reference=walk.weighted_field_reference[:, window])
    return arrays, dict(meta, weights=weights)


def _group_name(index, name):
    return f"{CHANNEL}_g{index}_{name[len(CHANNEL) + 1:]}"


def _group_plan(plan, columns):
    steps = np.asarray(plan["steps"], np.float64)[columns]
    pilot = dict(plan["pilot"], a_max=np.asarray(plan["pilot"]["a_max"], np.float64)[columns])
    return dict(plan, steps=steps, steps_sha256=_steps_digest(steps), pilot=pilot)


def _window_prefix(window):
    return "" if window == 0 else f"s{window}/"


def group_columns(meta):
    """Map each full-matrix column to its (zero-based group index, dense flag) in a pack."""
    channel = descriptor(meta)
    if channel is None:
        return {}
    if "groups" not in channel:
        return {c: (0, False) for c in range(channel["windows"][0]["C"])}
    return {c: (i, group["dense"]) for i, group in enumerate(_check_groups(channel)) for c in group["columns"]}


def _check_groups(channel):
    groups = channel["groups"]
    weights = channel["weights"]
    layout = [dict(columns=g["columns"], selector=g["selector"]) for g in groups]
    selection_groups(layout, weights["shape"][1], partition=weights["partition"])
    if any(g["dense"] is not (g["selector"] == "all") for g in groups):
        raise ValueError("weighted_field.group_layout: dense flag must agree with the selector")
    check_selections(channel, groups)
    return groups


def counter_rows(channel):
    """Expand ordinary row counter runs into uint64 walker indices and seeds in stored order."""
    runs = channel["ordinary_counter_runs"]
    if not runs:
        return np.empty(0, np.uint64), np.empty(0, np.uint64)
    if any(not all(type(value) is int for value in (seed, first, count)) or not 0 <= seed <= int(_M64)
           or first < 0 or count <= 0 or first + count > 2**64 for seed, first, count in runs):
        raise ValueError(f"{CHANNEL}.ordinary_counter_runs requires valid seed, first walker and count records")
    seeds, first, counts = np.asarray(runs, np.uint64).T
    counts = counts.astype(np.intp)
    starts = np.cumsum(counts, dtype=np.uint64) - counts.astype(np.uint64)
    indices = np.arange(int(counts.sum()), dtype=np.uint64) + np.repeat(first - starts, counts)
    return indices, np.repeat(seeds, counts)


def counter_runs(indices, seeds):
    """Encode the ordinary row order as contiguous (seed, first walker, count) runs."""
    if not len(indices):
        return []
    seeds = np.broadcast_to(np.asarray(seeds, np.uint64), np.shape(indices))
    cuts = np.r_[0, np.flatnonzero((seeds[1:] != seeds[:-1]) | (np.diff(indices) != 1)) + 1, len(indices)]
    return [[int(seeds[a]), int(indices[a]), int(b - a)] for a, b in zip(cuts[:-1], cuts[1:])]


def join_counter_runs(channels):
    """Concatenate ordinary row counter runs, coalescing adjacent ranges of one seed."""
    joined = []
    for channel in channels:
        for seed, first, count in channel["ordinary_counter_runs"]:
            if joined and seed == joined[-1][0] and first == joined[-1][1] + joined[-1][2]:
                joined[-1][2] += count
            else:
                joined.append([seed, first, count])
    return joined


def encode_walk_groups(walk, host, plan, *, expected_weights=None, sealed_lumens=None):
    """Encode every weighted window and return its tensors and pack channel descriptor."""
    weights = walk.work[CHANNEL]
    if expected_weights is not None:
        check_weight_rule({"weights": weights}, expected_weights, field=walk.field_basis, sealed_lumens=sealed_lumens)
    elif sealed_lumens is not None:
        raise ValueError("sealed_lumen_field requires expected_field_weights")
    channel = deepcopy(plan)
    channel["steps"] = np.asarray(channel["steps"], dtype=np.float64).tolist()
    channel["windows"] = []
    if len(walk.weighted_groups) <= 1:
        arrays = {ROWS: walk.weighted_field_rows, INDICES: walk.weighted_field_indices,
                  KEYS: walk.weighted_field_keys, SEEDS: walk_seeds(walk)}
        for window in range(walk.n_windows):
            tensors, meta = encode_walk_field(walk, host, plan, window=window)
            arrays.update({_window_prefix(window) + k: v for k, v in tensors.items()})
            channel["windows"].append(meta)
        return arrays, channel

    channel["weights"] = {k: v for k, v in weights.items() if k != "selections_digest"}
    channel["selections_digest"] = weights["selections_digest"]
    channel["groups"] = [{key: g[key] for key in ("columns", "selector", "dense")} for g in walk.weighted_groups]
    groups = _check_groups(channel)
    _check_sketch(weights)
    K, C = int(host["K"]), weights["shape"][1]
    _plan_steps(plan, C, K)
    seed = int(walk.seed) & int(_M64)
    arrays = {}
    if any(g["dense"] for g in groups):
        indices = walk.ordinary_walker_indices()
        channel["ordinary_counter_runs"] = counter_runs(indices, seed)
    windows = [[] for _ in range(walk.n_windows)]
    for i, group in enumerate(walk.weighted_groups):
        check_group_rows(group, walk.n_walkers)
        if group["dense"]:
            seeds, walker_index = seed, indices
        else:
            walker_index = group["indices"]
            seeds = np.full(len(walker_index), seed, np.uint64)
            arrays.update({_group_name(i, name): value for name, value in
                           zip(SHARED, (group["rows"], walker_index, group["keys"], seeds))})
        group_plan = _group_plan(plan, group["columns"])
        if "sample" not in group or "reference" not in group:
            raise ValueError(f"weighted_field_map: group {i} requires a write-time sample and reference")
        for window, records in enumerate(windows):
            counter_window = int(walk.block["window"]["index"]) if "window" in walk.block else window
            try:
                tensors, record = encode_weighted_field(
                    group["coeffs"][:, window], host, group_plan, seed=seeds, walker_index=walker_index,
                    window=counter_window, sample=group["sample"][:, window], reference=group["reference"][:, window])
            except ValueError as exc:
                raise ValueError(f"weighted_field group {i}: {exc}") from exc
            record["dither"].pop("seed", None)
            arrays.update({_window_prefix(window) + _group_name(i, name): value for name, value in tensors.items()})
            records.append(record)
    channel["windows"] = [dict(C=C, K=K, T=host["T"], groups=records) for records in windows]
    return arrays, channel


def walk_seeds(walk):
    """The uint64 dither seeds in selected row order."""
    return np.full(len(walk.weighted_field_indices), int(walk.seed) & int(_M64), np.uint64)


def _check_sketch(weights):
    return _sketch_rule(weights)[0]


def _sketch_rule(weights):
    """The recorded sketch columns and their rule (``((), None)`` without a sketch)."""
    if "sketch" not in weights and "sketch_columns" not in weights and "sketch_sha256" not in weights:
        return (), None
    sketch = weights.get("sketch")
    if not isinstance(sketch, dict):
        raise ValueError("weighted_field.sketch.spec requires canonical rule JSON")
    width = weights["shape"][1]
    columns = sketch_columns(weights.get("sketch_columns"), width)
    if sketch.get("rule") == RULE_SALT_GROUP:
        digest = weights.get("sketch_sha256")
        if not isinstance(digest, str):
            raise ValueError("weighted_field.sketch_sha256 requires the digest of the salt group record and columns")
        return columns, check_sketch_record(sketch, columns, width, sketch_sha256=digest)
    if not isinstance(sketch.get("spec"), str):
        raise ValueError("weighted_field.sketch.spec requires canonical rule JSON")
    spec = sketch["spec"]
    if sha256(spec.encode()).hexdigest() != sketch.get("spec_sha256"):
        raise ValueError("weighted_field.sketch.spec_sha256 does not match the stored spec")
    return columns, check_sketch_record(sketch, columns, width)


def check_weight_rule(meta, expected_weights, *, field=None, sealed_lumens=None):
    """Verify the fixed matrix digest, any sketch spec digest and any analytic sealed-lumen evidence.

    Supply the full source-ordered matrix: under ``salted-hash/1`` with zero placeholders in the sketch columns, its
    digest covering only the fixed (moment) columns. Under ``salted-hash/2`` and ``salted-hash/3`` the sketch columns
    carry source quartile masks and the digest covers the whole matrix. Evidence consists of positions in metres,
    owning source indices and compact fields for the fixed columns.
    """
    weights = meta["weights"]
    columns, rule = _sketch_rule(weights)
    grouped = rule in (RULE_GROUPED, RULE_SALT_GROUP)
    if columns:
        expected_weights = weight_matrix(expected_weights)
        if grouped and list(expected_weights.shape) != weights["shape"]:
            label = "group" if rule == RULE_GROUPED else "source quartile"
            raise ValueError(f"weighted_field_weights: expected the recorded shape with the {rule} {label} masks")
        if not grouped and (list(expected_weights.shape) != weights["shape"] or np.any(expected_weights[:, columns] != 0)):
            raise ValueError("weighted_field_weights: expected the recorded shape and zero sketch columns")
    if weight_digest(expected_weights, sketch_columns=() if grouped else columns) != weights["sha256"]:
        raise ValueError("weighted_field_weights: the re-derived weights do not match the recorded digest")
    if sealed_lumens is not None:
        if field is None:
            raise ValueError("weighted_field_pore: sealed-lumen evidence requires the source field")
        if columns:
            expected_weights = np.delete(expected_weights, columns, axis=1)
            if not expected_weights.shape[1]:
                raise ValueError("weighted_field_pore: sealed-lumen evidence requires fixed columns")
        positions, sources, compact = sealed_lumens
        check_sealed_lumen_field(field, positions, sources, expected_weights, compact)


def decode_weighted_field(arrays, channel, *, walker_index=None, expected_weights, window=0, group=0,
                          expected_selections=None, field=None, sealed_lumens=None):
    """Decode one group's (rows, columns, 2, modes) and verify its recorded rules.

    Pass the full tensor mapping or the tensors of the requested window without their window prefix.
    Grouped packs supply the counters from their ordinary row runs or sparse tensors. A legacy
    pack accepts its selected walker indices explicitly or reads them from the stored tensor.
    Supply ``expected_selections`` to verify the digest against an independently supplied layout.
    Zero codes decode to the exact float64 escape values.
    """
    meta = channel["windows"][window]
    grouped = "groups" in channel
    check_weight_rule(channel if grouped else meta, expected_weights, field=field, sealed_lumens=sealed_lumens)
    if expected_selections is not None:
        check_selections(channel if grouped else meta["weights"], expected_selections)
    if not grouped:
        if group != 0:
            raise IndexError("weighted_field: legacy packs have only group 0")
        tensors = _window_codes(arrays, window, CODES)
        if "seed" not in meta["dither"]:
            tensors[SEEDS] = arrays[SEEDS]
        return _decode_modes(tensors, channel, meta, arrays[INDICES] if walker_index is None else walker_index)
    groups = _check_groups(channel)
    if not 0 <= group < len(groups):
        raise IndexError(f"weighted_field: group {group} is outside the stored layout")
    _plan_steps(channel, meta["C"], meta["K"])
    return _decode_group(arrays, channel, window, group, walker_index)[0]


def _window_codes(arrays, window, name):
    window_name = _window_prefix(window) + name
    stored = window_name if window_name in arrays else name
    tensors = {CODES: arrays[stored]}
    tensors.update({key: arrays[stored + suffix] for key, suffix in
                    ((ESCAPE_INDEX, "_escape_index"), (ESCAPE_VALUE, "_escape_value"))
                    if stored + suffix in arrays})
    return tensors


def _decode_group(arrays, channel, window, group, walker_index=None):
    layout = channel["groups"][group]
    meta = channel["windows"][window]["groups"][group]
    if layout["dense"]:
        indices, seeds = counter_rows(channel)
    else:
        indices, seeds = (np.asarray(arrays[_group_name(group, field)]) for field in (INDICES, SEEDS))
    if walker_index is not None and not np.array_equal(walker_index, indices):
        raise ValueError(f"weighted_field: group {group} walker indices differ from the stored counters")
    tensors = _window_codes(arrays, window, _group_name(group, CODES))
    tensors[SEEDS] = seeds
    modes = _decode_modes(tensors, _group_plan(channel, layout["columns"]), meta, indices)
    return modes, indices, seeds


def _escape_list(arrays, name, meta, shape):
    index_name, value_name = f"{name}_escape_index", f"{name}_escape_value"
    if "escapes" not in meta and index_name not in arrays and value_name not in arrays:
        return np.empty((0, 4), np.int64), np.empty(0, np.float64)
    count = meta.get("escapes")
    indices, values = (np.asarray(arrays.get(key)) for key in (index_name, value_name))
    if (type(count) is not int or count < 0 or indices.shape != (count, 4) or values.shape != (count,)
            or indices.dtype != np.int64 or values.dtype != np.float64):
        raise ValueError("weighted_field_escape_count_mismatch: expected int64 (E, 4) and float64 (E,) tensors")
    if len(indices):
        order = np.lexsort(indices.T[::-1])
        if np.any(order != np.arange(len(indices))) or np.any(np.all(indices[1:] == indices[:-1], axis=1)):
            raise ValueError("weighted_field_escape_order: keys must be strictly increasing")
        if np.any((indices < 0) | (indices >= shape)):
            raise ValueError("weighted_field_escape_unused: a key is outside the code tensor")
    if not np.isfinite(values).all():
        raise ValueError("weighted_field_escape_nonfinite: escape values must be finite")
    return indices, values


def _decode_modes(arrays, plan, meta, walker_index):
    from dmipy_replay.replay.compression import unpack_bits

    record = meta["dither"]
    if record["kind"] != "subtractive_rpdf" or record["hash"] != "splitmix64":
        raise ValueError("weighted_field: unsupported dither record")
    n = len(walker_index)
    C, K = int(meta["C"]), int(meta["K"])
    steps = _plan_steps(plan, C, K)
    payload = np.asarray(arrays[CODES])
    if payload.shape != (n, _code_bytes(plan, C)) or payload.dtype != np.uint8:
        raise ValueError(f"{CODES} does not match the fixed table and selected row count")
    keys, values = _escape_list(arrays, CODES, meta, (n, C, 2, K))
    out = np.empty((n, C, 2, K), np.float64)
    chunk = max(1, SLICE_BYTES // (8 * C * 2 * K))
    seed = record["seed"] if "seed" in record else arrays[SEEDS]
    counter_seed = _dither_seed(seed, record["generation"])
    walker_index = np.asarray(walker_index)
    escape_rows = np.ascontiguousarray(keys[:, 0])
    for a in range(0, n, chunk):
        rows = slice(a, a + chunk)
        decoded = out[rows]
        sentinels = np.empty(decoded.shape, dtype=bool)
        for modes, bits, offset in _code_ranges(plan, C):
            count = 2 * C * (modes.stop - modes.start)
            packed = _extract_codes(payload[rows], offset, (count * bits + 7) // 8)
            codes = unpack_bits(packed, bits, count).reshape(-1, C, 2, modes.stop - modes.start)
            sentinels[..., modes] = codes == 0
            decoded[..., modes] = codes.astype(np.int32) - 2 ** (bits - 1)
        first, end = np.searchsorted(escape_rows, (a, a + chunk))
        row, column, component, mode = keys[first:end].T
        locations = (row - a, column, component, mode)
        if not sentinels[locations].all():
            raise ValueError("weighted_field_escape_unused: an escape key has a nonzero code")
        if np.count_nonzero(sentinels) != end - first:
            raise ValueError("weighted_field_escape_missing: a zero code has no escape entry")
        u = dither(counter_seed if np.ndim(counter_seed) == 0 else counter_seed[rows],
                   walker_index[rows], record["window"], (C, 2, K))
        coded = ~sentinels
        np.subtract(decoded, u, out=decoded, where=coded)
        np.multiply(decoded, steps, out=decoded, where=coded)
        decoded[locations] = values[first:end]
    return out


def is_weighted_tensor(name):
    """Whether a pack tensor belongs to a weighted group, in any window."""
    return name.rsplit("/", 1)[-1].startswith(CHANNEL + "_")


def is_weighted_rows(name):
    """Whether a tensor maps selected rows to ordinary rows."""
    return is_weighted_tensor(name) and name.endswith("_rows")


def is_weighted_shared(name):
    """Whether a tensor holds weighted row identities shared by all windows."""
    return is_weighted_tensor(name) and name.endswith(("_rows", "_indices", "_keys", "_seeds"))


def escape_code_name(name):
    """Return the packed code tensor name for a weighted escape tensor, or None."""
    for suffix in ("_escape_index", "_escape_value"):
        if is_weighted_tensor(name) and name.endswith("_codes" + suffix):
            return name.removesuffix(suffix)
    return None


def state_escape_requirement(meta, tensors, *, shape_of=None, recompute=False):
    """State the exact-value feature on a header with a nonempty escape tensor.

    Tensor storage may be an array, a list of array pieces, or a column
    descriptor when its shape is supplied by shape_of. A projection that
    discards tensors sets recompute to clear a stale escape declaration.
    """
    def has_rows(tensor):
        if shape_of is not None:
            return bool(shape_of(tensor)[0])
        pieces = tensor if isinstance(tensor, list) else (tensor,)
        return any(len(piece) for piece in pieces)

    escaped = any(has_rows(tensor) for name, tensor in tensors.items()
                  if escape_code_name(name) is not None and tensor is not None)
    if not escaped and not recompute:
        return
    from dmipy_replay.replay.features import REQUIRES, WEIGHTED_FIELD_ESCAPE_CONTRACT, WEIGHTED_FIELD_ESCAPES

    requires = meta.get(REQUIRES, [])
    if not isinstance(requires, list) or not all(isinstance(item, str) for item in requires):
        raise ValueError("requires_invalid: expected a list of feature names")
    if escaped:
        meta[REQUIRES] = list(dict.fromkeys([*requires, WEIGHTED_FIELD_ESCAPES]))
        meta[WEIGHTED_FIELD_ESCAPE_CONTRACT] = True
    else:
        meta.pop(WEIGHTED_FIELD_ESCAPE_CONTRACT, None)
        if WEIGHTED_FIELD_ESCAPES in requires:
            rest = [item for item in requires if item != WEIGHTED_FIELD_ESCAPES]
            if rest:
                meta[REQUIRES] = rest
            else:
                del meta[REQUIRES]


def code_records(channel):
    """Yield the packed code tensor name and descriptor for every window and group."""
    for w, window in enumerate(channel["windows"]):
        prefix = _window_prefix(w)
        if "groups" in channel:
            for i, record in enumerate(window["groups"]):
                yield prefix + _group_name(i, CODES), record
        else:
            yield prefix + CODES, window


def sparse_axes(channel):
    """Map each sparse tensor name to the rows tensor defining its selected axis."""
    if channel is None:
        return {}
    if "groups" not in channel:
        return dict.fromkeys((*SHARED, *(_window_prefix(w) + CODES for w in range(len(channel["windows"])))), ROWS)
    axes = {}
    for i, group in enumerate(channel["groups"]):
        if not group["dense"]:
            rows = _group_name(i, ROWS)
            axes.update({_group_name(i, name): rows for name in SHARED})
            axes.update({_window_prefix(w) + _group_name(i, CODES): rows for w in range(len(channel["windows"]))})
    return axes


def ordinary_tensors(arrays):
    """The ordinary pack tensors for readers whose row axis contains every walker."""
    if not any(is_weighted_tensor(k) for k in arrays):
        return arrays
    return {k: v for k, v in arrays.items() if not is_weighted_tensor(k)}


def descriptor(meta):
    """The weighted descriptor shared by the pack's windows, or None for an ordinary pack."""
    return (meta["compression"].get("channels") or {}).get(CHANNEL)


def descriptors(meta):
    """The window records in stored order, or an empty list for an ordinary pack."""
    channel = descriptor(meta)
    return [] if channel is None else channel["windows"]


def identity(meta):
    """The fixed matrix, sketch rule, selector and exact fixed-table digest shared by every window."""
    channel = descriptor(meta)
    if channel is None:
        return None
    windows = channel["windows"]
    first = windows[0]
    _plan_steps(channel, first["C"], first["K"])
    if any((w["C"], w["K"]) != (first["C"], first["K"]) for w in windows[1:]):
        raise ValueError(f"{CHANNEL}.steps must cover every window")
    if "groups" in channel:
        weights = channel["weights"]
        _check_sketch(weights)
        return dict(weights=weights, steps_sha256=channel["steps_sha256"], bits=channel["bits"],
                    groups=channel["groups"], selections_digest=channel["selections_digest"])
    weights = first["weights"]
    for field in ("sha256", "shape", "partition", "selector"):
        if field not in weights or any(w["weights"].get(field) != weights[field] for w in windows[1:]):
            raise ValueError(f"{CHANNEL}.weights.{field} must agree across windows")
    for field in ("sketch", "sketch_columns", "sketch_sha256"):
        if any(w["weights"].get(field) != weights.get(field) for w in windows[1:]):
            raise ValueError(f"{CHANNEL}.weights.{field} must agree across windows")
    _check_sketch(weights)
    return dict(weights=weights, steps_sha256=channel["steps_sha256"], bits=channel["bits"])


def check_identity(expected, actual, *, where):
    """Refuse a different sparse matrix, selector or fixed table, naming the differing field."""
    if expected is None or actual is None:
        if expected != actual:
            raise ValueError(f"{where} differs in {CHANNEL} presence")
        return
    a, b = expected.get("groups", ()), actual.get("groups", ())
    if [(g["columns"], g["dense"]) for g in a] != [(g["columns"], g["dense"]) for g in b]:
        raise ValueError(f"{where} differs in {CHANNEL}.group_layout")
    if [g["selector"] for g in a] != [g["selector"] for g in b]:
        raise ValueError(f"{where} differs in {CHANNEL}.selector")
    if expected.get("selections_digest") != actual.get("selections_digest"):
        raise ValueError(f"{where} differs in {CHANNEL}.selections_digest")
    for field in ("sha256", "shape", "partition", "selector", "sketch", "sketch_columns", "sketch_sha256",
                  "selections_digest"):
        if expected["weights"].get(field) != actual["weights"].get(field):
            raise ValueError(f"{where} differs in {CHANNEL}.weights.{field}")
    for field in ("steps_sha256", "bits"):
        if expected[field] != actual[field]:
            raise ValueError(f"{where} differs in {CHANNEL}.{field}")


def weighted_tensors(arrays, meta, n_walkers):
    """Validate and return tensors for the ordinary and selected weighted row axes."""
    tensors = {k: v for k, v in arrays.items() if is_weighted_tensor(k)}
    channel = descriptor(meta)
    if channel is None:
        if tensors:
            raise ValueError(f"{CHANNEL} tensors require a channel descriptor")
        return {}
    windows = channel["windows"]
    grouped = "groups" in channel
    groups = _check_groups(channel) if grouped else [dict(dense=False, columns=list(range(windows[0]["C"])))]
    expected = set()
    for i, group in enumerate(groups):
        names = {name: _group_name(i, name) if grouped else name for name in (*SHARED, CODES)}
        count = n_walkers
        if group["dense"]:
            if sum(run[2] for run in channel["ordinary_counter_runs"]) != count:
                raise ValueError(f"{CHANNEL}.ordinary_counter_runs must cover every ordinary row")
        else:
            expected.update(names[name] for name in SHARED)
            if names[ROWS] not in tensors:
                raise ValueError(f"{names[ROWS]} is required for the selected row axis")
            rows = np.asarray(tensors[names[ROWS]])
            if (rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0)
                    or np.any(rows >= n_walkers) or np.any(rows[1:] <= rows[:-1])):
                raise ValueError(f"{names[ROWS]} must be unique, increasing and within the ordinary row range")
            count = len(rows)
            keys = np.asarray(tensors.get(names[KEYS]))
            if keys.shape != (count, 2) or keys.dtype != np.uint32:
                raise ValueError(f"{names[KEYS]} requires two uint32 key words per selected row")
            for field in (INDICES, SEEDS):
                name = names[field]
                value = np.asarray(tensors.get(name))
                if value.shape != (count,) or value.dtype.kind not in "iu":
                    raise ValueError(f"{name} requires one integer per selected row")
        width = _code_bytes(channel, len(group["columns"]))
        for w in range(len(windows)):
            name = _window_prefix(w) + names[CODES]
            expected.add(name)
            value = tensors.get(name)
            if value is None or value.shape != (count, width) or value.dtype != np.uint8:
                raise ValueError(f"{name} must hold {width} code bytes per row")
    for name, record in code_records(channel):
        index_name, value_name = f"{name}_escape_index", f"{name}_escape_value"
        _escape_list(tensors, name, record, (len(tensors[name]), record["C"], 2, record["K"]))
        if "escapes" in record:
            expected.update((index_name, value_name))
    if set(tensors) != expected:
        differing = ", ".join(sorted(set(tensors) ^ expected))
        raise ValueError(f"{CHANNEL} tensors differ from the descriptor: {differing}")
    return tensors


def merge_weighted_tensors(parts, channel, sizes):
    """Join checked shard tensors, rebasing each escape row within its concatenated code tensor."""
    merged = {}
    for name in parts[0]:
        if escape_code_name(name) is not None:
            continue
        pieces = [part[name] for part in parts]
        if len({(piece.shape[1:], piece.dtype) for piece in pieces}) != 1:
            raise ValueError(f"the shards differ in weighted tensor {name!r} shape or dtype")
        if is_weighted_rows(name):
            pieces = [np.asarray(piece, np.int64) + offset for piece, offset in
                      zip(pieces, np.cumsum([0, *sizes[:-1]]))]
        merged[name] = pieces
    for name, record in code_records(channel):
        index_name, value_name = f"{name}_escape_index", f"{name}_escape_value"
        if not any(index_name in part for part in parts):
            continue
        indices = []
        values = []
        offset = 0
        for part in parts:
            if index_name in part:
                keys = np.asarray(part[index_name]).copy()
                keys[:, 0] += offset
                indices.append(keys)
                values.append(part[value_name])
            offset += len(part[name])
        record["escapes"] = sum(len(keys) for keys in indices)
        merged[index_name], merged[value_name] = indices, values
    return merged


def reproject(pack, host, matrix, *, window):
    """Reproject the parent's selected modes onto a new window, retaining the original row identities."""
    plan = descriptor(pack.meta)
    windows = plan["windows"]
    if len(windows) == 1:
        parent = windows[0]
    else:
        parent = windows[pack.meta["provenance"]["window"]["index"]]
    arrays = pack.arrays
    if "groups" in plan:
        _check_groups(plan)
        _plan_steps(plan, parent["C"], parent["K"])
        tensors = {k: v for k, v in arrays.items() if is_weighted_shared(k)}
        records = []
        parent_window = 0 if len(windows) == 1 else pack.meta["provenance"]["window"]["index"]
        for i, layout in enumerate(plan["groups"]):
            modes, indices, seeds = _decode_group(arrays, plan, parent_window, i)
            projected = np.einsum("jk,wcrk->wcrj", matrix, modes)
            previous = parent["groups"][i]
            encoded, record = _encode_modes(projected, host, _group_plan(plan, layout["columns"]), seed=seeds,
                                            walker_index=indices, window=window,
                                            generation=int(previous["dither"]["generation"]) + 1)
            tensors.update({_group_name(i, name): value for name, value in encoded.items()})
            records.append(dict(record, map_check=previous["map_check"]))
        return tensors, dict(plan, windows=[dict(parent, T=host["T"], groups=records)])
    indices, seeds = np.asarray(arrays[INDICES]), np.asarray(arrays[SEEDS])
    modes = _decode_modes(arrays, plan, parent, indices)
    projected = np.einsum("jk,wcrk->wcrj", matrix, modes)
    generation = int(parent["dither"]["generation"]) + 1
    tensors, meta = _encode_modes(projected, host, plan, seed=seeds, walker_index=indices, window=window, generation=generation)
    tensors.update({name: arrays[name] for name in SHARED})
    meta["weights"] = parent["weights"]
    meta["map_check"] = parent["map_check"]
    return tensors, dict(plan, windows=[meta])
