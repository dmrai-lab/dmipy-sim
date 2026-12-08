"""Native sparse weighted-field encoding for coefficient walks."""

from hashlib import sha256

import numpy as np

from ..fields.salted import sketch_columns, sketch_record
from ..fields.weighted import FLOAT_RTOL, check_modes, check_sealed_lumen_field, host_components, weight_digest, weight_matrix
from .compression import SLICE_BYTES, field_step, pack_bits


CHANNEL = "weighted_field"
ROWS = f"{CHANNEL}_rows"
INDICES = f"{CHANNEL}_indices"
KEYS = f"{CHANNEL}_keys"
SEEDS = f"{CHANNEL}_seeds"
SHARED = (ROWS, INDICES, KEYS, SEEDS)
CODES = f"{CHANNEL}_codes"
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
    Return the code tensor and the descriptor specific to this window.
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
                row, column, component, k = np.unravel_index(overflow.argmax(), overflow.shape)
                mode = modes.start + k
                peak = a_max[column, component, mode]
                factor = abs(float(values[row, column, component, k])) / float(peak) if peak else np.inf
                raise ValueError(f"weighted_field_overflow: walker {walker_index[a + row]}, column {column}, "
                                 f"component {component}, mode {mode} in mode range [{modes.start}, {modes.stop}), "
                                 f"|coefficient| / pilot a_max = {factor:.9g}. A new plan is required")
            codes = q.reshape(len(x), -1).astype(np.int32) + 2 ** (bits - 1)
            _insert_codes(payload[rows], pack_bits(codes, bits), offset)
    counter = dict(kind="subtractive_rpdf", window=int(window), hash="splitmix64", generation=int(generation))
    if np.ndim(seed) == 0:
        counter["seed"] = int(seed)
    return {CODES: payload}, dict(C=C, K=K, T=host["T"], components=["real", "imag"], dither=counter)


def encode_walk_field(walk, host, plan, *, window):
    """Encode one window and bind the selected rows, stable walker indices and weight digest."""
    if len(walk.weighted_groups) > 1:
        raise ValueError("weighted_groups: multiple selection groups require grouped field storage")
    weights = walk.work[CHANNEL]
    _check_sketch(weights)
    counter_window = int(walk.block["window"]["index"]) if "window" in walk.block else window
    arrays, meta = encode_weighted_field(walk.weighted_field_coeffs[:, window], host, plan,
                                         seed=walk_seeds(walk), walker_index=walk.weighted_field_indices, window=counter_window,
                                         sample=walk.weighted_field_sample[:, window],
                                         reference=walk.weighted_field_reference[:, window])
    return arrays, dict(meta, weights=weights)


def walk_seeds(walk):
    """The uint64 dither seeds in selected row order."""
    return np.full(len(walk.weighted_field_indices), int(walk.seed) & int(_M64), np.uint64)


def _check_sketch(weights):
    if "sketch" not in weights and "sketch_columns" not in weights:
        return ()
    sketch = weights.get("sketch")
    if not isinstance(sketch, dict) or not isinstance(sketch.get("spec"), str):
        raise ValueError("weighted_field.sketch.spec requires canonical rule JSON")
    spec = sketch["spec"]
    if sha256(spec.encode()).hexdigest() != sketch.get("spec_sha256"):
        raise ValueError("weighted_field.sketch.spec_sha256 does not match the stored spec")
    width = weights["shape"][1]
    columns = sketch_columns(weights.get("sketch_columns"), width)
    if spec != sketch_record(columns, width)["sketch"]["spec"]:
        raise ValueError("weighted_field.sketch.spec does not match the canonical rule for these columns")
    return columns


def check_weight_rule(meta, expected_weights, *, field=None, sealed_lumens=None):
    """Verify the fixed matrix digest, any sketch spec digest and any analytic sealed-lumen evidence.

    Supply the full source-ordered matrix with zero placeholders in sketch columns. Its digest covers
    only the fixed (moment) columns. Evidence consists of positions in metres, owning source indices
    and compact fields for the fixed columns.
    """
    weights = meta["weights"]
    columns = _check_sketch(weights)
    if columns:
        expected_weights = weight_matrix(expected_weights)
        if list(expected_weights.shape) != weights["shape"] or np.any(expected_weights[:, columns] != 0):
            raise ValueError("weighted_field_weights: expected the recorded shape and zero sketch columns")
    if weight_digest(expected_weights, sketch_columns=columns) != weights["sha256"]:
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


def decode_weighted_field(arrays, channel, *, walker_index, expected_weights, window=0, field=None, sealed_lumens=None):
    """Decode (selected, C, 2, modes) and verify the fixed matrix and any sketch rule for this window."""
    meta = channel["windows"][window]
    check_weight_rule(meta, expected_weights, field=field, sealed_lumens=sealed_lumens)
    return _decode_modes(arrays, channel, meta, walker_index)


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
    out = np.empty((n, C, 2, K), np.float64)
    chunk = max(1, SLICE_BYTES // (8 * C * 2 * K))
    seed = record["seed"] if "seed" in record else arrays[SEEDS]
    counter_seed = _dither_seed(seed, record["generation"])
    walker_index = np.asarray(walker_index)
    for a in range(0, n, chunk):
        rows = slice(a, a + chunk)
        for modes, bits, offset in _code_ranges(plan, C):
            count = 2 * C * (modes.stop - modes.start)
            packed = _extract_codes(payload[rows], offset, (count * bits + 7) // 8)
            codes = unpack_bits(packed, bits, count).astype(np.int32) - 2 ** (bits - 1)
            out[rows, ..., modes] = codes.reshape(-1, C, 2, modes.stop - modes.start)
        u = dither(counter_seed if np.ndim(counter_seed) == 0 else counter_seed[rows],
                   walker_index[rows], record["window"], (C, 2, K))
        out[rows] = (out[rows] - u) * steps
    return out


def is_weighted_tensor(name):
    """Whether a pack tensor belongs to the sparse channel, in any window."""
    return name.rsplit("/", 1)[-1].startswith(CHANNEL + "_")


def ordinary_tensors(arrays):
    """The ordinary pack tensors for readers whose row axis contains every walker."""
    if ROWS not in arrays:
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
    weights = first["weights"]
    for field in ("sha256", "shape", "partition", "selector"):
        if field not in weights or any(w["weights"].get(field) != weights[field] for w in windows[1:]):
            raise ValueError(f"{CHANNEL}.weights.{field} must agree across windows")
    for field in ("sketch", "sketch_columns"):
        if any(w["weights"].get(field) != weights.get(field) for w in windows[1:]):
            raise ValueError(f"{CHANNEL}.weights.{field} must agree across windows")
    _check_sketch(weights)
    if any((w["C"], w["K"]) != (first["C"], first["K"]) for w in windows[1:]):
        raise ValueError(f"{CHANNEL}.steps must cover every window")
    return dict(weights=weights, steps_sha256=channel["steps_sha256"], bits=channel["bits"])


def check_identity(expected, actual, *, where):
    """Refuse a different sparse matrix, selector or fixed table, naming the differing field."""
    if expected is None or actual is None:
        if expected != actual:
            raise ValueError(f"{where} differs in {CHANNEL} presence")
        return
    for field in ("sha256", "shape", "partition", "selector", "sketch", "sketch_columns"):
        if expected["weights"].get(field) != actual["weights"].get(field):
            raise ValueError(f"{where} differs in {CHANNEL}.weights.{field}")
    for field in ("steps_sha256", "bits"):
        if expected[field] != actual[field]:
            raise ValueError(f"{where} differs in {CHANNEL}.{field}")


def sparse_tensors(arrays, meta, n_walkers):
    """Validate and return the tensors indexed by the pack's selected rows."""
    tensors = {k: v for k, v in arrays.items() if is_weighted_tensor(k)}
    windows = descriptors(meta)
    if not windows and not tensors:
        return {}
    if not windows:
        raise ValueError(f"{CHANNEL} tensors require a channel descriptor")
    expected = set(SHARED)
    expected.update(CODES if i == 0 else f"s{i}/{CODES}" for i in range(len(windows)))
    if set(tensors) != expected:
        differing = ", ".join(sorted(set(tensors) ^ expected))
        raise ValueError(f"{CHANNEL} tensors differ from the descriptor: {differing}")
    rows = np.asarray(tensors[ROWS])
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0) or
            np.any(rows >= n_walkers) or np.any(rows[1:] <= rows[:-1])):
        raise ValueError(f"{ROWS} must be unique, increasing and within the ordinary row range")
    if np.shape(tensors[KEYS]) != (len(rows), 2) or np.asarray(tensors[KEYS]).dtype != np.uint32:
        raise ValueError(f"{KEYS} requires two uint32 key words per selected row")
    for name in (INDICES, SEEDS):
        if np.shape(tensors[name]) != rows.shape or np.asarray(tensors[name]).dtype.kind not in "iu":
            raise ValueError(f"{name} requires one integer per selected row")
    for name, value in tensors.items():
        if np.shape(value)[:1] != rows.shape:
            raise ValueError(f"{name} must hold one entry per selected row")
    width = _code_bytes(descriptor(meta), windows[0]["C"])
    for name in expected.difference(SHARED):
        value = tensors[name]
        if value.shape != (len(rows), width) or value.dtype != np.uint8:
            raise ValueError(f"{name} must hold {width} code bytes per selected row")
    return tensors


def reproject(pack, host, matrix, *, window):
    """Reproject the parent's selected modes onto a new window, retaining the original row identities."""
    plan = descriptor(pack.meta)
    windows = plan["windows"]
    if len(windows) == 1:
        parent = windows[0]
    else:
        parent = windows[pack.meta["provenance"]["window"]["index"]]
    arrays = pack.arrays
    indices, seeds = np.asarray(arrays[INDICES]), np.asarray(arrays[SEEDS])
    modes = _decode_modes(arrays, plan, parent, indices)
    projected = np.einsum("jk,wcrk->wcrj", matrix, modes)
    generation = int(parent["dither"]["generation"]) + 1
    tensors, meta = _encode_modes(projected, host, plan, seed=seeds, walker_index=indices, window=window, generation=generation)
    tensors.update({name: arrays[name] for name in SHARED})
    meta["weights"] = parent["weights"]
    meta["map_check"] = parent["map_check"]
    return tensors, dict(plan, windows=[meta])
