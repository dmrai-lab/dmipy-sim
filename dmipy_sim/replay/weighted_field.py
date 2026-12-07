"""Native sparse weighted-field encoding for coefficient walks."""

import numpy as np

from ..fields.weighted import FLOAT_RTOL, check_modes, check_sealed_lumen_field, host_components, weight_digest
from .compression import SLICE_BYTES, pack_bits


CHANNEL = "weighted_field"
ROWS = f"{CHANNEL}_rows"
INDICES = f"{CHANNEL}_indices"
KEYS = f"{CHANNEL}_keys"
SEEDS = f"{CHANNEL}_seeds"
SHARED = (ROWS, INDICES, KEYS, SEEDS)
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_ZERO_STEP = np.finfo(np.float32).tiny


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
        return host["container"]
    if host.get("bits") in (8, 16):
        return [{"modes": [0, int(host["K"])], "bits": int(host["bits"])}]
    raise ValueError("weighted_field requires an integer host field codec")


def _dither_seed(seed, generation):
    """A distinct counter seed for each successive re-projection of a stored walk."""
    if generation == 0:
        return seed
    return _splitmix64(_splitmix64(seed) ^ _splitmix64(np.uint64(generation)))


def encode_weighted_field(coeffs, host, *, seed, walker_index, window, sample, reference):
    """Encode (selected, C, 2, modes) with the host's mode ranges and subtractive dither.

    Before rounding, check the map on up to four selected walkers' compact modes and independent
    host-shape accumulation for this window. The quantisation step belongs to a walker, weight column,
    component and mode, with half a step of headroom. It is independent of which other walkers are stored.
    """
    if sample.shape[0] == 0 and len(coeffs):
        raise ValueError("weighted_field requires a sample for the write-time map check")
    check_modes(host_components(sample), reference, "weighted_field_map")
    arrays, meta = _encode_modes(coeffs, host, seed=seed, walker_index=walker_index, window=window, generation=0)
    meta["map_check"] = dict(sample_rows=int(sample.shape[0]), relative_to_row_peak=FLOAT_RTOL)
    return arrays, meta


def _encode_modes(coeffs, host, *, seed, walker_index, window, generation):
    from dmipy_replay.replay.compression import range_name

    K = int(host["K"])
    if coeffs.ndim != 4 or coeffs.shape[1] < 1 or coeffs.shape[-2] != 2 or not 1 <= K <= coeffs.shape[-1]:
        raise ValueError("weighted_field requires (selected, C, 2, modes) covering the host band")
    n, C = coeffs.shape[:2]
    if np.shape(walker_index) != (n,) or np.shape(seed) not in ((), (n,)):
        raise ValueError("weighted_field requires original walker indices and seeds")
    ranges = _ranges(host)
    scale = np.empty((n, C, 2, K), np.float32)
    arrays = {}
    storage = []
    for i, entry in enumerate(ranges):
        k0, k1 = entry["modes"]
        bits = int(entry["bits"])
        width = k1 - k0 if bits in (8, 16) else ((k1 - k0) * bits + 7) // 8
        dtype = {8: np.int8, 16: np.int16}.get(bits, np.uint8)
        stored = np.empty((n, C, 2, width), dtype)
        arrays[range_name(CHANNEL, i, bits)] = stored
        storage.append((slice(k0, k1), bits, stored))
    chunk = max(1, SLICE_BYTES // (8 * C * 2 * K))
    counter_seed = _dither_seed(seed, generation)
    for a in range(0, n, chunk):
        rows = slice(a, a + chunk)
        x = np.asarray(coeffs[rows, ..., :K], dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("weighted_field coefficients must be finite")
        u = dither(counter_seed if np.ndim(counter_seed) == 0 else counter_seed[rows], walker_index[rows], window, (C, 2, K))
        for i, (modes, bits, stored) in enumerate(storage):
            lim = 2 ** (bits - 1) - 1
            values = x[..., modes]
            step = np.maximum(np.abs(values) / (lim - 0.5), _ZERO_STEP).astype(np.float32)
            scale[rows, ..., modes] = step
            q = np.rint(values / step + u[..., modes])
            if np.max(np.abs(q), initial=0) > lim:
                raise ValueError(f"weighted_field: dithered codes exceed the signed range in mode range {i}")
            if bits not in (8, 16):
                packed = pack_bits(q.reshape(-1, values.shape[-1]).astype(np.int32) + 2 ** (bits - 1), bits)
                q = packed.reshape(stored[rows].shape)
            stored[rows] = q
    arrays[f"{CHANNEL}_scale"] = scale
    counter = dict(kind="subtractive_rpdf", window=int(window), hash="splitmix64", generation=int(generation))
    if np.ndim(seed) == 0:
        counter["seed"] = int(seed)
    meta = dict(C=C, K=K, T=host["T"], components=["real", "imag"], container=ranges, dither=counter,
                error=dict(bound_steps=0.5, variance_steps_squared=1.0 / 12.0))
    return arrays, meta


def encode_walk_field(walk, host, *, window):
    """Encode one window and bind the selected rows, stable walker indices and weight digest."""
    counter_window = int(walk.block["window"]["index"]) if "window" in walk.block else window
    arrays, meta = encode_weighted_field(walk.weighted_field_coeffs[:, window], host,
                                         seed=walk_seeds(walk), walker_index=walk.weighted_field_indices, window=counter_window,
                                         sample=walk.weighted_field_sample[:, window],
                                         reference=walk.weighted_field_reference[:, window])
    return arrays, dict(meta, weights=walk.work[CHANNEL])


def walk_seeds(walk):
    """The uint64 dither seeds in selected row order."""
    return np.full(len(walk.weighted_field_indices), int(walk.seed) & int(_M64), np.uint64)


def check_weight_rule(meta, expected_weights, *, field=None, sealed_lumens=None):
    """Verify the re-derived weights and any analytic sealed-lumen evidence.

    The evidence is a tuple of positions in metres, owning source indices and compact fields.
    """
    if weight_digest(expected_weights) != meta["weights"]["sha256"]:
        raise ValueError("weighted_field_weights: the re-derived weights do not match the recorded digest")
    if sealed_lumens is not None:
        if field is None:
            raise ValueError("weighted_field_pore: sealed-lumen evidence requires the source field")
        positions, sources, compact = sealed_lumens
        check_sealed_lumen_field(field, positions, sources, expected_weights, compact)


def decode_weighted_field(arrays, meta, *, walker_index, expected_weights, field=None, sealed_lumens=None):
    """Decode (selected, C, 2, modes), verifying the caller's re-derived weight matrix."""
    check_weight_rule(meta, expected_weights, field=field, sealed_lumens=sealed_lumens)
    return _decode_modes(arrays, meta, walker_index)


def _decode_modes(arrays, meta, walker_index):
    from dmipy_replay.replay.compression import range_name, unpack_bits

    record = meta["dither"]
    if record["kind"] != "subtractive_rpdf" or record["hash"] != "splitmix64":
        raise ValueError("weighted_field: unsupported dither record")
    scale = np.asarray(arrays[f"{CHANNEL}_scale"], np.float64)
    n = len(walker_index)
    C, K = int(meta["C"]), int(meta["K"])
    out = np.empty((n, C, 2, K), np.float64)
    for i, entry in enumerate(meta["container"]):
        k0, k1 = entry["modes"]
        bits = int(entry["bits"])
        data = np.asarray(arrays[range_name(CHANNEL, i, bits)])
        if not n:
            continue
        if bits not in (8, 16):
            flat = data.reshape(n * C * 2, data.shape[-1])
            data = (unpack_bits(flat, bits, k1 - k0).astype(np.int32) - 2 ** (bits - 1)).reshape(n, C, 2, k1 - k0)
        out[..., k0:k1] = data
    seed = record["seed"] if "seed" in record else arrays[SEEDS]
    return (out - dither(_dither_seed(seed, record["generation"]), walker_index, record["window"], (C, 2, K))) * scale


def is_weighted_tensor(name):
    """Whether a pack tensor belongs to the sparse channel, in any window."""
    return name.rsplit("/", 1)[-1].startswith(CHANNEL + "_")


def ordinary_tensors(arrays):
    """The ordinary pack tensors for readers whose row axis contains every walker."""
    if ROWS not in arrays:
        return arrays
    return {k: v for k, v in arrays.items() if not is_weighted_tensor(k)}


def descriptors(meta):
    """The weighted descriptors in stored window order, or an empty list for an ordinary pack."""
    channel = (meta["compression"].get("channels") or {}).get(CHANNEL)
    return [] if channel is None else channel["windows"]


def identity(meta):
    """The matrix and selector shared by every window of a sparse pack."""
    windows = descriptors(meta)
    if not windows:
        return None
    weights = windows[0]["weights"]
    for field in ("sha256", "shape", "partition", "selector"):
        if field not in weights or any(w["weights"].get(field) != weights[field] for w in windows[1:]):
            raise ValueError(f"{CHANNEL}.weights.{field} must agree across windows")
    return weights


def check_identity(expected, actual, *, where):
    """Refuse a different sparse matrix or selector, naming the differing field."""
    if expected is None or actual is None:
        if expected != actual:
            raise ValueError(f"{where} differs in {CHANNEL} presence")
        return
    for field in ("sha256", "shape", "partition", "selector"):
        if expected[field] != actual[field]:
            raise ValueError(f"{where} differs in {CHANNEL}.weights.{field}")


def sparse_tensors(arrays, meta, n_walkers):
    """Validate and return the tensors indexed by the pack's selected rows."""
    from dmipy_replay.replay.compression import range_name

    tensors = {k: v for k, v in arrays.items() if is_weighted_tensor(k)}
    windows = descriptors(meta)
    if not windows and not tensors:
        return {}
    if not windows:
        raise ValueError(f"{CHANNEL} tensors require a channel descriptor")
    expected = set(SHARED)
    for i, win in enumerate(windows):
        prefix = "" if i == 0 else f"s{i}/"
        expected.add(prefix + f"{CHANNEL}_scale")
        expected.update(prefix + range_name(CHANNEL, j, r["bits"]) for j, r in enumerate(win["container"]))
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
    return tensors


def reproject(pack, host, matrix, *, window):
    """Reproject the parent's selected modes onto a new window, retaining the original row identities."""
    windows = descriptors(pack.meta)
    if len(windows) == 1:
        parent = windows[0]
    else:
        parent = windows[pack.meta["provenance"]["window"]["index"]]
    arrays = pack.arrays
    indices, seeds = np.asarray(arrays[INDICES]), np.asarray(arrays[SEEDS])
    modes = _decode_modes(arrays, parent, indices)
    projected = np.einsum("jk,wcrk->wcrj", matrix, modes)
    generation = int(parent["dither"]["generation"]) + 1
    tensors, meta = _encode_modes(projected, host, seed=seeds, walker_index=indices, window=window, generation=generation)
    tensors.update({name: arrays[name] for name in SHARED})
    meta["weights"] = parent["weights"]
    meta["map_check"] = parent["map_check"]
    return tensors, dict(windows=[meta])
