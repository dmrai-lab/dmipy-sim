"""Native sparse weighted-field encoding for coefficient walks."""

import numpy as np

from ..fields.weighted import FLOAT_RTOL, check_modes, check_sealed_lumen_field, host_components, weight_digest
from .compression import pack_bits


CHANNEL = "weighted_field"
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
    computed alone, on the host or a device, whatever batch it was walked in."""
    n_el = int(np.prod(shape))
    h0 = _splitmix64(np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF))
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


def encode_weighted_field(coeffs, host, *, seed, walker_index, window, sample, reference):
    """Encode (selected, C, 2, modes) with the host's mode ranges and subtractive dither.

    Before rounding, check the map on up to four selected walkers' compact modes and independent
    host-shape accumulation for this window. A component's quantisation step is per weight column
    and mode, from its maximum magnitude over the selected walkers with half a step of headroom.
    """
    from dmipy_replay.replay.compression import range_name

    if sample.shape[0] == 0 and len(coeffs):
        raise ValueError("weighted_field requires a sample for the write-time map check")
    check_modes(host_components(sample), reference, "weighted_field_map")
    K = int(host["K"])
    if coeffs.ndim != 4 or coeffs.shape[-2] != 2 or coeffs.shape[-1] < K:
        raise ValueError("weighted_field requires (selected, C, 2, modes) covering the host band")
    x = np.asarray(coeffs[..., :K], dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("weighted_field coefficients must be finite")
    n, C, _, _ = x.shape
    if np.shape(walker_index) != (n,):
        raise ValueError("weighted_field requires one stable walker index per selected row")
    ranges = _ranges(host)
    peak = np.max(np.abs(x), axis=0, initial=0.0)
    scale = np.empty((C, 2, K), np.float32)
    u = dither(seed, walker_index, window, (C, 2, K))
    arrays = {}
    for i, entry in enumerate(ranges):
        k0, k1 = entry["modes"]
        bits = int(entry["bits"])
        lim = 2 ** (bits - 1) - 1
        step = np.maximum(peak[..., k0:k1] / (lim - 0.5), _ZERO_STEP)
        step = step.astype(np.float32)
        scale[..., k0:k1] = step
        q = np.rint(x[..., k0:k1] / step + u[..., k0:k1])
        if np.max(np.abs(q), initial=0) > lim:
            raise ValueError(f"weighted_field: dithered codes exceed the signed range in mode range {i}")
        if bits in (8, 16):
            stored = q.astype(np.int8 if bits == 8 else np.int16)
        elif n:
            packed = pack_bits(q.reshape(n * C * 2, k1 - k0).astype(np.int32) + 2 ** (bits - 1), bits)
            stored = packed.reshape(n, C, 2, packed.shape[-1])
        else:
            stored = np.empty((0, C, 2, ((k1 - k0) * bits + 7) // 8), np.uint8)
        arrays[range_name(CHANNEL, i, bits)] = stored
    arrays[f"{CHANNEL}_scale"] = scale
    meta = dict(C=C, K=K, T=host["T"], components=["real", "imag"], container=ranges,
                dither=dict(kind="subtractive_rpdf", seed=int(seed), window=int(window), hash="splitmix64"),
                error=dict(bound_steps=0.5, variance_steps_squared=1.0 / 12.0),
                map_check=dict(sample_rows=int(sample.shape[0]), relative_to_row_peak=FLOAT_RTOL))
    return arrays, meta


def encode_walk_field(walk, host, *, window):
    """Encode one window and bind the selected rows, stable walker indices and weight digest."""
    if len(walk.weighted_groups) > 1:
        raise ValueError("weighted_groups: multiple selection groups are stored by round C")
    counter_window = int(walk.block["window"]["index"]) if "window" in walk.block else window
    arrays, meta = encode_weighted_field(walk.weighted_field_coeffs[:, window], host,
                                         seed=walk.seed, walker_index=walk.weighted_field_indices, window=counter_window,
                                         sample=walk.weighted_field_sample[:, window],
                                         reference=walk.weighted_field_reference[:, window])
    return arrays, dict(meta, weights=walk.work[CHANNEL])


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
    from dmipy_replay.replay.compression import range_name, unpack_bits

    check_weight_rule(meta, expected_weights, field=field, sealed_lumens=sealed_lumens)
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
    return (out - dither(record["seed"], walker_index, record["window"], (C, 2, K))) * scale
