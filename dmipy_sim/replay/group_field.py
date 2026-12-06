"""The field per source group beside an unchanged host pack: the check that the groups sum to the total, their
encoding in the host field channel's codec with a seeded dither, its decoder and stated error, and the per-walker
coupling digest of the ordinary channels that binds a group-field row to its host walker.

A walk given a group map (``_walk_geometry(field_groups=)``, :mod:`dmipy_sim.fields.groups`) returns the total field
modes exactly as without one (``CoefficientWalk.field_coeffs``) and, accumulated in the same pass,
``CoefficientWalk.group_field_coeffs`` ``(n, n_windows, G, K_c3, n_ch)``. This module turns that into stored tensors.

**The sum check** (:func:`check_group_sum`). In real arithmetic the groups sum to the total exactly (the read is a sum
over sources and the accumulation is linear). In float32 the two differ by rounding only: the total sums the sources
in one order and every group in another, and each is then accumulated through the same chain of trapezoids, moments
and ring projections. The check, per walker, window and channel row, is ``|sum_g c_g,k - c_k| <= GROUP_SUM_RTOL x
S`` for every mode ``k``, with ``S = max_k (|c_k| + sum_g |c_g,k|)`` the row's scale. ``GROUP_SUM_RTOL = 2^-12``
(about 2.4e-4, 2^11 float32 ulps of the scale): a reordered sum of ``n`` float32 terms differs by at most about ``n
u`` of the sum of the terms' magnitudes (``u = 2^-24``), and the chain sums at most a few thousand read increments
per window, so a correct split stays orders of magnitude inside it (the test suite measures the worst ratio), while a
missing or doubled group is an error of the order of that group's own share. It is a gross-error check; the per-group
VALUES are held to an independent oracle in the tests (the walk of each group's sources alone).

**The encoding** (:func:`encode_group_field`). Each group is stored as the host stores its field: the host channel's
stored channels, its ``K`` modes and its container (the same mode ranges at the same depths, or its one native depth),
a per-(group, channel, mode) scale from the group's own largest magnitude over the walkers. Two departures, both
stated in the record: the scale is ``max|c| / (lim - 1/2)`` rather than ``max|c| / lim``, so that the value plus its
dither never leaves ``[-lim, lim]`` and no value is clipped; and the integer is ``rint(c / s + d)`` with ``d`` a
dither uniform in ``[-1/2, 1/2)`` drawn per element from a counter hash (:func:`dither`), so the rounding error of
walkers with near-equal values is independent from walker to walker rather than one shared offset. A reader
regenerates ``d`` from the recorded seed and the walker's index and SUBTRACTS it (:func:`decode_group_field`): the
error is then ``|e| <= s / 2``, uniform, variance ``s^2 / 12``, independent of the value. A reader that does not
subtract it has ``|e| <= s`` and variance ``s^2 / 6``, still with zero mean (:func:`stated_error`).

**The coupling digest** (:func:`coupling_digest`). 64 bits per walker over the bytes of its rows of the host's
ordinary quantised channels exactly as a pack stores them (see :data:`COUPLING_TENSORS`), the per-pack scale tables
of those channels folded into every walker's digest."""
from __future__ import annotations

import re
from hashlib import blake2b

import numpy as np

#: the relative tolerance of the sum check (module docstring)
GROUP_SUM_RTOL = 2.0 ** -12

#: the tensors of a pack (any window's, ``s<i>/`` prefixed or not) the coupling digest reads, by channel: the
#: positions (each walker's exact start and displacement per axis), the diffusion bands (the quantised sine bands of
#: the path per axis, every range) and the contact (its start, endpoint and quantised bands); the shared tables are
#: the scale tables of the same channels, the same for every walker of the pack
COUPLING_TENSORS = dict(
    positions=r"pos_[xyz]_ends",
    diffusion=r"pos_[xyz]_b\d+(?:u\d+)?",
    contact=r"blt_start|blt_endpoint|blt_b\d+(?:u\d+)?",
)
COUPLING_SHARED = r"pos_band_scale|blt_band_scale"

_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_ZERO_STEP = float(np.finfo(np.float32).tiny)


# ---------------------------------------------------------------------------------------------------- the sum check
def check_group_sum(total, groups, rtol=GROUP_SUM_RTOL):
    """Refuse by name (``group_sum``) a split whose groups do not sum to the total: ``total`` ``(n, n_win, K, n_ch)``,
    ``groups`` ``(n, n_win, G, K, n_ch)``, compared in float64 per (walker, window, channel) row against the row's
    scale (module docstring). Returns the worst ratio ``|sum - total| / (rtol S)`` (at most 1 when it passes)."""
    t = np.asarray(total, np.float64)
    g = np.asarray(groups, np.float64)
    if g.ndim != t.ndim + 1 or g.shape[:2] != t.shape[:2] or g.shape[3:] != t.shape[2:]:
        raise ValueError(f"group_sum: groups of shape {g.shape} do not split a total of shape {t.shape}")
    diff = np.abs(g.sum(axis=2) - t)                                          # (n, n_win, K, n_ch)
    scale = (np.abs(t) + np.abs(g).sum(axis=2)).max(axis=2, keepdims=True)    # (n, n_win, 1, n_ch)
    bound = rtol * scale
    ok = diff <= bound
    ratio = float(np.max(np.where(bound > 0, diff / np.where(bound > 0, bound, 1.0), np.where(diff > 0, np.inf, 0.0)),
                         initial=0.0))
    if not ok.all():
        w, win, k, c = np.unravel_index(int(np.argmax(np.where(ok, -np.inf, diff - bound))), diff.shape)
        raise ValueError(f"group_sum: the field groups do not sum to the total field: {int((~ok).sum())} elements beyond "
                         f"{rtol:.3g} of their row's scale, the worst walker {w}, window {win}, mode {k}, channel {c}: "
                         f"|sum - total| = {diff[w, win, k, c]:.6g} against {bound[w, win, 0, c]:.6g}")
    return ratio


# ------------------------------------------------------------------------------------------------------- the dither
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
    ``shape``, i.e. ``(group, stored channel, mode)``) of walker ``i`` is ``h / 2^53 - 1/2`` with ``h`` the top 53 bits
    of ``m(m(m(seed) ^ i) ^ (window 2^32 + e))``, ``m`` SplitMix64's finaliser. A counter hash: any walker's dither is
    computed alone, on the host or a device, whatever batch it was walked in."""
    n_el = int(np.prod(shape))
    h0 = _splitmix64(np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF))
    hw = _splitmix64(h0 ^ np.asarray(walker_index, np.uint64))                     # (n,)
    ctr = (np.uint64(int(window)) << np.uint64(32)) + np.arange(n_el, dtype=np.uint64)
    h = _splitmix64(hw[:, None] ^ ctr[None, :])
    u = (h >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 - 0.5
    return u.reshape((-1,) + tuple(shape))


# ----------------------------------------------------------------------------------------------------- the encoding
def _host_ranges(host_meta):
    """``[(k0, k1, bits), ...]`` of the host path channel's codec (its ranges, or its one native depth)."""
    import dmipy_replay.replay.compression as rc
    K = int(host_meta["K"])
    if host_meta.get("container"):
        return rc._band_ranges(host_meta["container"], K)
    bits = host_meta.get("bits")
    if bits in (8, 16):
        return [(0, K, int(bits))]
    raise ValueError(f"group_field: the host field channel is stored as {host_meta.get('dtype')!r} with no integer codec; "
                     f"the groups are encoded in the host's codec")


def encode_group_field(group_coeffs, host_meta, *, seed, walker_index, window=0, channel_names=None, dither_on=True):
    """The group field of one window as stored tensors in the host field channel's codec, dithered.

    ``group_coeffs`` ``(n, G, K_c3, n_ch)`` (one window of ``CoefficientWalk.group_field_coeffs``), ``host_meta`` the
    host pack's ``compression.channels.susc_field_basis`` (its ``channels``, ``K`` and ``container`` / ``bits``),
    ``channel_names`` the walk's channel order (the field basis's ``channel_names``; default the twelve of
    :data:`~dmipy_replay.replay.field.CHANNEL_NAMES`), ``seed`` the dither's seed, ``walker_index`` ``(n,)`` each
    walker's index in the walk's seed. Returns ``(arrays, meta)``: ``group_field_b<i>[u<b>]`` ``(n, G, n_stored, m |
    bytes)`` per range, ``group_field_scale`` ``(G, n_stored, K)`` float32, and the record (the ranges, the scale
    rule, the dither and its stated error). ``dither_on=False`` rounds without a dither (a comparison, never a
    member)."""
    import dmipy_replay.replay.compression as rc
    from dmipy_replay.replay.field import CHANNEL_NAMES
    from . import compression as cx
    names = list(CHANNEL_NAMES if channel_names is None else channel_names)
    x = np.asarray(group_coeffs, np.float64)
    if x.ndim != 4 or x.shape[3] != len(names):
        raise ValueError(f"group_field: group modes are (n, G, K_c3, {len(names)}); got {x.shape}")
    stored = list(host_meta["channels"])
    K = int(host_meta["K"])
    if K > x.shape[2]:
        raise ValueError(f"group_field: the host stores {K} modes and the walk accumulated {x.shape[2]}")
    missing = [c for c in stored if c not in names]
    if missing:
        raise ValueError(f"group_field: the host stores channels {missing} the walk does not read")
    x = np.transpose(x[:, :, :K, [names.index(c) for c in stored]], (0, 1, 3, 2))     # (n, G, n_st, K)
    n, G, n_st, _ = x.shape
    walker_index = np.asarray(walker_index, np.int64).reshape(-1)
    if walker_index.shape[0] != n:
        raise ValueError(f"group_field: {walker_index.shape[0]} walker indices for {n} walkers")
    d = dither(seed, walker_index, window, (G, n_st, K)) if dither_on else np.zeros_like(x)
    ranges = _host_ranges(host_meta)
    amax = np.abs(x).max(axis=0)                                                    # (G, n_st, K)
    scale = np.ones((G, n_st, K), np.float32)
    arrays, cont = {}, []
    for i, (k0, k1, b) in enumerate(ranges):
        lim = 2 ** (b - 1) - 1
        sc = (amax[..., k0:k1] / (lim - 0.5)).astype(np.float32)
        sc[sc == 0] = _ZERO_STEP
        scale[..., k0:k1] = sc
        v = x[..., k0:k1] / sc.astype(np.float64)[None] + d[..., k0:k1]
        q = np.rint(v)
        if np.abs(q).max(initial=0) > lim:                                          # the headroom rule guarantees none
            raise ValueError(f"group_field: a dithered value left [-{lim}, {lim}] in range {i}")
        flat = q.reshape(n * G, n_st, k1 - k0)
        t = cx._store_range(np.swapaxes(flat, 1, 2), b)                            # (nG, m | bytes, n_st)
        t = np.swapaxes(t, 1, 2)
        arrays[rc.range_name("group_field", i, b)] = np.ascontiguousarray(t.reshape((n, G) + t.shape[1:]))
        cont.append({"modes": [int(k0), int(k1)], "bits": int(b)})
    arrays["group_field_scale"] = scale
    meta = dict(channel="group_field", G=int(G), K=int(K), T=host_meta.get("T"), channels=stored, container=cont,
                scale_rule="max_abs_over_walkers / (2^(bits-1) - 1 - 1/2)",
                dither=(dict(kind="subtractive_rpdf", seed=int(seed), hash="splitmix64",
                             counter="m(m(m(seed) ^ walker_index) ^ (window * 2^32 + (group * n_stored + channel) * K + mode))",
                             value="top 53 bits / 2^53 - 1/2", window=int(window))
                        if dither_on else None),
                error=stated_error(dither_on))
    return arrays, meta


def stated_error(dither_on=True):
    """The record of the encoding's error in units of the element's scale ``s`` (the step)."""
    if not dither_on:
        return dict(rule="round to nearest, no dither", bound=0.5, variance=1.0 / 12.0, independent_of_value=False)
    return dict(subtracted=dict(bound=0.5, variance=1.0 / 12.0, independent_of_value=True),
                not_subtracted=dict(bound=1.0, variance=1.0 / 6.0, independent_of_value=False, mean=0.0))


def decode_group_field(arrays, meta, *, walker_index, subtract=True):
    """``(n, G, n_stored, K)`` float64: :func:`encode_group_field` inverted, the dither regenerated and subtracted
    (``subtract=False`` keeps it, the non-subtractive read)."""
    import dmipy_replay.replay.compression as rc
    G, K, n_st = int(meta["G"]), int(meta["K"]), len(meta["channels"])
    scale = np.asarray(arrays["group_field_scale"], np.float64)
    out = None
    for i, r in enumerate(meta["container"]):
        (k0, k1), b = r["modes"], int(r["bits"])
        t = np.asarray(arrays[rc.range_name("group_field", i, b)])
        n = t.shape[0]
        flat = np.swapaxes(t.reshape((n * G,) + t.shape[2:]), 1, 2)                 # (nG, m | bytes, n_st)
        q = rc._load_range(flat, b, k1 - k0).astype(np.float64)                     # (nG, m, n_st)
        q = np.swapaxes(q, 1, 2).reshape(n, G, n_st, k1 - k0)
        if out is None:
            out = np.zeros((n, G, n_st, K))
        out[..., k0:k1] = q
    dz = meta.get("dither")
    if dz is not None and subtract:
        out = out - dither(dz["seed"], walker_index, dz["window"], (G, n_st, K))
    return out * scale[None]


# ----------------------------------------------------------------------------------------------- the coupling digest
def _coupling_names(arrays):
    """The per-walker and shared tensors of a pack the digest reads, in canonical order: windows ascending (an
    unprefixed tensor is window 0's of a one-window pack), then by name."""
    per = "|".join(f"(?:{p})" for p in COUPLING_TENSORS.values())
    rx_w = re.compile(rf"^(?:s(\d+)/)?({per})$")
    rx_s = re.compile(rf"^(?:s(\d+)/)?({COUPLING_SHARED})$")
    key = lambda m, k: (int(m.group(1) or 0), m.group(2), k)
    walker = sorted((key(m, k) for k in arrays if (m := rx_w.match(k))))
    shared = sorted((key(m, k) for k in arrays if (m := rx_s.match(k))))
    return [k for *_, k in walker], [k for *_, k in shared]


def coupling_digest(arrays):
    """``(n,)`` uint64: each walker's coupling digest over a pack's ordinary quantised channels (``arrays`` a pack's
    tensors, ``ReplayPack.arrays``). The walker's bytes are its row of every tensor of :data:`COUPLING_TENSORS`, in
    :func:`_coupling_names`' order, as stored (little-endian), concatenated and zero-padded to whole 64-bit words
    ``w_1 .. w_m`` (little-endian); the digest is ``h_m`` of ``h_j = m(h_(j-1) ^ w_j)`` (``m`` SplitMix64's
    finaliser) from ``h_0`` = the first 8 bytes (little-endian) of BLAKE2b-64 over the layout (every tensor's name,
    dtype and row shape) and the shared tables' bytes (:data:`COUPLING_SHARED`). Not a cryptographic hash: it binds a
    row to its host walker against an accidental mismatch (another walker, another walk, another codec)."""
    walker, shared = _coupling_names(arrays)
    if not walker:
        raise ValueError("coupling digest: this pack carries none of the ordinary channels it reads "
                         f"({sorted(COUPLING_TENSORS)})")
    rows = []
    hdr = blake2b(digest_size=8)
    n = None
    for k in walker:
        a = np.ascontiguousarray(np.asarray(arrays[k]))
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        if n is None:
            n = a.shape[0]
        if a.shape[0] != n:
            raise ValueError(f"coupling digest: {k} has {a.shape[0]} rows where the walkers are {n}")
        hdr.update(f"{k}|{a.dtype.str}|{a.shape[1:]};".encode())
        rows.append(a.reshape(n, -1).view(np.uint8))
    for k in shared:
        a = np.ascontiguousarray(np.asarray(arrays[k]))
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        hdr.update(f"{k}|{a.dtype.str}|{a.shape};".encode())
        hdr.update(a.tobytes())
    b = np.concatenate(rows, axis=1)
    pad = (-b.shape[1]) % 8
    if pad:
        b = np.concatenate([b, np.zeros((n, pad), np.uint8)], axis=1)
    words = np.ascontiguousarray(b).view("<u8")                                     # (n, m)
    h = np.full(n, np.frombuffer(hdr.digest(), "<u8")[0], np.uint64)
    for j in range(words.shape[1]):
        h = _splitmix64(h ^ words[:, j])
    return h
