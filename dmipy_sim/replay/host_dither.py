"""Subtractive dither of a pack's host channels, and the linked field channels.

Two host channels of a pack can be stored with SUBTRACTIVE dither instead of rounding to nearest: the field
(``compression.channels.susc_field_basis``, the ``susc_path_dct`` modes) and the positions (the bridge bands of the
position container). The containers and their bits are unchanged; only the rounding changes. A value ``c`` of step
``s`` is stored as ``q = rint(c / s + u)`` and decoded as ``(q - u) s``, with ``u`` uniform on ``[-1/2, 1/2)`` from a
counter-based stream. The error is then uniform on ``[-s/2, s/2]`` and independent of ``c``. It is mean 0 with
variance ``s^2 / 12`` per value, including where every walker sits within one step of the others. Rounding to
nearest would make that error a coherent offset shared by every walker.

**The stream** is the construction of the surface pool's path basis (:data:`~dmipy_sim.replay.bank.SURFACE_DITHER`,
:func:`~dmipy_sim.replay.bank.surface_path_dither`): ``u = (splitmix64(splitmix64(seed) ^ index) >> 11) 2^-53 - 1/2``
at ``index = (walker * n_ch + channel) * K + mode``, with ``walker`` the walker's index in its walk's seed. It is a
function of (seed, walker index, channel, mode) only, so any walker slice re-derives its own. Each host channel has
its own stream seed, derived from the walk's seed with a label (:func:`stream_seed`): ``"host_field"`` and
``"host_pos"`` never share a stream with each other or with a surface pool, which takes the walk's seed as given.
A later storage window ``w`` of one walk takes the seed of window 0 hashed with ``w``.

**Linked field channels.** Outside its sheath, a hollow cylinder's field is one complex function on ``iso_P`` and
``aniso_G`` with the weights ``-(b^2 - a^2) / 2`` and ``(b^2 - a^2) / 12``
(:mod:`dmipy_sim.fields.hollow_cylinder`). So ``aniso_G_xx = -iso_P_xx / 6``, ``aniso_G_yy = -iso_P_yy / 6`` and
``aniso_G_xy = -iso_P_xy / 6`` hold for every walker that reads the field outside every sheath. A pack can store the
source channel alone and declare the link (``susc_field_basis.linked``). The writer checks each pair on the float
coefficients before quantising. Where the magnetic sheath is structurally empty, only walkers with zero sheath
read time enter the check. The pair is linked only if ``max |c_link - f c_src|`` over those walkers and modes is at
most :data:`LINK_TOL` of the step the linked channel would have had. Otherwise the channel is stored and the pair
recorded in ``linked_refused``. A reader decodes a linked channel as ``f`` times the decoded, dither-subtracted source.

:func:`decode_field` and :func:`subtract_position_dither` are this package's reference decodes. A route of this
package that decodes a pack without them refuses a dithered or linked pack by name (:func:`refuse_host_coding`).

**What a reader must implement.** A reader that does not know these records reads such a pack wrong, not with an error:
it decodes the dithered codes without subtracting ``u`` and drops the linked channels. So a dithered or linked pack
names the feature in its header's ``requires`` list (:data:`FEATURE_HOST_DITHER`, :data:`FEATURE_LINKED_CHANNELS`;
:func:`state_requires`), and a reader that does not implement a listed feature refuses the pack by name. A pack with
neither carries no ``requires`` of its own.
"""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256

import numpy as np

#: The dither's kind: the surface pool's construction (``bank.SURFACE_DITHER``), named again here so that a descriptor
#: of a host channel reads the same as a surface pool's.
HOST_DITHER = "subtractive_uniform_splitmix64"
#: The label of the field channel's stream (:func:`stream_seed`).
FIELD_LABEL = "host_field"
#: The label of the position bands' stream (:func:`stream_seed`).
POSITION_LABEL = "host_pos"
#: The index of a stored value in its stream; ``channel`` is the stored channel (the field) or the axis (positions).
INDEX = "((walker * n_ch + channel) * K + mode)"
#: The stream at that index.
STREAM = "(splitmix64(splitmix64(seed) ^ index) >> 11) * 2^-53 - 1/2"
#: How a label's stream seed is derived from the walk's seed.
SEED_RULE = ("seed = splitmix64(splitmix64(walk_seed) ^ label_key) for storage window 0, label_key the first 8 bytes "
             "of sha256(label) read little-endian; window w > 0: splitmix64(splitmix64(seed_0) ^ splitmix64(w))")
#: What the dither's error is, stated in each descriptor.
ERROR = ("uniform on [-step/2, step/2] per value, independent of it: mean 0, variance step^2 / 12; a reader decodes "
         "(q - u) step and must subtract u (decoded without it: mean 0, variance up to step^2 / 4)")
#: The dithered step: no value clips, since ``|c / step| <= lim - 1/2`` and ``|u| <= 1/2``.
STEP_RULE = "max |c| / (2^(bits-1) - 3/2) per (channel, mode, block), rounded up to float32; a zero mode the float32 tiny"

#: The feature a pack whose host positions or field are dithered requires (its header's ``requires``). To implement it
#: a reader reads the ``dither`` record of ``compression`` and of ``compression.channels.susc_field_basis`` (kind
#: :data:`HOST_DITHER`, the stream :data:`STREAM` at :data:`INDEX` from the runs' seeds, :data:`SEED_RULE` for a later
#: window) and decodes every stored value as ``(q - u) step``, as :func:`decode_field` and :func:`read_positions` do.
FEATURE_HOST_DITHER = "host_dither/1"

#: The pairs a pack may link:``(linked channel, source channel)``. The same index on both, and a NEGATIVE factor.
LINKED_PAIRS = (("aniso_G_xx", "iso_P_xx"), ("aniso_G_yy", "iso_P_yy"), ("aniso_G_xy", "iso_P_xy"))
#: The factor of every pair: ``c_link = LINK_FACTOR * c_src`` outside every sheath.
LINK_FACTOR = Fraction(-1, 6)
#: The largest ``max |c_link - f c_src|`` over walkers and modes, in steps of the linked channel, at which a pair links.
LINK_TOL = 0.05
#: The rule of the link check: on the FLOAT coefficients, before quantising, once per shard (version 1).
LINK_RULE = "float/1"
#: The feature a pack that declares a linked field channel requires (its header's ``requires``). To implement it a
#: reader reads ``compression.channels.susc_field_basis.linked`` (each entry one of :data:`LINKED_PAIRS` at
#: :data:`LINK_FACTOR`, written as an exact rational string) and decodes each linked channel, which is not stored, as
#: the factor times its decoded source, as :func:`decode_field` does.
FEATURE_LINKED_CHANNELS = "linked_channels/1"
#: The header field that lists the features a reader must implement.
REQUIRES = "requires"

_M64 = 0xFFFFFFFFFFFFFFFF
_ZERO_STEP = float(np.finfo(np.float32).tiny)


def _splitmix64(x):
    """SplitMix64's finaliser on uint64 (wrapping arithmetic), elementwise: ``bank._splitmix64``'s."""
    from .bank import _splitmix64 as sm
    return sm(np.asarray(x, np.uint64))


def label_key(label):
    """The 64-bit key of a stream label: the first 8 bytes of ``sha256(label)`` read little-endian."""
    return int.from_bytes(sha256(str(label).encode()).digest()[:8], "little")


def stream_seed(walk_seed, label, window=0):
    """The stream seed of channel ``label`` (:data:`FIELD_LABEL`, :data:`POSITION_LABEL`) in storage window ``window``
    of the walk of seed ``walk_seed``, by :data:`SEED_RULE`. Refuses a seed that is not one integer: a merged pack's
    list of seeds names no single stream."""
    if isinstance(walk_seed, (list, tuple, np.ndarray)) or walk_seed is None or isinstance(walk_seed, bool):
        raise ValueError(f"the host dither's stream is derived from ONE walk seed; got {walk_seed!r}. Dither each shard "
                         "when it is built, from its own walk")
    s = np.uint64(int(walk_seed) & _M64)
    seed = _splitmix64(_splitmix64(s) ^ np.uint64(label_key(label)))
    if int(window):
        seed = _splitmix64(_splitmix64(seed) ^ _splitmix64(np.uint64(int(window))))
    return int(seed)


def stream(seeds, walkers, n_ch, K):
    """The dither ``u`` ``(n, n_ch, K)`` float64 on ``[-1/2, 1/2)`` of walkers ``walkers`` ``(n,)`` (each walker's
    index in its walk), each with its own stream seed ``seeds`` ``(n,)`` or one for all: :data:`STREAM` at
    :data:`INDEX`. With one seed and consecutive walkers it is :func:`~dmipy_sim.replay.bank.surface_path_dither`."""
    walkers = np.asarray(walkers, np.uint64).reshape(-1)
    seeds = np.broadcast_to(np.asarray(seeds, np.uint64), walkers.shape)
    c = np.arange(int(n_ch), dtype=np.uint64)[None, :, None]
    k = np.arange(int(K), dtype=np.uint64)[None, None, :]
    with np.errstate(over="ignore"):
        i = (walkers[:, None, None] * np.uint64(n_ch) + c) * np.uint64(K) + k
    key = _splitmix64(seeds)[:, None, None]
    return (_splitmix64(i ^ key) >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 - 0.5


def runs_rows(runs, a, b):
    """``(seeds, walkers)`` ``(b - a,)`` uint64 of a pack's rows ``a:b`` from its runs ``[[seed, first_walker, count],
    ...]`` in row order (a merged pack has one run per shard)."""
    seeds, walkers, pos = [], [], 0
    for seed, first, count in runs:
        lo, hi = max(a, pos), min(b, pos + int(count))
        if lo < hi:
            seeds.append(np.full(hi - lo, int(seed), np.uint64))
            walkers.append(np.arange(int(first) + lo - pos, int(first) + hi - pos, dtype=np.uint64))
        pos += int(count)
    if pos < b:
        raise ValueError(f"the dither's runs cover {pos} rows; rows {a}..{b - 1} were asked for")
    if not seeds:
        return np.zeros(0, np.uint64), np.zeros(0, np.uint64)
    return np.concatenate(seeds), np.concatenate(walkers)


def descriptor_dither(d, a, b, n_ch, K, window=0):
    """The dither ``(b - a, n_ch, K)`` of rows ``a:b`` of the channel whose descriptor's ``dither`` record is ``d``, in
    storage window ``window``."""
    check_record(d)
    seeds, walkers = runs_rows(d["runs"], a, b)
    if int(window):
        seeds = _splitmix64(_splitmix64(seeds) ^ _splitmix64(np.uint64(int(window))))
    return stream(seeds, walkers, n_ch, K)


def record(label, walk_seed, first_walker, n_walkers):
    """The ``dither`` record of a channel dithered on one walk's walkers ``first_walker .. first_walker + n_walkers - 1``:
    the kind, the stream's label, rule, index and formula, the error, and the runs ``[[seed, first_walker, count]]``
    (the seed the label's window-0 stream seed; a merged pack carries one run per shard)."""
    return dict(kind=HOST_DITHER, label=str(label), seed_rule=SEED_RULE, index=INDEX, stream=STREAM, step=STEP_RULE,
                error=ERROR, runs=[[stream_seed(walk_seed, label), int(first_walker), int(n_walkers)]])


def check_record(d):
    """Refuse a dither record this revision does not read, by name."""
    if not isinstance(d, dict) or d.get("kind") != HOST_DITHER:
        raise ValueError(f"a host dither record states kind {HOST_DITHER!r}; got {d!r}")
    if d.get("label") not in (FIELD_LABEL, POSITION_LABEL) or d.get("index") != INDEX or d.get("stream") != STREAM:
        raise ValueError(f"the host dither record states a stream this revision does not read: {d!r}")
    runs = d.get("runs")
    if not runs or any(len(r) != 3 or int(r[2]) <= 0 or int(r[1]) < 0 for r in runs):
        raise ValueError(f"the host dither record's runs are [[seed, first_walker, count], ...]; got {runs!r}")


def dither_step(amax, bits):
    """The dithered step of values of largest magnitude ``amax`` at ``bits``: :data:`STEP_RULE`, as float64 values that
    float32 holds exactly (the stored step is the one used)."""
    lim = 2 ** (int(bits) - 1) - 1
    s = np.asarray(amax, np.float64) / (lim - 0.5)
    s32 = s.astype(np.float32)
    s32 = np.where(s32.astype(np.float64) < s, np.nextafter(s32, np.float32(np.inf)), s32)
    return np.where(s == 0, _ZERO_STEP, s32.astype(np.float64))


def quantise(x, step, u, bits, where):
    """``rint(x / step + u)`` as int64, refused by name where a value would leave ``[-lim, lim]``."""
    lim = 2 ** (int(bits) - 1) - 1
    q = np.rint(np.asarray(x, np.float64) / step + u)
    if np.any(np.abs(q) > lim):
        raise ValueError(f"{where}: a dithered value leaves the {bits}-bit range; the step is too small for the values")
    return q.astype(np.int64)


# ---------------------------------------------------------------------------------------------------- linked channels
def linked_declaration(linked):
    """The ``linked`` entries of the pairs ``linked`` (``(channel, source)`` tuples): ``{"channel", "source", "factor"}``
    with the factor an exact rational string."""
    f = f"{LINK_FACTOR.numerator}/{LINK_FACTOR.denominator}"
    return [{"channel": c, "source": s, "factor": f} for c, s in linked]


def declared_pairs(pm):
    """``[(channel, source, factor), ...]`` of a field descriptor's ``linked`` entries; each refused by name unless it is
    one of :data:`LINKED_PAIRS` at :data:`LINK_FACTOR`."""
    out = []
    for e in pm.get("linked") or []:
        pair = (e.get("channel"), e.get("source"))
        if pair not in LINKED_PAIRS or Fraction(str(e.get("factor"))) != LINK_FACTOR:
            raise ValueError(f"susc_field_basis.linked declares {e!r}; this revision links only {LINKED_PAIRS} at "
                             f"{LINK_FACTOR}")
        out.append((pair[0], pair[1], float(LINK_FACTOR)))
    return out


def canonical_order(names, full):
    """``names`` in the order of ``full`` (the canonical channel list)."""
    return [c for c in full if c in names]


def misread_times(walk):
    """Trapezoid-weighted sheath read time in seconds, per walker and storage window of a coefficient walk.

    For a hollow-cylinder field with a structurally empty magnetic pool, the sheath indicator is three times
    ``iso_local``. Its orthonormal constant mode is the integral divided by the square root of the window duration.
    Returns None when the field or substrate cannot establish that sheath reads are misreads.
    """
    if not walk.has_field or walk.field_basis.meta.get("kind") != "hollow_cylinder":
        return None
    spec = walk.spec
    if spec is None:
        return None
    pools = spec.field_source_pools
    seeded = spec.seeding.pools
    if len(pools) != 1 or seeded is None:
        return None
    pool = pools[0]
    if pool.id in seeded or pool.D != 0.0:
        return None
    if any((w.inside_pool == pool.id and w.permeability.out_to_in != 0.0)
           or (w.outside_pool == pool.id and w.permeability.in_to_out != 0.0) for w in spec.walls):
        return None
    local = list(walk.field_basis.channel_names).index("iso_local")
    mode0 = np.asarray(walk.field_coeffs[:, :, 0, local], np.float64)
    if not np.all(np.isfinite(mode0)):
        raise ValueError("iso_local mode 0 must be finite to determine field misread time")
    return 3.0 * np.sqrt(walk.T_window) * np.maximum(mode0, 0.0)


def check_links(coeffs, names, candidates, link_steps, *, misread_time_s, kept_by_layout=()):
    """Check float coefficients ``(walkers, channels, modes)`` against each pair's hypothetical storage step.

    ``misread_time_s`` gives one time per walker for this window. None means that sheath reads cannot be
    classified and every row is checked. Return linked pairs, refused pairs and their measured check record.
    ``kept_by_layout`` names pairs that a stated layout requires to stay stored.
    """
    misread = np.zeros(len(coeffs), dtype=bool) if misread_time_s is None else misread_time_s > 0.0
    count = int(misread.sum())
    time = 0.0 if misread_time_s is None else float(misread_time_s.sum())
    linked, refused, pairs = [], [], []
    for link, src in LINKED_PAIRS:
        pair = (link, src)
        if pair not in candidates and pair not in kept_by_layout:
            continue
        clean_max, misread_max = None, None
        if src in names:
            dev = _link_deviations(coeffs, names, link, src, link_steps[link])
            clean_max = float(np.max(dev, where=(~misread)[:, None], initial=0.0)) if count < len(coeffs) else None
            misread_max = float(np.max(dev, where=misread[:, None], initial=0.0)) if count else None
        pairs.append(dict(channel=link, source=src, clean_max_abs_dev_over_step=clean_max,
                          misread_max_abs_dev_over_step=misread_max, misread_walkers=count, misread_time_s=time))
        if pair in kept_by_layout:
            reason = "stored by the stated layout, whose first piece refused the pair"
        elif src not in names:
            reason = "source not stored"
        elif clean_max is None:
            reason = "no clean walkers to check"
        elif clean_max <= LINK_TOL:
            linked.append(pair)
            continue
        else:
            reason = f"max |c_link - f c_src| on clean walkers exceeds {LINK_TOL} of the linked channel's step"
        refused.append(dict(channel=link, source=src, max_abs_dev_over_step=clean_max, reason=reason))
    accepted = [p["clean_max_abs_dev_over_step"] for p in pairs if (p["channel"], p["source"]) in linked]
    return linked, refused, dict(rule=LINK_RULE, max_abs_dev_over_step=max(accepted, default=0.0), tol=LINK_TOL,
                                 pairs=pairs)


def _link_deviations(coeffs, names, link, src, step):
    dev = np.abs(coeffs[:, names.index(link)] - float(LINK_FACTOR) * coeffs[:, names.index(src)])
    return dev / np.asarray(step, np.float64)[None]


def link_deviation(coeffs, names, link, src, step):
    """Maximum deviation in linked-channel steps over the float coefficients' walkers and modes."""
    dev = _link_deviations(coeffs, names, link, src, step)
    return float(dev.max()) if dev.size else 0.0


def combine_link_checks(checks):
    """Combine per-pair maxima, times and counts over independent pieces."""
    first = checks[0]
    merged = dict(first, max_abs_dev_over_step=max(c["max_abs_dev_over_step"] for c in checks))
    if all("pairs" not in check for check in checks):
        return merged
    if any("pairs" not in check for check in checks):
        raise ValueError("the shards differ in linked_check: rebuild them with the same link check")
    pairs = []
    for records in zip(*(c["pairs"] for c in checks), strict=True):
        pair = dict(records[0])
        for key in ("clean_max_abs_dev_over_step", "misread_max_abs_dev_over_step"):
            pair[key] = max((r[key] for r in records if r[key] is not None), default=None)
        for key in ("misread_walkers", "misread_time_s"):
            pair[key] = sum(r[key] for r in records)
        pairs.append(pair)
    return dict(merged, pairs=pairs)


def effective_weights(W, names, pairs):
    """The weights ``(n_dir, n_stored)`` of the STORED channels of a linked layout: ``W`` ``(n_dir, len(names))`` the
    weights of every channel in ``names`` (stored and linked), the stored ones taking ``W_src + f W_link`` for each
    pair ``(channel, source, f)``."""
    W = np.asarray(W, np.float64).copy()
    linked = {c for c, _, _ in pairs}
    for c, s, f in pairs:
        W[:, names.index(s)] += f * W[:, names.index(c)]
    return W[:, [i for i, n in enumerate(names) if n not in linked]]


# ------------------------------------------------------------------------------------------------- reference decodes
def is_host_dithered(meta):
    """Whether a pack's positions or field are stored with the host dither."""
    comp = meta.get("compression") or {}
    pm = (comp.get("channels") or {}).get("susc_field_basis") or {}
    return comp.get("dither") is not None or pm.get("dither") is not None


def is_linked(meta):
    """Whether a pack's field descriptor declares linked channels."""
    pm = ((meta.get("compression") or {}).get("channels") or {}).get("susc_field_basis") or {}
    return bool(pm.get("linked"))


def refuse_host_coding(meta, route):
    """Refuse, by name, a pack whose host channels are dithered or linked, on a ``route`` that decodes it without
    :func:`decode_field` / :func:`subtract_position_dither`: it would read the codes without the dither subtracted
    (an error up to ``step^2 / 4``, outside what the certificate prices) or miss the linked channels."""
    if is_host_dithered(meta) or is_linked(meta):
        raise ValueError(f"{route} does not read a pack whose host positions or field are stored with subtractive dither "
                         "or linked field channels (compression.dither, susc_field_basis.dither / linked): it would decode "
                         "them without the dither subtracted. Build the pack with host_dither=False and link_field=False "
                         "for this route")


def required_features(meta):
    """The features of this module a pack's header ``meta`` must list in ``requires``, in this order:
    :data:`FEATURE_HOST_DITHER` when its positions or field are dithered, :data:`FEATURE_LINKED_CHANNELS` when its field
    declares a linked channel (a ``linked`` list that is empty links nothing and requires nothing)."""
    return ([FEATURE_HOST_DITHER] if is_host_dithered(meta) else []) + ([FEATURE_LINKED_CHANNELS] if is_linked(meta) else [])


def _requires_list(value, where):
    """A ``requires`` value as a list of strings; ``None`` (absent) is the empty list; anything else refused by name."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(f, str) for f in value):
        raise ValueError(f"{where}: {REQUIRES} is a list of strings (the features a reader must implement); got {value!r}")
    return value


def state_requires(meta, carried=()):
    """``meta`` with ``meta["requires"]`` stating every feature a reader must implement, changed in place and returned:
    the list ``meta`` already carries, then each list in ``carried`` (the pieces' a pack is joined from: its windows, its
    shards), then :func:`required_features` of ``meta``, in that order and without duplicates. A new list is assigned,
    so a list ``meta`` shares with a piece's header is never changed. When the result is empty and ``meta`` carried no
    ``requires``, none is added: a pack with neither feature keeps its header as it was."""
    had = REQUIRES in meta
    out = list(_requires_list(meta.get(REQUIRES), "the pack's header"))
    for i, lst in enumerate(carried):
        out.extend(_requires_list(lst, f"piece {i}'s header"))
    out.extend(required_features(meta))
    out = list(dict.fromkeys(out))
    if out or had:
        meta[REQUIRES] = out
    return meta


def field_step_table(arrays, key="susc_path_scale"):
    """The field's step table as ``(n_blocks, n_ch, K)`` float64."""
    t = np.asarray(arrays[key], np.float64)
    return t[None] if t.ndim == 2 else t


def _blocks(arrays, a, b):
    return (np.asarray(arrays["band_block"], np.int64)[a:b] if "band_block" in arrays
            else np.zeros(b - a, np.int64))


def decode_field(arrays, pm, *, window=0, rows=None):
    """The reference decode of a field channel: ``(n, n_ch, K)`` float64 and its channel names, in the reader's
    convention (:func:`~dmipy_replay.replay.field.susc_path_coeffs`: the canonical twelve channels, or six without an
    anisotropic one, a channel the pack leaves out zero). The stored channels are ``(q - u) step`` (the dither
    subtracted where the descriptor states one, ``q step`` otherwise), each walker at its block's step; a linked
    channel is ``f`` times its decoded source. ``rows`` ``(a, b)`` decodes a walker range (default all)."""
    from dmipy_replay.replay.field import CHANNEL_NAMES, susc_path_coeffs
    n_all = _n_field_rows(arrays)
    a, b = (0, n_all) if rows is None else (int(rows[0]), int(rows[1]))
    sub = arrays if (a, b) == (0, n_all) else {k: (v[a:b] if _field_walker_key(k) else v) for k, v in arrays.items()}
    base = {k: v for k, v in pm.items() if k not in ("dither", "linked", "linked_check", "linked_refused")}
    C, names = susc_path_coeffs(sub, base)                     # q * step at each walker's block, canonical channels
    C = np.array(C, np.float64, copy=True)
    names = list(names)
    stored = list(pm["channels"])
    if pm.get("dither") is not None:
        K = C.shape[2]
        idx = [names.index(n) for n in stored]
        step = field_step_table(arrays)[_blocks(arrays, a, b)]                          # (n, n_stored, K)
        C[:, idx] -= descriptor_dither(pm["dither"], a, b, len(stored), K, window) * step[:, :, :K]
    pairs = declared_pairs(pm)
    if pairs:
        full = list(CHANNEL_NAMES)
        out = np.zeros((C.shape[0], len(full), C.shape[2]))
        out[:, [full.index(n) for n in names]] = C
        for c, s, f in pairs:
            out[:, full.index(c)] = f * out[:, full.index(s)]
        C, names = out, full
    return C, names


def _field_walker_key(k):
    """Whether a tensor of a field channel's arrays is walker-leading (the codes and the walkers' blocks)."""
    return k.startswith("susc_path_dct") or k == "band_block"


def _n_field_rows(arrays):
    for k, v in arrays.items():
        if k.startswith("susc_path_dct"):
            return int(np.shape(v)[0])
    raise ValueError("the arrays carry no field channel (susc_path_dct)")


def float_field_view(arrays, pm, *, window=0):
    """``(arrays, pm)`` of the field channel in today's FLOAT form (``bits`` None, the canonical channels, no dither,
    no link), from :func:`decode_field`: what a route that reads the float container reads, exactly the reference
    decode."""
    C, names = decode_field(arrays, pm, window=window)
    out = {k: v for k, v in pm.items() if k not in ("dither", "linked", "linked_check", "linked_refused", "container")}
    out.update(channels=names, n_ch=len(names), bits=None, dtype="float64")
    return {"susc_path_dct": C}, out


def subtract_position_dither(C, arrays, d, a, b, *, window=0):
    """Subtract the host dither from decoded position coefficients ``C`` ``(b - a, K + 2, n_axes)`` (``q step``, as
    :func:`~dmipy_replay.replay.compression.read_position_coeffs` reads rows ``a:b`` of ``arrays``) by the record ``d``:
    the bands ``C[:, 2:]`` less ``u step`` at each walker's block. The endpoints are stored exactly and carry none."""
    C = np.array(C, np.float64, copy=True)
    K, n_ax = C.shape[1] - 2, C.shape[2]
    scale = np.asarray(arrays["pos_band_scale"], np.float64)                            # (n_blocks, n_axes, K)
    u = descriptor_dither(d, a, b, n_ax, K, window)                                     # (n, n_axes, K)
    step = scale[_blocks(arrays, a, b)][:, :n_ax, :K]
    C[:, 2:, :] -= np.transpose(u * step, (0, 2, 1))
    return C


def read_positions(arrays, meta, *, window=0, rows=None):
    """The reference decode of a pack's position coefficients ``(n, K + 2, n_axes)`` float64: the reader's ``q step``
    with the host dither subtracted where ``meta["compression"]["dither"]`` states one."""
    from dmipy_replay.replay.compression import position_shape, read_position_coeffs, walker_rows
    n_all = int(position_shape(arrays)[0])
    a, b = (0, n_all) if rows is None else (int(rows[0]), int(rows[1]))
    sub = walker_rows(arrays, a, b) if (a, b) != (0, n_all) else arrays
    C = read_position_coeffs(sub, dtype=np.float64)
    d = (meta.get("compression") or {}).get("dither")
    return C if d is None else subtract_position_dither(C, arrays, d, a, b, window=window)


def join_records(records, n):
    """The ``dither`` record of shards merged in order (``n`` their walker counts): the first shard's with every
    shard's runs, one after another; ``None`` where no shard is dithered. Shards that disagree in whether they are
    dithered or in anything but their runs are refused by name."""
    if all(r is None for r in records):
        return None
    if any(r is None for r in records):
        raise ValueError("some shards store this host channel with subtractive dither and others do not; the shards of "
                         "one pack carry one coding")
    base = {k: v for k, v in records[0].items() if k != "runs"}
    for r in records[1:]:
        if {k: v for k, v in r.items() if k != "runs"} != base:
            raise ValueError("the shards' host dither records differ in more than their runs")
    runs = []
    for r, m in zip(records, n):
        check_record(r)
        if sum(int(x[2]) for x in r["runs"]) != int(m):
            raise ValueError("a shard's host dither runs do not cover its walkers")
        runs.extend([list(map(int, x)) for x in r["runs"]])
    seen = {}
    for seed, first, count in runs:                 # one stream value must never serve two walkers
        for lo, hi in seen.get(seed, []):
            if first < hi and lo < first + count:
                raise ValueError(f"two shards' host dither runs share walkers {max(first, lo)}..{min(first + count, hi) - 1} "
                                 f"of stream seed {seed}: their dither would repeat. Walk the shards with distinct seeds "
                                 "or walker ranges")
        seen.setdefault(seed, []).append((first, first + count))
    return dict(base, runs=runs)


# ------------------------------------------------------------------------------------------- the reference correction
def field_attenuation(arrays, pm, g, W_eff, *, rows=None):
    """``A_w`` ``(n,)``: what the field's subtractive dither multiplies ``exp(i phi_w)`` by in expectation, per walker,
    for a read whose cosine projection is ``g`` ``(K,)`` (s^1/2) and whose STORED channels weigh ``W_eff`` ``(n_stored,)``
    (T per unit coefficient: :func:`~dmipy_sim.replay.bank.stored_field_weights` at one direction, a linked channel's
    weight folded onto its source, since a linked channel carries its source's dither ``f`` times):
    ``prod_k prod_ch sinc(gamma g_k W_eff,ch step_b,ch,k / 2)`` (:func:`~dmipy_sim.replay.weighted_field.dither_attenuation`)
    at each walker's block's steps. 1 for a field stored without dither."""
    from dmipy_analytic.constants import GAMMA
    from .weighted_field import dither_attenuation
    n_all = _n_field_rows(arrays)
    a, b = (0, n_all) if rows is None else (int(rows[0]), int(rows[1]))
    if pm.get("dither") is None:
        return np.ones(b - a)
    g = np.asarray(g, np.float64)
    step = field_step_table(arrays)[:, :, :g.shape[0]]                                  # (n_blocks, n_stored, K)
    w = GAMMA * np.asarray(W_eff, np.float64)[:, None] * g[None, :]                       # (n_stored, K) rad per unit
    A = dither_attenuation(step.reshape(step.shape[0], -1), np.abs(w).reshape(-1))         # (n_blocks,)
    return A[_blocks(arrays, a, b)]


def position_attenuation(arrays, meta, W, *, rows=None):
    """``A_w`` ``(n,)`` of the positions' subtractive dither for a read whose band weights are ``W`` ``(K, n_axes)``
    (rad per unit band coefficient: ``gamma`` times the waveform's band projection):
    ``prod_k prod_a sinc(W_k,a step_k,a / 2)`` at each walker's block's steps. 1 without the dither."""
    from dmipy_replay.replay.compression import position_shape
    from .weighted_field import dither_attenuation
    n_all = int(position_shape(arrays)[0])
    a, b = (0, n_all) if rows is None else (int(rows[0]), int(rows[1]))
    if (meta.get("compression") or {}).get("dither") is None:
        return np.ones(b - a)
    W = np.asarray(W, np.float64)
    step = np.asarray(arrays["pos_band_scale"], np.float64)[:, :W.shape[1], :W.shape[0]]    # (n_blocks, n_axes, K)
    A = dither_attenuation(step.reshape(step.shape[0], -1), np.abs(W.T).reshape(-1))
    return A[_blocks(arrays, a, b)]


def corrected_signal(phi, A, w=None):
    """``sum_w w e^{i phi_w} / A_w / sum_w w``: the dithered read corrected for its attenuation, unbiased since
    ``E[e^{i eps}] = A_w`` for the uniform dither error ``eps`` of walker ``w``."""
    phi, A = np.asarray(phi, np.float64), np.asarray(A, np.float64)
    w = np.ones(phi.shape[0]) if w is None else np.asarray(w, np.float64)
    return np.sum(w * np.exp(1j * phi) / A) / np.sum(w)
