"""Per-walker signed count sketches of source-ordered susceptibility fields."""

import json
from hashlib import sha256

import numpy as np


RULE = "salted-hash/1"
_DOMAIN = np.uint64(int.from_bytes(sha256(RULE.encode()).digest()[:8], "little"))


def _splitmix64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def bucket_sign(keys, sources, G):
    """Return (walker, source) bucket indices and ±1 signs for uint32 keys and source indices."""
    keys = np.asarray(keys, dtype=np.uint64)
    sources = np.atleast_1d(np.asarray(sources, dtype=np.uint64))
    key = keys[:, 0] | (keys[:, 1] << np.uint64(32))
    z = _splitmix64(key[:, None] ^ _DOMAIN ^ _splitmix64(sources))
    buckets = ((z >> np.uint64(32)) % np.uint64(G)).astype(np.int8)
    signs = np.where(z & np.uint64(1), np.int8(1), np.int8(-1))
    return buckets, signs


def signed_buckets(keys, n_sources, G):
    """Return signed one-based int8 bucket indices in walker and source order."""
    sources = np.arange(n_sources, dtype=np.uint32)
    codes = np.empty((len(keys), n_sources), dtype=np.int8)
    rows = max(1, (1 << 20) // n_sources)
    for first in range(0, len(keys), rows):
        part = slice(first, first + rows)
        buckets, signs = bucket_sign(keys[part], sources, G)
        codes[part] = (buckets + np.int8(1)) * signs
    return codes


def spec_json(G, moments):
    """Return the canonical salted-hash/1 JSON for G buckets and the fixed moment orders."""
    return json.dumps(dict(rule=RULE, mix="splitmix64", domain="sha256('salted-hash/1')[:8] little-endian",
                           key="k0 | k1 << 32", z="sm64(K ^ D ^ sm64(i))", bucket="(z >> 32) % G",
                           sign="z & 1 -> +1 else -1", G=int(G), moments=[int(m) for m in moments],
                           moment_x="2 (b - b_min) / (b_max - b_min) - 1", p1_dense=True),
                      sort_keys=True, separators=(",", ":"))


def sketch_record(columns, width):
    """Bind ordered bucket columns and the canonical rule for the remaining fixed moment columns."""
    G = len(columns)
    spec = spec_json(G, range(1, width - G + 1))
    return dict(sketch_columns=list(columns), sketch=dict(spec=spec, spec_sha256=sha256(spec.encode()).hexdigest()))


def sketch_columns(columns, width):
    """Validate and return the ordered bucket columns of a weight matrix of the given width."""
    if (not isinstance(columns, (list, tuple, np.ndarray))
            or isinstance(columns, np.ndarray) and columns.ndim != 1
            or not 1 <= len(columns) <= 64
            or any(not isinstance(c, (int, np.integer)) or isinstance(c, (bool, np.timedelta64))
                   or not 0 <= c < width for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError("field_sketch.columns requires distinct weight column indices")
    return tuple(int(c) for c in columns)


def validate_sketch(sketch, weights, partition):
    """Validate the rule, bucket count and zero placeholders and return the bucket columns."""
    if not isinstance(sketch, dict) or not isinstance(sketch.get("rule"), str) or sketch["rule"] != RULE:
        raise ValueError(f"field_sketch.rule requires {RULE!r}")
    G = sketch.get("G")
    if not isinstance(G, (int, np.integer)) or isinstance(G, (bool, np.timedelta64)) or not 1 <= G <= 64:
        raise ValueError("field_sketch.G requires an integer in [1, 64]")
    columns = sketch_columns(sketch.get("columns"), weights.shape[1])
    if len(columns) != G:
        raise ValueError("field_sketch.columns must have length G")
    if np.any(weights[:, columns] != 0):
        raise ValueError("field_sketch.columns must be zero in field_weights")
    if partition is not None and np.isin(partition, columns).any():
        raise ValueError("field_partition overlaps field_sketch.columns")
    return columns


#: The released g-channel layout: G salted sketch buckets plus Legendre moments P1..P5 of the source outer radius,
#: P1 stored on every walker. The digest is the canonical spec of that layout (spec_json(8, [1, 2, 3, 4, 5])).
LAYOUT_G = 8
LAYOUT_MOMENT_ORDER = 5
LAYOUT_SPEC_SHA256 = "c87f172b1ee3fca8a0c3b982da977ae269200d49f23561470bfa46df78a5b46e"


def g_channel_layout(outer_radii, thresholds, *, G=LAYOUT_G, moment_order=LAYOUT_MOMENT_ORDER):
    """The weight matrix, selection groups and sketch input of the g-channel layout for sources with ``outer_radii``.

    Columns: 0 = P1 (group ``all``: every walker), 1..G = the salted sketch buckets (zero placeholders; the walk
    computes them per walker key), G+1.. = P2..P``moment_order``. The sketch and P2.. form the ``g-subset/1`` group
    with the per-voxel ``thresholds``. Moments are Legendre polynomials of x = 2 (b - b_min) / (b_max - b_min) - 1.
    Returns ``(weights, field_selections, field_sketch)`` for the walk's ``field_weights``, ``field_selections`` and
    ``field_sketch`` inputs.
    """
    b = np.asarray(outer_radii, dtype=np.float64)
    if b.ndim != 1 or b.size < 2 or not np.isfinite(b).all() or b.max() <= b.min():
        raise ValueError("g_channel_layout requires at least two finite, distinct outer radii")
    if not isinstance(moment_order, (int, np.integer)) or moment_order < 1:
        raise ValueError("g_channel_layout.moment_order must be a positive integer")
    x = 2 * (b - b.min()) / (b.max() - b.min()) - 1
    P = np.polynomial.legendre.legvander(x, int(moment_order))[:, 1:]          # P1..Pm
    width = 1 + int(G) + int(moment_order) - 1
    W = np.zeros((b.size, width))
    W[:, 0] = P[:, 0]
    W[:, 1 + int(G):] = P[:, 1:]
    sketch_cols = list(range(1, 1 + int(G)))
    subset_cols = sketch_cols + list(range(1 + int(G), width))
    selections = [{"columns": [0], "selector": "all"},
                  {"columns": subset_cols, "selector": {"g-subset/1": [int(t) for t in thresholds]}}]
    sketch = {"rule": RULE, "G": int(G), "columns": sketch_cols}
    return W, selections, sketch
