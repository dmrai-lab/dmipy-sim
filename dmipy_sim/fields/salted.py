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
