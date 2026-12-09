"""Per-walker signed count sketches of source-ordered susceptibility fields.

Two rules share the splitmix64 mix of a walker key ``K = k0 | k1 << 32`` and a source index ``i``, each under its
own domain ``D = sha256(rule)[:8]`` read little-endian: ``z = sm64(K ^ D ^ sm64(i))``, bucket ``(z >> 32) % G`` and
sign ``+1`` when ``z & 1`` else ``-1``.

``salted-hash/1`` is one sketch over every source: the ``G`` bucket columns are zero placeholders in the weight
matrix and a column's per-source value is the walker's salted sign where the source's bucket is the column's.

``salted-hash/2`` is one sketch per group of sources: every source lies in exactly one group ``q(i)``, the outer
radius quartile ``q = #(b_i > e_k)`` against the edges ``e = np.quantile(b, [0.25, 0.5, 0.75])``. Group ``q`` owns a
block of ``G_g`` columns, each carrying the group's 0/1 mask in the weight matrix, and column ``(q, j)``'s per-source
value is ``sign_i * [bucket_i == j] * W[i, col]``: the signed sum over the walker's sources in group ``q`` whose
bucket is ``j``.
"""

import json
from hashlib import sha256

import numpy as np


RULE = "salted-hash/1"
RULE_GROUPED = "salted-hash/2"
_DOMAINS = {rule: np.uint64(int.from_bytes(sha256(rule.encode()).digest()[:8], "little"))
            for rule in (RULE, RULE_GROUPED)}
_DOMAIN = _DOMAINS[RULE]

#: The grouped rule's groups: the outer-radius quartiles.
GROUP_RULE = "outer-radius quartile, q = #(b_i > e_k)"
QUARTILES = (0.25, 0.5, 0.75)
N_GROUPS = len(QUARTILES) + 1
#: How a grouped spec states its edges: the numbers depend on the substrate, so the spec names their derivation and
#: their encoding, and the record beside it carries the values and their own digest (:func:`edges_record`).
EDGES_RULE = ("np.quantile(b, [0.25, 0.5, 0.75]) (linear), float64; the values are the record's edges (float.hex) "
              "and edges_sha256 the sha256 of their little-endian float64 bytes")


def _splitmix64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _domain(rule):
    if rule not in _DOMAINS:
        raise ValueError(f"field_sketch.rule requires {RULE!r} or {RULE_GROUPED!r}, got {rule!r}")
    return _DOMAINS[rule]


def bucket_sign(keys, sources, G, rule=RULE):
    """Return (walker, source) bucket indices and ±1 signs for uint32 keys and source indices under ``rule``.

    ``G`` is the bucket count of the rule: the sketch's under ``salted-hash/1``, a group's (``G_g``) under
    ``salted-hash/2``.
    """
    domain = _domain(rule)
    keys = np.asarray(keys, dtype=np.uint64)
    sources = np.atleast_1d(np.asarray(sources, dtype=np.uint64))
    key = keys[:, 0] | (keys[:, 1] << np.uint64(32))
    z = _splitmix64(key[:, None] ^ domain ^ _splitmix64(sources))
    buckets = ((z >> np.uint64(32)) % np.uint64(G)).astype(np.int8)
    signs = np.where(z & np.uint64(1), np.int8(1), np.int8(-1))
    return buckets, signs


def signed_buckets(keys, n_sources, G, rule=RULE):
    """Return signed one-based int8 bucket indices in walker and source order under ``rule``."""
    sources = np.arange(n_sources, dtype=np.uint32)
    codes = np.empty((len(keys), n_sources), dtype=np.int8)
    rows = max(1, (1 << 20) // n_sources)
    for first in range(0, len(keys), rows):
        part = slice(first, first + rows)
        buckets, signs = bucket_sign(keys[part], sources, G, rule)
        codes[part] = (buckets + np.int8(1)) * signs
    return codes


def quartile_edges(outer_radii):
    """The grouped rule's three edges: ``np.quantile(b, [0.25, 0.5, 0.75])`` (linear) in float64."""
    return np.quantile(np.asarray(outer_radii, dtype=np.float64), QUARTILES)


def quartile_groups(outer_radii, edges):
    """Each source's group ``q = #(b_i > e_k)`` in [0, 4)."""
    b = np.asarray(outer_radii, dtype=np.float64)
    return np.sum(b[:, None] > np.asarray(edges, dtype=np.float64)[None, :], axis=1)


def edges_record(edges):
    """The edges as exact float64 hex strings and the sha256 of their little-endian float64 bytes."""
    edges = np.asarray(edges, dtype="<f8")
    return [float(e).hex() for e in edges], sha256(edges.tobytes()).hexdigest()


def spec_json(G, moments):
    """Return the canonical salted-hash/1 JSON for G buckets and the fixed moment orders."""
    return json.dumps(dict(rule=RULE, mix="splitmix64", domain="sha256('salted-hash/1')[:8] little-endian",
                           key="k0 | k1 << 32", z="sm64(K ^ D ^ sm64(i))", bucket="(z >> 32) % G",
                           sign="z & 1 -> +1 else -1", G=int(G), moments=[int(m) for m in moments],
                           moment_x="2 (b - b_min) / (b_max - b_min) - 1", p1_dense=True),
                      sort_keys=True, separators=(",", ":"))


def grouped_spec_json(G_g, moments, group_columns):
    """Return the canonical salted-hash/2 JSON for ``G_g`` buckets per group, the column block of each group (in
    group order) and the fixed moment orders.

    The spec carries no edge values: it states the group rule and how the edges are derived and encoded
    (:data:`EDGES_RULE`), so one layout has one spec digest on every substrate, and the record beside it binds the
    substrate's edges by their own digest (:func:`sketch_record`).
    """
    return json.dumps(dict(rule=RULE_GROUPED, mix="splitmix64", domain="sha256('salted-hash/2')[:8] little-endian",
                           key="k0 | k1 << 32", z="sm64(K ^ D2 ^ sm64(i))", bucket="(z >> 32) % G_g",
                           sign="z & 1 -> +1 else -1", G_g=int(G_g), group_rule=GROUP_RULE, edges=EDGES_RULE,
                           group_columns=[[int(c) for c in block] for block in group_columns],
                           mask="W[i, col] = [q(i) == q] on every column of group q's block",
                           column_value="sign_i * [bucket_i == j] * W[i, col]",
                           moments=[int(m) for m in moments],
                           moment_x="2 (b - b_min) / (b_max - b_min) - 1", p1_dense=True),
                      sort_keys=True, separators=(",", ":"))


def group_blocks(columns, G_g):
    """The ordered sketch columns cut into the groups' blocks of ``G_g``: column ``(q, j)`` is ``columns[q G_g + j]``."""
    return [list(columns[q * G_g:(q + 1) * G_g]) for q in range(len(columns) // G_g)]


def sketch_record(columns, width, *, rule=RULE, G=None, edges=None):
    """Bind ordered bucket columns and the canonical rule for the remaining fixed moment columns.

    Under ``salted-hash/2`` give ``G`` (buckets per group) and the three ``edges``; the record then carries the
    edges as float64 hex strings and their ``edges_sha256`` beside the spec.
    """
    moments = range(1, width - len(columns) + 1)
    if rule == RULE:
        spec = spec_json(len(columns), moments)
        return dict(sketch_columns=list(columns), sketch=dict(spec=spec, spec_sha256=sha256(spec.encode()).hexdigest()))
    _domain(rule)
    spec = grouped_spec_json(G, moments, group_blocks(columns, int(G)))
    hexes, digest = edges_record(edges)
    return dict(sketch_columns=list(columns), sketch=dict(spec=spec, spec_sha256=sha256(spec.encode()).hexdigest(),
                                                          edges=hexes, edges_sha256=digest))


def record_rule(sketch):
    """The rule a stored sketch record's canonical spec names."""
    try:
        rule = json.loads(sketch["spec"]).get("rule")
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("weighted_field.sketch.spec does not match the canonical rule for these columns") from exc
    if rule not in _DOMAINS:
        raise ValueError("weighted_field.sketch.spec does not match the canonical rule for these columns")
    return rule


def check_sketch_record(sketch, columns, width):
    """Refuse a stored sketch record that is not the canonical record of its rule for these columns; return the
    rule. The spec digest is checked by the caller."""
    rule = record_rule(sketch)
    if rule == RULE:
        if sketch["spec"] != sketch_record(columns, width)["sketch"]["spec"]:
            raise ValueError("weighted_field.sketch.spec does not match the canonical rule for these columns")
        return rule
    G_g = json.loads(sketch["spec"]).get("G_g")
    hexes = sketch.get("edges")
    try:
        edges = [float.fromhex(h) for h in hexes]
    except (TypeError, ValueError) as exc:
        raise ValueError("weighted_field.sketch.edges requires the salted-hash/2 edges as float64 hex strings") from exc
    if len(edges) != len(QUARTILES) or edges_record(edges)[0] != list(hexes):
        raise ValueError("weighted_field.sketch.edges requires the salted-hash/2 edges as float64 hex strings")
    if edges_record(edges)[1] != sketch.get("edges_sha256"):
        raise ValueError("weighted_field.sketch.edges_sha256 does not match the stored edges")
    if (not isinstance(G_g, int) or isinstance(G_g, bool) or G_g < 1
            or sketch["spec"] != sketch_record(columns, width, rule=rule, G=G_g, edges=edges)["sketch"]["spec"]):
        raise ValueError("weighted_field.sketch.spec does not match the canonical rule for these columns")
    return rule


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


def _grouped_edges(edges):
    if (not isinstance(edges, (list, tuple, np.ndarray)) or len(edges) != len(QUARTILES)
            or any(not isinstance(e, (float, int, np.floating, np.integer)) or isinstance(e, bool) for e in edges)):
        raise ValueError(f"{RULE_GROUPED}: field_sketch.edges requires the three outer-radius quartile edges")
    edges = np.asarray(edges, dtype=np.float64)
    if not np.isfinite(edges).all() or np.any(np.diff(edges) < 0):
        raise ValueError(f"{RULE_GROUPED}: field_sketch.edges requires three finite nondecreasing edges")
    return edges


def _validate_grouped(sketch, weights, columns, G, outer_radii):
    """The grouped rule's conditions on the masks, each refused by its own name."""
    edges = _grouped_edges(sketch.get("edges"))
    if len(columns) != N_GROUPS * G:
        raise ValueError(f"{RULE_GROUPED}: field_sketch.G is the bucket count per group (G_g); {N_GROUPS} groups of "
                         f"G_g = {int(G)} need {N_GROUPS * int(G)} columns, got {len(columns)}")
    masks = weights[:, list(columns)]
    if not np.any(masks):
        raise ValueError(f"{RULE_GROUPED}: field_sketch.columns are zero placeholders in field_weights; the rule "
                         f"requires each group's 0/1 mask in its columns")
    if not np.all((masks == 0) | (masks == 1)):
        raise ValueError(f"{RULE_GROUPED}: field_sketch.columns must carry 0/1 group masks in field_weights")
    blocks = masks.reshape(len(masks), N_GROUPS, int(G))
    if np.any(blocks != blocks[:, :, :1]):
        raise ValueError(f"{RULE_GROUPED}: every column of a group's block must carry the same mask")
    counts = blocks[:, :, 0].sum(axis=1)
    if np.any(counts != 1):
        raise ValueError(f"{RULE_GROUPED}: the group blocks must partition the sources (each source in exactly one "
                         f"group): {int(np.sum(counts == 0))} in none, {int(np.sum(counts > 1))} in several")
    if outer_radii is not None:
        b = np.asarray(outer_radii, dtype=np.float64)
        if b.shape != (len(masks),):
            raise ValueError("field_weights requires one row per field source, in source order")
        if not np.array_equal(quartile_edges(b), edges):
            raise ValueError(f"{RULE_GROUPED}: field_sketch.edges are not np.quantile(b, {list(QUARTILES)}) of the "
                             f"sources' outer radii")
        wrong = np.flatnonzero(np.argmax(blocks[:, :, 0], axis=1) != quartile_groups(b, edges))
        if wrong.size:
            raise ValueError(f"{RULE_GROUPED}: the group masks disagree with {GROUP_RULE} at {wrong.size} sources "
                             f"(first: {int(wrong[0])})")


def validate_sketch(sketch, weights, partition, *, outer_radii=None):
    """Validate the rule, bucket count and its weight columns and return the bucket columns.

    ``salted-hash/1``: ``G`` columns, zero placeholders. ``salted-hash/2``: ``edges`` (the three quartile edges),
    ``G`` the buckets per group and ``4 G`` columns, group ``q``'s block ``columns[q G:(q + 1) G]`` carrying its 0/1
    mask in every column, the blocks a partition of the sources; with the sources' ``outer_radii`` the edges must be
    their quartiles and the masks their groups.
    """
    if not isinstance(sketch, dict) or not isinstance(sketch.get("rule"), str) or sketch["rule"] not in _DOMAINS:
        raise ValueError(f"field_sketch.rule requires {RULE!r} or {RULE_GROUPED!r}")
    G = sketch.get("G")
    if not isinstance(G, (int, np.integer)) or isinstance(G, (bool, np.timedelta64)) or not 1 <= G <= 64:
        raise ValueError("field_sketch.G requires an integer in [1, 64]")
    columns = sketch_columns(sketch.get("columns"), weights.shape[1])
    if sketch["rule"] == RULE:
        if len(columns) != G:
            raise ValueError("field_sketch.columns must have length G")
        if np.any(weights[:, columns] != 0):
            raise ValueError("field_sketch.columns must be zero in field_weights")
    else:
        _validate_grouped(sketch, weights, columns, G, outer_radii)
    if partition is not None and np.isin(partition, columns).any():
        raise ValueError("field_partition overlaps field_sketch.columns")
    return columns


#: The released g-channel layout: G salted sketch buckets plus Legendre moments P1..P5 of the source outer radius,
#: P1 stored on every walker. The digest is the canonical spec of that layout (spec_json(8, [1, 2, 3, 4, 5])).
LAYOUT_G = 8
LAYOUT_MOMENT_ORDER = 5
LAYOUT_SPEC_SHA256 = "c87f172b1ee3fca8a0c3b982da977ae269200d49f23561470bfa46df78a5b46e"

#: The released grouped g-channel layout (``groups="quartile"``): P1 dense, four salted-hash/2 sketches of
#: LAYOUT_G_GROUP buckets (one per outer-radius quartile, column ``1 + 4 q + j``), then P2..P5: 21 columns. The digest
#: is the canonical spec of that layout, ``grouped_spec_json(4, [1, 2, 3, 4, 5], [[1..4], [5..8], [9..12],
#: [13..16]])``, which holds no edge values; a walk's record carries the substrate's edges and their own sha256.
LAYOUT_G_GROUP = 4
LAYOUT_SPEC_SHA256_GROUPED = "23097c161360d5e4958499b921675141a52b22767518a49e343d91908419e5fe"


def g_channel_layout(outer_radii, thresholds, *, G=None, moment_order=LAYOUT_MOMENT_ORDER, groups=None,
                     G_group=LAYOUT_G_GROUP):
    """The weight matrix, selection groups and sketch input of the g-channel layout for sources with ``outer_radii``.

    ``groups=None`` (the default) is the ``salted-hash/1`` layout. Columns: 0 = P1 (group ``all``: every walker),
    1..G = the salted sketch buckets (zero placeholders; the walk computes them per walker key; ``G`` defaults to
    :data:`LAYOUT_G`), G+1.. = P2..P``moment_order``.

    ``groups="quartile"`` is the ``salted-hash/2`` layout: column 0 = P1, then one sketch of ``G_group`` buckets per
    outer-radius quartile ``q = #(b_i > e_k)``, ``e = np.quantile(b, [0.25, 0.5, 0.75])``, column ``1 + G_group q + j``
    carrying group ``q``'s 0/1 mask (the walk multiplies it by the walker's salted sign where the source's bucket is
    ``j``), then P2..P``moment_order``. ``G`` is the ``salted-hash/1`` count and is refused here.

    The sketch and P2.. form the ``g-subset/1`` group with the per-voxel ``thresholds``. Moments are Legendre
    polynomials of x = 2 (b - b_min) / (b_max - b_min) - 1. Returns ``(weights, field_selections, field_sketch)`` for
    the walk's ``field_weights``, ``field_selections`` and ``field_sketch`` inputs.
    """
    b = np.asarray(outer_radii, dtype=np.float64)
    if b.ndim != 1 or b.size < 2 or not np.isfinite(b).all() or b.max() <= b.min():
        raise ValueError("g_channel_layout requires at least two finite, distinct outer radii")
    if not isinstance(moment_order, (int, np.integer)) or moment_order < 1:
        raise ValueError("g_channel_layout.moment_order must be a positive integer")
    if groups not in (None, "quartile"):
        raise ValueError(f"g_channel_layout.groups requires None (salted-hash/1) or 'quartile' (salted-hash/2), "
                         f"got {groups!r}")
    if groups is None:
        G = LAYOUT_G if G is None else G
        n_sketch = int(G)
    else:
        if G is not None:
            raise ValueError("g_channel_layout.G is the salted-hash/1 bucket count; the grouped layout's buckets per "
                             "group are G_group")
        if (not isinstance(G_group, (int, np.integer)) or isinstance(G_group, bool)
                or not 1 <= G_group <= 64 // N_GROUPS):
            raise ValueError(f"g_channel_layout.G_group requires an integer in [1, {64 // N_GROUPS}]")
        n_sketch = N_GROUPS * int(G_group)
    x = 2 * (b - b.min()) / (b.max() - b.min()) - 1
    P = np.polynomial.legendre.legvander(x, int(moment_order))[:, 1:]          # P1..Pm
    width = 1 + n_sketch + int(moment_order) - 1
    W = np.zeros((b.size, width))
    W[:, 0] = P[:, 0]
    W[:, 1 + n_sketch:] = P[:, 1:]
    sketch_cols = list(range(1, 1 + n_sketch))
    subset_cols = sketch_cols + list(range(1 + n_sketch, width))
    selections = [{"columns": [0], "selector": "all"},
                  {"columns": subset_cols, "selector": {"g-subset/1": [int(t) for t in thresholds]}}]
    if groups is None:
        return W, selections, {"rule": RULE, "G": int(G), "columns": sketch_cols}
    edges = quartile_edges(b)
    q = quartile_groups(b, edges)
    for group, block in enumerate(group_blocks(sketch_cols, int(G_group))):
        W[:, block] = (q == group)[:, None]
    sketch = {"rule": RULE_GROUPED, "G": int(G_group), "columns": sketch_cols, "edges": [float(e) for e in edges]}
    return W, selections, sketch
