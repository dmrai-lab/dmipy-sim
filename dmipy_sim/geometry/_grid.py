"""The uniform cell grid every accelerated geometry shares: primitives bucketed into the cells their bounding
boxes overlap at setup, and the walker's 27-cell gather of those primitives inside the kernels.

A `Mesh` buckets its triangles, `PackedCurvedCylinders` and a `StrandFieldBasis` their segments, a `SphereUnion` its
spheres; on a periodic square (:func:`bucket_periodic_plane`) the concentric wall search and the near list of a
hollow-cylinder field bucket their cylinders. The (primitive, cell) pairs are generated with numpy and sorted once:
primitive ids ascending within each cell, ``-1`` padding, and a fixed overflow rule when a cap is given.

Two table forms exist, and each reader states which it keeps. :func:`bucket_occupied_by_bbox` stores only the rows of cells
that hold a primitive, plus one empty row, with an int32 index from grid cell to row (:func:`gather` reads
``ROWS[ROW[cids]]``): a long thin substrate in a big box then pays for its occupied cells, not for the box. The
dense form -- one row per grid cell, read by :func:`gather_dense` -- is kept by the readers whose layout is priced
on the dense table's bytes or whose tables are pinned by frozen references (the sphere union's levels, the myelin
wall search, the hollow-cylinder near list, and :func:`bucket_periodic_plane` which feeds them); their grids are
priced under a byte cap by construction. Both reads return the same candidates in the same order for the same
cells, so a walk is the same bytes over either form. The gather is traceable and runs under jit.
"""
from dmipy_sim._lazy_jax import jnp
import numpy as np

NEIGHBOUR_OFFSETS = np.array([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)], np.int32)
"""``(27, 3)`` cell offsets of a point's own cell and its 26 neighbours, x-major."""


def gather(ROWS, ROW, OFF, GMIN, CS, dims, r):
    """The primitive ids in the 27 cells around the point ``r`` and their validity, over the occupied-rows table.

    ``ROWS`` is the ``(n_rows, C)`` table of :func:`bucket_occupied_by_bbox` -- one row per cell that holds a primitive
    plus row 0, the empty row -- and ``ROW`` the ``(n_cells,)`` int32 index from grid cell to row (0 for a cell
    that holds nothing). ``OFF`` the ``(27, 3)`` offsets, ``GMIN`` the grid origin, ``CS`` the cell size and
    ``dims`` the ``(3,)`` grid dimensions, all device arrays. Returns ``(cand, valid)`` of length ``27 C``: the
    ids with the padding replaced by 0, and the mask of the real entries. The candidates and their order are the
    dense table's: row ``ROW[c]`` is cell ``c``'s row, and an empty cell reads row 0, all ``-1``.
    """
    c = cell_index(GMIN, CS, dims, r)
    nb = jnp.clip(c[None, :] + OFF, 0, dims - 1)
    cids = (nb[:, 0] * dims[1] + nb[:, 1]) * dims[2] + nb[:, 2]
    cand = ROWS[ROW[cids]].reshape(-1)
    valid = cand >= 0
    return jnp.where(valid, cand, 0), valid


def gather_dense(CELL, OFF, GMIN, CS, dims, r):
    """The dense-form read: ``CELL`` is the ``(n_cells, C)`` table with one row per grid cell.

    Same candidates, same order, as :func:`gather` over the occupied-rows form. Kept for the tables that keep
    the dense form -- the sphere union's levels, the myelin wall search and the hollow-cylinder near list price
    their layout on the dense table's bytes (the chosen layout is part of their recorded behaviour) or are
    pinned bit-for-bit by frozen references, and their construction rules read every cell's row; their grids are
    priced under a byte cap by construction, so the empty rows the occupied form would drop are already paid
    for. ``OFF`` the ``(27, 3)`` offsets, ``GMIN`` the grid origin, ``CS`` the cell size, ``dims`` the ``(3,)``
    grid dimensions, all device arrays. Returns ``(cand, valid)`` of length ``27 C``.
    """
    c = cell_index(GMIN, CS, dims, r)
    nb = jnp.clip(c[None, :] + OFF, 0, dims - 1)
    cids = (nb[:, 0] * dims[1] + nb[:, 1]) * dims[2] + nb[:, 2]
    cand = CELL[cids].reshape(-1)
    valid = cand >= 0
    return jnp.where(valid, cand, 0), valid


def cell_index(GMIN, CS, dims, r):
    """The ``(3,)`` int32 index of the cell holding the point ``r``, clipped to the grid: the cell :func:`gather`
    centres its offsets on."""
    return jnp.clip(jnp.floor((r - GMIN) / CS).astype(jnp.int32), 0, dims - 1)


def wrap_periodic(VMIN, L, PER, r):
    """``r`` wrapped into the box ``[VMIN, VMIN + L)`` on the axes where ``PER > 0``, unchanged on the others."""
    w = VMIN + jnp.mod(r - VMIN, L)
    return jnp.where(PER > 0, w, r)


def cell_pairs(lo, hi, dims):
    """The (cell id, primitive id) pairs of the bucketing rule, sorted by cell id.

    ``lo``/``hi`` are ``(n, 3)`` integer cell indices (inclusive) already clipped to ``dims``. Returns
    ``(cid_s, prim_s)`` as int64 arrays: every cell each primitive's bounding box overlaps, sorted by cell
    id with the primitive ids ascending within a cell -- a stable sort of the x-major / y / z-minor
    enumeration, so the order within a cell is the order :func:`bucket_by_bbox` writes. The budget check
    and the table builder share this one enumeration, so the width the check counts is the width the
    table stores.
    """
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    dims = np.asarray(dims, np.int64)
    n = lo.shape[0]
    span = hi - lo + 1                                            # (n, 3) cells per axis
    per = span.prod(1)                                            # cells per primitive
    prim = np.repeat(np.arange(n), per)                           # primitive id of each pair
    # local (ix, iy, iz) within each primitive's box, in the x-major / y / z-minor order of the
    # loop this replaces, so ids stay ascending within a cell after a stable sort
    off = np.arange(per.sum()) - np.repeat(np.cumsum(per) - per, per)
    sp = span[prim]
    iz = off % sp[:, 2]
    iy = (off // sp[:, 2]) % sp[:, 1]
    ix = off // (sp[:, 2] * sp[:, 1])
    cx = lo[prim, 0] + ix
    cy = lo[prim, 1] + iy
    cz = lo[prim, 2] + iz
    cid = (cx * dims[1] + cy) * dims[2] + cz
    order = np.argsort(cid, kind="stable")                        # keeps ascending prim per cell
    return cid[order], prim[order]


def bucket_by_bbox(lo, hi, dims, cap=None):
    """Dense int32 cell table of primitive ids from inclusive, clipped cell-index boxes.

    Returns ``(table, C, max_occ, overflow)``. The table has one row per grid cell in
    x-major order, with ascending primitive ids and ``-1`` padding. ``C`` is the row
    width, ``max_occ`` the largest uncapped count, and ``overflow`` the number of ids
    dropped by the cap.
    """
    table, _, width, max_occ, overflow = _bucket(lo, hi, dims, cap, occupied=False)
    return table, width, max_occ, overflow


def bucket_occupied_by_bbox(lo, hi, dims, cap=None):
    """Occupied-rows cell table and cell-to-row index from primitive cell-index bounding boxes.

    ``lo``/``hi`` are ``(n, 3)`` integer cell indices (inclusive) already clipped to ``dims``. Returns
    ``(table, ROW, C, max_occ, overflow)``: ``table`` is ``(n_occupied + 1, C)`` int32 -- one row per cell
    that holds a primitive, in ascending cell order, plus row 0, the empty row (all ``-1``) that every empty
    cell reads; ids ascend within a row and ``-1`` pads it. ``ROW`` is the ``(n_cells,)`` int32 index from
    grid cell to row, 0 for a cell that holds nothing. ``C`` is the row width (``max_occ`` or ``cap``),
    ``max_occ`` the fullest cell's count, and ``overflow`` the ids dropped by ``cap``. The candidates
    :func:`gather` reads are the dense table's, in the same order: row ``ROW[c]`` is cell ``c``'s old dense
    row. No per-cell temporary is allocated beyond ``ROW`` itself -- the counts come from the sorted pairs --
    so a big mostly-empty grid costs its pairs, not its cells.
    """
    return _bucket(lo, hi, dims, cap, occupied=True)


def _bucket(lo, hi, dims, cap, *, occupied):
    n_cells = int(np.prod(dims, dtype=np.int64))
    cid_s, prim_s = cell_pairs(lo, hi, dims)
    cells, counts = np.unique(cid_s, return_counts=True)
    max_occ = int(counts.max()) if counts.size else 0
    width = max_occ if cap is None else int(cap)
    if np.asarray(lo).shape[0] or cap is None:
        width = max(width, 1)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    rank = np.arange(cid_s.size) - starts
    keep = rank < width
    overflow = int((~keep).sum())
    cell_ids = cid_s[keep]
    index = None
    n_rows = n_cells
    if occupied:
        index = np.zeros(n_cells, np.int32)
        index[cells] = np.arange(1, cells.size + 1, dtype=np.int32)
        cell_ids = index[cell_ids]
        n_rows = cells.size + 1
    table = np.full((n_rows, width), -1, np.int32)
    table[cell_ids, rank[keep]] = prim_s[keep].astype(np.int32)
    return table, index, width, max_occ, overflow


def periodic_spans(lo, hi, G):
    """Per object the cell-index intervals ``[a, b]`` that cover the unwrapped index range ``[lo, hi]`` on a periodic
    axis of ``G`` cells: one interval (the whole axis when the range spans ``G`` cells or more, else ``[lo mod G,
    hi mod G]`` when it does not cross the seam) or two (``[lo mod G, G - 1]`` and ``[0, hi mod G]``). Returns
    ``(a1, b1, a2, b2, two)``; the intervals of one object are disjoint."""
    full = (hi - lo + 1) >= G
    a, b = np.mod(lo, G), np.mod(hi, G)
    two = (~full) & (a > b)
    a1 = np.where(full, 0, a)
    b1 = np.where(full, G - 1, np.where(two, G - 1, b))
    a2 = np.where(two, 0, 0)
    b2 = np.where(two, b, -1)
    return a1, b1, a2, b2, two


def bucket_periodic_plane(c, half, L, G):
    """Cell table ``(G * G, C)`` of object ids on a ``G x G`` grid over the periodic square ``[-L/2, L/2)^2``.

    Cell ``(i, j)`` (id ``i * G + j``, ``i`` along x) covers ``[-L/2 + i s, -L/2 + (i + 1) s)`` x the same in y, ``s
    = L / G``. Object ``k`` (centre ``c`` ``(n, 2)``, metres) is listed in every cell its box ``c_k +- half_k`` meets
    on the cell-index lattice, its index range split at the periodic seam into the intervals of
    :func:`periodic_spans` and bucketed by :func:`bucket_by_bbox`. Ids ascend within a cell, ``-1`` pads a row; ``C``
    is the fullest cell's count.

    The DENSE form is returned, one row per cell: the readers of this table (the myelin wall search and the
    hollow-cylinder near list) price their layout on the dense table's bytes and read every cell's row in their
    construction rules, and the near list is pinned bit-for-bit by a frozen reference -- see :func:`gather_dense`.
    """
    c = np.asarray(c, np.float64)
    half = np.asarray(half, np.float64)
    n = c.shape[0]
    s = L / G
    lo = np.floor((c - half[:, None] + L / 2.0) / s).astype(np.int64)
    hi = np.floor((c + half[:, None] + L / 2.0) / s).astype(np.int64)
    xa1, xb1, xa2, xb2, x2 = periodic_spans(lo[:, 0], hi[:, 0], G)
    ya1, yb1, ya2, yb2, y2 = periodic_spans(lo[:, 1], hi[:, 1], G)
    own, LO, HI = [], [], []
    for (xa, xb, xm) in ((xa1, xb1, np.ones(n, bool)), (xa2, xb2, x2)):
        for (ya, yb, ym) in ((ya1, yb1, np.ones(n, bool)), (ya2, yb2, y2)):
            m = xm & ym
            own.append(np.flatnonzero(m))
            LO.append(np.stack([xa[m], ya[m], np.zeros(m.sum(), np.int64)], 1))
            HI.append(np.stack([xb[m], yb[m], np.zeros(m.sum(), np.int64)], 1))
    own = np.concatenate(own)
    order = np.argsort(own, kind="stable")                # rows by object: ids ascend within a cell
    own = own[order]
    table, _, _, _ = bucket_by_bbox(np.concatenate(LO)[order], np.concatenate(HI)[order], (G, G, 1))
    valid = table >= 0
    return np.where(valid, own[np.where(valid, table, 0)], -1).astype(np.int32)
