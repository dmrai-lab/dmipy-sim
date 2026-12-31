"""Triangular-mesh geometry with spatial acceleration and optional 3D periodicity.

``Mesh`` lets the Monte-Carlo engine run arbitrary closed *or* periodic triangular
surface meshes (e.g. dense multi-cell microstructure phantoms exported as PLY) with
the same physics as the analytic geometries: restricted diffusion, surface
relaxivity (Brownstein–Tarr) and membrane permeability (Powles).

Design
------
* **Spatial acceleration.** A static uniform grid buckets every triangle by the
  cells its axis-aligned bounding box overlaps, and keeps only the rows of cells that hold a
  triangle -- one empty row plus an int32 index from grid cell to row -- so a long thin substrate
  in a big box pays for its occupied cells, not for the box.  Each step only tests the triangles
  in the walker's 27-cell neighbourhood, turning the per-step cost from
  ``O(n_triangles)`` into ``O(candidates)`` — the difference between "intractable"
  and "seconds" on a 10^6-triangle mesh.  This is exact provided the grid cell size
  is at least the maximum single step (guaranteed by the ``cell_size`` default,
  which is tied to the diffusion step).  The gather reads ``ROWS[ROW[cids]]``; the candidates and
  their order are the dense table's, so the walk is the same bytes over either form.
* **3D periodicity** (``periodic=True``).  Triangles within one cell of a periodic
  face are replicated ("ghosts") across to the opposite side, so a walker crossing
  the box sees the continuing structure.  Geometry queries use the *wrapped*
  position while the returned position stays *continuous* (unfolded), which keeps
  the gradient phase correct — the same convention the packed geometries use.  The
  box faces are wrap planes, **not** reflecting walls, so open (clipped) cells on
  the boundary are stitched to their periodic partners.
* **Smooth reflection.** Reflections and surface-relaxivity path lengths use a
  barycentrically-interpolated vertex normal, reducing the flat-facet error from
  ``O(h/R)`` to ``O(h^2/R^2)`` in the triangle edge length ``h``.
* **Leak-proof permeation.** The Powles crossing decision is taken once, at the
  first membrane hit; if the walker reflects, the remainder of the step is resolved
  by a multi-bounce reflection scan (no further crossing draws).  This neither
  leaks walkers through convex corners nor double-counts crossings there.

Accuracy note
-------------
Restricted diffusion and surface relaxivity reach the Monte-Carlo noise floor even
for coarse meshes; membrane *permeability* is more sensitive to the surface
tessellation (its bias falls ~``O(h^2)``), so accurate permeability needs a fairly
fine mesh (edge length ``<~ 0.04`` of the local feature radius).
"""
from __future__ import annotations

from collections.abc import Mapping
import itertools
import math
from collections import deque
import warnings
from typing import NamedTuple

from dmipy_sim._lazy_jax import jax, jnp, lazy_program
from ._grid import bucket_occupied_by_bbox, cell_pairs, NEIGHBOUR_OFFSETS, gather, wrap_periodic
from ._boundary import vdot, BounceLoop, wall_hit, specular, transmit_probability, off_wall, wall_push
import numpy as np

from .base import Geometry, LengthScales, placement_seed
from ..compartments import POOL_NAMES, Compartments, Pool

# Above this median-edge / feature-radius ratio the surface is too coarsely
# tessellated for membrane permeability to reach the MC noise floor (its faceting
# bias falls ~O(h^2); measured: ratio 0.075 -> ~8x noise, 0.038 -> at noise floor).
# Restricted diffusion and surface relaxivity are unaffected at these ratios.
_PERM_EDGE_RATIO_MAX = 0.05


_DEFAULT_MAX_GRID_BYTES = 2 * 1024**3


def _check_grid_budget(lo, hi, dims, cap, max_grid_bytes: int) -> None:
    """Refuse a grid whose tables and bucketing workspace exceed the byte limit, counting what is really stored.

    The table keeps only the rows of cells that hold a triangle, plus one empty row, with an int32 index from
    grid cell to row, so what is stored is the occupied rows and the index -- not one row per cell of the box.
    The triangle-cell pairs are enumerated exactly (cheap next to the tables they index), so the price counts
    the true occupied-cell count and the fullest cell's true count. The workspace is priced first and refused
    before the enumeration runs, so a grid that cannot fit is refused without allocating its pairs; the
    cell-count refusal comes before that, since the pairs' cell ids are int64 and a grid past int32 cells
    cannot be indexed at all.
    """
    cells = math.prod(dims)
    # Python integer arithmetic keeps products and totals exact even for a refused grid.
    pairs = sum(math.prod(map(int, span)) for span in hi - lo + 1)
    if cells > np.iinfo(np.int32).max:
        raise ValueError(
            f"mesh_grid_budget_exceeded: {cells:,} cells, {pairs:,} triangle-cell pairs; the grid's cell "
            f"index is int32 and {cells:,} cells do not fit in it. max_grid_bytes={max_grid_bytes:,}. "
            "Use shorter triangles to reduce bounding-box overlap, or increase feature_radius "
            "where appropriate to allow larger default grid cells."
        )
    # Reserve 20 int64 slots per pair for enumeration, sorting and indexing temporaries. Priced before the
    # pairs are enumerated: the enumeration itself is that workspace, and a grid whose workspace alone
    # exceeds the limit is refused without allocating it. The bucketing allocates no per-cell temporary
    # beyond the ROW index itself, which is storage and priced below.
    workspace_bytes = 20 * pairs * np.dtype(np.int64).itemsize
    if workspace_bytes > max_grid_bytes:
        raise ValueError(
            f"mesh_grid_budget_exceeded: {cells:,} cells, {pairs:,} triangle-cell pairs; the bucketing "
            f"workspace estimate alone is {workspace_bytes:,} bytes, over max_grid_bytes={max_grid_bytes:,}. "
            "Use shorter triangles to reduce bounding-box overlap, or increase feature_radius "
            "where appropriate to allow larger default grid cells."
        )
    _, counts = np.unique(cell_pairs(lo, hi, dims)[0], return_counts=True)
    occupied = int(counts.size)
    max_occ = int(counts.max()) if counts.size else 0
    C = max(1, max_occ) if cap is None else max(1, int(cap))
    rows_bytes = (occupied + 1) * C * np.dtype(np.int32).itemsize
    index_bytes = cells * np.dtype(np.int32).itemsize
    required = rows_bytes + index_bytes + workspace_bytes
    if required > max_grid_bytes:
        raise ValueError(
            f"mesh_grid_budget_exceeded: {cells:,} cells, {pairs:,} triangle-cell pairs; {occupied:,} cells "
            f"hold a triangle and the fullest holds {max_occ:,}; occupied rows {rows_bytes:,} bytes, cell "
            f"index {index_bytes:,} bytes and bucketing workspace estimate {workspace_bytes:,} bytes "
            f"({required:,} bytes total). max_grid_bytes={max_grid_bytes:,}. Use shorter triangles to reduce "
            "bounding-box overlap, or increase feature_radius where appropriate to allow larger default "
            "grid cells."
        )


def _smooth_vertex_normals(V, F):
    """Area-weighted vertex normals, shape (n_vertices, 3)."""
    tris = V[F]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])  # ||=2*area
    vn = np.zeros((len(V), 3))
    np.add.at(vn, F[:, 0], cross)
    np.add.at(vn, F[:, 1], cross)
    np.add.at(vn, F[:, 2], cross)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    return vn



def _parse_ascii_ply(path):
    """Vertices/faces from an ASCII PLY, ignoring the declared index type.

    Returns ``(None, None)`` for anything that is not a plain ascii PLY with float x/y/z vertices and a
    triangle face list -- the caller then keeps whatever the general loader produced.
    """
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        head_end = raw.find(b"end_header")
        if head_end < 0:
            return None, None
        header = raw[:head_end].decode("ascii", "replace").splitlines()
        if not any(l.strip() == "format ascii 1.0" for l in header):
            return None, None
        n_v = n_f = None
        for line in header:
            t = line.split()
            if len(t) == 3 and t[0] == "element" and t[1] == "vertex":
                n_v = int(t[2])
            elif len(t) == 3 and t[0] == "element" and t[1] == "face":
                n_f = int(t[2])
        if not n_v or not n_f:
            return None, None
        body = raw[raw.find(b"\n", head_end) + 1:].decode("ascii", "replace").split()
        # vertices: 3 floats each (properties beyond x/y/z are not handled -> bail out via length check)
        need_v = 3 * n_v
        vals = body[:need_v]
        if len(vals) < need_v:
            return None, None
        V = np.asarray(vals, dtype=np.float64).reshape(n_v, 3)
        rest = body[need_v:]
        faces, i = [], 0
        for _ in range(n_f):
            if i >= len(rest):
                return None, None
            k = int(rest[i]); i += 1
            if k != 3:
                return None, None                      # only triangles
            faces.append(rest[i:i + 3]); i += 3
        F = np.asarray(faces, dtype=np.int64)
        if F.max() >= n_v:
            return None, None
        return V, F
    except Exception:
        return None, None



def write_ply(path, vertices, faces):
    """Write an ASCII PLY (metres). The inverse of :func:`load_ply` at ``scale=1``, so a spec can
    reference a surface that only existed in memory."""
    V = np.asarray(vertices, np.float64); F = np.asarray(faces, np.int64)
    with open(path, "w") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write(f"element vertex {len(V)}\nproperty double x\nproperty double y\nproperty double z\n")
        fh.write(f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
        for v in V:
            fh.write(f"{float(v[0]):.17g} {float(v[1]):.17g} {float(v[2]):.17g}\n")
        for f in F:
            fh.write(f"3 {int(f[0])} {int(f[1])} {int(f[2])}\n")
    return str(path)

def mesh_feature_radius(V, F):
    """A cheap feature radius for a mesh: half its median edge length (what a bundle's ``feature_radius`` is
    sized from when no pore radius is known)."""
    V = np.asarray(V, float); F = np.asarray(F)
    e = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
    return 0.5 * float(np.median(e))


def load_ply(path, scale=1.0, recenter=False, repairs=None):
    """Load vertices and faces from a mesh file (PLY/STL/OBJ/...).

    Uses :mod:`trimesh` (install the ``mesh`` extra: ``pip install dmipy-sim[mesh]``).

    Parameters
    ----------
    path : str
        Path to the mesh file.
    scale : float
        Multiply all coordinates by this factor — use it to convert a mesh stored
        in arbitrary/normalised units into **metres** (the simulator's unit).
    repairs : dict, optional
        Filled with what the loader repaired: ``degenerate_faces_dropped`` and ``duplicate_vertices_merged``
        (the counts the warning states).
    recenter : bool
        If True, translate the mesh so its bounding box is centred on the origin.

    Returns
    -------
    vertices : (n_vertices, 3) float64 ndarray, metres
    faces    : (n_faces, 3) int64 ndarray
    """
    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover - exercised via the extra
        raise ImportError(
            "load_ply requires trimesh — install with `pip install dmipy-sim[mesh]` "
            "or `pip install trimesh`."
        ) from exc
    m = trimesh.load(path, process=False)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    # An ASCII PLY may declare a face-index type too small for its own vertex count -- MATLAB's plywrite
    # emits `property list uchar ushort vertex_indices` even past 65535 vertices. The decimal text holds
    # the true indices, but a reader that honours the declared type masks them to 16 bits, silently
    # rewiring every face above the limit: the mesh keeps a plausible bounding box while its volume and
    # surface area become meaningless. Detect it (no face reaches the upper vertices) and re-parse.
    if len(V) > 65536 and F.size and int(F.max()) == 65535:
        Vf, Ff = _parse_ascii_ply(path)
        if Vf is not None and int(Ff.max()) > 65535:
            warnings.warn(f"{path}: face indices were truncated to 16 bits by the declared PLY type "
                 f"(max index {int(F.max())} for {len(V)} vertices); re-parsed the ASCII payload "
                 f"(max index now {int(Ff.max())}).")
            V, F = Vf.astype(np.float64), Ff.astype(np.int64)
    keep = nondegenerate_faces(V, F)
    V, F, n_merged = merge_duplicate_vertices(V, F[keep])                     # near-duplicate vertices: cracks and pinches
    if repairs is not None:
        repairs.update(degenerate_faces_dropped=int((~keep).sum()), duplicate_vertices_merged=int(n_merged))
    if not keep.all() or n_merged:
        warnings.warn(f"{path}: {int((~keep).sum())} degenerate face(s) (zero area or a repeated vertex) dropped and "
                      f"{n_merged} duplicate vertex(es) merged; a face without a normal cannot reflect a walker")
    if recenter:
        V = V - 0.5 * (V.min(0) + V.max(0))
    return V * scale, F


def _boundary_vertices(V, F):
    """The vertices on an edge that only one face holds."""
    e = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return np.unique(u[cnt == 1])


def merge_duplicate_vertices(V, F, rel_tol=1e-3, crack_rel_tol=0.5):
    """``(V, F, n_merged)`` with vertices closer than ``rel_tol`` of the median edge made one, and, where THAT
    leaves a boundary edge, the boundary's vertices closer than ``crack_rel_tol`` of the median edge: what a
    writer that duplicates a vertex where two sheets meet leaves behind, exactly or to its own rounding (a
    crack: two boundary edges on vertices a few nanometres apart). Faces that lose a distinct vertex to a merge
    are dropped.

    **The two passes are ordered, and the order is load-bearing.** The crack pass is far looser than the
    duplicate pass -- half a median edge against a thousandth of one -- so it sees only the boundary that
    SURVIVES the duplicate pass. On a fine ring every neighbour is within half an edge of the next, so a crack
    pass given the raw boundary would read a merely duplicated seam as a pair of lips and union-find would
    chain the whole ring into one vertex. Both tolerances are relative to the median edge, so the result does
    not depend on the unit the mesh is written in. Tests: ``tests/geometry/test_mesh_repair_passes.py``.
    """
    from scipy.spatial import cKDTree
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
    if F.size == 0:
        return V, F, 0
    edge = float(np.median(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)))
    n0 = len(V)
    V, F = _merge_pairs(V, F, cKDTree(V).query_pairs(rel_tol * edge, output_type="ndarray"))
    bnd = _boundary_vertices(V, F)                       # the boundary the duplicate pass LEAVES, not the raw one
    if crack_rel_tol > 0 and len(bnd) > 1:               # a crack: its lips, within a fraction of an edge
        near = cKDTree(V[bnd]).query_pairs(crack_rel_tol * edge, output_type="ndarray")
        if len(near):
            V, F = _merge_pairs(V, F, bnd[near])
    return V, F, int(n0 - len(V))


def _merge_pairs(V, F, pairs):
    """``(V, F)`` with every pair of vertex indices in ``pairs`` made one (union-find, the earlier index stays);
    faces that lose a distinct vertex are dropped."""
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    if not len(pairs):
        return V, F
    parent = np.arange(len(V))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    rep = np.array([root(i) for i in range(len(V))])
    keep = np.flatnonzero(rep == np.arange(len(V)))
    rank = np.full(len(V), -1, np.int64); rank[keep] = np.arange(len(keep))
    F = rank[rep[F]]
    distinct = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V[keep], F[distinct]


def nondegenerate_faces(V, F):
    """Which faces have three distinct vertices and a non-zero area."""
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
    distinct = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return distinct & (np.linalg.norm(n, axis=1) > 0.0)


def surface_topology(V, F):
    """What closes a surface and what does not: ``dict(boundary_edges, nonmanifold_edges)``. A surface with no
    boundary edge (an edge on one face) encloses its volume; an edge on three or more faces (a pinch where two
    sheets touch) is reported and does not open it."""
    F = np.asarray(F, np.int64)
    edges = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return dict(boundary_edges=int((counts == 1).sum()), nonmanifold_edges=int((counts > 2).sum()))


def _boundary_edges(F):
    """Vertex-index pairs of the edges held by exactly one face."""
    F = np.asarray(F, np.int64)
    e = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return u[cnt == 1]


def prism_open_axis(V, F, periodic, vmin, vmax, tol_frac=1e-5):
    """Which periodic axis, if any, carries this surface's ENTIRE boundary on its two box faces.

    That is the one condition under which an open rim is not a defect: the surface is an extrusion along
    a periodic axis, truncated at the box and continued through the periodic images, so both endpoints of
    EVERY boundary edge sit on ``vmin[axis]`` or ``vmax[axis]`` (within a tight fraction of the box
    extent -- these are construction coordinates, not a noisy measurement). ``None`` means either the
    surface has no boundary at all (already closed, a different route) or its boundary is not confined to
    a single periodic axis's two faces -- open for some reason periodicity alone cannot explain, let alone
    close.
    """
    bnd = _boundary_edges(F)
    if len(bnd) == 0:
        return None
    V = np.asarray(V, float)
    vmin = np.asarray(vmin, float); vmax = np.asarray(vmax, float)
    for a in range(3):
        if not periodic[a]:
            continue
        tol = tol_frac * max(vmax[a] - vmin[a], 1e-300)
        va, vb = V[bnd[:, 0], a], V[bnd[:, 1], a]
        at_min = (np.abs(va - vmin[a]) < tol) & (np.abs(vb - vmin[a]) < tol)
        at_max = (np.abs(va - vmax[a]) < tol) & (np.abs(vb - vmax[a]) < tol)
        if np.all(at_min | at_max):
            return a
    return None


#: two rims meet across the periodic face when no point of one lies further from the other than this share of the
#: longest rim edge: two polygons of different vertex counts on one circle differ by the sagitta of an edge
RIM_TOL = 0.05


def open_ends_gap(V, F, axis, periodic, vmin, vmax):
    """``(gap, allowed)``: how far the rim on one face of the periodic ``axis`` lies from the rim on the other.

    The box repeats along ``axis``, so the rim at the upper face must be the rim at the lower one, as curves, up to
    whole periods on the other periodic axes. Else the continued surface has a hole at the face, and a walker comes
    out on the other side of the wall without crossing it. ``gap`` is the largest distance from a vertex or an edge's
    middle of either rim to the other rim's edges (``inf`` where only one face carries a rim); ``allowed`` is
    :data:`RIM_TOL` of the longest rim edge.
    """
    from scipy.spatial import cKDTree
    V = np.asarray(V, float)
    vmin = np.asarray(vmin, float); L = np.asarray(vmax, float) - vmin
    across = [a for a in range(3) if a != axis]
    period = np.array([L[a] if periodic[a] else 0.0 for a in across])
    edges = V[_boundary_edges(F)]
    upper = edges[:, :, axis].mean(1) > vmin[axis] + L[axis] / 2
    rims = [edges[side][:, :, across] for side in (~upper, upper)]
    allowed = RIM_TOL * float(np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1).max())
    if not len(rims[0]) or not len(rims[1]):
        return float("inf"), allowed

    def near(d):
        """The difference ``d`` under the nearest image of the other periodic axes."""
        return d - np.where(period > 0, period * np.round(d / np.where(period > 0, period, 1.0)), 0.0)

    def furthest(rim, other):
        points = np.concatenate([rim[:, 0], rim.mean(1)])
        middle = other.mean(1)
        # the nearest edges by their middles, the images of the periodic axes included
        shifts = np.array([[i, j] for i in ((-1, 0, 1) if period[0] else (0,)) for j in ((-1, 0, 1) if period[1] else (0,))])
        tree = cKDTree((middle[None] + (shifts * period)[:, None]).reshape(-1, 2))
        base = np.where(period > 0, vmin[across] + np.mod(points - vmin[across], np.where(period > 0, period, 1.0)), points)
        k = min(16, tree.n)
        _, index = tree.query(base, k=k)
        edge = other[np.asarray(index).reshape(len(points), k) % len(other)]
        a, along = edge[:, :, 0], edge[:, :, 1] - edge[:, :, 0]
        d = near(points[:, None] - a)
        s = np.clip((d * along).sum(-1) / np.maximum((along ** 2).sum(-1), 1e-300), 0.0, 1.0)
        return float(np.linalg.norm(d - s[..., None] * along, axis=-1).min(1).max())

    return max(furthest(rims[0], rims[1]), furthest(rims[1], rims[0])), allowed


def periodic_open_contains(V, F, axis, periodic, vmin, vmax, pts):
    """Exact "inside" for a surface whose only boundary lies on the two faces of the periodic ``axis``.

    Parity of the crossings of a ray that runs ACROSS ``axis`` (along a transverse axis, in the plane of the
    point), summed over the periodic images of the surface that can contain the point. Why it is exact:

    1. Away from the two faces every edge has two faces, so the plane through the point normal to ``axis``
       cuts the surface in closed curves; no open end lies in that plane.
    2. A ray inside that plane crosses a closed curve an odd number of times exactly when its origin is inside
       it, and the XOR over curves is the inside of the surface (an annulus's hole cancels).
    3. The images of the surface on the other periodic axes are the translates by whole periods of the
       box; the point is inside the periodic surface iff it is inside an odd number of them, and only the
       translates whose extent meets the box can contain a point of it, so testing ``p - k L`` against the
       stored surface for those ``k`` is complete.

    The surface's two rims must meet across the face (:func:`open_ends_gap`), which :class:`Mesh` checks. A point
    on the face lies in the plane of a rim, where the ray would graze every rim edge: it is read one millionth of the
    box inside the face.

    A ray ALONG ``axis`` would leave through the open ends of a tube that continues across the face; this
    one never does. Edge and vertex hits are resolved by :func:`mesh_contains_fast`, which casts the ray as
    its +z ray (the transverse axis is placed there): a ray within ``tol`` of a triangle's edge in
    projection is flagged and re-cast from an origin jittered in the plane normal to the ray, a warning if
    it stays flagged. Points are wrapped into the box on the periodic axes first.
    """
    from ..fields.susceptibility_field import mesh_contains_fast
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    vmin = np.asarray(vmin, float)
    vmax = np.asarray(vmax, float)
    L = vmax - vmin
    q = np.array(pts, float)
    for a in range(3):
        if periodic[a]:
            q[:, a] = vmin[a] + np.mod(q[:, a] - vmin[a], L[a])
    q[:, axis] = np.clip(q[:, axis], vmin[axis] + 1e-6 * L[axis], vmax[axis] - 1e-6 * L[axis])
    u, w = [a for a in range(3) if a != axis]          # the ray runs along u, in the plane of axis
    ks = []
    for a in (u, w):
        if periodic[a]:
            lo = int(np.ceil((vmin[a] - V[:, a].max()) / L[a]))
            hi = int(np.floor((vmax[a] - V[:, a].min()) / L[a]))
            ks.append(range(lo, hi + 1))
        else:
            ks.append(range(1))
    shift = np.array([[k * L[u] if periodic[u] else 0.0, k2 * L[w] if periodic[w] else 0.0]
                      for k in ks[0] for k2 in ks[1]])
    moved = np.repeat(q[None], len(shift), axis=0)
    moved[:, :, u] -= shift[:, 0:1]
    moved[:, :, w] -= shift[:, 1:2]
    perm = [w, axis, u]
    odd = mesh_contains_fast(V[:, perm], F, moved.reshape(-1, 3)[:, perm])
    return np.logical_xor.reduce(odd.reshape(len(shift), len(q)), axis=0)


def _half_edges(F):
    """The shared-edge structure of a surface, from one sort of its half-edges.

    ``(f0, f1, opposite, pinched)``: the two faces on every manifold edge, whether they traverse it in
    OPPOSITE directions -- which is the statement that their windings agree -- and, per face, whether it holds
    an edge that is not on exactly two faces. A face holding one is on a boundary or a pinch, so the component
    it belongs to does not enclose a volume of its own.
    """
    F = np.asarray(F, np.int64)
    n_f = len(F)
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(he, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks = key[order]
    start = np.ones(len(ks), bool)
    start[1:] = (ks[1:] != ks[:-1]).any(axis=1)
    gid = np.cumsum(start) - 1
    counts = np.bincount(gid)
    first = np.flatnonzero(start)
    pair = counts == 2
    i0, i1 = order[first[pair]], order[first[pair] + 1]
    pinched = np.zeros(n_f, bool)
    pinched[order[(~pair)[gid]] % n_f] = True
    return i0 % n_f, i1 % n_f, ~(he[i0] == he[i1]).all(axis=1), pinched


def winding_inconsistency(V, F):
    """How many manifold edges the two faces on them traverse the SAME way, i.e. with opposed windings.

    Zero on a surface whose faces are wound consistently. A surface states which side is inside through the
    sign of its face normals, and the classifier, the escape net and the vertex-interpolated normal all read
    that sign, so a file that writes some of its triangles the other way round is not a cosmetic difference.
    """
    if len(F) == 0:
        return 0
    return int((~_half_edges(F)[2]).sum())


def enclosed_volume(V, F):
    """The signed volume a closed surface encloses: positive when its faces face outward.

    Meaningless on an open surface, where no test can say which side is inside.
    """
    t = np.asarray(V, np.float64)[np.asarray(F, np.int64)]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def orient_faces(V, F):
    """``(F, report)``: the same triangles wound consistently within each connected component, and outward
    wherever the component encloses a volume.

    Run on every surface, because the question is per COMPONENT and no property of the whole answers it: a
    bundle spec concatenates every wall into one ``Mesh`` (``spec.walk``), where one inward cell among outward
    ones has no inconsistent edge anywhere and a positive volume overall. On a surface already consistent and
    outward the faces come back unchanged, bit for bit.

    The winding is propagated across shared edges from one face per component -- only when some edge disagrees,
    since that is the only thing propagation can fix -- and each component that encloses a volume is then
    turned outward by the sign of ITS OWN volume. A component that encloses nothing (it holds a boundary or a
    pinched edge) has no such sign, so it keeps the sense the majority of its faces were written with.

    ``report``: ``components``, ``open_components`` (the ones enclosing nothing), ``inconsistent_edges``
    (before, and what propagation could not resolve), ``reoriented``, and the enclosed ``volume`` before and
    after -- the last read again afterwards, since on an open surface the repair cannot fix the sense and must
    not be reported as if it had.
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64).copy()
    n_f = len(F)
    report = dict(components=0, open_components=0, inconsistent_edges=0, inconsistent_edges_after=0,
                  reoriented=0, volume=0.0, volume_after=0.0)
    if n_f == 0:
        return F, report
    f0, f1, opposite, pinched = _half_edges(F)
    report["inconsistent_edges"] = int((~opposite).sum())
    report["volume"] = enclosed_volume(V, F)
    comp, n_comp = _components(f0, f1, n_f)
    report["components"] = int(n_comp)
    flip = (_winding_parity(f0, f1, opposite, n_f) if report["inconsistent_edges"]
            else np.zeros(n_f, bool))
    F[flip] = F[flip][:, [0, 2, 1]]
    t = V[F]
    dv = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))
    # A pinch (an edge on three or more faces) cuts the adjacency graph, so a component of it can be an open
    # patch with no boundary edge of its own and no volume: a signed volume per patch is then origin-dependent
    # noise. Measured on the UNWELDED read of the Winther G6 inner surfaces (7,652 / 1,806 / 15,830 pinched
    # edges before the loader's weld, 14 after it): deciding a patch's sense by that number turned 812 / 146 /
    # 1,827 faces of a consistently wound surface inside out and moved its enclosed volume by up to 22 %.
    encloses = np.bincount(comp, weights=pinched, minlength=n_comp) == 0
    volume = np.bincount(comp, weights=dv, minlength=n_comp)
    majority = np.bincount(comp, weights=flip, minlength=n_comp) * 2 > np.bincount(comp, minlength=n_comp)
    back = np.where(encloses, volume < 0, majority)[comp]
    F[back] = F[back][:, [0, 2, 1]]
    report.update(open_components=int((~encloses).sum()), reoriented=int((flip ^ back).sum()),
                  inconsistent_edges_after=int((~_half_edges(F)[2]).sum()) if report["inconsistent_edges"] else 0,
                  volume_after=enclosed_volume(V, F))
    return F, report


def _components(f0, f1, n_f):
    """``(label, count)`` of the connected components of the faces that share an edge."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(f0), np.int8), (f0, f1)), shape=(n_f, n_f))
    n_comp, label = connected_components(g, directed=False)
    return label.astype(np.int64), int(n_comp)


def _winding_parity(f0, f1, opposite, n_f):
    """Which faces must be reversed to agree with the first face of their component.

    Breadth-first over the faces sharing an edge. An edge both faces traverse the same way is frustrated where
    no assignment satisfies it (a pinched surface can be); the traversal then leaves that one edge disagreeing
    rather than turning a patch over, which is why the count after is reported.
    """
    src = np.concatenate([f0, f1])
    dst = np.concatenate([f1, f0])
    agree = np.concatenate([opposite, opposite])
    o = np.argsort(src, kind="stable")
    src, dst, agree = src[o], dst[o], agree[o]
    ptr = np.searchsorted(src, np.arange(n_f + 1))
    flip = np.zeros(n_f, bool)
    seen = np.zeros(n_f, bool)
    for s in range(n_f):
        if seen[s]:
            continue
        seen[s] = True
        queue = deque([s])
        while queue:
            f = queue.popleft()
            for k in range(ptr[f], ptr[f + 1]):
                g = int(dst[k])
                if not seen[g]:
                    seen[g] = True
                    flip[g] = flip[f] ^ (not agree[k])
                    queue.append(g)
    return flip


class _MeshArrays(NamedTuple):
    """The mesh's JAX geometry arrays, bundled as a pytree.

    Passing this bundle as an *argument* to a jitted function makes jax treat the arrays as runtime device
    buffers rather than baking them into the compiled executable as constants. For a large-bounding-box mesh
    the grid tables (ROWS and its ROW index) alone can be gigabytes, which as a captured constant blows up
    the executable and exhausts memory on load; as arguments they are just data living in device memory.
    """
    TRIS: jnp.ndarray
    NRM: jnp.ndarray
    CENT: jnp.ndarray
    ROWS: jnp.ndarray
    ROW: jnp.ndarray
    dims_arr: jnp.ndarray
    GMIN: jnp.ndarray
    CS: jnp.ndarray
    VMIN: jnp.ndarray
    L: jnp.ndarray
    PER: jnp.ndarray
    OFF: jnp.ndarray


def _wrap_arr(A, r):
    return wrap_periodic(A.VMIN, A.L, A.PER, r)


def _gather_arr(A, r_w):
    return gather(A.ROWS, A.ROW, A.OFF, A.GMIN, A.CS, A.dims_arr, r_w)


def _gather_is_populated(A, r):
    """Does the 27-cell gather around ``r`` contain any triangle at all?

    The classifier's answer is only meaningful where this is true. Exposed because "no wall nearby" and
    "outside" are different statements, and conflating them is what makes the failure silent.
    """
    return _gather_arr(A, _wrap_arr(A, r))[1].any()


#: the relative width, on the squared distance, within which two facets are the same distance from a point to
#: float32: a facet whose closest point is within this of the closest one's counts as closest (see :func:`_surface_side`)
SIDE_TIE_REL = 1e-5


def _surface_side(A, r_w, ci, valid):
    """``(inside, decided, d2_min)``: on which side of the closed surface the point ``r_w`` (already wrapped) lies,
    from the triangles ``ci`` of its gather (``valid`` marks the real ones). THE rule of every place that takes a
    side from the closest facet (the walk's start label, the step's label, the escape guard, the classifier).

    The side is read off the closest POINT of the surface, ``(r - c) . n < 0`` inside. Where two facets meet at an
    edge the closest point of the facet ``r`` sees face-on and that of its neighbour (an edge point) can be the same
    distance to float32 -- ``r`` within ~1e-4 um of the neighbour's plane at an inward (reflex) edge -- and a strict
    "nearer" then goes to whichever comes first in the gather; the edge point gives the side of the neighbour's
    plane, which ``r`` has just crossed, and a point 0.68 um inside reads outside. So every facet within
    ``SIDE_TIE_REL`` of the closest distance is closest, and then

    * a facet whose closest point is its own interior decides (the ball of that radius holds no other part of the
      surface, so ``r`` is on the side of the plane it is nearest to);
    * with none, the closest point is an edge or a vertex, ``r`` is in its normal cone and every facet that meets
      there must agree; facets that disagree leave the side ``decided = False`` (a point on the cone's boundary).

    ``inside`` is then 1 where the deciding facets put ``r`` inside and 0 elsewhere (an undecided point reads 0, the
    way a point with no triangle in reach does); ``d2_min`` is the squared distance to the closest one, ``inf`` with
    none.
    """
    d2, c, interior = _closest_on_triangles_ex(A.TRIS[ci], r_w)
    d2 = jnp.where(valid, d2, jnp.inf)
    d2_min = d2.min()
    tied = valid & (d2 <= d2_min * (1.0 + SIDE_TIE_REL))
    side = ((r_w[None] - c) * A.NRM[ci]).sum(1)
    face = tied & interior
    use = jnp.where(face.any(), face, tied & ~interior)
    has_in = (use & (side < 0)).any()
    has_out = (use & (side >= 0)).any()
    decided = valid.any() & (has_in != has_out)
    return (has_in & ~has_out & valid.any()).astype(jnp.int32), decided, d2_min


def _label_arr(A, r):
    """``(label, decides)``: :func:`_classify_arr`'s label and whether the gather DECIDES it -- whether it holds a
    triangle at all and its closest one lies within the radius the gather certifies, the distance from ``r`` to
    the edge of its 3x3x3 block of cells (a triangle nearer than that is in the gather; a farther one need not be
    the closest of the mesh, and its side need not be ``r``'s). Measured on the CACTUS bundle: walkers 20-550 nm
    from every surface were refused step after step on labels read off such a triangle. A walker that crossed a
    wall is within one step of it, and a step is shorter than a cell (the collision-lookup rule), so an escape is
    always decided."""
    r_w = _wrap_arr(A, r)
    ci, valid = _gather_arr(A, r_w)
    label, decided, d2_min = _surface_side(A, r_w, ci, valid)
    base = jnp.clip(jnp.floor((r_w - A.GMIN) / A.CS).astype(jnp.int32), 0, A.dims_arr - 1)
    lo = jnp.where(base >= 1, r_w - (A.GMIN + (base - 1) * A.CS), jnp.inf)
    hi = jnp.where(base + 2 <= A.dims_arr - 1, A.GMIN + (base + 2) * A.CS - r_w, jnp.inf)
    r_cert = jnp.minimum(lo.min(), hi.min())
    return label, valid.any() & decided & (d2_min < r_cert * r_cert)


def _closest_on_triangles(T, p):
    """``(d2, c)``: the squared distance from ``p`` (3,) to each triangle of ``T`` (n, 3, 3) and the closest point
    ``c`` (n, 3) on it -- the projection onto the plane where it falls inside the triangle, else the nearest point
    of its three edges."""
    d2, c, _interior = _closest_on_triangles_ex(T, p)
    return d2, c


def _closest_on_triangles_ex(T, p):
    """``(d2, c, interior)``: :func:`_closest_on_triangles` and, per triangle, whether the closest point is the
    foot of the perpendicular inside the triangle (a face) rather than a point of its edges or vertices."""
    A, B, C = T[:, 0], T[:, 1], T[:, 2]
    n = jnp.cross(B - A, C - A)
    nn = jnp.maximum((n * n).sum(1), jnp.float32(1e-38))
    q = p[None] - ((p[None] - A) * n).sum(1, keepdims=True) / nn[:, None] * n          # onto the plane
    inside = ((jnp.cross(B - A, q - A) * n).sum(1) >= 0) & ((jnp.cross(C - B, q - B) * n).sum(1) >= 0) & \
             ((jnp.cross(A - C, q - C) * n).sum(1) >= 0) & ((n * n).sum(1) > 0)      # a degenerate face has no plane

    def on_edge(P0, P1):
        e = P1 - P0
        t = jnp.clip(((p[None] - P0) * e).sum(1) / jnp.maximum((e * e).sum(1), jnp.float32(1e-38)), 0.0, 1.0)
        c = P0 + t[:, None] * e
        return ((p[None] - c) ** 2).sum(1), c

    (dab, cab), (dbc, cbc), (dca, cca) = on_edge(A, B), on_edge(B, C), on_edge(C, A)
    ce = jnp.where((dab <= dbc)[:, None], cab, cbc); de = jnp.minimum(dab, dbc)
    ce = jnp.where((dca < de)[:, None], cca, ce); de = jnp.minimum(de, dca)
    c = jnp.where(inside[:, None], q, ce)
    return jnp.where(inside, ((p[None] - q) ** 2).sum(1), de), c, inside


def _classify_arr(A, r):
    """Interior (1) / exterior (0) from the array bundle.

    Single source of truth for both ``Mesh.classify_position`` and the ``init_positions`` seeding jit.
    Sidedness comes from the CLOSEST surface triangle in the local 27-cell gather -- closest by the exact
    point-triangle distance -- read off its normal at the closest point: ``(r - c) . n < 0`` is interior. The
    closest point of a closed surface sees the surface's own side; the nearest triangle CENTROID does not: on a
    bundle whose surfaces lie closer to each other than a triangle's circumradius it belongs to the
    neighbouring surface for 0.2 % of the points with a wall in reach (0.3 % of the extra-axonal space called
    interior on the 344-strand CACTUS bundle, dmipy-sim#711), where the closest triangle errs on none.
    A point with **no** triangle anywhere in that gather cannot be enclosed by a wall, so it is exterior. Without that guard
    the ``argmin`` over an all-``inf`` distance array silently falls back to a far-away triangle whose
    outward normal gives a *random* sign, and empty space near a thin feature is misclassified as interior
    -- which poisons ``init_positions``, seeding "intra" walkers into open space where they diffuse freely.
    THE GUARD'S VALIDITY CONDITION IS ON THE OBJECT, NOT THE MESH. It holds only while every genuine
    interior point has a wall inside its gather -- i.e. while the enclosed feature is no wider than the
    gather neighbourhood. But the cell size scales with the TRIANGLE size, not the object size, so a
    finely-meshed thick fibre breaks it: measured on a 366-strand axon bundle (median edge 0.371 um -> cell
    0.124 um -> gather reach ~0.19 um, lumen radii ~1-2 um), 19.6% of genuinely interior points are
    reported EXTERIOR, and 99.4% of those have an empty gather.

    Use :func:`_gather_is_populated` to tell "outside" from "cannot tell", and resolve the latter with an
    exact test (:func:`dmipy_sim.fields.susceptibility_field.mesh_contains`). :meth:`Mesh.init_positions` does
    exactly that; the walk carries each walker's compartment from step to step (:meth:`Mesh.classify_position_carry`).
    """
    r_w = _wrap_arr(A, r)
    ci, valid = _gather_arr(A, r_w)
    inside, _decided, _d2 = _surface_side(A, r_w, ci, valid)    # no nearby wall => not enclosed => exterior
    return inside


# Hoisted to MODULE scope on purpose. jax.jit caches compiled programs on the identity of the
# function object it wraps, so a `jax.jit(...)` built inside a function body is a fresh object on
# every call and can never hit that cache -- `classify_positions_exact` below rebuilt both of these
# per call, recompiling every time. Both close over nothing (the mesh arrives as an argument, with
# in_axes=None), so one shared program serves every Mesh; distinct `_A` shapes still retrace, which
# is correct. jax.jit does no device work until called, so this costs nothing at import, and
# jax.clear_caches() stays safe: it drops compiled code, not the wrapper (see gpu.py).
_classify_batch = lazy_program(lambda: jax.jit(jax.vmap(_classify_arr, in_axes=(None, 0))))
_populated_batch = lazy_program(lambda: jax.jit(jax.vmap(_gather_is_populated, in_axes=(None, 0))))
_label_batch = lazy_program(lambda: jax.jit(jax.vmap(_label_arr, in_axes=(None, 0))))


def _onwall_arr(A, r, tie2):
    """Whether the walk treats ``r`` as ON the wall: a triangle of its 27-cell gather lies within the tie
    band ``sqrt(tie2)`` -- the perpendicular distance below which the float32 side test cannot resolve a
    side and the collision search takes a path's end as ON the facet plane (:attr:`Mesh._TIE`). Built on
    the walk's own gather and point-triangle distance, so the band the check exempts is the band the walk
    itself resolves, not a second inside test."""
    r_w = _wrap_arr(A, r)
    ci, valid = _gather_arr(A, r_w)
    d2, _c = _closest_on_triangles(A.TRIS[ci], r_w)
    d2 = jnp.where(valid, d2, jnp.inf)
    return valid.any() & (jnp.min(d2) <= tie2)


_onwall_batch = lazy_program(lambda: jax.jit(jax.vmap(_onwall_arr, in_axes=(None, 0, None))))




def _seed_pool(pool):
    """Pool id of a seeding request: ``"intra"`` / 1 -> 1, ``"extra"`` / 0 -> 0."""
    if pool in ("intra", 1, True):
        return 1
    if pool in ("extra", 0, False):
        return 0
    raise ValueError(f"pool must be 'intra' or 'extra', got {pool!r}")


class Mesh(Geometry):
    """Reflecting/permeable triangular-mesh geometry (see module docstring).

    Parameters
    ----------
    vertices : (n_vertices, 3) array-like, metres
    faces : (n_faces, 3) array-like of int
        Triangle vertex-index triples.
    periodic : bool or (bool, bool, bool)
        Wrap walkers periodically along the given axes (default False = closed mesh).
        When any axis is periodic you must pass ``voxel_min``/``voxel_max`` defining
        the periodic box (the mesh bbox is usually slightly larger than the true
        period, so it is not a safe default).
    voxel_min, voxel_max : (3,) array-like, optional
        The simulation box.  Defaults to the mesh bounding box (closed meshes only).
    feature_radius : float, optional
        Characteristic feature size (e.g. a cell/pore radius), used to size the grid
        cell and, through the collision criterion on that cell, the diffusion sub-step
        (a step may not outrun the 27-cell gather).  Defaults to half the smallest box side, which is
        the pore of a closed cell and far too large for a bundle in a big box: **pass
        the real cell radius for packed substrates**, otherwise the step is too coarse.
    permeability : float or mapping, optional
        Membrane permeability κ (m/s).  A float is symmetric (same both directions,
        the default). A mapping ``{"intra_to_extra": κ_out, "extra_to_intra": κ_in}``
        makes it direction-dependent — note asymmetric κ is a *pump* (net flux, not
        passive equilibrium). None → impermeable.
    compartments : Compartments, optional
        Per-compartment properties of the ``intra`` (inside a cell, id 1) and ``extra`` (id 0)
        pools, e.g. ``Compartments(intra=Pool(T2=0.05, D=1.7e-9), extra=Pool(T2=0.08, D=1.7e-9))``.
        ``surface_relaxivity_t2`` is a wall effect seen from that pool's side: a spin hitting the
        wall from inside vs outside takes a different relaxivity weight (may be set on one pool
        only). ``D`` (m²/s), ``T2`` (s), ``T1`` (s) are bulk properties resolved per step (the
        walker's step uses its compartment's D, its log-weight that compartment's
        1/T2 · χ + 1/T1 · (1−χ)); if given, a value is required for BOTH pools. T1 only acts
        during longitudinal storage (χ=0, e.g. a PGSTE mixing time). Unequal ``D`` across a
        permeable wall is rejected (diffusivity-discontinuity interface).
    pool : {"intra", "extra"}
        The pool a driver seeds when it is given no ``r0``: inside the surface (``"intra"``, id 1)
        or outside it (``"extra"``, id 0). Stated at construction so that "which pool did this run
        walk?" is answered by the geometry, not by a default hidden in the seeding call. A fibre
        bundle's extra-axonal water is ``Mesh(outer_surface, pool="extra")``.
    reject_escape, box_reflect, adaptive_nudge : bool
        Collision-response flags, all with the validated default (True, True, False): re-eject a
        walker that ends a step across an impermeable wall; treat the non-periodic voxel faces as
        specular walls inside the bounce loop (the alternative, mirroring after the step, put 18-19%
        of a bundle's extra-axonal walkers inside fibres); an opt-in near-surface nudge that cuts
        crossings further but does not reach zero. They are measurement switches for the engine's
        own tests, not physics -- a signal you can only get by changing one is not a signal.
    orientation : (3,) array-like, optional
        Direction, in the scanner frame (B0 = +z), along which the mesh's native
        +z axis (e.g. a periodic / fibre axis) is placed in the bore.  Applied as
        an acquisition rotation (the gradient is rotated into the mesh frame in
        ``simulate``), so the walk itself is unchanged.  The in-plane rotation is
        arbitrary — pass ``R`` for meshes whose in-plane orientation matters.
    R : (3, 3) array-like, optional
        Explicit mesh→lab rotation matrix (mutually exclusive with ``orientation``).
    cell_size : float, optional
        Acceleration-grid cell size.  Defaults to three 90th-percentile edge lengths,
        clipped to ``[step, 4 * step]``: a cell holds a few triangles rather than a
        few hundred, and the collision rule then bounds the sub-step at ``0.9 cell``.
        The walk's cost per waveform step is independent of the cell (candidates per
        cell scale as ``(cell / edge)^2``, sub-steps as ``(step / cell)^2``); the
        gather's device memory scales with the candidates, so the smallest cell that
        still holds a triangle is the right one. ``quality_report()`` and
        :meth:`memory_estimate` show the consequence.
    max_grid_bytes : int, optional
        Limit in bytes for the grid's tables and their estimated bucketing workspace,
        default 2 GiB (2,147,483,648 bytes). The table keeps only the rows of cells that hold a
        triangle plus one empty row, with an int32 index from grid cell to row; the estimate
        enumerates the triangle-cell pairs exactly and prices those occupied rows, the index and
        the workspace. Setup refuses a grid over this limit before allocating the tables.
    """
    replay_parity = True

    supports_permeability = True   #: has a membrane a walker can cross

    # `self.radius` is `feature_radius` -- a MESH-RESOLUTION parameter, not a physical
    # pore size. It therefore does NOT bound a step the way an analytic radius does, and
    # physics.tolerance_sub_steps must use the collision criterion INSTEAD of R/6 here (see #59).
    # Analytic geometries that merely carry a spatial index (PackedCurvedCylinders) leave this
    # False, so both criteria apply to them.
    radius_is_mesh_feature = True

    def __init__(self, vertices, faces, *, periodic=False, voxel_min=None,
                 voxel_max=None, feature_radius=None,
                 permeability=None, compartments=None, orientation=None,
                 R=None, cell_size=None, cap=None, max_bounces=None, pool="intra", reject_escape=True,
                 box_reflect=True, adaptive_nudge=False, seeding=None,
                 max_grid_bytes: int = _DEFAULT_MAX_GRID_BYTES):
        #: Where this surface's walkers start, when that is not a property of the surface: the
        #: :class:`~dmipy_sim.spec.substrate.Seeding` the spec it was built from declares, so
        #: :func:`~dmipy_sim.spec.spec_of` can write it back and ``spec -> geometry -> spec`` stays a fixed
        #: point. ``None`` for a mesh built from arrays, whose seeding is the default uniform draw.
        self.seeding = seeding
        V = np.asarray(vertices, np.float64)
        F = np.asarray(faces, np.int64)
        # A face normal is the surface's statement about which side is inside, and the interior/exterior
        # classifier, the escape net and the vertex-interpolated normal all read it, so the faces are wound
        # consistently here before any normal is taken from them. Measured on Disimpy's
        # `cylinder_mesh_closed.pkl`, which writes 294 of its 588 triangles the other way round: the
        # classifier called 50.5% of the lumen exterior, `reject_escape` then discarded 15.6% of 775 nm
        # steps outright, and the PGSE signal sat 2.0e-2 below MISST (dmrai-lab/dmipy-sim#479).
        F, self.winding = orient_faces(V, F)
        self.winding_inconsistent_edges = self.winding["inconsistent_edges"]
        self.n_faces_reoriented = self.winding["reoriented"]
        if self.n_faces_reoriented:
            w = self.winding
            why = (f"{self.winding_inconsistent_edges} manifold edge(s) were traversed the same way by both "
                   f"their faces" if self.winding_inconsistent_edges else
                   "every edge agreed, so a whole component was written inside-out")
            if w["open_components"]:
                # An open component has no volume to take a sign from, so the repair can make the winding
                # consistent and still leave the surface inside-out. Measured on the RAW (unwelded)
                # cylinder_mesh_closed.pkl: 112 boundary edges, 730 -> 0 inconsistent edges, 245 faces
                # reoriented, and still -3.92e-16 m^3 with 40.3% of the lumen classified exterior and 1.65% of
                # 775 nm steps refused. Welding it (load_ply merges duplicate vertices and cracks) closes the
                # surface and the same pass then turns it outward.
                what = (f"{w['open_components']} of {w['components']} component(s) hold a boundary or pinched "
                        f"edge and enclose no volume, so which side is inside is NOT decided for them: the "
                        f"surface still encloses {w['volume_after']:.4g} m^3. A cracked surface cannot be "
                        f"oriented -- weld it first (geometry.mesh.load_ply merges duplicate vertices and "
                        f"cracks)")
            else:
                what = (f"every one of {w['components']} component(s) encloses a volume and now faces outward "
                        f"({w['volume']:.4g} -> {w['volume_after']:.4g} m^3)")
            warnings.warn(
                f"mesh winding: {self.n_faces_reoriented} face(s) of {len(F)} were reoriented ({why}); {what}. "
                f"A surface whose normals disagree, or point inward, cannot say which side is inside: its "
                f"classifier, its escape net and its interpolated normals all read that sign.", stacklevel=2)
        self.vertices = V
        self.pool = POOL_NAMES[_seed_pool(pool)]           # the pool init_positions seeds
        self.faces = F

        if isinstance(periodic, bool):
            periodic = (periodic, periodic, periodic)
        self.periodic = tuple(bool(p) for p in periodic)

        bbmin, bbmax = V.min(0), V.max(0)
        self.vmin = np.asarray(voxel_min, np.float64) if voxel_min is not None else bbmin.copy()
        self.vmax = np.asarray(voxel_max, np.float64) if voxel_max is not None else bbmax.copy()
        self.L = self.vmax - self.vmin

        # ---- surface-resolution statistics (they size the defaults below) ----
        _e = V[F]
        edge = np.concatenate([
            np.linalg.norm(_e[:, 1] - _e[:, 0], axis=1),
            np.linalg.norm(_e[:, 2] - _e[:, 1], axis=1),
            np.linalg.norm(_e[:, 0] - _e[:, 2], axis=1)])
        self.edge_median = float(np.median(edge))
        self.edge_p90 = float(np.percentile(edge, 90))
        if feature_radius is None:
            sides = self.vmax - self.vmin
            feature_radius = 0.5 * float(np.min(sides[sides > 0]))
        self.radius = float(feature_radius)              # read by core sub-step auto-tune
        # NB: `radius` here is a MESHING parameter, not a pore size -- see
        # `radius_is_mesh_feature` on the class and physics.tolerance_sub_steps.
        step_l = self.radius / 6.0
        if cell_size is None:
            # Keep a few triangles per cell and bound the collision sub-step.
            cell_size = float(np.clip(3.0 * self.edge_p90, step_l, 4.0 * step_l))
        self.cell_size = float(cell_size)
        if not math.isfinite(self.cell_size) or self.cell_size <= 0:
            raise ValueError("Mesh cell_size must be finite and positive")
        if not isinstance(max_grid_bytes, (int, np.integer)) or max_grid_bytes < 1:
            raise ValueError("Mesh max_grid_bytes must be a positive integer")
        self.margin = self.cell_size
        self.grid_min = self.vmin - self.margin
        grid_max = self.vmax + self.margin
        dims = tuple(max(1, math.ceil(size)) for size in (grid_max - self.grid_min) / self.cell_size)

        # Count periodic copies in the same order as the collision table.
        tmin, tmax = _e.min(1), _e.max(1)
        ghosts = []
        lower, upper = [tmin], [tmax]
        shifts = [(-1, 0, 1) if p else (0,) for p in self.periodic]
        for combo in itertools.product(*shifts):
            if combo == (0, 0, 0):
                continue
            keep = np.ones(len(F), bool)
            shift = np.zeros(3)
            for a, direction in enumerate(combo):
                if direction == -1:
                    keep &= tmax[:, a] > self.vmax[a] - self.margin
                    shift[a] = -self.L[a]
                elif direction == 1:
                    keep &= tmin[:, a] < self.vmin[a] + self.margin
                    shift[a] = self.L[a]
            if keep.any():
                ghosts.append((keep, shift))
                lower.append(tmin[keep] + shift)
                upper.append(tmax[keep] + shift)
        # Keep the ranges representable even when a grid has more than int64 cells on an axis.
        index_dtype = np.int64 if max(dims) < 2**53 else object
        last_cell = np.asarray(dims, dtype=index_dtype) - 1
        lo = np.clip(np.floor((np.concatenate(lower) - self.grid_min) / self.cell_size), 0, last_cell)
        hi = np.clip(np.floor((np.concatenate(upper) - self.grid_min) / self.cell_size), 0, last_cell)
        if index_dtype is object:
            lo, hi = np.frompyfunc(int, 1, 1)(lo), np.frompyfunc(int, 1, 1)(hi)
        else:
            lo, hi = lo.astype(np.int64), hi.astype(np.int64)
        _check_grid_budget(lo, hi, dims, cap, int(max_grid_bytes))
        self.dims = np.asarray(dims, dtype=int)

        self.reject_escape = bool(reject_escape)         # impermeable-leak safety net
        # Reflect at the voxel faces INSIDE the bounce loop (dmipy-sim#61), DEFAULT ON. A mirror applied to
        # the position after the step is a reflection of space with no collision test, so it can teleport a
        # walker across a fibre wall: measured on a 358-fibre CACTUS bundle, 18-19% of extra-axonal walkers
        # per 20 ms ended inside fibres that way. Voxel faces belong in the same ordered bounce loop as the
        # triangles, which makes teleportation impossible by construction. Applies only to NON-periodic axes;
        # see `_box_face_hit`.
        self.box_reflect = bool(box_reflect)
        # Barycentric slack in the ray-triangle inside test. 0.0 reproduces the exact (non-watertight)
        # bounds; see `_mt` for the measurement that motivates a non-zero value.
        self.bary_tol = 0.0
        # MC/DC layer 3: a hit within `edge_margin` (barycentric) of a facet EDGE or VERTEX has no
        # well-defined normal, so reflecting off the interpolated one is arbitrary. MC/DC refuses to:
        # `if (col_location == on_edge || on_vertex) bounced_direction = -step`. Back-scatter is retro-
        # reflection rather than specular, but at a seam any choice is arbitrary and this one cannot send the
        # walker through the wall. On 0.25 um CACTUS facets, margin 1e-4 in barycentric units is ~2.5e-11 m,
        # comparable to _NUDGE, so it fires on a narrow band of hits and costs little in physics.
        # DEFAULT ON (#430): a specular bounce at the rim of a closed cylinder mesh keeps the walker's outward
        # component, puts it on the neighbouring facet's plane, and that wall then reads as a non-hit
        # (t <= 0); the impact table leaked 96 of 55,848 rows that way, and 0 with the back-scatter.
        self.edge_backscatter = True
        self.edge_margin = 1e-4
        # How to bounce when the hit is within `edge_margin` of a facet seam.
        #   'backscatter' -- MC/DC's choice, d_ref = -dh. Cannot escape, but retro-reflection is unphysical
        #                    and costs displacement preferentially at walls, i.e. it biases local time.
        #   'geometric'   -- ours: specular off the facet's GEOMETRIC normal, which is exact for a plane even
        #                    where the vertex-interpolated normal is ill-conditioned. Preserves step length
        #                    and the outward sense, so it should bias the boundary channel less. If it sends
        #                    the walker at the neighbouring facet, the same bounce loop catches that next.
        self.edge_mode = "backscatter"
        # REST-FACET EXCLUSION (ours; an improvement on MC/DC's `Walker::bouncing` + distance epsilon).
        # After a bounce the walker sits `_NUDGE` off the facet it just hit, and a nearly-tangential outgoing
        # ray can re-hit that same facet at a tiny positive t purely through float32 error. MC/DC suppresses
        # this with a distance floor, which necessarily also suppresses genuine hits on OTHER facets at short
        # range -- the measured tunnelling mechanism. The thing that actually must be ignored is one specific
        # facet, and it is known by INDEX, so exclude it by identity and leave every other wall live at any
        # distance. Then a walker stepping into a neighbouring wall can never have that hit discarded.
        # DEFAULT ON. 63.3 +- 3.3 -> 50.0 +- 1.4 crossings (3.7 sigma) with no local-time cost, and it
        # supersedes the state-conditional floor below (this path never consults it).
        self.rest_facet_exclusion = True
        # MC/DC's state-conditional floor, OPT-IN. It is their fix and defensible, but under the unified
        # crossing metric it is not a measurable win on its own (63.0 +- 2.9 shipped vs 63.3 +- 3.3 with it),
        # and enabling it by default would silently change the accepted-hit threshold for every existing mesh
        # caller. `rest_facet_exclusion` supersedes it anyway: that path never consults the floor.
        self.state_conditional_floor = False
        # Which normal the OUTGOING direction is mirrored about.
        #   'smooth'    -- vertex-interpolated, so a coarse mesh diffuses like the curved surface it samples.
        #                  Physically motivated, but it is not the plane the walker is actually behind, so the
        #                  reflected ray can point below the facet -- which is what `_GRAZE` exists to patch,
        #                  and the _GRAZE sweep improving monotonically with size is evidence for this cause.
        #   'geometric' -- mirror about the FACET normal. The facet is the wall the walker cannot pass, so this
        #                  is the confinement truth and needs no _GRAZE rescue. Cost: faceted rather than
        #                  smooth curvature, i.e. slightly wrong tortuosity on a coarse mesh.
        # The contact (the boundary local time of the surface channels, C2 relaxivity and C4 MT, and the crossing
        # probability) is the push of the reflection, read off the same normal the walker is reflected about: under
        # 'geometric' the facet's, so the local time is the walked polyhedron's own, E l(t) = D t S/V of the mesh. The
        # vertex-interpolated normal is tilted from the facet by the surface's curvature over a facet (area-weighted
        # mean cosine 0.990 on the CACTUS inner surfaces), and a contact read off it falls short of the push by that
        # factor.
        # DEFAULT 'geometric'. Measured on CACTUS (3000 walkers, 3 seeds): crossings 63.0 +- 2.9 -> 7.0 +- 0.8.
        # Validated to cost nothing in curvature: flawless sphere local time 1.0011x vs 1.0006x
        # (fine mesh) and 1.0432x vs 1.0430x (coarse), long-time lattice ADC 0.7815 +- 0.0085 vs
        # 0.7807 +- 0.0041 (fine) and 0.8080 +- 0.0077 vs 0.8112 +- 0.0121 (coarse).
        self.reflect_mode = "geometric"
        self._REST_THR = jnp.float32(8.0 * 4.8e-11)
        self._BLO = jnp.asarray(self.vmin, jnp.float32)
        self._BHI = jnp.asarray(self.vmax, jnp.float32)

        # ---- compartment (intra / extra) surface properties ----
        # The membrane between the intra (inside a cell) and extra compartments can
        # relax spins and let them cross with DIFFERENT strength depending on the
        # side/direction of the collision — the side is already known at the wall
        # (sign of the outward-normal · step).  This first layer supports a
        # side-dependent surface relaxivity ρ and a direction-dependent
        # permeability κ; internally each is stored as a nominal value (read by the
        # engine's step builder) times a per-side/-direction multiplier applied in
        # reflect_with_log_weight / permeate.  Bulk diffusivity and T2 remain single
        # (set on simulate()); per-compartment D/T2 is a later layer.
        comps = Compartments.coerce(compartments)
        if "myelin" in comps:
            raise ValueError("a Mesh has two pools, extra (0) and intra (1); it has no myelin pool")
        for _p in comps.values():
            if _p.water_fraction is not None:
                raise NotImplementedError("Mesh pools carry D/T2/T1/surface_relaxivity_t2; a per-pool "
                                          "water_fraction is not applied by the mesh engine")
        self.compartments = comps
        intra = comps["intra"] if "intra" in comps else Pool()
        extra = comps["extra"] if "extra" in comps else Pool()
        rho_i = float(intra.surface_relaxivity_t2) if intra.surface_relaxivity_t2 is not None else 0.0
        rho_e = float(extra.surface_relaxivity_t2) if extra.surface_relaxivity_t2 is not None else 0.0
        rho_nom = max(rho_i, rho_e)
        self.surface_relaxivity_t2 = rho_nom if rho_nom > 0 else None   # nominal (engine reads this)
        self._rho_mult_intra = jnp.float32(rho_i / rho_nom if rho_nom > 0 else 1.0)
        self._rho_mult_extra = jnp.float32(rho_e / rho_nom if rho_nom > 0 else 1.0)

        # permeability: scalar κ (symmetric, default) OR
        # dict(intra_to_extra=…, extra_to_intra=…) for a direction-dependent (rectifying) wall.
        if isinstance(permeability, Mapping):
            keys = ("intra_to_extra", "extra_to_intra")
            if set(permeability) != set(keys):
                missing = [k for k in keys if k not in permeability]
                unknown = sorted(set(permeability) - set(keys))
                raise ValueError(f"Mesh(permeability=) is a scalar (symmetric) or a mapping with exactly the keys "
                                 f"{keys}; missing {missing}, unknown {unknown}")
            k_out = float(permeability["intra_to_extra"])   # leaving a cell
            k_in = float(permeability["extra_to_intra"])    # entering a cell
        elif permeability is not None:
            from .base import PermeabilitySchedule
            if isinstance(permeability, PermeabilitySchedule) or np.ndim(permeability) != 0:
                raise NotImplementedError(
                    "Mesh(permeability=) is one number or the mapping of the two crossing directions: the mesh's walk "
                    "carries no label of which surface a facet belongs to, so a permeability per surface has nothing to "
                    "be read at, and a permeability over time is not walked on a mesh")
            k_out = k_in = float(permeability)
        else:
            k_out = k_in = 0.0
        k_nom = max(k_out, k_in)
        self.permeability = k_nom if k_nom > 0 else None
        self._kappa_mult_out = jnp.float32(k_out / k_nom if k_nom > 0 else 1.0)
        self._kappa_mult_in = jnp.float32(k_in / k_nom if k_nom > 0 else 1.0)

        # ---- per-compartment BULK diffusivity / T2 / T1 (per-step effects) ----
        # index convention: 0 = extra, 1 = intra (the pool id classify_position returns).
        # T2 acts while transverse; T1 acts only during longitudinal storage — both
        # are gated by the waveform's coherence flag chi_t in make_step_fn.
        def _pair(key):
            vi, ve = getattr(intra, key), getattr(extra, key)
            if vi is None and ve is None:
                return None
            if vi is None or ve is None:
                raise ValueError(f"per-compartment '{key}' needs a value for BOTH intra and "
                                 f"extra (got intra={vi}, extra={ve}).")
            return (float(ve), float(vi))                    # indexed by pool id: 0 extra, 1 intra
        D_pair = _pair("D")
        T2_pair = _pair("T2")
        T1_pair = _pair("T1")
        if D_pair is not None and self.permeability is not None and D_pair[0] != D_pair[1]:
            raise NotImplementedError(
                "per-compartment D across a PERMEABLE wall is unequal-D at an interface "
                "(a diffusivity-discontinuity problem not yet handled). Use equal D with "
                "permeability, or an impermeable wall for distinct intra/extra D.")
        self._D_comp = D_pair
        self._T2_comp = T2_pair
        self._T1_comp = T1_pair
        self._has_bulk_comp = any(p is not None for p in (D_pair, T2_pair, T1_pair))
        self._D_comp_jax = jnp.asarray(D_pair, jnp.float32) if D_pair is not None else None
        self._inv_T2_comp_jax = (jnp.asarray([1.0 / T2_pair[0], 1.0 / T2_pair[1]], jnp.float32)
                                 if T2_pair is not None else None)
        self._inv_T1_comp_jax = (jnp.asarray([1.0 / T1_pair[0], 1.0 / T1_pair[1]], jnp.float32)
                                 if T1_pair is not None else None)
        self._D_comp_max = max(D_pair) if D_pair is not None else None

        # ---- placement in the scanner frame (B0 = +z convention) ----
        # The mesh, its grid and periodic box live in the mesh's NATIVE frame and
        # the walk runs entirely there.  `orientation`/`R` declare how that frame
        # is placed in the lab/scanner frame (B0 = +z); simulate() then rotates the
        # ACQUISITION (gradient vectors -- and later B0) into the mesh frame,
        # exactly the "rotate the waveform, not the geometry" convention used by the
        # mesoscopic orchestration.  This keeps the (validated) walk untouched and
        # makes the placement a pure acquisition rotation.  Default: mesh frame IS
        # the scanner frame (native +z, e.g. a periodic/fibre axis, along B0 = +z).
        self.orientation = orientation
        if R is not None:
            Rm = np.asarray(R, np.float64).reshape(3, 3)
        elif orientation is not None:
            from dmipy_replay.replay.so3 import rotation_of  # R z = orientation; the azimuth is the convention's
            Rm = rotation_of(orientation)
        else:
            Rm = None
        # mesh->lab rotation; None when unoriented (simulate skips the hook).
        self._orient_R = None if Rm is None else np.ascontiguousarray(Rm, np.float32)

        # ---- permeability coarseness warning ----
        self.edge_feature_ratio = self.edge_median / self.radius
        if self.permeability is not None and self.edge_feature_ratio > _PERM_EDGE_RATIO_MAX:
            warnings.warn(
                f"Mesh is likely too coarse for MC-noise-accurate PERMEABILITY: "
                f"median edge / feature_radius = {self.edge_feature_ratio:.3f} "
                f"(need <~ {_PERM_EDGE_RATIO_MAX}). The permeability faceting bias "
                f"falls ~O(h^2); restricted diffusion and surface relaxivity are "
                f"unaffected. Use a finer / less-decimated mesh for permeability, or "
                f"call .quality_report() for details.",
                stacklevel=2)

        vn = _smooth_vertex_normals(V, F)
        tri_vn = vn[F]
        tri_all = np.concatenate([_e, *(_e[keep] + shift for keep, shift in ghosts)])
        vn_all = np.concatenate([tri_vn, *(tri_vn[keep] for keep, _ in ghosts)])
        self.n_ghost = len(tri_all) - len(F)

        nrm_all = np.cross(tri_all[:, 1] - tri_all[:, 0], tri_all[:, 2] - tri_all[:, 0])
        nrm_all /= np.maximum(np.linalg.norm(nrm_all, axis=1, keepdims=True), 1e-30)

        cell_tri, ROW, C, self.max_occ, self.overflow = bucket_occupied_by_bbox(lo, hi, self.dims, cap)
        self.C = C
        #: the grid's storage on the device: the occupied rows and the int32 cell-to-row index
        self.grid_row_bytes = int(cell_tri.nbytes)
        self.grid_index_bytes = int(ROW.nbytes)

        self._TRIS = jnp.asarray(tri_all, jnp.float32)
        self._VN = jnp.asarray(vn_all, jnp.float32)
        self._NRM = jnp.asarray(nrm_all, jnp.float32)
        self._CENT = jnp.asarray(tri_all.mean(1), jnp.float32)
        self._OCCUPIED_ROWS = jnp.asarray(cell_tri, jnp.int32)
        self._ROW = jnp.asarray(ROW, jnp.int32)
        self._DIMS = tuple(int(x) for x in self.dims)
        self._dims_arr = jnp.asarray(self._DIMS, jnp.int32)
        self._GMIN = jnp.asarray(self.grid_min, jnp.float32)
        self._CS = jnp.float32(self.cell_size)
        self._VMIN = jnp.asarray(self.vmin, jnp.float32)
        self._L = jnp.asarray(self.L, jnp.float32)
        self._PER = jnp.asarray([1.0 if p else 0.0 for p in self.periodic], jnp.float32)
        _scale = float(np.min(self.L))
        # Smallest length the float32 coordinates can still resolve. A candidate collision closer than
        # this is numerical noise -- in practice the walker re-detecting the triangle it just left -- so
        # the segment test discards it. Domain-scaled because float32 precision is relative.
        self._EPS = jnp.float32(1e-7 * _scale)
        # ...which means the post-collision nudge has to CLEAR that noise floor by a wide margin. It is
        # what stands between the walker and the wall it just bounced off; if it is comparable to _EPS,
        # the guard that rejects the re-hit also rejects a genuine wall lying just ahead, and the walker
        # passes through. The two were scaled independently -- _EPS to the box, the nudge to the step --
        # so refining a mesh shrank the nudge while _EPS stayed put and the leak grew: _EPS/nudge ran
        # 0.075 at 384 triangles and 0.160 at 6144, and escape tracked it. Measured at 20,000 walkers,
        # scaling _EPS by 100 (the same squeeze, from the other side) escapes 24% of the ensemble.
        # The floor keeps that ratio bounded whatever the mesh does. 16x, not more: the nudge is an
        # unphysical outward displacement applied at EVERY collision, so buying margin with it has a
        # price. 16 puts the ratio at 1/16 = 0.0625 -- an order of magnitude under the 1.33 that leaks,
        # and tighter than the 0.16 that already measures 0 escapes in 4,000 -- while keeping the
        # displacement at 2.6e-3 of a step on the tightest real geometry (CACTUS: 30 um box, 0.135 um
        # features). A 64x floor would have bounded the ratio just as well and cost 1% of a step there,
        # which is trading one bias for another.
        self._NUDGE = jnp.float32(max(1e-4 * step_l, 16.0 * float(self._EPS)))
        # Floor for the ADAPTIVE nudge (see the bounce body): even in the tightest crevice the walker must be
        # displaced by something float32 can represent at these coordinates, or it stays on the surface and
        # the next collision is discarded as ts <= _EPS.
        self._MIN_NUDGE = jnp.float32(8.0 * float(self._EPS))
        # The TIE BAND of a facet plane: a perpendicular distance below what the float32 side test resolves at these
        # coordinates (a few ulps of the box; `_EPS` is ~3 ulps of its half-side). A path that ENDS within it is on
        # the plane, so the collision search takes it as a hit (reflected, nudged off) instead of leaving the walker
        # there: measured on the CACTUS bundle (dmipy-sim#630), free flights that ended at |side| < 3e-13 m froze
        # 0.2 % of the extra-axonal walkers for the rest of the walk, every later step refused (an inward ray meets
        # the plane at t <= 0, an outward one at a tiny t > 0 from behind and is nudged inward). Four `_EPS`, a
        # quarter of the nudge: a walker the nudge left off a facet is never in it.
        self._TIE = jnp.float32(4.0 * float(self._EPS))
        # Opt-in near-surface confinement guard, OFF by default: it cuts crossings on a CACTUS bundle at no
        # cost in boundary local time but does not reach zero, so it is an improvement to enable, not a
        # guarantee to rely on. See dmipy-sim#61.
        self.adaptive_nudge = bool(adaptive_nudge)
        # minimum sine of the angle the outgoing ray must make with the triangle it left
        # DEFAULT 6e-2, not 1e-4. With a geometric reflection normal the outgoing cosine against the facet is
        # already non-negative, so this only lifts genuinely grazing incidences (shallower than ~3.4 deg), and
        # it buys 7.7 +- 1.2 -> 3.0 +- 0.8 crossings (~3.9 sigma). At the old 1e-4 the lift produced rays
        # essentially parallel to the wall, which on concave geometry is how walkers ended up inside.
        self._GRAZE = jnp.float32(6e-2)
        # Reflections one step can need. The grazing lift bounds the angle a reflected ray makes with
        # the wall from below, so on a surface of curvature radius ~feature_radius the chord between
        # bounces is at least 2 sin(asin(_GRAZE)) R, and the collision rule bounds the step at
        # 0.9 cell. Ten is the floor (the measured worst case on the confinement tests); a larger
        # cell or a smaller feature raises it.
        if max_bounces is None:
            chord_floor = 2.0 * float(self._GRAZE) * float(self.radius)
            max_bounces = max(10, int(np.ceil(0.9 * float(self.cell_size) / chord_floor)) + 2)
        self._bounce_budget = int(max_bounces)
        self._OFF = jnp.asarray(NEIGHBOUR_OFFSETS)
        self._A = _MeshArrays(TRIS=self._TRIS, NRM=self._NRM, CENT=self._CENT, ROWS=self._OCCUPIED_ROWS, ROW=self._ROW,
                              dims_arr=self._dims_arr, GMIN=self._GMIN, CS=self._CS,
                              VMIN=self._VMIN, L=self._L, PER=self._PER, OFF=self._OFF)

    @property
    def length_scales(self):
        # `feature_radius` is a meshing parameter; the collision-lookup cell bounds a mesh step.
        return LengthScales(min_feature=self.radius, lookup_cell=self.cell_size,
                            is_mesh_feature=True)

    # ------------------------------------------------------------------
    def _wrap(self, r):
        return wrap_periodic(self._VMIN, self._L, self._PER, r)

    def _gather(self, r_w):
        return gather(self._OCCUPIED_ROWS, self._ROW, self._OFF, self._GMIN, self._CS, self._dims_arr, r_w)

    def _hit_floor(self, bouncing):
        """Lower bound on an accepted hit distance, conditioned on whether the walker is MID-BOUNCE.

        A fresh step and a continuing bounce need different answers, and one constant cannot serve both. On a
        continuing bounce the walker sits `_NUDGE` off the facet it just hit, so a hit at t~0 is that same
        facet and must be discarded. On a FRESH step the walker also sits `_NUDGE` off a facet -- from the
        previous step -- but now a hit at t~0 is a genuine collision with a wall it is moving INTO, and
        discarding it walks the walker straight through.

        Applying `_EPS` unconditionally (as this engine did) drops exactly that case. Measured on the CACTUS
        bundle: leaked walkers sat at d = -4.8e-11 m (one nudge) before the step, with the crossing 1.1e-10 m
        in -- `_NUDGE`/cos(theta) -- and every crossed triangle already in the gather.

        This follows MC/DC (Rafael-Patino et al.), the reference implementation for mesh diffusion and the
        source of the CACTUS substrates, which keys the same rejection on a `Walker::bouncing` status:
        "a spin that's bouncing ignores collision at 0 (is in a wall)" ... "if we are not bouncing, all
        collisions counts."
        """
        if not self.state_conditional_floor:
            return self._EPS                     # shipped behaviour: one floor, applied unconditionally
        return jnp.where(bouncing, self._EPS, jnp.float32(0.0))

    def _mt(self, r0, d_hat, tri, valid):
        """Moller-Trumbore, with the inside test widened by ``self.bary_tol`` and a guard on ``det``.

        Exact barycentric bounds in float32 are NOT watertight. A ray crossing an edge shared by two
        triangles can be rejected by BOTH -- rounding places it marginally outside each -- so the wall has a
        seam along every edge, and a near-parallel ray drives ``det`` to zero so ``t, u, v`` become garbage
        (previously an unguarded division). Either way the hit is silently dropped and the walker flies
        straight through a wall that was in the gather all along.

        Measured on the 358-fibre CACTUS bundle over 20 ms: of 63 leaked walkers, 58 genuinely crossed a
        triangle, every one of those triangles WAS in the walker's gather (0 absent, so the grid is sound),
        and 43 of 58 crossings sat within 1% of the step start -- at 1.1e-10 m, which is `_NUDGE`/cos(theta).
        The walker is parked at nudge distance off a facet, steps back toward it, and the intersection is
        missed near the facet edge. This is also why the parity guard changed nothing: parity is built on this
        same routine and inherits the same blind spot.

        Widening the bounds makes adjacent triangles overlap slightly, so an edge-crossing ray hits at least
        one of them. That is conservative for confinement -- a spurious hit just reflects the walker -- which
        is the right way to be wrong about an impermeable wall.
        """
        A = tri[:, 0]; E1 = tri[:, 1] - A; E2 = tri[:, 2] - A; T = r0[None] - A
        P = jnp.cross(jnp.broadcast_to(d_hat, E2.shape), E2); det = (P * E1).sum(1)
        Q = jnp.cross(T, E1)
        tiny = jnp.float32(1e-30)
        safe = jnp.where(jnp.abs(det) < tiny, tiny, det)
        t = (Q * E2).sum(1) / safe
        u = (P * T).sum(1) / safe
        v = (Q * jnp.broadcast_to(d_hat, E2.shape)).sum(1) / safe
        b = jnp.float32(self.bary_tol)
        ok = ((u >= -b) & (u <= 1 + b) & (v >= -b) & (u + v <= 1 + b)
              & (jnp.abs(det) > tiny) & valid)
        return jnp.where(ok, t, jnp.inf), u, v

    def classify_position(self, r):
        """Compartment id: 1 = interior (inside a cell), 0 = exterior.

        Delegates to :func:`_classify_arr` so the seeding jit and this method cannot diverge.
        """
        return _classify_arr(self._A, r)

    def _escaped(self, r, r_out):
        """Did this step cross a wall that the collision search failed to catch?

        The leak safety net, and it may only fire where the classifier can actually tell. `_classify_arr`
        calls a point with an empty 27-cell gather *exterior* -- correct for open space, but inside a pore
        wider than the gather the deep interior reads exterior too (see `_classify_arr`: 19.6% of genuinely
        interior points on a real axon bundle). Comparing the raw labels then flags the *gather frontier*
        as a crossing and rejects the step in BOTH directions, sealing the near-wall shell off from the
        bulk: measured 18.3% of steps discarded at r/R=0.8 on an R=2um mesh sphere with no wall within
        reach. That starves the boundary-local-time channel, which is what surface relaxation and MT
        binding are built from -- the mesh sphere reached only 67% of the analytic local time and an
        equilibrium bound fraction of 0.2296 against 0.3333.

        Gating on the gather's decision (`_label_arr`: a triangle in reach and the closest one within the radius
        the gather certifies) is not merely conservative, it is the physical statement: a walker with no wall
        within that radius has none within a step, so it cannot have crossed one. Genuine escapes stay caught,
        because a walker that just passed through a wall is by construction within one step of it.
        """
        lab_in, dec_in = _label_arr(self._A, r)
        lab_out, dec_out = _label_arr(self._A, r_out)
        return dec_in & dec_out & (lab_in != lab_out)

    def _smooth_normal(self, vnf, nrmf, u, v, idx, d_hat):
        bu, bv = u[idx], v[idx]
        ns = (1 - bu - bv) * vnf[idx, 0] + bu * vnf[idx, 1] + bv * vnf[idx, 2]
        ns = ns / jnp.linalg.norm(ns)
        n = jnp.where(vdot(d_hat, nrmf[idx]) > 0, -ns, ns)  # side by face, dir by smooth
        return n

    # ------------------------------------------------------------------
    def _bounce(self, vnf, nrmf, u, v, idx, dh):
        """Outgoing direction, smooth normal and geometric normal for one collision.

        The smooth (vertex-interpolated) normal is what lets a coarse mesh reflect like the curved
        surface it stands for, so it sets the reflection. But it is an interpolation and can sit far from
        the plane actually hit: 85 degrees at the rim of a capped cylinder, where one vertex is shared by
        the wall and the flat cap. Real data is mostly better behaved and still not clean -- axon06-inner
        of the Winther set runs a median of 3.1 degrees but reaches 179.9, with 0.01% of its 159k
        triangle corners pointing the wrong side of their own face.

        Reflecting off such a normal can send the ray BELOW the triangle it just bounced off; the walker
        then travels into the wall and out the far side. It is a per-COLLISION escape, so it does not
        shrink with the timestep, and sub-stepping makes it worse by resolving more collisions. Grazing
        hits make it the common case rather than a corner case: there dot(dh, n) is small, the outgoing
        ray lies almost in the surface, and a few degrees of normal error is enough to tip it through.

        The geometric normal therefore gets the final say on which side the walker ends up -- the
        outgoing ray is lifted back above the triangle's own plane. On a capped cylinder with the escape
        guard off this takes retention from 64.7% to 94.7% (coarse) and 72.2% to 99.2% (fine); reflecting
        off the geometric normal alone scores the same, i.e. the correction removes the whole effect.
        """
        n = self._smooth_normal(vnf, nrmf, u, v, idx, dh)
        nf = jnp.where(vdot(dh, nrmf[idx]) > 0, -nrmf[idx], nrmf[idx])
        n_ref = nf if self.reflect_mode == "geometric" else n
        d_ref = specular(dh, n_ref)
        d_ref /= jnp.linalg.norm(d_ref)
        c = vdot(d_ref, nf)
        d_ref = jnp.where(c < self._GRAZE, d_ref + (self._GRAZE - c) * nf, d_ref)
        d_ref /= jnp.linalg.norm(d_ref)
        if self.edge_backscatter:
            # barycentric distance to the nearest edge; w = 1-u-v is the third coordinate
            bu, bv = u[idx], v[idx]
            edge = jnp.minimum(jnp.minimum(bu, bv), 1.0 - bu - bv) < jnp.float32(self.edge_margin)
            if self.edge_mode == "geometric":
                d_geo = specular(dh, nf)
                d_geo = d_geo / jnp.linalg.norm(d_geo)
                alt = d_geo
            else:
                alt = -dh
            d_ref = jnp.where(edge, alt, d_ref)
        return d_ref, n, nf

    def _wall(self, r, step, kappa_over_D, rho_over_D, perm_key):
        """The one wall interaction: bounce, or cross if the membrane grants it.

        `reflect`, `reflect_with_log_weight` and `permeate` were three copies of this loop,
        and they had drifted apart in BOTH directions -- six of eleven features were present
        in some and missing from others (#88):

            rest_facet_exclusion, box_reflect, adaptive_nudge   only in reflect_with_log_weight
            kappa_mult, crossed                                 only in permeate
            rho_mult                                            missing from reflect

        So an impermeable mesh walk through `reflect` silently had no voxel-face reflection
        and no adaptive nudge, and a permeable walk had neither of those either. This is the
        union: every feature, once, so a fix lands in one place and no caller gets a
        quietly-reduced version of the physics.

        The loop is :class:`~dmipy_sim.geometry._boundary.BounceLoop` (``self.bounce_loop``); this method is
        the mesh's rule -- the triangles of the gather, the voxel faces, the smooth normal, the adaptive nudge --
        and the refusal of an escape. Its state is the crossing decision and the facet just bounced off.

        Returns a :class:`~dmipy_sim.geometry._boundary.WallHit` whose ``illegal`` is the refusal of an escape.
        At ``kappa_over_D = 0`` no crossing is ever granted, so this is exactly a reflection -- see :meth:`reflect`.
        """
        r_w = self._wrap(r)
        ci, valid = self._gather(r_w)
        tri = self._TRIS[ci]; vnf = self._VN[ci]; nrmf = self._NRM[ci]
        step_l = jnp.linalg.norm(step)
        d_hat = jnp.where(step_l > 0, step / jnp.maximum(step_l, self._EPS),
                          jnp.zeros(3, jnp.float32))
        u_rand = jax.random.uniform(perm_key, dtype=jnp.float32)

        def rule(r0, dh, rem, state, i):
            decided, last = state
            ts, u, v = self._mt(r0, dh, tri, valid)
            # the path's end within the tie band of a facet's plane is ON it: a hit, so the walker is reflected and
            # nudged off rather than left on a plane whose side float32 cannot tell (a correction, #630)
            # a walker whose path is spent (rem <= 0 after a hit at its end) meets nothing more, as the CUDA loop
            # stops there
            reach = ((ts < rem) | ((ts - rem) * jnp.abs(vdot(nrmf, dh)) < self._TIE)) & (rem > 0)
            vm = (ts > self._hit_floor(i > 0)) & reach
            if self.rest_facet_exclusion:
                # ignore ONLY the facet just bounced off, and only at grazing range
                same = jnp.arange(ts.shape[0]) == last
                vm = (ts > 0.0) & reach & jnp.logical_not(same & (ts < self._REST_THR))
            ts = jnp.where(vm, ts, jnp.inf)
            # int32 explicitly: argmin returns int64 once anything enables x64 (bloch MT does
            # and never restores it), and the scan carry is pinned int32.
            idx = jnp.argmin(ts).astype(jnp.int32); d = ts[idx]; hit = d < jnp.inf
            # a tie-band hit is taken at the path's end, which lies within the band of the plane: the ray meets the
            # plane up to band / |n . dh| beyond it, microns along a grazing ray, a place the walker never reached
            d = jnp.where(hit, jnp.minimum(d, jnp.maximum(rem, 0.0)), d)
            d_ref, n, nf = self._bounce(vnf, nrmf, u, v, idx, dh)

            # side of the collision: dh . (outward face normal) > 0 -> leaving a cell
            outward = vdot(dh, nrmf[idx]) > 0
            kappa_mult = jnp.where(outward, self._kappa_mult_out, self._kappa_mult_in)
            rho_mult = jnp.where(outward, self._rho_mult_intra, self._rho_mult_extra)

            # A voxel face competes with the triangles in the SAME ordered loop, so whichever
            # the walker reaches first acts first. Box faces carry no surface log-weight and
            # are never permeable -- only the mesh walls are.
            if self.box_reflect:
                d_bx, n_bx, ax_bx = self._box_face_hit(r0, dh, rem)
                use_box = d_bx < d
                d = jnp.where(use_box, d_bx, d)
                hit = hit | (d_bx < jnp.inf)
                d_ref = jnp.where(use_box, dh.at[ax_bx].multiply(-1.0), d_ref)
                nf = jnp.where(use_box, n_bx, nf)
                n = jnp.where(use_box, n_bx, n)
            else:
                use_box = jnp.zeros((), bool)

            # the contact is the push of the reflection, along the normal the walker is reflected about (the facet's
            # under 'geometric'): the local time is then the walked surface's own, E l(t) = D t S/V of the mesh
            cos_a = -vdot(dh, nf if self.reflect_mode == "geometric" else n)
            d_perp = jnp.maximum(rem - d, 0.0) * cos_a           # a tie-band hit lies up to the band beyond the path
            first_hit = hit & (~decided) & jnp.logical_not(use_box)
            p_t = transmit_probability(jnp.float32(kappa_over_D) * kappa_mult, d_perp)
            transmit = first_hit & (u_rand < p_t)
            r_hit = r0 + d * dh
            do_reflect = hit & ~transmit

            # ADAPTIVE nudge: cap the step off the wall at a fraction of the clearance
            # actually available along the outgoing normal, keeping the float32 floor that
            # the on-surface case needs. A fixed nudge has no safe constant -- measured on a
            # CACTUS bundle, crossings per 3000 walkers went 4.70% / 0.37% / 0.27% / 1.33%
            # for 4.8e-13 / 4.8e-12 / 4.8e-11 / 4.8e-9 m: a minimum, not a plateau.
            if self.adaptive_nudge:
                ts_n, _un, _vn = self._mt(r_hit, nf, tri, valid)
                clear = jnp.min(jnp.where(ts_n > self._EPS, ts_n, jnp.inf))
                nudge = jnp.minimum(self._NUDGE, jnp.maximum(0.25 * clear, self._MIN_NUDGE))
            else:
                nudge = self._NUDGE

            r_new = jnp.where(do_reflect, off_wall(r_hit, nf, False, nudge), r0 + jnp.maximum(rem, 0.0) * dh)
            d_new = jnp.where(do_reflect, d_ref, dh)
            rem_new = jnp.where(do_reflect, rem - d - nudge, jnp.float32(0.0))
            # the wall's push: the ideal reflection's 2 d_perp and the displacement the nudge adds along the facet normal
            push = wall_push(transmit, d_perp, nudge, jnp.maximum(vdot(d_ref, nf), 0.0), rem - d)
            dperp_refl = jnp.where((do_reflect | transmit) & jnp.logical_not(use_box), rho_mult * push,
                                   jnp.float32(0.0))
            return (r_new, d_new, rem_new, (decided | first_hit, idx),
                    -jnp.float32(rho_over_D) * dperp_refl, transmit, do_reflect)

        b = self.bounce_loop(rule, r_w, d_hat, step_l, state_init=(jnp.zeros((), bool), jnp.int32(-1)))
        dlogw, crossed_f = b.dlog_w, b.crossed
        r_out = r + (b.r - r_w)
        refused = jnp.zeros((), bool)
        if self.reject_escape:
            # a GRANTED crossing is an escape from the starting compartment and must be kept;
            # everything else that changed side did so without permission
            refused = self._escaped(r, r_out) & jnp.logical_not(crossed_f)
            r_out = jnp.where(refused, r, r_out)
        return wall_hit(b, r=r_out, illegal=refused)

    @property
    def bounce_loop(self):
        return BounceLoop(self.bounce_budget or self._bounce_budget, count=self.count_walls)

    def _box_face_hit(self, r0, dh, rem):
        """Distance along ``dh`` to the nearest voxel face within ``rem``, and that face's inward normal.

        The six faces are axis-aligned planes, so this is one division per axis -- no triangle test. Only the
        face being APPROACHED on each axis can be hit, which is the one selected by the sign of ``dh``.
        """
        safe = jnp.where(jnp.abs(dh) < jnp.float32(1e-30), jnp.float32(1e-30), dh)
        t = jnp.where(dh > 0, (self._BHI - r0) / safe, (self._BLO - r0) / safe)
        t = jnp.where(jnp.abs(dh) < jnp.float32(1e-30), jnp.inf, t)
        # A PERIODIC axis has no wall at its faces -- they are wrap boundaries, and reflecting there confines
        # the walk to one cell. Measured when this was missed: long-time ADC in a periodic sphere lattice
        # collapsed from 0.78 D to 0.276 D, because every walker was trapped in its own cell.
        t = jnp.where(self._PER > 0, jnp.inf, t)
        # `t >= 0`, NOT `t > _EPS`. A plane has no on-surface ambiguity to protect against: only the face being
        # approached is selected, so a walker sitting exactly ON a face and moving outward must reflect at
        # t=0 rather than have the hit discarded. With `> _EPS` it instead flies out, and once outside
        # `(hi - r0)/dh` is negative and excluded, so it can never come back -- a one-way trap that stranded
        # 0.4% of walkers outside the box.
        t = jnp.where((t >= 0.0) & (t < rem), t, jnp.inf)
        ax = jnp.argmin(t)
        n = jnp.zeros(3, jnp.float32).at[ax].set(-jnp.sign(dh[ax]))
        return t[ax], n, ax

    # ------------------------------------------------------------------
    def init_positions(self, n_walkers, key, pool=None):
        """Seed walkers in ``pool`` (default: the geometry's ``pool``) by exact rejection sampling.

        Three routes, chosen by what the surface's own boundary says about it:

        * **Closed** (no boundary edge): every candidate is decided by :func:`mesh_contains`, ray-crossing
          parity, a global test -- ``mesh_inside`` proposes, only the proposals are ray cast, and nothing
          genuinely inside is discarded before the exact stage sees it.
        * **Open only because periodic** (:func:`prism_open_axis` finds a periodic axis carrying the whole
          boundary): a tube of any outline, straight or not, continued through the faces of that axis. Decided
          by :func:`periodic_open_contains`, ray parity across the axis, exact for any such surface.
        * **Open for any other reason**: refused, by name, with the boundary-edge count (#400). Ray parity
          through a rim that periodicity does not close is undefined, and guessing from the nearest triangle
          centroid (the cell-gather classifier, this method's behaviour before #400) silently misplaces
          walkers near the wall -- measured 6.3% on a coarse open, non-periodic cylinder -- which is a
          defect this library refuses to ship rather than a convenience worth keeping.
        """
        from ..fields.susceptibility_field import mesh_contains
        intra = _seed_pool(self.pool if pool is None else pool) == 1
        rng = np.random.default_rng(placement_seed(key))
        V = np.asarray(self.vertices, float)
        F = np.asarray(self.faces, np.int64)
        out, need = [], n_walkers
        if self._surface_is_closed():
            while need > 0:
                pts = rng.uniform(self.vmin, self.vmax, (max(need * 4, 1024), 3)).astype(np.float32)
                inside = mesh_contains(V, F, pts.astype(float))
                out.append(pts[inside if intra else ~inside])
                need = n_walkers - sum(len(a) for a in out)
            return jnp.asarray(np.concatenate(out)[:n_walkers], jnp.float32)

        axis = self._open_axis()
        if axis is not None:
            while need > 0:
                pts = rng.uniform(self.vmin, self.vmax, (max(need * 4, 1024), 3)).astype(np.float32)
                inside = self._contains_open(axis, pts.astype(float))
                out.append(pts[inside if intra else ~inside])
                need = n_walkers - sum(len(a) for a in out)
            return jnp.asarray(np.concatenate(out)[:n_walkers], jnp.float32)

        axis = prism_open_axis(V, F, self.periodic, self.vmin, self.vmax)
        if axis is not None:
            gap, allowed = open_ends_gap(V, F, axis, self.periodic, self.vmin, self.vmax)
            raise ValueError(
                f"init_positions cannot seed this open surface: the ends of the tube do not meet across the face of "
                f"the periodic axis {axis}: the largest distance between the two rims is {gap:.3g} m, {allowed:.3g} m is "
                f"allowed. Repeated, the surface would have a hole there.")
        n_open = surface_topology(V, F)["boundary_edges"]
        raise ValueError(
            f"init_positions cannot seed this OPEN surface: {n_open} boundary edge(s), and no periodic "
            f"axis closes them by identification (no periodic axis carries the whole boundary, "
            f"prism_open_axis). Ray parity through a genuinely open rim is undefined "
            f"(see mesh_contains), and this library will not guess at it. Seed this surface from its own "
            f"geometry instead (pass r0= explicitly to simulate()), or close the surface.")

    def _surface_is_closed(self):
        """Does every edge have two faces? Cached -- it is a property of the mesh, not of a call.

        A check that cannot run raises what stopped it -- a missing ``trimesh`` its ``ImportError``, any other failure
        its own exception -- since neither says anything about this mesh's topology: read as "open", it turns into
        the contradictory ``init_positions`` error "cannot seed this OPEN surface: 0 boundary edge(s)"."""
        if getattr(self, "_closed", None) is None:
            import trimesh
            m = trimesh.Trimesh(vertices=np.asarray(self.vertices, float),
                                faces=np.asarray(self.faces, np.int64), process=False)
            n_open = len(trimesh.grouping.group_rows(m.edges_sorted, require_count=1))
            self._closed = bool(n_open == 0)
        return self._closed

    def _open_axis(self):
        """The periodic axis carrying this surface's whole boundary (:func:`prism_open_axis`), its two rims meeting
        across the face (:func:`open_ends_gap`), cached -- a property of the mesh, not of a call; ``None`` for a
        closed surface or one open for another reason."""
        if getattr(self, "_open_ax", "unset") == "unset":
            axis = prism_open_axis(self.vertices, self.faces, self.periodic, self.vmin, self.vmax)
            if axis is not None:
                gap, allowed = open_ends_gap(self.vertices, self.faces, axis, self.periodic, self.vmin, self.vmax)
                axis = axis if gap <= allowed else None
            self._open_ax = axis
        return self._open_ax

    def _contains_open(self, axis, pts):
        return periodic_open_contains(self.vertices, self.faces, axis, self.periodic, self.vmin, self.vmax, pts)

    def classify_position_carry(self, r, comp_prev):
        """Compartment label, keeping ``comp_prev`` wherever the gather cannot decide.

        A walker whose 27-cell gather is empty has no wall within reach, so it cannot have crossed one
        since the previous step -- its compartment is whatever it already was. Re-deriving the label from
        local geometry instead makes the walker's compartment depend on how finely its own fibre happens
        to be meshed: deep inside a thick fibre the gather is empty, the raw classifier defaults to
        exterior, and an intra-axonal walker reads as extra-axonal for as long as it stays away from the
        wall (measured: 19.6% of interior points on a real axon bundle, 66% on a subdivided tube).

        Compartment is a state that changes at crossings, not a property to be re-measured every step, so
        carrying it is both cheaper and more correct. Only the initial labels need an exact test.
        """
        lab, decides = _label_arr(self._A, r)
        return jnp.where(decides, lab, comp_prev).astype(jnp.int32)

    def classify_positions_exact(self, pts):
        """Initial labels, resolving undecidable points with exact parity (setup-time, host-side)."""
        pts = np.asarray(pts, float)
        jpts = jnp.asarray(pts, jnp.float32)
        lab, decides = (np.array(a) for a in _label_batch(self._A, jpts))
        undecided = ~decides
        if undecided.any():
            from ..fields.susceptibility_field import mesh_contains
            axis = self._open_axis()
            inside = (self._contains_open(axis, pts[undecided]) if axis is not None else
                      mesh_contains(np.asarray(self.vertices, float),
                                    np.asarray(self.faces, np.int64), pts[undecided]))
            lab[undecided] = np.where(inside, 1, 0)
        return jnp.asarray(lab, jnp.int32)

    def _pool_check(self):
        """``(ids, route)`` for the start check: the declared pool ids and the inside-test route (``"closed"``,
        ``"open"``), or ``(None, None)`` when the surface has no inside -- open for a reason periodicity
        does not close, where the seeding itself refuses and explicit starts are the documented escape.
        Cached on the instance in a dict, which the walk's scalar-state key does not read: the check runs
        on the host, outside any trace."""
        cached = self.__dict__.get("_pool_check_cache")
        if cached is None:
            V = np.asarray(self.vertices, float)
            F = np.asarray(self.faces, np.int64)
            if surface_topology(V, F)["boundary_edges"] == 0:
                cached = ((int(_seed_pool(self.pool)),), "closed")
            elif self._open_axis() is not None:
                cached = ((int(_seed_pool(self.pool)),), "open")
            else:
                cached = (None, None)
            self.__dict__["_pool_check_cache"] = cached
        return cached

    def seeded_pool_ids(self):
        """The pool this mesh declares, where its own seeding has an inside test for arbitrary points: a
        closed surface (exact ray parity) or a periodic extrusion (the prism route). An open surface has
        no inside -- ray parity through a rim periodicity does not close is undefined, the seeding refuses
        it by name, and explicit starts are the documented escape -- so it declares nothing to contradict. Nor does a
        mesh whose wall lets water through."""
        return None if self._water_crosses() else self._pool_check()[0]

    def start_pool_ids(self, pts):
        """Pool id of each host-side start, by this mesh's own exact containment test -- the one its
        seeding uses: ray parity on a closed surface (:func:`mesh_contains_fast`, NumPy, needing no
        optional package), ray parity across the open axis on a periodic tube (:func:`periodic_open_contains`).
        Starts are wrapped into the voxel box on the periodic axes first, as the walk wraps them."""
        from ..fields.susceptibility_field import mesh_contains_fast
        ids, route = self._pool_check()
        pts = np.asarray(pts, np.float64)
        w = pts.copy()
        for a in range(3):
            if self.periodic[a]:
                w[:, a] = self.vmin[a] + np.mod(w[:, a] - self.vmin[a], self.L[a])
        V = np.asarray(self.vertices, float)
        F = np.asarray(self.faces, np.int64)
        inside = np.empty(len(w), bool)
        chunk = 50_000
        for lo in range(0, len(w), chunk):
            rows = w[lo:lo + chunk]
            if route == "closed":
                inside[lo:lo + chunk] = mesh_contains_fast(V, F, rows)
            elif route == "open":
                inside[lo:lo + chunk] = self._contains_open(self._open_axis(), rows)
            else:                    # unreachable: no declaration, so the check never calls this
                raise ValueError(f"{type(self).__name__} has no inside test for arbitrary starts")
        return np.where(inside, 1, 0)

    def starts_on_wall(self, pts):
        """Starts within the walk's own tie band of a facet: ``_TIE`` = 4·_EPS, the perpendicular distance
        below which the float32 side test cannot resolve a side and the collision search takes a path's
        end as ON the plane (reflected, nudged off) -- so a start there is not a contradiction of the
        declared pool, and a walk continued from its own end is not refused by rounding. Computed with the
        walk's own gather and point-triangle distance (:func:`_onwall_arr`)."""
        pts = np.asarray(pts, np.float32)
        if len(pts) == 0:
            return np.zeros(0, bool)
        tie2 = np.float32(float(self._TIE) ** 2)
        out = np.empty(len(pts), bool)
        chunk = 20_000
        for lo in range(0, len(pts), chunk):
            rows = jnp.asarray(pts[lo:lo + chunk])
            out[lo:lo + chunk] = np.asarray(_onwall_batch(self._A, rows, tie2))
        return out

    @property
    def gather_bytes_per_walker(self):
        """Bytes one walker's 27-cell candidate gather holds per sub-step: the triangle vertices,
        vertex normals and face normals of ``27 C`` triangles in float32."""
        return int(27 * self.C * (9 + 9 + 3) * 4)

    @property
    def grid_bytes(self):
        """Bytes the grid's tables hold on the device, once per mesh: the occupied rows (one per cell
        that holds a triangle, plus the empty row) and the int32 index from grid cell to row."""
        return int(self.grid_row_bytes + self.grid_index_bytes)

    def memory_estimate(self, n_walkers):
        """Rough peak device memory (bytes) of a walk with ``n_walkers``: two live copies of the
        gather (the gather and the segment-test intermediates), plus the positions, plus the grid's
        own tables -- the occupied rows and the cell-to-row index, held once per mesh. Compare with
        the device's memory before choosing ``walker_batch_size``."""
        return int(2 * n_walkers * self.gather_bytes_per_walker + n_walkers * 3 * 4 * 8 + self.grid_bytes)

    def quality_report(self, verbose=True):
        """Surface-resolution diagnostics + per-effect accuracy verdict.

        Returns a dict; also prints a table when ``verbose``.  Uses trimesh (if
        installed) to add watertight / component info.  The key number is
        ``edge_feature_ratio`` = median edge / feature_radius: permeability needs
        it ``<~ 0.05`` to reach the MC noise floor; diffusion and surface
        relaxivity are fine at much coarser ratios.
        """
        ratio = self.edge_feature_ratio
        perm_ok = ratio <= _PERM_EDGE_RATIO_MAX
        rep = {
            "n_vertices": int(len(self.vertices)),
            "n_faces": int(len(self.faces)),
            "n_ghost_faces": int(self.n_ghost),
            "winding_inconsistent_edges": int(self.winding_inconsistent_edges),
            "faces_reoriented": int(self.n_faces_reoriented),
            "surface_components": int(self.winding["components"]),
            "open_components": int(self.winding["open_components"]),
            "enclosed_volume": float(self.winding["volume_after"]),
            "feature_radius": self.radius,
            "edge_median": self.edge_median,
            "edge_p90": self.edge_p90,
            "edge_feature_ratio": ratio,
            "grid_dims": tuple(int(x) for x in self.dims),
            "grid_cells": int(np.prod(self.dims)),
            "grid_occupied_rows": int(self._OCCUPIED_ROWS.shape[0]),
            "grid_row_bytes": int(self.grid_row_bytes),
            "grid_index_bytes": int(self.grid_index_bytes),
            "grid_max_occupancy": int(self.max_occ),
            "grid_overflow": int(self.overflow),
            "candidates_per_cell": int(self.C),
            "gather_bytes_per_walker": int(self.gather_bytes_per_walker),
            "periodic": self.periodic,
            "diffusion_noise_floor": True,
            "relaxivity_noise_floor": True,
            "permeability_noise_floor": bool(perm_ok),
        }
        try:
            import trimesh
            tm = trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)
            rep["watertight"] = bool(tm.is_watertight)
            rep["n_components"] = int(tm.body_count)
        except Exception:
            pass
        if verbose:
            print("Mesh quality report")
            print(f"  vertices/faces        : {rep['n_vertices']:,} / {rep['n_faces']:,}"
                  + (f"  (+{rep['n_ghost_faces']:,} periodic ghosts)" if self.n_ghost else ""))
            if "watertight" in rep:
                print(f"  watertight/components : {rep['watertight']} / {rep['n_components']}")
            if self.n_faces_reoriented:
                print(f"  winding               : {rep['winding_inconsistent_edges']} inconsistent edge(s); "
                      f"{rep['faces_reoriented']} face(s) reoriented")
            print(f"  feature_radius        : {self.radius*1e6:.3f} um")
            print(f"  edge median / p90     : {self.edge_median*1e6:.3f} / {self.edge_p90*1e6:.3f} um")
            print(f"  edge/feature ratio    : {ratio:.3f}  (permeability needs <~ {_PERM_EDGE_RATIO_MAX})")
            print(f"  grid dims / max-occ   : {rep['grid_dims']} / {rep['grid_max_occupancy']}"
                  + (f"  OVERFLOW={rep['grid_overflow']}" if self.overflow else ""))
            print(f"  grid storage          : {self._OCCUPIED_ROWS.shape[0]:,} rows "
                  f"({self.grid_row_bytes / 1e6:.1f} MB) + cell index ({self.grid_index_bytes / 1e6:.1f} MB)"
                  f" over {int(np.prod(self.dims)):,} cells")
            print(f"  gather per walker     : 27 x {self.C} triangles = "
                  f"{self.gather_bytes_per_walker / 1e6:.2f} MB  "
                  f"(~{self.memory_estimate(10_000) / 1e9:.1f} GB for 10k walkers)")
            print("  MC-noise-floor accuracy:")
            print("    restricted diffusion : YES")
            print("    surface relaxivity   : YES")
            print(f"    permeability         : {'YES' if perm_ok else 'NO -- mesh too coarse; use a finer mesh'}")
        return rep

    @classmethod
    def from_ply(cls, path, scale=1.0, recenter=False, **kwargs):
        """Construct a Mesh directly from a mesh file (see :func:`load_ply`)."""
        V, F = load_ply(path, scale=scale, recenter=recenter)
        m = cls(V, F, **kwargs)
        m.source = {"file": str(path), "scale": float(scale), "recenter": bool(recenter)}
        return m
