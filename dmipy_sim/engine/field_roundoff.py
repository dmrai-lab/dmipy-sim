"""Numerical evidence for the ordinary susceptibility field integral.

Version 1 bounded only the CPU float32 accumulation and treated the reads as exact inputs. Version 2
(:data:`FIELD_ROUNDOFF_VERSION`) records all three error sources of the walk's field coefficient
``a_{c,m} = sum_t M_{t,m} r_{t,c}`` -- the per-read evaluation (``read``), the forming of each term
``M_t . r_t`` (``projection``) and the sum over ``t`` (``accumulation``) -- as ``fidelity.terms.field_roundoff``
components, with ``per_voxel`` totals in version 1's shape.
"""

import hashlib
import inspect
import math
from functools import lru_cache

import numpy as np


FIELD_ROUNDOFF_VERSION = 2

#: the version an EXTERNAL backend's own roundoff evidence is recorded at: the backend's producer states its record
#: itself (the card's is version 2 as well, by its own job); only the in-process CPU walk records version 2 here
BACKEND_ROUNDOFF_VERSION = 1

#: the unit roundoff of float32, the walk's own (read and position) precision
U32 = 2.0 ** -24
#: the unit roundoff of float64
U64 = 2.0 ** -53

#: the reason a weighted column's term is stated absent when the walk's read is the near/far hybrid: its sums are
#: tabulated, so no absolute-term integral is accumulated for a column bound
WEIGHTED_COLUMN_ABSENT_NEAR_FAR = "in-process near_far hybrid read: no weighted-column roundoff bound is computed"


def _accumulation_bound_channels(qv, n_reads):
    """Version 1's accumulation bound per channel, float64 ``(..., n_channels)``: see :func:`accumulation_roundoff`."""
    qv = np.asarray(qv)
    u = float(np.finfo(qv.dtype).eps) / 2
    nu = (n_reads + 11) * u
    if nu >= 0.5:
        raise ValueError("field_roundoff: too many reads for the accumulation precision")
    qv_exact = qv.astype(np.float64) / (1 - nu / (1 - nu))
    su = (n_reads + 4) * u
    bound = (su / (1 - su)) * np.sqrt(n_reads * qv_exact)
    bound *= 1 + 8 * np.finfo(np.float64).eps  # roundoff in evaluating the bound
    return bound


def accumulation_roundoff(qv, n_reads, channels):
    """Bound rounding of the sum of trapezoid increments, in field units times seconds.

    The inputs are a walk's per-window accumulated squared increments Q and
    its interval count N. With unit roundoff u = eps(dtype)/2 and
    gamma(k) = ku/(1-ku), the standard floating-point product bound gives
    gamma(N+4) times the sum of absolute exact increments. Each increment
    has at most three operations on its time weight, one endpoint addition,
    one multiplication and N-1 summation additions.
    Cauchy–Schwarz bounds that absolute sum by sqrt(N * Q_exact). The
    nonnegative Q reduction has at most N additions per increment's path,
    plus the increment formation (twice for squaring) and the square itself.
    Hence Q_exact <= Q/(1-gamma(N+11)). These bounds assume normal
    arithmetic and treat the sampled endpoint fields as inputs. The
    resulting bound covers the time integral in the sampled field domain.

    Returns float64 bounds per walker and window, taking the largest channel
    bound in each of the isotropic and anisotropic families. A family with
    no stored channels has zero error. In version 2 this is the record's
    ``accumulation`` component, unchanged.
    """
    bound = _accumulation_bound_channels(qv, n_reads)
    iso = np.asarray([name.startswith("iso_") for name in channels])
    aniso = np.asarray([name.startswith("aniso_") for name in channels])
    return np.stack((bound[..., iso].max(axis=-1, initial=0), bound[..., aniso].max(axis=-1, initial=0)), axis=-1)


def backend_roundoff_kwargs(method, n_walkers, labels):
    """Request field-read evidence when the backend exposes the roundoff keyword."""
    if "roundoff_voxel" not in inspect.signature(method).parameters:
        return {}
    # An unpartitioned launch belongs to the whole-cell voxel.
    labels = np.zeros(n_walkers, np.int64) if labels is None else np.asarray(labels)
    if (labels.shape != (n_walkers,) or labels.dtype.kind not in "iu" or np.any(labels < 0)
            or np.any(labels > np.iinfo(np.int64).max)):
        raise ValueError("roundoff_voxel: expected one nonnegative int64 voxel label per walker")
    return {"roundoff_voxel": np.ascontiguousarray(labels, dtype=np.int64)}


def backend_roundoff(batch, labels):
    """Read the backend's ordinary full-path bound in input walker order.

    The backend supplies (walkers, 1 + weighted columns, 2), with the
    ordinary field at column zero and (isotropic, anisotropic) on the last
    axis. Its voxel aggregates describe the full launch. The walker rows
    allow the producer to reduce the actual shard census after selection.
    """
    evidence = getattr(batch, "roundoff", None)
    if evidence is None:
        return None
    walker = np.asarray(evidence.walker)
    active = np.asarray(evidence.active)
    voxels, counts = np.unique(labels, return_counts=True)
    if (walker.dtype != np.float64 or walker.ndim != 3 or walker.shape[0] != len(labels)
            or walker.shape[1] < 1 or walker.shape[2] != 2 or active.shape != walker.shape[:2]
            or active.dtype != np.bool_ or not active[:, 0].all()
            or not np.array_equal(evidence.voxel, voxels)
            or np.shape(evidence.voxel_count) != (len(voxels), walker.shape[1])
            or not np.array_equal(evidence.voxel_count[:, 0], counts)):
        raise ValueError("field_roundoff: backend evidence disagrees with the batch census")
    ordinary = walker[:, 0]
    if not np.all(np.isfinite(ordinary) & (ordinary >= 0)):
        raise ValueError("field_roundoff: backend bounds must be finite and nonnegative")
    return ordinary[:, None, :]


def backend_roundoff_columns(batch):
    """Read the backend's per-column full-path bounds, or None when the walk has no weighted column.

    Returns ``(bounds, active)``: float64 (walkers, columns, 2) in field units times seconds and the bool
    (walkers, columns) mask of walkers that read each column. The backend charges a column its own weight casts
    and products, so these rows are carried beside the ordinary bound rather than derived from it. Inactive rows
    are zero and are excluded from every reduction.
    """
    evidence = getattr(batch, "roundoff", None)
    if evidence is None or np.asarray(evidence.walker).shape[1] <= 1:
        return None
    walker, active = np.asarray(evidence.walker), np.asarray(evidence.active)
    bounds, mask = walker[:, 1:], active[:, 1:]
    if not np.all(np.isfinite(bounds) & (bounds >= 0)) or np.any(bounds[~mask] != 0):
        raise ValueError("field_roundoff: weighted-column bounds must be finite, nonnegative and zero where inactive")
    return np.ascontiguousarray(bounds), np.ascontiguousarray(mask)


def _gamma(k, u):
    return k * u / (1 - k * u)


def float32_cast_error(weights):
    """Largest relative error of casting the nonzero ``weights`` (float64) to float32, as ``|w32 - w| / |w|``."""
    w = np.asarray(weights, np.float64)
    nz = w != 0
    if not nz.any():
        return np.zeros(w.shape[1:])
    cast = w.astype(np.float32).astype(np.float64)
    rel = np.where(nz, np.abs(cast - w) / np.where(nz, np.abs(w), 1.0), 0.0)
    return rel.max(axis=0)


def weighted_column_roundoff(absolute, *, T, n_reads, n_sources, periodic, cast_error, acc_dtype,
                             served_by_ordinary=None, ordinary=None, include_extra_terms=True, read_error=None):
    """Bound the rounding of each weighted column of the in-process walk, in field units times seconds.

    A weighted column is read as ``sum_i w_i f_i`` over the field's sources (a compact component, ``-2 Re`` or
    ``2 Im``) and its trapezoid accumulated like the ordinary field. The ordinary bound's arithmetic applied to the
    column's own terms: the accumulation adds at most ``gamma(N+4) sum |increment|`` and ``sum |increment|`` is at
    most ``A``, the trapezoid of the read's absolute terms ``sum_i |w_i| |f_i|`` (the walk accumulates it beside the
    column; ``absolute`` is its mode 0, so ``A = absolute sqrt(T)``). The two extra terms a weighted column is charged
    are the float32 cast of its weights, ``r_c / (1 - r_c)`` of ``A`` with ``r_c`` the largest relative cast error
    of the column's weights (:func:`float32_cast_error`), and the one rounding of each weight times field product,
    ``u_32`` of ``A``; the float32 sum over the sources adds ``gamma_32(adds)`` of ``A`` (``adds`` the sources less
    one, plus the lattice tail's when the cell is periodic). Each is a bound on the read; the ordinary column's read
    is an input of its sampled domain, a weighted column's read is built from the weights and so is charged.

    ``absolute`` is float64 (walkers, windows, 2 * columns); the result is float64 (walkers, columns, 2) summed over
    the windows. A column served from the ordinary field's projection (``served_by_ordinary``, bool (columns,) or
    (walkers, columns)) adds twice the ordinary isotropic bound of the window (both compact components are isotropic
    channels). ``read_error`` adds coordinate and wall-band bounds per window to other columns.
    ``include_extra_terms=False`` leaves out the cast and the product (a test's plant).
    """
    absolute = np.asarray(absolute, np.float64)
    n_walkers, n_win, width = absolute.shape
    n_columns = width // 2
    u = float(np.finfo(acc_dtype).eps) / 2
    u32 = 2.0 ** -24
    if (n_reads + 8) * u >= 0.5 or (n_sources + 4) * u32 >= 0.5:
        raise ValueError("field_roundoff: too many reads or sources for the weighted column bound")
    scale0 = float(np.sqrt(T))
    # A's own rounding: a sum of nonnegative terms in the accumulation dtype and a read in float32
    exact_up = 1 / ((1 - _gamma(n_reads + 8, u)) * (1 - _gamma(n_sources + 4, u32)))
    A = absolute.reshape(n_walkers, n_win, n_columns, 2) * scale0 * exact_up
    adds = n_sources if periodic else max(n_sources - 1, 0)
    cast = np.broadcast_to(np.asarray(cast_error, np.float64), (n_columns,))
    read = np.full(n_columns, _gamma(adds, u32))
    if include_extra_terms:
        read = read + u32 + cast / (1 - cast)
    su = (n_reads + 4) * u
    bound = A * (su / (1 - su) + read)[None, None, :, None]
    if served_by_ordinary is not None:
        flag = np.broadcast_to(np.asarray(served_by_ordinary, bool), (n_walkers, n_columns))
        iso = 2 * np.asarray(ordinary, np.float64)[..., 0]                      # (walkers, windows)
        bound = bound + flag[:, None, :, None] * iso[:, :, None, None]
    if read_error is not None:
        extra = read_error if served_by_ordinary is None else np.where(flag[:, None, :], 0.0, read_error)
        bound += np.asarray(extra)[..., None]
    n64 = float(np.finfo(np.float64).eps) / 2
    total = bound.sum(axis=1) / (1 - n_win * n64)
    total *= 1 + 8 * float(np.finfo(np.float64).eps)
    return np.nextafter(total, np.inf, where=total > 0, out=total)


# --------------------------------------------------------------------- version 2

#: the stated upper bound on the float32 operations one source of the closed-form read contributes to one channel
#: (the per-cylinder basis of :func:`dmipy_analytic.jax.fields.hollow_cylinder_basis` -- norm, unit vectors, cross,
#: the three outer products, the region selects and the channel assembly -- plus the lattice regular part), used by
#: the read component's float32 evaluation model
READ_MODEL_OPS_PER_SOURCE = 192
#: the stated upper bound on the float32 operations of the read's fixed part (the wrap, the reductions and the
#: channel assembly) beyond the per-source ones
READ_MODEL_OPS_FIXED = 64
#: the grid allowance in the blended strand read, which uses a separate interpolation path
READ_MODEL_OPS_GRID = 320
#: the lattice rings summed in the bound of the Weierstrass regular part's supremum over the cell
W_SUP_RINGS = 1024


def _lattice_W_sup(L, rings=W_SUP_RINGS):
    """An upper bound of ``|W(z)|`` over the cell ``|Re z|, |Im z| <= L/2``, ``W`` the regular part of the square
    lattice's Weierstrass function (:func:`~dmipy_sim.fields.hollow_cylinder.lattice_regular_part`).

    ``W(z) = sum'_{w != 0} [1/(z - w)^2 - 1/w^2]``, so with ``|z| <= L/sqrt(2)`` (the cell's half-diagonal) and
    ``|z - w| >= |w| - |z|``::

        |W(z)| <= sum'_{w != 0} |z| (2|w| + |z|) / (|w|^2 (|w| - |z|)^2)

    summed over the lattice points ``w = L (m + i n)`` within ``rings``, with the geometric tail beyond them bounded
    by ``12 |z| sum_{|w| > rings L} 1/|w|^3 <= 24 pi |z| / (L^3 rings)`` (there ``|w| - |z| >= |w|/2`` and
    ``2|w| + |z| <= 3|w|``)."""
    L = float(L)
    z = L / math.sqrt(2.0)
    m = np.arange(-rings, rings + 1, dtype=np.float64)
    mm, nn = np.meshgrid(m, m, indexing="ij")
    r = np.hypot(mm, nn)
    keep = r > 0
    w = L * r[keep]
    total = float(np.sum(z * (2.0 * w + z) / (w * w * (w - z) ** 2)))
    tail = 24.0 * math.pi * z / (L ** 3 * rings)
    return total + tail


def field_supremum(field, channel_names):
    """``F``: the supremum of ``|r_c|`` over the substrate for every channel, derived on the host, as float64.

    A :class:`~dmipy_sim.fields.hollow_cylinder.HollowCylinderField` reads the closed form, whose per-cylinder
    channels are bounded by the absolute coefficients of its regions (each entry of the projector ``P = I - u u^T``,
    of ``S = e1 e1^T - e2 e2^T`` and of ``u u^T`` is at most 1 in modulus): ``iso_local <= 1/3``, each stored
    ``iso_P`` channel ``<= 0.5 + a^2 / (2 a^2) = 1``, each ``aniso_G`` channel
    ``<= 0.5 ln(b/a) + 5/18 + 1/9 + 1/6``; in a periodic cell the lattice tail adds
    ``sum_k (b_k^2 - a_k^2) / 2`` times the bound of :func:`_lattice_W_sup` on ``iso_P_{xx,yy,xy}`` and
    ``sum_k (b_k^2 - a_k^2) / 12`` times it on ``aniso_G_{xx,yy,xy}``. A raster
    (:class:`~dmipy_sim.fields.susceptibility_field.FieldGrid`) is read by trilinear interpolation, whose modulus
    over a voxel attains its maximum at a node, so its supremum is the largest node value of each channel grid. A
    strand basis (:class:`~dmipy_sim.fields.strand_field.StrandFieldBasis`) reads each gathered segment's closed
    form (:func:`dmipy_analytic.jax.fields.segment_basis`), whose modulus decreases with the distance from the
    axis and is continued at the outer wall within the sheath, so one segment's channels are bounded by the
    infinite-line values at its outer wall, ``(b^2 - a^2) / (2 b^2)`` on ``iso_P`` and ``(b^2 - a^2) / (12 b^2)``
    on ``aniso_G`` (no local term); summed over every segment, and with a far grid the switch blends the near sum
    and the grid's trilinear read convexly, so the channel's supremum is the larger of the two. Any other field
    is refused by name."""
    names = list(channel_names)
    n_ch = len(names)
    from ..fields.hollow_cylinder import HollowCylinderField
    if isinstance(field, HollowCylinderField):
        a = np.asarray(field.inner_radii, np.float64)
        b = np.asarray(field.outer_radii, np.float64)
        n = len(a)
        F = np.zeros(n_ch)
        for i, name in enumerate(names):
            if name == "iso_local":
                per = 1.0 / 3.0
            elif name.startswith("iso_P_"):
                per = 1.0
            else:
                per = 0.5 * float(np.log((b / a).max())) + 5.0 / 18.0 + 1.0 / 9.0 + 1.0 / 6.0
            F[i] = n * per
            if field.L is not None and name in ("iso_P_xx", "iso_P_yy", "iso_P_xy"):
                F[i] += float(np.sum(b * b - a * a)) / 2.0 * _lattice_W_sup(field.L)
            elif field.L is not None and name in ("aniso_G_xx", "aniso_G_yy", "aniso_G_xy"):
                F[i] += float(np.sum(b * b - a * a)) / 12.0 * _lattice_W_sup(field.L)
        return F
    from ..fields.strand_field import StrandFieldBasis
    if isinstance(field, StrandFieldBasis):
        sid = np.asarray(field._sid, np.int64)
        a = np.asarray(field.inner_radii, np.float64)[sid]
        b = np.asarray(field.outer_radii, np.float64)[sid]
        F = np.zeros(n_ch)
        for i, name in enumerate(names):
            if name == "iso_local":
                continue                                    # the segment basis carries no local term
            per_seg = (b * b - a * a) / (2.0 * b * b) if name.startswith("iso_P_") else (b * b - a * a) / (12.0 * b * b)
            F[i] = float(per_seg.sum())
        if getattr(field, "far", None) is not None:
            values = np.asarray(field.far.values, np.float64)
            if values.shape[-1] == 13:                       # a grid stored with iso_P_zz: dropped on reading
                values = np.delete(values, 3, axis=-1)
            if values.shape[-1] != n_ch:
                raise ValueError(f"field_roundoff: the far grid's {values.shape[-1]} channels do not match the "
                                 f"{n_ch} channel names")
            F = np.maximum(F, np.abs(values).reshape(-1, n_ch).max(axis=0))
        return F
    grids = getattr(field, "grids", None)
    if callable(grids) and hasattr(field, "origin"):
        g = np.asarray(grids(np.float64))
        if g.shape[0] != n_ch:
            raise ValueError(f"field_roundoff: the raster's {g.shape[0]} channel grids do not match the "
                             f"{n_ch} channel names")
        return np.abs(g).reshape(n_ch, -1).max(axis=1)
    raise ValueError(f"field_roundoff: no supremum derivation for a field of type {type(field).__name__}; the "
                     "version 2 record needs the closed form, a strand basis or a raster")


@lru_cache(maxsize=8)
def _raster_read_counts(periodic):
    """Count scalar rounding operations in the float32 grid reader for one channel."""
    import jax
    import jax.numpy as jnp
    from ..fields.susceptibility_field import grid_channels_at

    grid = jax.ShapeDtypeStruct((1, 2, 2, 2), jnp.float32)
    xyz = jax.ShapeDtypeStruct((3,), jnp.float32)
    with jax.disable_jit():
        graph = jax.make_jaxpr(lambda g, o, h, p: grid_channels_at(g, o, h, periodic, p))(grid, xyz, xyz, xyz)
    k = c = 0
    rounded = {"add", "sub", "mul", "div", "rem"}
    exact = {"broadcast_in_dim", "dynamic_slice", "floor", "gather", "select_n", "slice", "squeeze"}
    for eq in graph.jaxpr.eqns:
        for out in eq.outvars:
            if out.aval.dtype != jnp.float32 or eq.primitive.name in exact:
                continue
            if eq.primitive.name not in rounded:
                raise ValueError(f"field_roundoff: unclassified raster operation {eq.primitive.name}")
            lanes = math.prod(out.aval.shape)
            if "grid_coordinates" in str(eq.source_info.name_stack):
                c += lanes
            else:
                k += lanes
    return k, c


def _raster_read_roundoff(field, F):
    """Per-channel trilinear read error over one raster box, including its periodic seams."""
    periodic = tuple(bool(p) for p in field.periodic)
    k, c = _raster_read_counts(periodic)
    grids = field.grids()
    # The outer faces of an n-node raster have indices -0.5 and n-0.5.
    idx_max = np.asarray(grids.shape[1:], np.float64) - 0.5
    # The cast of a translated origin can be large in index units even
    # when the grid itself is small. A spacing cast scales with the index.
    origin = np.asarray(field.origin, np.float64).reshape(3)
    pitch = np.asarray(field.basis["voxel_size"], np.float64)
    origin_cast = np.abs(origin.astype(np.float32).astype(np.float64) - origin)
    coordinate = _gamma(c, U32) * (idx_max + 1)
    coordinate += (1 + _gamma(c, U32)) * origin_cast / pitch
    rho = _gamma(k, U32) * F
    for axis, wrapped in enumerate(periodic):
        # A trilinear slice is piecewise linear in this index, with slope
        # a convex combination of adjacent differences. This holds across
        # an integer index and, on periodic axes, across the seam.
        for ch, nodes in enumerate(grids):
            adjacent = np.diff(nodes, axis=axis)
            np.abs(adjacent, out=adjacent)
            slope = adjacent.max(initial=0.0)
            if wrapped:
                seam = nodes.take(-1, axis=axis) - nodes.take(0, axis=axis)
                slope = max(slope, np.abs(seam).max())
            rho[ch] += coordinate[axis] * slope
    return rho


def closed_form_coordinate_roundoff(field, names):
    """Smooth-phase coordinate error of the hollow-cylinder read, in basis units.

    Bound the displacement in the cell before propagating it through the radius
    and direction, as in the device read model. Phase changes at the two walls
    require a separate bound. The periodic term includes the change in all
    other image poles.
    """
    from ..fields.hollow_cylinder import periodic_coordinate_offset

    a, b = field.inner_radii, field.outer_radii
    centers = field.centers
    center_cast = np.linalg.norm(centers.astype(np.float32).astype(np.float64) - centers, axis=-1)
    if field.L is None:
        t = U32 + (1 + U32) * center_cast / a
        offset = None
    else:
        L = field.L
        offset = periodic_coordinate_offset(centers, L)
        t = offset / a
    if np.any(t >= 0.5):
        raise ValueError("field_roundoff: coordinate uncertainty is too large for the inner radii")
    # For |delta d| / |d| <= t, |1/r_hat^2 - 1/r^2| relative
    # to 1/r^2 is at most (1-t)^-2 - 1. S contains sin/cos(2 theta).
    inverse_square = np.expm1(-2 * np.log1p(-t))
    direction = 2 * t / (1 - t)
    iso = (inverse_square + (1 + inverse_square) * direction) / 2
    aniso = (inverse_square + (2 + inverse_square) * direction) / 12 - np.log1p(-t) / 2
    if offset is not None:
        # The other poles on square ring s are at least (s - 1/2)L
        # away in the nearest-image cell. There are 8s poles. Bound
        # the decreasing ring sum beyond s=1 by its integral from 1.
        q = 0.5
        pole_gradient = 16 / L**3 * (1 / (1 - q)**3 + 1 / (1 - q) + q / (2 * (1 - q)**2))
        tail = (b - a) * (b + a) * pole_gradient * offset
        iso += tail / 2
        aniso += tail / 12
    iso_xy = ("iso_P_xx", "iso_P_yy", "iso_P_xy")
    aniso_xy = ("aniso_G_xx", "aniso_G_yy", "aniso_G_xy")
    return np.array([iso.sum() if name in iso_xy else aniso.sum() if name in aniso_xy else 0. for name in names])


def read_roundoff_rho(field, F, channel_names):
    """Return the CPU float32 per-channel read allowance and the read source digest.

    ``F`` is the channel magnitude envelope in basis units. A raster combines
    traced interpolation roundoff with the coordinate error propagated through
    adjacent node differences. Each hollow-cylinder read adds a smooth
    coordinate allowance to its per-source evaluation model. Near/far also
    allows for a change of series at a grid edge.
    """
    names = list(channel_names)
    from ..fields.hollow_cylinder import HollowCylinderField
    from ..fields.strand_field import StrandFieldBasis
    from ..fields.susceptibility_field import FieldGrid

    F = np.asarray(F, np.float64)
    if isinstance(field, FieldGrid):
        rho = _raster_read_roundoff(field, F)
    else:
        if isinstance(field, HollowCylinderField):
            n_op = READ_MODEL_OPS_PER_SOURCE * len(field.centers) + READ_MODEL_OPS_FIXED
        elif isinstance(field, StrandFieldBasis):
            n_op = READ_MODEL_OPS_PER_SOURCE * int(field.n_segments) + READ_MODEL_OPS_GRID
        else:
            raise ValueError(f"field_roundoff: no read model for a field of type {type(field).__name__}")
        if n_op * U32 >= 0.5:
            raise ValueError("field_roundoff: the read model's operation count is too large for float32")
        rho = _gamma(n_op, U32) * F
        if isinstance(field, HollowCylinderField):
            rho += closed_form_coordinate_roundoff(field, names)
            if field.read == "near_far":
                # The two precisions can select different cells at an edge.
                # Compare each local series to the common lattice value.
                edge = 2 * field.near_far()["bound"].max()
                for i, name in enumerate(names):
                    if name in ("iso_P_xx", "iso_P_yy", "iso_P_xy"):
                        rho[i] += edge / 2
                    elif name in ("aniso_G_xx", "aniso_G_yy", "aniso_G_xy"):
                        rho[i] += edge / 12
    module = inspect.getsourcefile(type(field))
    with open(module, "rb") as fh:
        source = f"{type(field).__module__}@{hashlib.sha256(fh.read()).hexdigest()}"
    return rho, source


def projection_constants(acc_dtype, m):
    """``(delta_M, u_p, c_P)``: the projection component's constants for a walk whose block table and projection
    products are evaluated in ``acc_dtype`` (the accumulation dtype, float32 in production).

    The window's projection matrix M is the block table (:func:`~dmipy_sim.replay.compression.block_table`) evaluated
    ON THE DEVICE in the accumulation dtype, not in float64 rounded once: its phase is reduced exactly in integers
    (``r = k (2 b + 1) mod 4 N``) and ``cos``/``sin`` are the accurate float32 functions of the device's math library
    (at most one unit roundoff each), so each table entry ``(omega h)^j cos^(j)(omega t_b) / j!`` carries at most
    ``m + 8`` roundings (the two constants, the phase and ``omega h`` multiplications, ``j`` powers, the derivative,
    the division, and the two transcendentals): ``delta_M = gamma_{m+8}(u)``. The projection product
    ``tab[q, :, j] * mom[q, j]`` (:func:`~dmipy_sim.engine.accumulate.ring_projection`) is one rounding in the same
    dtype: ``u_p = u``. ``c_P = delta_M + u_p + delta_M u_p``."""
    u = float(np.finfo(np.dtype(acc_dtype)).eps) / 2
    m = int(m)
    if (m + 8) * u >= 0.5:
        raise ValueError("field_roundoff: the block order is too large for the projection precision")
    delta_M = _gamma(m + 8, u)
    u_p = u
    c_P = delta_M + u_p + delta_M * u_p
    return delta_M, u_p, c_P


def window_l1_M(T_win, n_blocks, K_c3, m, sub_steps, n_read):
    """``l1_M``: per mode ``k = 0..K_c3-1`` the window's ``||M_k||_1 = sum_t |M_{t,k}|``, float64, computed on the host
    from the same mode basis the backend uses.

    Read ``t`` enters the window's projection through the trapezoid of its interval: interval ``i`` (of half-length
    ``half_i`` at block-midpoint ``tau_i`` of block ``b_i``) contributes ``g_k(tau_i, b_i) half_i r`` to mode ``k``
    with ``g_k = sum_j table[b, k, j] tau^j`` the block table in float64, so the per-read weight is
    ``M_{t,k} = half_t g_k(tau_t, b_t) + half_{t-1} g_k(tau_{t-1}, b_{t-1})`` (the two intervals adjacent to read
    ``t``) and ``||M_k||_1`` sums its absolute value over the window's ``N + 1`` reads. The table is the one definition
    the JAX kernels evaluate in the walk (:func:`~dmipy_sim.replay.compression.block_table`, host branch)."""
    l1 = np.abs(window_read_weights(T_win, n_blocks, K_c3, m, sub_steps, n_read)).sum(axis=0)
    return np.nextafter(l1, np.inf, where=l1 > 0, out=l1)


def window_read_weights(T_win, n_blocks, K_c3, m, sub_steps, n_read):
    """The float64 trapezoid weights in seconds, indexed by read endpoint and cosine mode."""
    from ..replay.compression import block_table
    from .accumulate import read_intervals
    T_win, n_blocks, K_c3, m = float(T_win), int(n_blocks), int(K_c3), int(m)
    sub_steps, n_read = int(sub_steps), int(n_read)
    tab = np.asarray(block_table(1.0, n_blocks, K_c3 - 1, m), np.float64)       # (n_blocks, K_c3, m+1)
    dt_step = T_win / n_blocks / sub_steps
    intervals = read_intervals(sub_steps, n_read)
    half, tau, blk = [], [], []
    for b in range(n_blocks):
        start = 0
        for length in intervals:
            half.append(0.5 * length * dt_step)
            tau.append((start + 0.5 * length) / sub_steps - 0.5)
            blk.append(b)
            start += length
    half = np.asarray(half); tau = np.asarray(tau); blk = np.asarray(blk)
    n_int = len(half)
    # g[i, k] = sum_j tab[blk[i], k, j] tau[i]^j
    taupow = tau[:, None] ** np.arange(m + 1)[None, :]                              # (n_int, m+1)
    g = np.einsum("ikj,ij->ik", tab[blk], taupow)                                   # (n_int, K_c3)
    w = half[:, None] * g                                                          # (n_int, K_c3)
    M = np.zeros((n_int + 1, K_c3))
    M[:-1] += w                                                                    # read i as its interval's left end
    M[1:] += w                                                                     # read i as the previous interval's right end
    return M


def field_roundoff_model(field, *, T_win, n_blocks, K_c3, m, sub_steps, n_read, read_count, n_windows,
                         acc_dtype, fixed_step, backend="jax", counted_wall_band=False):
    """The version 2 record's pack-level part: ``version``, ``backend``, the three ``components`` and ``l1_M``.

    ``read``: :func:`read_roundoff_rho` (a supremum, with an endpoint tally for positional wall reads).
    ``projection``: the
    ``sup`` form (the CPU walk does not accumulate ``sum_t |M_t| |r_t|`` per walker and mode, so no per-walker storage
    exists): :func:`projection_constants` and :func:`field_supremum`. ``accumulation``: version 1's
    :func:`accumulation_roundoff`, recorded as ``form: cpu_gamma_sqrtNQ`` with the accumulator's unit
    roundoff and ``read_count + 1`` endpoints for ``read_count`` trapezoid intervals. ``l1_M``: :func:`window_l1_M`
    per window (every window of a walk shares the read
    cadence, so each window's list is the same). For the fixed-step ring scan, stage counts are per output lane
    and report the longest chain for a partial or full ring. ``c_j`` counts the roundings that form a block-moment
    term of order j, starting with the computed midpoint tau and including the rounding of the half interval."""
    names = list(field.channel_names)
    F = field_supremum(field, names)
    rho, source = read_roundoff_rho(field, F, names)
    delta_M, u_p, c_P = projection_constants(acc_dtype, m)
    l1 = window_l1_M(T_win, n_blocks, K_c3, m, sub_steps, n_read)
    u_a = float(np.finfo(np.dtype(acc_dtype)).eps) / 2
    acc_name = np.dtype(acc_dtype).name
    # the CPU walk's own stage list, from the code: the block moments' sequential chain per read interval
    # (accumulate.moment_scan), the ring projection's chain over the ring's blocks and moment orders
    # (accumulate.ring_projection), and the window accumulator's additions of the ring results (accumulate.ring_scan);
    # the accumulation component is version 1's proved gamma(N+4) sqrt(N Q) bound over the composed chain
    from .accumulate import RING
    n_bw = int(n_blocks)
    ring_blocks = min(n_bw, RING) if fixed_step else RING
    stages = [
        dict(name="block_moments", n=int(read_count) // n_bw, precision=acc_name,
             absolute_sum="sum over the block's read intervals of |tau|^j |inc| per moment order j, from Q (form)"),
        dict(name="ring_projection", n=ring_blocks * (int(m) + 1), precision=acc_name,
             absolute_sum="sum over the ring's blocks and moment orders of |table[b, k, j]| |mom[q, j]|"),
        dict(name="window_accumulator", n=-(-n_bw // int(RING)), precision=acc_name,
             absolute_sum="sum over the window's rings of the ring projections"),
    ]
    if fixed_step:
        # Half interval cast, endpoint add, trapezoid multiply, then j multiplications for tau**j * inc.
        stages[0]["c_j"] = [3 + j for j in range(int(m) + 1)]
    return dict(
        version=FIELD_ROUNDOFF_VERSION,
        backend=str(backend),
        components=dict(
            read=dict(rho={name: float(rho[i]) for i, name in enumerate(names)}, source=source,
                      basis=("sup_over_substrate_plus_counted_wall_band" if counted_wall_band else "sup_over_substrate")),
            projection=dict(c_P=float(c_P), delta_M=float(delta_M), u_p=float(u_p), form="sup",
                            F={name: float(F[i]) for i, name in enumerate(names)}),
            accumulation=dict(u_a=float(u_a), n_terms=int(read_count) + 1, form="cpu_gamma_sqrtNQ", stages=stages),
        ),
        l1_M={str(w): [float(x) for x in l1] for w in range(int(n_windows))},
    )


def field_roundoff_v2(qv, n_reads, channels, model, *, counted_wall_band,
                      wall_band_counts=None, max_read_weight=None):
    """The walk's per-walker version 2 total bound, float64 ``(walkers, windows, 2)`` in version 1's shape.

    Per window and channel ``c`` and mode ``k``, ``E = E_read + E_proj + E_acc`` with ``E_read = rho_c ||M_k||_1``,
    ``E_proj = c_P (F_c + rho_c) ||M_k||_1`` (the ``sup`` form) and ``E_acc`` version 1's per-channel accumulation
    bound; the channel's total takes the largest mode and each family the largest of its channels, as version 1
    reduced. When ``counted_wall_band`` is true, the bound requires counts of endpoints
    in the wall band and the largest absolute endpoint weight in seconds. Each counted
    endpoint contributes a jump bound of ``2 F`` times that weight.
    The final value is evaluated in float64 and multiplied by ``1 + 8 eps_64``."""
    names = list(channels)
    comp = model["components"]
    rho = np.asarray([comp["read"]["rho"][name] for name in names], np.float64)
    F = np.asarray([comp["projection"]["F"][name] for name in names], np.float64)
    c_P = float(comp["projection"]["c_P"])
    acc = _accumulation_bound_channels(qv, n_reads)
    windowless = acc.ndim == 2                                       # (walkers, n_ch): one window, no window axis
    if windowless:
        acc = acc[:, None, :]
    n_win = acc.shape[1]
    l1 = np.stack([np.asarray(model["l1_M"][str(w)], np.float64) for w in range(n_win)], axis=0)  # (windows, K_c3)
    read_proj = (rho + c_P * (F + rho))[None, None, :] * l1[:, :, None]               # (windows, modes, n_ch)
    total = acc + read_proj.max(axis=1)
    if counted_wall_band:
        if wall_band_counts is None or max_read_weight is None:
            raise ValueError("field_roundoff_wall_band_missing: expected integer band counts and endpoint weight")
        counts = np.asarray(wall_band_counts)
        if counts.shape != acc.shape[:2] or counts.dtype.kind not in "iu" or np.any((counts < 0) | (counts > n_reads + 1)):
            raise ValueError("field_roundoff_wall_band_count: expected a count of endpoints per walker and window")
        total += counts[..., None] * (2 * F * max_read_weight)
    total *= 1 + 8 * np.finfo(np.float64).eps
    iso = np.asarray([name.startswith("iso_") for name in names])
    aniso = np.asarray([name.startswith("aniso_") for name in names])
    out = np.stack((total[..., iso].max(axis=-1, initial=0), total[..., aniso].max(axis=-1, initial=0)), axis=-1)
    return out[:, 0] if windowless else out
