"""Numerical evidence for the ordinary susceptibility field integral."""

import inspect

import numpy as np


FIELD_ROUNDOFF_VERSION = 1

#: the reason a weighted column's term is stated absent when the walk's read is the near/far hybrid: its sums are
#: tabulated, so no absolute-term integral is accumulated for a column bound
WEIGHTED_COLUMN_ABSENT_NEAR_FAR = "in-process near_far hybrid read: no weighted-column roundoff bound is computed"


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
    no stored channels has zero error.
    """
    qv = np.asarray(qv)
    u = float(np.finfo(qv.dtype).eps) / 2
    nu = (n_reads + 11) * u
    if nu >= 0.5:
        raise ValueError("field_roundoff: too many reads for the accumulation precision")
    qv_exact = qv.astype(np.float64) / (1 - nu / (1 - nu))
    su = (n_reads + 4) * u
    bound = (su / (1 - su)) * np.sqrt(n_reads * qv_exact)
    bound *= 1 + 8 * np.finfo(np.float64).eps  # roundoff in evaluating the bound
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
                             served_by_ordinary=None, ordinary=None, include_extra_terms=True):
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
    channels). ``include_extra_terms=False`` leaves out the cast and the product (a test's plant).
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
    n64 = float(np.finfo(np.float64).eps) / 2
    total = bound.sum(axis=1) / (1 - n_win * n64)
    total *= 1 + 8 * float(np.finfo(np.float64).eps)
    return np.nextafter(total, np.inf, where=total > 0, out=total)
