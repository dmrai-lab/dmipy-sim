"""Numerical evidence for the ordinary susceptibility field integral."""

import inspect

import numpy as np


FIELD_ROUNDOFF_VERSION = 1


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
