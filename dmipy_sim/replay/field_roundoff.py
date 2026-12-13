"""Producer-side metadata for the field roundoff fidelity term."""

import math

import numpy as np

from ..engine.field_roundoff import FIELD_ROUNDOFF_VERSION


def validate_field_roundoff(meta):
    """Require field roundoff on field-bearing packs of the versioned walk contract."""
    block = (meta.get("walk_params") or {}).get("block") or {}
    channels = (meta.get("compression") or {}).get("channels") or {}
    version = block.get("field_roundoff_version")
    if version is None or version < FIELD_ROUNDOFF_VERSION or channels.get("susc_field_basis") is None:
        return
    fidelity = meta.get("fidelity") or {}
    for record in (fidelity, *fidelity.get("windows", ())):
        if (record.get("terms") or {}).get("field_roundoff") is None:
            raise ValueError("field_roundoff_missing: a versioned field walk requires fidelity.terms.field_roundoff")


def field_roundoff_term(bounds, labels):
    """Summarize field-unit seconds by C-order start voxel on the shard's walker census."""
    labels = np.asarray(labels)
    bounds = np.asarray(bounds, np.float64)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("field_roundoff: expected nonnegative integer voxel labels")
    if bounds.shape != (len(labels), 2) or not np.all(np.isfinite(bounds) & (bounds >= 0)):
        raise ValueError("field_roundoff: expected finite nonnegative isotropic and anisotropic walker bounds")
    voxels, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    sums, maxima = np.zeros((len(voxels), 2)), np.zeros((len(voxels), 2))
    np.add.at(sums, inverse, bounds)
    np.maximum.at(maxima, inverse, bounds)
    # Enclose the exact sum and mean of the individually bounded walker errors.
    means = sums / (1 - counts[:, None] * (np.finfo(np.float64).eps / 2)) / counts[:, None]
    np.nextafter(means, np.inf, where=means > 0, out=means)
    means = np.minimum(means, maxima)
    return dict(n_walkers=len(labels), per_voxel={
        str(int(voxel)): dict(n_walkers=int(count), iso_mean=float(mean[0]), aniso_mean=float(mean[1]),
                              iso_max=float(maximum[0]), aniso_max=float(maximum[1]))
        for voxel, count, mean, maximum in zip(voxels, counts, means, maxima)
    })


def walk_roundoff_term(bounds, labels):
    """Summarize the full-path bounds, adding separately measured windows in walker order."""
    n_windows = bounds.shape[1]
    if n_windows == 1:
        return field_roundoff_term(bounds[:, 0], labels)
    total = bounds.sum(axis=1) / (1 - n_windows * (np.finfo(np.float64).eps / 2))
    np.nextafter(total, np.inf, where=total > 0, out=total)
    return field_roundoff_term(total, labels)


def combine_roundoff(records, *, windows):
    """Sum window bounds or pool shard bounds by voxel with their walker counts."""
    if not records or any(record is None for record in records):
        return None
    grouped = {}
    for record in records:
        for voxel, row in record["per_voxel"].items():
            grouped.setdefault(voxel, []).append(row)
    result = {}
    for voxel, rows in grouped.items():
        counts = [row["n_walkers"] for row in rows]
        if windows and (len(rows) != len(records) or len(set(counts)) != 1):
            raise ValueError("field_roundoff: window voxel censuses disagree")
        count = counts[0] if windows else sum(counts)
        row = dict(n_walkers=count)
        for family in ("iso", "aniso"):
            mean_key, max_key = f"{family}_mean", f"{family}_max"
            if windows:
                row[mean_key] = _upper_sum(r[mean_key] for r in rows)
                row[max_key] = _upper_sum(r[max_key] for r in rows)
            else:
                mean = _upper_sum(_up(r[mean_key] * n) for r, n in zip(rows, counts)) / count
                row[max_key] = max(r[max_key] for r in rows)
                row[mean_key] = min(_up(mean), row[max_key])
        result[voxel] = row
    n_walkers = sum(row["n_walkers"] for row in result.values())
    return dict(n_walkers=n_walkers, per_voxel=result)


def _upper_sum(values):
    return _up(math.fsum(values))


def _up(value):
    return math.nextafter(value, math.inf) if value else value
