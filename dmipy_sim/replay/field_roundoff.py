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
        term = (record.get("terms") or {}).get("field_roundoff")
        if term is None:
            raise ValueError("field_roundoff_missing: a versioned field walk requires fidelity.terms.field_roundoff")
        for voxel, row in term.get("per_voxel", {}).items():
            for column, record_ in (row.get("columns") or {}).items():
                if "absent" in record_:
                    if not isinstance(record_["absent"], str) or not record_["absent"]:
                        raise ValueError(f"field_roundoff_column_missing: voxel {voxel} column {column} is absent "
                                         "without a reason")
                elif not all(k in record_ for k in ("n_walkers", "weight_sum", "iso_mean", "iso_max", "aniso_mean", "aniso_max")):
                    raise ValueError(f"field_roundoff_column_missing: voxel {voxel} column {column} is neither a bound "
                                     "nor an absent record")


def weighted_column_term(term, voxel, column):
    """The roundoff row of weighted ``column`` in start ``voxel`` of a pack's ``field_roundoff`` term.

    A reader that certifies a weighted read calls this where the column's term is needed: a column the term does
    not hold, or states absent (with its reason), is refused by name, never read as zero.
    """
    row = ((term or {}).get("per_voxel") or {}).get(str(int(voxel)))
    record = None if row is None else (row.get("columns") or {}).get(str(int(column)))
    if record is None:
        raise ValueError(f"field_roundoff_column_missing: no roundoff term for weighted column {column} in voxel {voxel}")
    if "absent" in record:
        raise ValueError(f"field_roundoff_column_missing: the roundoff term of weighted column {column} in voxel {voxel} "
                         f"is absent: {record['absent']}")
    return record


_U64 = np.finfo(np.float64).eps / 2
FAMILIES = ("iso", "aniso")


def spin_weights_f32(weights):
    """The weights as the pack stores and the replay reads them (float32), in float64; None stays None."""
    return None if weights is None else np.asarray(np.asarray(weights, np.float32), np.float64)


def _weight_vector(weights, n):
    """The walkers' spin weights as float64, or ones: the weights the replay's signal is the mean under."""
    if weights is None:
        return np.ones(n)
    weights = np.asarray(weights, np.float64)
    if weights.shape != (n,) or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("field_roundoff: expected one finite nonnegative spin weight per walker")
    return weights


def _voxel_rows(bounds, labels, weights):
    """Per start voxel: walker count, weight sum, and the weighted mean and maximum of the walker bounds.

    The replay's signal in a voxel is the modulus of the ensemble mean under the walkers' spin weights, so the
    bound on its error is the mean of the walkers' phase bounds under the SAME weights (triangle inequality and
    ``|exp(i x) - 1| <= |x|``), not the unweighted mean. The weighted mean is enclosed from above: the numerator's
    sum of ``n`` products is at most its computed value over ``1 - (n + 1) u`` and the denominator's at least its
    computed value over ``1 + (n + 1) u``. The maximum is exact and bounds any weights.
    """
    voxels, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    wsum = np.zeros(len(voxels))
    np.add.at(wsum, inverse, weights)
    if np.any(wsum <= 0):
        raise ValueError("field_roundoff: a voxel's walkers carry no spin weight")
    sums, maxima = np.zeros((len(voxels), 2)), np.zeros((len(voxels), 2))
    np.add.at(sums, inverse, bounds * weights[:, None])
    np.maximum.at(maxima, inverse, bounds)
    k = (counts[:, None] + 1) * _U64
    means = (sums / (1 - k)) * (1 + k) / wsum[:, None]
    np.nextafter(means, np.inf, where=means > 0, out=means)
    means = np.minimum(means, maxima)
    return {
        str(int(voxel)): dict(n_walkers=int(count), weight_sum=float(w),
                              **{f"{family}_{kind}": float(value[i])
                                 for i, family in enumerate(FAMILIES)
                                 for kind, value in (("mean", mean), ("max", maximum))})
        for voxel, count, w, mean, maximum in zip(voxels, counts, wsum, means, maxima)
    }


def field_roundoff_term(bounds, labels, weights=None, *, columns=None, active=None, absent=None):
    """Summarize field-unit seconds by C-order start voxel on the shard's walker census.

    ``weights`` are the walkers' spin weights, the ones the replay's signal is the mean under (None: all one,
    and the weighted and unweighted means coincide); the record states which. ``columns`` (walkers, columns, 2)
    with the bool ``active`` (walkers, columns) are the backend's own bounds of each weighted column, summarized
    per voxel over the walkers that read the column under the same weights, as ``per_voxel[v]["columns"][c]``.
    A walk with weighted columns and no bound for them (``columns`` None, ``absent`` the reason) records each
    column its walkers of a voxel read as ``{"absent": reason}``: a term that cannot be computed is stated absent,
    never left out.
    """
    labels = np.asarray(labels)
    bounds = np.asarray(bounds, np.float64)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("field_roundoff: expected nonnegative integer voxel labels")
    if bounds.shape != (len(labels), 2) or not np.all(np.isfinite(bounds) & (bounds >= 0)):
        raise ValueError("field_roundoff: expected finite nonnegative isotropic and anisotropic walker bounds")
    w = _weight_vector(weights, len(labels))
    per_voxel = _voxel_rows(bounds, labels, w)
    if columns is None and absent is not None:
        if active is None:
            raise ValueError("field_roundoff: an absent column bound needs the mask of the walkers that read each column")
        active = np.asarray(active, bool)
        if active.ndim != 2 or active.shape[0] != len(labels):
            raise ValueError("field_roundoff: expected the (walkers, columns) mask of the walkers that read each column")
        for c in range(active.shape[1]):
            for voxel in np.unique(labels[active[:, c]]):
                per_voxel[str(int(voxel))].setdefault("columns", {})[str(c)] = dict(absent=str(absent))
    if columns is not None:
        columns, active = np.asarray(columns, np.float64), np.asarray(active, bool)
        if (columns.ndim != 3 or columns.shape[0] != len(labels) or columns.shape[2] != 2
                or active.shape != columns.shape[:2] or not np.all(np.isfinite(columns) & (columns >= 0))):
            raise ValueError("field_roundoff: expected finite nonnegative (walkers, columns, 2) column bounds and a mask")
        for c in range(columns.shape[1]):
            rows = np.flatnonzero(active[:, c])
            if len(rows):
                for voxel, row in _voxel_rows(columns[rows, c], labels[rows], w[rows]).items():
                    per_voxel[voxel].setdefault("columns", {})[str(c)] = row
    return dict(n_walkers=len(labels), weights="uniform" if weights is None else "spin_weights", per_voxel=per_voxel)


def walk_roundoff_term(bounds, labels, weights=None, *, columns=None, active=None, absent=None):
    """Summarize the full-path bounds, adding separately measured windows in walker order."""
    n_windows = bounds.shape[1]
    if n_windows == 1:
        return field_roundoff_term(bounds[:, 0], labels, weights, columns=columns, active=active, absent=absent)
    total = bounds.sum(axis=1) / (1 - n_windows * _U64)
    np.nextafter(total, np.inf, where=total > 0, out=total)
    return field_roundoff_term(total, labels, weights, columns=columns, active=active, absent=absent)


def _pool_columns(held, renormalised):
    """Pool one voxel's column records of several shards. A column absent in any shard that holds it is absent in
    the pool, with the sorted distinct reasons joined by '; ' (independent of shard order, so two merges of the same
    shards write the same bytes; an already pooled reason is split first); a column some shards do not hold is
    pooled over those that do."""
    result = {}
    for name in sorted(set().union(*held)):
        rows = [c[name] for c in held if name in c]
        absent = [r["absent"] for r in rows if "absent" in r]
        if absent:
            reasons = sorted({part for reason in absent for part in str(reason).split("; ") if part})
            result[name] = dict(absent="; ".join(reasons))
        else:
            result[name] = _pool_rows(rows, renormalised)
    return result


def _pool_rows(rows, renormalised):
    """Pool one voxel's rows of several shards: the means weighted by their weight sums, the maxima by maximum."""
    row = dict(n_walkers=sum(r["n_walkers"] for r in rows), weight_sum=_upper_sum(r["weight_sum"] for r in rows))
    wsum_low = math.fsum(r["weight_sum"] for r in rows) * (1 - len(rows) * _U64)
    for family in FAMILIES:
        mean_key, max_key = f"{family}_mean", f"{family}_max"
        row[max_key] = max(r[max_key] for r in rows)
        if renormalised:
            # The merge reweights the walkers to the union's census: a mean under weights that are not
            # recoverable from the shards is bounded by the maximum, which bounds any convex weighting.
            row[mean_key] = row[max_key]
        else:
            mean = _upper_sum(_up(r[mean_key] * r["weight_sum"]) for r in rows) / wsum_low
            row[mean_key] = min(_up(mean), row[max_key])
    return row


def combine_roundoff(records, *, windows, renormalised=False):
    """Sum window bounds or pool shard bounds by voxel, weighted by their spin-weight sums.

    ``renormalised`` states that the merge replaced the shards' weights by the union's: the pooled mean is then
    the maximum (``weights = "union_renormalised"``), a bound under any weights.
    """
    if not records or any(record is None for record in records):
        return None
    grouped = {}
    for record in records:
        for voxel, row in record["per_voxel"].items():
            grouped.setdefault(voxel, []).append(row)
    result = {}
    for voxel, rows in grouped.items():
        if windows:
            counts = [row["n_walkers"] for row in rows]
            if len(rows) != len(records) or len(set(counts)) != 1:
                raise ValueError("field_roundoff: window voxel censuses disagree")
            sums = [row["weight_sum"] for row in rows]
            if max(sums) - min(sums) > 1e-9 * max(sums):
                raise ValueError("field_roundoff: window voxel weights disagree")
            row = dict(n_walkers=counts[0], weight_sum=sums[0])
            for family in FAMILIES:
                for kind in ("mean", "max"):
                    row[f"{family}_{kind}"] = _upper_sum(r[f"{family}_{kind}"] for r in rows)
        else:
            row = _pool_rows(rows, renormalised)
            held = [r["columns"] for r in rows if r.get("columns")]
            if held:
                row["columns"] = _pool_columns(held, renormalised)
        result[voxel] = row
    sources = {record.get("weights") for record in records}
    source = "union_renormalised" if renormalised else (sources.pop() if len(sources) == 1 else "mixed")
    return dict(n_walkers=sum(row["n_walkers"] for row in result.values()), weights=source, per_voxel=result)


def _upper_sum(values):
    return _up(math.fsum(values))


def _up(value):
    return math.nextafter(value, math.inf) if value else value
