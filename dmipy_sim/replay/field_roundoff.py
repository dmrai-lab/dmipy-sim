"""Producer-side metadata for the field roundoff fidelity term."""

import math

import numpy as np

from ..engine.field_roundoff import FIELD_ROUNDOFF_VERSION


#: the fields a version 2 record's ``components`` must hold, by component name
_V2_COMPONENT_FIELDS = {
    "read": ("rho", "source", "basis"),
    "projection": ("c_P", "delta_M", "u_p", "form", "F"),
    "accumulation": ("u_a", "n_terms", "form"),
}


def _check_v2_term(term, where):
    """Refuse a version 2 record that is not complete, by name: ``field_roundoff_model_incomplete``.

    A version 2 record must carry ``version: 2`` and all three named components, each with its fields, and
    ``l1_M`` per window; a version 1 record handed to a version 2 walk is refused the same way."""
    if term.get("version") != 2:
        raise ValueError(f"field_roundoff_model_incomplete: {where} carries a field_roundoff record of version "
                         f"{term.get('version')!r}, not 2")
    components = term.get("components")
    if not isinstance(components, dict):
        raise ValueError(f"field_roundoff_model_incomplete: {where} has no components")
    for name, fields in _V2_COMPONENT_FIELDS.items():
        component = components.get(name)
        if not isinstance(component, dict) or any(field not in component for field in fields):
            raise ValueError(f"field_roundoff_model_incomplete: {where} is missing the {name} component or one of "
                             f"its fields {fields}")
    if not isinstance(term.get("l1_M"), dict) or not term["l1_M"]:
        raise ValueError(f"field_roundoff_model_incomplete: {where} carries no l1_M per window")


def validate_field_roundoff(meta, *, merge_shard=None):
    """Require field roundoff on field-bearing packs of the versioned walk contract, and for a version 2 walk
    require the complete version 2 record. With a ``merge_shard`` label, also require the shard's censuses."""
    block = (meta.get("walk_params") or {}).get("block") or {}
    channels = (meta.get("compression") or {}).get("channels") or {}
    version = block.get("field_roundoff_version")
    if version is None or channels.get("susc_field_basis") is None:
        return
    fidelity = meta.get("fidelity") or {}
    for window, record in enumerate((fidelity, *fidelity.get("windows", ())), start=-1):
        term = (record.get("terms") or {}).get("field_roundoff")
        if term is None:
            raise ValueError("field_roundoff_missing: a versioned field walk requires fidelity.terms.field_roundoff")
        if int(version) >= 2:
            _check_v2_term(term, "fidelity.terms.field_roundoff" if record is fidelity else "a window's record")
        rows = term.get("per_voxel", {})
        if merge_shard is not None:
            where = f"shard {merge_shard}" if window < 0 else f"shard {merge_shard} window {window}"
            rows = _merge_voxel_rows(term, where)
        for voxel, row in rows.items():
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


def _require_row_census(row, where):
    """Require both census fields on a bound at the given record location."""
    for key in ("n_walkers", "weight_sum"):
        if row.get(key) is None:
            raise ValueError(f"merge_roundoff_counts_missing: {where} has no {key}")


def _merge_voxel_rows(term, where):
    """Return the voxel rows after requiring the walker count and weight sum of every stated bound."""
    rows = term.get("per_voxel")
    if rows is None:
        raise ValueError(f"merge_roundoff_counts_missing: {where} has no per_voxel census")
    for voxel, row in rows.items():
        _require_row_census(row, f"{where} voxel {voxel}")
        for column, bound in (row.get("columns") or {}).items():
            if "absent" not in bound:
                _require_row_census(bound, f"{where} voxel {voxel} column {column}")
    return rows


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


def field_roundoff_term(bounds, labels, weights=None, *, columns=None, active=None, absent=None, model=None):
    """Summarize field-unit seconds by C-order start voxel on the shard's walker census.

    ``weights`` are the walkers' spin weights, the ones the replay's signal is the mean under (None: all one,
    and the weighted and unweighted means coincide); the record states which. ``columns`` (walkers, columns, 2)
    with the bool ``active`` (walkers, columns) are the backend's own bounds of each weighted column, summarized
    per voxel over the walkers that read the column under the same weights, as ``per_voxel[v]["columns"][c]``.
    A walk with weighted columns and no bound for them (``columns`` None, ``absent`` the reason) records each
    column its walkers of a voxel read as ``{"absent": reason}``: a term that cannot be computed is stated absent,
    never left out. ``model`` is the walk's version 2 pack-level record (``version``, ``backend``, ``components``,
    ``l1_M``): the term carries it beside ``per_voxel``, which keeps version 1's shape.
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
    term = dict(n_walkers=len(labels), weights="uniform" if weights is None else "spin_weights", per_voxel=per_voxel)
    if model is not None:
        if model.get("version") != FIELD_ROUNDOFF_VERSION:
            raise ValueError("field_roundoff_model_incomplete: the walk's model is not a version 2 record")
        term = dict(model, **term)
    return term


def walk_roundoff_term(bounds, labels, weights=None, *, columns=None, active=None, absent=None, model=None):
    """Summarize the full-path bounds, adding separately measured windows in walker order."""
    n_windows = bounds.shape[1]
    if n_windows == 1:
        return field_roundoff_term(bounds[:, 0], labels, weights, columns=columns, active=active, absent=absent,
                                   model=model)
    total = bounds.sum(axis=1) / (1 - n_windows * _U64)
    np.nextafter(total, np.inf, where=total > 0, out=total)
    return field_roundoff_term(total, labels, weights, columns=columns, active=active, absent=absent, model=model)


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
    """Pool one voxel's rows of several shards: the means weighted by their weight sums, the maxima by maximum.

    Why the weight-sum-weighted mean is exact for the union: a walker ``i`` of the voxel has a phase bound ``b_i``
    (computed by its own shard, at that shard's own read cadence and accumulation arithmetic) and a spin weight
    ``w_i``. The replay's signal is the modulus of the weighted ensemble mean, so its error is at most
    ``sum_i w_i b_i / sum_i w_i`` (triangle inequality and ``|exp(i x) - 1| <= |x|``). Grouping the sum by shard,
    ``sum_i w_i b_i = sum_s W_s m_s`` with ``W_s`` the shard's weight sum and ``m_s`` its stored mean, and
    ``sum_i w_i = sum_s W_s``: the union's mean is exactly the ``W_s``-weighted mean of the shards' means, with no
    loss. Under uniform weights ``W_s`` is the shard's walker count (the count-weighted mean); under spin weights it is
    their sum, the weighting the replay applies, so a count-weighted mean there would be another quantity. The mean is
    enclosed from above, as the shards' own are.

    Every row carries its walker count and weight sum. The mean is the maximum when ``renormalised`` states
    that the merge replaced the weights. The maxima bound any weights and are exact."""
    weight_sum = math.fsum(r["weight_sum"] for r in rows)
    row = dict(n_walkers=sum(r["n_walkers"] for r in rows), weight_sum=_up(weight_sum))
    wsum_low = weight_sum * (1 - len(rows) * _U64)
    for family in FAMILIES:
        mean_key, max_key = f"{family}_mean", f"{family}_max"
        row[max_key] = max(r[max_key] for r in rows)
        if not renormalised:
            mean = _upper_sum(_up(r[mean_key] * r["weight_sum"]) for r in rows) / wsum_low
            row[mean_key] = min(_up(mean), row[max_key])
        else:
            row[mean_key] = row[max_key]
    return row


#: The accumulation stages whose count ``n`` follows the read cadence (the read intervals one block sums), by name.
#: Every other stage, and every other field of every stage, is the walk's own structure (block, ring, window,
#: arithmetic) and is a model constant.
CADENCE_STAGES = ("block_moments",)


def _accumulation_constants(acc):
    """The accumulation component without what follows the read cadence: ``n_terms`` and the counts of the
    :data:`CADENCE_STAGES`. What is left is the model, and must agree across shards."""
    rest = {k: v for k, v in acc.items() if k not in ("n_terms", "stages")}
    stages = acc.get("stages")
    if stages is not None:
        stages = [{k: v for k, v in stage.items() if not (k == "n" and stage.get("name") in CADENCE_STAGES)}
                  for stage in stages]
    return rest, stages


def _pool_accumulation(accs, coarsest):
    """The pooled accumulation component of the shards' (``accs``), once their model constants agree.

    The component is a model of the arithmetic (``u_a``, the form, the stages' precision, definitions and counts); the
    walkers' own values are not in it but in the per-voxel rows, each walker's accumulation bound computed by its
    shard at its own cadence from its own quadratic variation and pooled by :func:`_pool_rows`. The one thing that
    legitimately differs between shards in the model is how many read intervals a block's moment chain sums (a shard's
    read snaps to a whole number of its own rounds): the count of each :data:`CADENCE_STAGES` stage. The pooled record
    states the LARGEST count over the shards: the accumulation bound ``gamma(N + 4) sqrt(N Q)`` is increasing in the
    count, so the longest chain bounds every shard's. ``n_terms`` stays the coarsest read's."""
    pooled = dict(coarsest)
    if coarsest.get("stages") is not None:
        pooled["stages"] = [
            dict(stage, n=max(a["stages"][i]["n"] for a in accs)) if stage.get("name") in CADENCE_STAGES else dict(stage)
            for i, stage in enumerate(coarsest["stages"])]
    return pooled


def _max_l1_by_mode(vectors):
    """The upper envelope of corresponding mode norms, in seconds."""
    try:
        return [max(values) for values in zip(*vectors, strict=True)]
    except ValueError as error:
        raise ValueError("field_roundoff_model_incomplete: l1_M mode counts disagree") from error


def _pool_model(records, *, windows):
    """The version 2 pack-level part of pooled records.

    ``version``, ``backend`` and every model constant (the ``read`` and ``projection`` components, the accumulator's
    precision and form, the stages' definitions) are the same across shards or windows, or the merge is refused by
    name: a per-voxel row computed under one model is not comparable with one computed under another, and none of
    these is relaxed. The read cadence is not an identity key (a shard's read snaps to a whole number of its own
    rounds per block): ``accumulation.n_terms``, the counts of the cadence-following stages (:data:`CADENCE_STAGES`)
    and ``l1_M`` may differ. The pooled record carries the coarsest read's ``n_terms`` (fewest terms per window),
    the largest cadence-following stage counts, and upper bounds on ``l1_M`` for each mode and window."""
    models = [r for r in records if any(k in r for k in ("version", "backend", "components", "l1_M"))]
    if not models:
        return {}
    for key in ("version", "backend"):
        if any(r.get(key) != models[0].get(key) for r in models[1:]):
            raise ValueError(f"field_roundoff_model_incomplete: the records' {key} disagree across shards or windows; "
                             "the version 2 record is per pack")
    for key in ("read", "projection"):
        if any(r["components"].get(key) != models[0]["components"].get(key) for r in models[1:]):
            raise ValueError(f"field_roundoff_model_incomplete: the records' {key} component disagrees across shards "
                             "or windows; the version 2 components are per pack")
    accs = [r["components"]["accumulation"] for r in models]
    if any(_accumulation_constants(acc) != _accumulation_constants(accs[0]) for acc in accs[1:]):
        raise ValueError("field_roundoff_model_incomplete: the records' accumulation component disagrees across "
                         "shards or windows beyond the read cadence; it is per pack")
    coarsest = min(models, key=lambda r: r["components"]["accumulation"]["n_terms"])
    l1s = [r["l1_M"] for r in models]
    # Each mode's read + projection bound is (rho + c_P * (F + rho)) * l1_M, with a nonnegative multiplier.
    # The per-mode maximum therefore dominates this part of every input's bound. The per-voxel rows still
    # compose the bounds calculated at each input's own cadence, including accumulation and wall-band terms.
    if windows:
        # A window's record can carry its parent walk's full map of mode norms.
        upper = _max_l1_by_mode([modes for table in l1s for modes in table.values()])
        l1 = {str(w): upper.copy() for w in range(len(records))}
    else:
        if any(table.keys() != l1s[0].keys() for table in l1s[1:]):
            raise ValueError("field_roundoff_model_incomplete: l1_M window keys disagree across shards")
        l1 = {w: _max_l1_by_mode([table[w] for table in l1s]) for w in l1s[0]}
    pooled = {k: coarsest[k] for k in ("version", "backend", "components")}
    pooled["l1_M"] = l1
    pooled["components"] = dict(pooled["components"],
                                accumulation=_pool_accumulation(accs, coarsest["components"]["accumulation"]))
    return pooled


def combine_roundoff(records, *, windows, renormalised=False):
    """Sum window bounds or pool shard bounds by voxel, weighted by their spin-weight sums.

    The composition rule of a merge, and why it is sound. A merge pools the shards of ONE window at a time
    (``windows=False``; the merged pack's window records are then summed, ``windows=True``): the shards' windows are
    never summed into one before they are pooled. Per voxel the walkers' bounds are pooled by :func:`_pool_rows` (the
    weight-sum-weighted mean of the shards' means, exact for the union, with a required census on every row). The
    windows' pooled bounds add because a walker's error over the walk is at most the sum of its windows' bounds, and
    a mean of sums is the sum of the means under the same weights (the
    maximum of the sums is at most the sum of the maxima). The pack-level model compares model constants and
    encloses the inputs' mode norms (:func:`_pool_model`).

    ``renormalised`` states that the merge replaced the shards' weights by the union's: the pooled mean is then
    the maximum (``weights = "union_renormalised"``), a bound under any weights. The version 2 pack-level part
    (``version``, ``backend``, ``components``, ``l1_M``) is the pooled model of the records (:func:`_pool_model`).
    """
    grouped = {}
    for index, record in enumerate(records):
        if record is None:
            continue
        where = f"window {index}" if windows else f"shard {index}"
        for voxel, row in _merge_voxel_rows(record, where).items():
            grouped.setdefault(voxel, []).append(row)
    if not records or any(record is None for record in records):
        return None
    model = _pool_model(records, windows=windows)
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
    return dict(model, n_walkers=sum(row["n_walkers"] for row in result.values()), weights=source, per_voxel=result)


def _upper_sum(values):
    return _up(math.fsum(values))


def _up(value):
    return math.nextafter(value, math.inf) if value else value
