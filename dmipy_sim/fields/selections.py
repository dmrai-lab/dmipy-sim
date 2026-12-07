"""Column selections and row bindings for weighted susceptibility channels."""

from hashlib import sha256
from struct import pack

import numpy as np


SUBSET = "g-subset/1"


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64))


def _selector_parts(selector):
    if isinstance(selector, str) and selector == "all":
        return "all", ()
    if ((isinstance(selector, dict) and {"mask", "field_mask"} & selector.keys())
            or (isinstance(selector, str) and selector in ("mask", "field_mask"))):
        raise ValueError("field_selections selector: explicit masks are unsupported")
    if isinstance(selector, dict) and selector.keys() == {SUBSET}:
        thresholds = selector[SUBSET]
        if (not isinstance(thresholds, (list, tuple))
                or any(not _integer(t) or not 0 <= t <= 2**64 for t in thresholds)):
            raise ValueError("field_selections g-subset/1 requires integer thresholds in [0, 2**64]")
        return SUBSET, tuple(int(t) for t in thresholds)
    raise ValueError("field_selections: unknown selector; expected all or g-subset/1")


def selection_groups(groups, n_columns, *, partition):
    """Validate ordered column groups and return a copy with Python integer columns and thresholds."""
    if not isinstance(groups, (list, tuple)):
        raise ValueError("field_selections requires an ordered list of groups")
    owners = {}
    result = []
    for i, group in enumerate(groups):
        if not isinstance(group, dict) or group.keys() != {"columns", "selector"}:
            if isinstance(group, dict) and {"mask", "field_mask"} & group.keys():
                raise ValueError("field_selections selector: explicit masks are unsupported")
            raise ValueError("field_selections groups require columns and selector")
        kind, thresholds = _selector_parts(group["selector"])
        columns = group["columns"]
        if (not isinstance(columns, (list, tuple)) or not columns
                or any(not _integer(col) or not 0 <= col < n_columns for col in columns)):
            raise ValueError(f"field_selections columns must be nonempty and in [0, {n_columns})")
        for col in columns:
            if col in owners:
                raise ValueError(f"field_selections: overlapping column {col}")
            owners[col] = i
        result.append(dict(columns=list(map(int, columns)),
                           selector="all" if kind == "all" else {kind: list(thresholds)}))
    for col in range(n_columns):
        if col not in owners:
            raise ValueError(f"field_selections: missing column {col}")
    if partition is not None and len({owners[col] for col in partition}) != 1:
        raise ValueError("field_partition must lie inside one field_selections group")
    return result


def selections_digest(groups):
    """Return SHA-256 of the concatenated group bytes, in declaration order.

    Each group contributes its column count and its columns in order as little-endian uint32,
    its selector kind as UTF-8 preceded by its byte count as little-endian uint32, and its
    thresholds in voxel order. Each threshold is a pair of little-endian uint64 words (hi, lo),
    where hi = threshold >> 64 and lo = threshold modulo 2**64. The all selector has no thresholds.
    """
    digest = sha256()
    for group in groups:
        columns = group["columns"]
        kind, thresholds = _selector_parts(group["selector"])
        name = kind.encode("utf-8")
        digest.update(pack("<I", len(columns)))
        digest.update(np.asarray(columns, dtype="<u4").tobytes())
        digest.update(pack("<I", len(name)))
        digest.update(name)
        for threshold in thresholds:
            digest.update(pack("<QQ", threshold >> 64, threshold % 2**64))
    return digest.hexdigest()


def check_selections(meta, groups):
    """Verify groups against a weighted field metadata record's selections_digest."""
    if meta.get("selections_digest") != selections_digest(groups):
        raise ValueError("selections_digest: selection groups do not match the recorded digest")


def group_rows_digest(rows, indices, keys):
    """Hash the ordinary row numbers, stable seed indices, and two-word walker keys.

    Arrays are concatenated in that order, in row order, as little-endian uint64, uint64 and uint32.
    """
    digest = sha256()
    for values, dtype in ((rows, "<u8"), (indices, "<u8"), (keys, "<u4")):
        digest.update(np.asarray(values, dtype=dtype).tobytes())
    return digest.hexdigest()


def bind_group_rows(group, rows, indices, keys, coeffs):
    """Bind coefficients to ordinary rows and keys, with local dense or stable sparse indices."""
    if group["dense"]:
        indices = rows
    return dict(group, rows=rows, indices=indices, keys=keys, coeffs=coeffs,
                rows_digest=group_rows_digest(rows, indices, keys))


def check_group_rows(group, n_ordinary):
    """Verify a group's coefficient rows against the ordinary row count and recorded row binding."""
    rows = np.asarray(group.get("rows"))
    coeffs = np.asarray(group.get("coeffs"))
    if group["dense"] and (rows.shape != (n_ordinary,) or coeffs.shape[:1] != (n_ordinary,)):
        raise ValueError("weighted_groups: dense row-count mismatch")
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= n_ordinary)
            or np.any(rows[1:] <= rows[:-1]) or coeffs.shape[:1] != rows.shape):
        raise ValueError("weighted_groups: rows are not an ordered subset of ordinary rows")
    indices = np.asarray(group.get("indices"))
    if (indices.shape != rows.shape or indices.dtype.kind not in "iu" or np.any(indices < 0)
            or (group["dense"] and not np.array_equal(indices, rows))):
        raise ValueError("weighted_groups: row index mismatch")
    keys = np.asarray(group.get("keys"))
    if keys.shape != (len(rows), 2) or keys.dtype.kind != "u" or keys.dtype.itemsize != 4:
        raise ValueError("weighted_groups: walker key mismatch")
    if group.get("rows_digest") != group_rows_digest(rows, indices, keys):
        raise ValueError("weighted_groups: row digest mismatch for rows, indices or walker keys")
