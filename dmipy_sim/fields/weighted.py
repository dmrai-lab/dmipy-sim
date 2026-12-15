"""Weighted susceptibility channels of parallel hollow cylinders."""
from __future__ import annotations

from hashlib import sha256

import numpy as np

from ..math.portable import complex_abs, complex_mul


MAP_SAMPLE_WALKERS = 4
FLOAT_RTOL = 2.0 ** -12
_PORE_CHECK_ROWS = 32


def indicator_weights(labels, channels):
    """Return a float64 (source, channel) indicator partition from source-ordered integer labels."""
    labels = np.asarray(labels)
    if (labels.ndim != 1 or labels.dtype.kind not in "iu" or not isinstance(channels, (int, np.integer))
            or channels < 1 or np.any(labels < 0) or np.any(labels >= channels)):
        raise ValueError("indicator weights require integer source labels in [0, channels)")
    return (labels[:, None] == np.arange(channels)).astype(np.float64)


def weight_matrix(weights):
    """Validate a finite signed float matrix and copy it to C-order little-endian float64."""
    weights = np.asarray(weights)
    if (weights.ndim != 2 or not all(weights.shape) or weights.dtype.kind != "f"
            or not np.isfinite(weights).all()):
        raise ValueError("field_weights requires a nonempty finite float matrix (sources, channels)")
    return np.array(weights, dtype="<f8", order="C", copy=True)


def weight_digest(weights, *, sketch_columns=()):
    """Hash the fixed (moment) columns only when sketch columns are present.

    Pass the ``salted-hash/1`` placeholder columns as ``sketch_columns``. Rules /2 and /3 carry the source quartile
    masks in their sketch columns and hash them with the rest of the matrix. The SHA-256 input is the two
    little-endian uint64 dimensions of the fixed matrix followed by its canonical little-endian float64 bytes in
    source and column order.
    """
    weights = weight_matrix(weights)
    if sketch_columns:
        weights = np.delete(weights, sketch_columns, axis=1)
    return sha256(np.asarray(weights.shape, dtype="<u8").tobytes() + weights.tobytes()).hexdigest()


def partition_weights(weights, columns):
    """Return unsigned bucket columns for an explicitly declared indicator or signed partition."""
    if columns is None:
        return None
    cols = np.asarray(columns)
    if (cols.ndim != 1 or not cols.size or cols.dtype.kind not in "iu" or len(np.unique(cols)) != len(cols)
            or np.any(cols < 0) or np.any(cols >= weights.shape[1])):
        raise ValueError("field_partition requires distinct weight column indices")
    unsigned = np.abs(weights[:, cols])
    if not (np.all((unsigned == 0) | (unsigned == 1)) and np.all(unsigned.sum(axis=1) == 1)):
        raise ValueError("field_partition requires exactly one unit-magnitude bucket per source")
    return unsigned


def voxel_mask(keys, start_voxel, thresholds):
    """Select walker keys by domain-separated SHA-256 and integer start-voxel thresholds in [0, 2**64].

    Hash b"g-subset/1|" followed by the two little-endian uint32 key words, in order. Read the first eight
    digest bytes as a big-endian uint64 and select when it is strictly below the C-order start voxel's threshold.
    """
    keys = np.asarray(keys)
    if keys.ndim != 2 or keys.shape[1] != 2 or keys.dtype.kind != "u" or keys.dtype.itemsize != 4:
        raise ValueError("field_voxel_thresholds requires two uint32 key words per walker")
    keys = keys.astype("<u4", copy=False)
    voxels = np.asarray(start_voxel)
    thresholds = tuple(thresholds)
    if (voxels.shape != (len(keys),) or voxels.dtype.kind not in "iu"
            or np.any(voxels < 0) or np.any(voxels >= len(thresholds))):
        raise ValueError("field_voxel_thresholds requires one labelled start voxel per walker")
    if any(not isinstance(t, (int, np.integer)) or not 0 <= int(t) <= 2**64 for t in thresholds):
        raise ValueError("field_voxel_thresholds requires integer thresholds in [0, 2**64]")
    return np.fromiter((int.from_bytes(sha256(b"g-subset/1|" + key.tobytes()).digest()[:8], "big") < int(thresholds[v])
                        for key, v in zip(keys, voxels)), dtype=bool, count=len(keys))


def host_components(modes):
    """Map (..., 2, modes) outside-field coefficients to (..., 12, modes) in host order."""
    re, im = np.moveaxis(np.asarray(modes), -2, 0)
    zero = np.zeros_like(re)
    return np.stack((zero, -re / 2, re / 2, im / 2, zero, zero,
                     re / 12, -re / 12, zero, -im / 12, zero, zero), axis=-2)


def check_modes(actual, expected, what):
    """Refuse a discrepancy exceeding 2**-12 of the peak per walker, window and weight column.

    The scale is the maximum absolute value in either representation over components and modes. The absolute
    row bound accommodates cancellation in individual cosine modes and float32 source and ring reductions.
    """
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    if actual.shape != expected.shape:
        raise ValueError(f"{what}: compared different shapes {actual.shape} and {expected.shape}")
    scale = np.maximum(np.max(np.abs(actual), axis=(-2, -1), keepdims=True),
                       np.max(np.abs(expected), axis=(-2, -1), keepdims=True))
    if not np.all(np.abs(actual - expected) <= FLOAT_RTOL * scale):
        raise ValueError(f"{what}: field modes differ by more than {FLOAT_RTOL:g} of the row peak")


def weighted_device_read(field, weights, unsigned, *, sketch=(), sketch_rule=None, sketch_G=None,
                         sketch_S=None, dtype=np.float32, absolute=False, walk=False):
    """Exact device reads of (Re S, Im S) and a sampled independent 12-component accumulation.

    The field supplies the source geometry. A hybrid reader uses this same exact read for its sketch columns.
    The optional unsigned partition appends one transient (Re S, Im S) field. Nearest images and regular lattice
    contributions are reduced separately, matching the ordinary exact field's order of operations.
    The ordered sketch columns use each walker's signed one-based bucket codes in source order. Under
    ``salted-hash/1`` (the default) a sketch column's per-source weight IS the salted sign where the source's bucket
    is the column's (the column is a zero placeholder). Under ``salted-hash/2`` the columns are the groups' blocks of
    ``sketch_G`` (column ``(q, j)`` is ``sketch[q sketch_G + j]``, bucket ``j``), and the salted sign multiplies the
    column's weight, the group's 0/1 mask: ``sign_i [bucket_i == j] W[i, col]``.
    Under ``salted-hash/3`` the caller passes a scalar salt group ID instead of a code row. The
    same source quartile masks apply and the read takes its codes from an ``(S, n_sources)`` int8 table.
    With ``walk=True``, positions in metres are canonicalized as in the ordinary walk read. The
    read accepts the same signed source label as :meth:`HollowCylinderField.device_read`.

    With ``absolute`` the read ends with one more block of ``2 * columns`` values, the compact components of
    ``sum_i |w_i| (|local_i| + |tail_i|)`` under the same effective (salted) weights: the sum of the absolute
    terms of each column's read, from which the walk bounds the column's roundoff. Its trapezoid is accumulated
    beside the column's modes and its mode 0 is the integral.
    """
    import jax
    import jax.numpy as jnp
    from .hollow_cylinder import HollowCylinderField, canonical_walk_xy, cylinder_local_basis, lattice_regular_part
    from .salted import RULE_GROUPED, RULE_SALT_GROUP, salt_group_count, signed_buckets

    salt_grouped = sketch_rule == RULE_SALT_GROUP
    grouped = sketch_rule in (RULE_GROUPED, RULE_SALT_GROUP)
    if salt_grouped:
        sketch_S = salt_group_count(sketch_S)

    if not isinstance(field, HollowCylinderField):
        raise ValueError("field_weights requires a HollowCylinderField")
    if weights.shape[0] != len(field.centers):
        raise ValueError("field_weights requires one row per field source, in source order")
    periodic = field.L is not None
    area = field.outer_radii**2 - field.inner_radii**2
    arrays = tuple(jnp.asarray(x, dtype) for x in
                   (field.centers, field.inner_radii, field.outer_radii, -area / 2, area / 12,
                    field.L if periodic else 0, weights.T))
    if sketch and grouped:
        # A mask column is a unit column only for a walker whose every source is in the column's bucket with sign +1
        # (decided per walker in the walk); the static flag covers the fixed columns, the second the full masks.
        in_sketch = np.isin(np.arange(weights.shape[1]), sketch)
        arrays += (jnp.asarray(np.all(weights == 1, axis=0) & ~in_sketch),)
    else:
        arrays += (jnp.asarray(np.all(weights == 1, axis=0)),)
    if not np.isfinite(np.asarray(arrays[6])).all():
        raise ValueError(f"field_weights must be representable in the field read's {np.dtype(dtype).name} precision")
    if unsigned is not None:
        arrays += (jnp.asarray(unsigned.T, dtype),)
    if sketch and grouped:
        bucket_ids = np.zeros(weights.shape[1], dtype=np.int8)
        if salt_grouped:
            arrays += (jnp.asarray(signed_buckets(None, len(field.centers), sketch_G, sketch_rule, S=sketch_S)),)
        bucket_ids[list(sketch)] = np.arange(len(sketch), dtype=np.int8) % np.int8(sketch_G) + np.int8(1)
        arrays += (jnp.asarray(np.all(weights == 1, axis=0) & in_sketch), jnp.asarray(bucket_ids))
    elif sketch:
        bucket_ids = np.zeros(weights.shape[1], dtype=np.int8)
        bucket_ids[list(sketch)] = np.arange(1, len(sketch) + 1, dtype=np.int8)
        arrays += (jnp.asarray(bucket_ids),)

    def read(arrays, r, reference, codes, label=None):
        centers, a, b, tp, ta, length, weights = arrays[:7]
        if sketch and salt_grouped:
            codes = arrays[-3][codes]
        xy = jnp.asarray(r[:2], centers.dtype)
        if walk:
            xy = canonical_walk_xy(xy, length if periodic else None)
        d = xy - centers
        if periodic:
            d = ((d + 0.5 * length) % length) - 0.5 * length
        local = cylinder_local_basis(d, a, b, jnp.arange(centers.shape[0]), label)
        if periodic:
            tail = lattice_regular_part(jax.lax.complex(d[:, 0], d[:, 1]), length)
            pr, pi = tp * tail.real, tp * tail.imag

        def compact(w):
            re = jnp.sum(w * local[:, 1])
            im = jnp.sum(w * local[:, 3])
            if periodic:
                re = re + jnp.sum(w * pr)
                im = im - jnp.sum(w * pi)
            return jnp.stack((-2 * re, 2 * im))

        def compact_abs(w):
            aw = jnp.abs(w)
            re = jnp.abs(local[:, 1]) + (jnp.abs(pr) if periodic else 0)
            im = jnp.abs(local[:, 3]) + (jnp.abs(pi) if periodic else 0)
            return jnp.stack((2 * jnp.sum(aw * re), 2 * jnp.sum(aw * im)))

        def weighted_columns(project):
            if codes is None:
                return jax.lax.map(project, weights)

            def column(args):
                fixed, bucket = args
                salted = jnp.where(jnp.abs(codes) == bucket, jnp.sign(codes), 0).astype(weights.dtype)
                if grouped:
                    salted = salted * fixed                  # the group's 0/1 mask
                return project(jnp.where(bucket != 0, salted, fixed))

            return jax.lax.map(column, (weights, arrays[-1]))

        parts = [weighted_columns(compact).reshape(-1)]
        if unsigned is not None:
            parts.append(jax.lax.map(compact, arrays[8]).sum(axis=0))
        if reference:
            def full(w):
                value = jnp.sum(w[:, None] * local, axis=0)
                if periodic:
                    p, q = jnp.sum(w * pr), jnp.sum(w * pi)
                    u, v = jnp.sum(w * ta * tail.real), jnp.sum(w * ta * tail.imag)
                    z = jnp.zeros_like(p)
                    value = value + jnp.stack((z, p, -p, -q, z, z, u, -u, z, -v, z, z))
                return value
            parts.append(weighted_columns(full).reshape(-1))
        if absolute:
            parts.append(weighted_columns(compact_abs).reshape(-1))
        return jnp.concatenate(parts)

    key = ("weighted cylinder field", field.summation, np.dtype(dtype).name, weights.shape,
           None if unsigned is None else unsigned.shape[1], sketch, bool(absolute))
    if sketch and grouped:
        key += ((sketch_rule, int(sketch_G)),)
        if salt_grouped:
            key += (sketch_S,)
    return arrays, read, key + (("walk",) if walk else ())


def hybrid_device_read(field, weights, tables, columns, unsigned, *, sketch=(), sketch_rule=None,
                       sketch_G=None, sketch_S=None, dtype=np.float32, walk=False):
    """Return arrays, a hybrid read and its compilation key for the active layout columns.

    The read returns the ordinary twelve channels and a flat weighted vector in layout order. Fixed
    columns share the ordinary near list and use their host series from field.weighted_near_far.
    Ordered sketch columns use the exact read with the walker's signed codes or salt group ID. Inactive columns are
    zero. If an unsigned partition is requested, its sum is the ordinary compact read. The sampled
    twelve-component reference uses the same source read as each column's compact value.
    """
    import jax.numpy as jnp

    width = weights.shape[1]
    fixed = tuple(c for c in tables["columns"] if c in columns)
    series = [tables["columns"].index(c) for c in fixed]
    fi, si = np.asarray(fixed, np.int32), np.asarray(sketch, np.int32)
    near_arrays, near_read, near_key = field.weighted_near_far_device_read(
        weights[:, fi], tables["coefficients"][:, series], dtype, walk=walk)
    if sketch:
        exact_arrays, exact_read, exact_key = weighted_device_read(
            field, weights[:, si], None, sketch=tuple(range(len(sketch))), sketch_rule=sketch_rule,
            sketch_G=sketch_G, sketch_S=sketch_S, dtype=dtype, walk=walk)
    else:
        exact_arrays, exact_key = (), None
    unit_columns = jnp.asarray(np.all(weights == 1, axis=0) & np.isin(np.arange(width), fixed))

    def compact(field_values):
        return jnp.stack((-2 * field_values[..., 1], 2 * field_values[..., 3]), axis=-1)

    def read(arrays, r, reference, codes, label=None):
        near_arrays, exact_arrays, _ = arrays
        ordinary, fixed_field = near_read(near_arrays, r, label)
        out = jnp.zeros((width, 2), dtype).at[fi].set(compact(fixed_field))
        if sketch:
            exact = exact_read(exact_arrays, r, reference, codes, label)
            end = 2 * len(sketch)
            out = out.at[si].set(exact[:end].reshape(-1, 2))
        parts = [out.reshape(-1)]
        if unsigned:
            parts.append(compact(ordinary))
        if reference:
            full = jnp.zeros((width, 12), dtype).at[fi].set(fixed_field)
            if sketch:
                full = full.at[si].set(exact[end:].reshape(-1, 12))
            parts.append(full.reshape(-1))
        return ordinary, jnp.concatenate(parts)

    return (near_arrays, exact_arrays, unit_columns), read, (near_key, exact_key, width, fixed, sketch, unsigned)


def far_sketch_tables(field, weights, sketch):
    """Build the float64 far series of a salted-hash/3 sketch on a periodic near/far cylinder field.

    ``weights`` is the source-ordered layout matrix, and ``sketch`` is the walk input with the
    rule, ordered columns, source quartile edges, buckets per source quartile ``G`` and salt
    group count ``S``. The coefficient axes are (cell, salt group, sketch column, power), with
    cell index ``ix * cells_per_side + iy`` and ascending powers of the complex displacement
    from the cell centre divided by cell size, both in metres.

    Each column uses the fixed columns' non-local series with the salt group's signed bucket
    weights. It includes every image of a far source and every image except the nearest of a
    near source.

    The returned ``bound[cell, salt_group, column]`` is the dimensionless absolute remainder of
    the complex series. Divide by two for the iso_P basis components or twelve for aniso_G.
    ``sha256`` hashes the C-order little-endian complex128 coefficient bytes (binary64 real then
    imaginary), ``byte_definition`` states this encoding and ``table_bytes`` counts those same
    bytes. The int8 codes and bounds are separate.
    """
    from .hollow_cylinder import HollowCylinderField
    from .salted import RULE_SALT_GROUP, quartile_groups, signed_buckets, validate_sketch

    if not isinstance(field, HollowCylinderField) or field.read != "near_far":
        raise ValueError("far_sketch_tables requires a HollowCylinderField with read='near_far'")
    if not isinstance(sketch, dict) or sketch.get("rule") != RULE_SALT_GROUP:
        raise ValueError(f"far_sketch_tables requires field_sketch.rule {RULE_SALT_GROUP!r}")
    weights = weight_matrix(weights)
    columns = validate_sketch(sketch, weights, None, outer_radii=field.outer_radii)
    G, S = int(sketch["G"]), int(sketch["S"])
    n_sources = len(field.centers)
    source_quartiles = quartile_groups(field.outer_radii, sketch["edges"])
    codes = signed_buckets(None, n_sources, G, RULE_SALT_GROUP, S=S)
    source_columns = G * source_quartiles + np.abs(codes) - 1
    signed_weights = np.zeros((n_sources, S, len(columns)), dtype=np.float64)
    sources = np.arange(n_sources)
    masks = weights[sources, np.asarray(columns)[source_columns]]
    signed_weights[sources, np.arange(S)[:, None], source_columns] = np.sign(codes) * masks
    coefficients, bound = field.sketch_near_far(signed_weights.reshape(n_sources, -1))
    coeff = np.ascontiguousarray(coefficients, dtype="<c16")
    coeff = coeff.reshape(len(coeff), S, len(columns), coeff.shape[-1])
    return dict(columns=columns, coefficients=coeff, bound=bound.reshape(coeff.shape[:-1]),
                sha256=sha256(memoryview(coeff)).hexdigest(), table_bytes=coeff.nbytes,
                byte_definition=("little-endian complex128 (binary64 real then imaginary), "
                                 "C order (cell, salt_group, column, power)"),
                codes=codes, source_quartiles=source_quartiles, G=G, S=S)


def far_sketch_read(field, tables, points, salt_group):
    """Read the float64 sketch basis at positions in metres for one salt group.

    ``tables`` comes from :func:`far_sketch_tables` on this field. ``points`` has shape
    ``(n, 2)`` or ``(n, 3)``, or is a single position. The result has shape
    ``(n, columns, 12)`` in sketch column and field basis order, omitting the leading
    axis for a single position. The near sources use the closed form at their nearest
    image with the same salt group codes used in the series.
    """
    from dmipy_analytic.fields import hollow_cylinder_basis

    if (not isinstance(salt_group, (int, np.integer)) or isinstance(salt_group, (bool, np.timedelta64))
            or not 0 <= salt_group < tables["S"]):
        raise ValueError("far_sketch_read: salt_group must be an integer in [0, S)")
    p = np.asarray(points, dtype=np.float64)
    single = p.ndim == 1
    p = np.atleast_2d(p)
    if p.ndim != 2 or p.shape[1] not in (2, 3) or not np.isfinite(p).all():
        raise ValueError("far_sketch_read requires finite points with two or three coordinates")
    nf = field.near_far()
    L, cs, G = field.L, nf["cell_size"], nf["cells_per_side"]
    wrapped = np.mod(p[:, :2] + L / 2, L)
    ij = np.minimum(np.floor(wrapped / cs).astype(np.int64), G - 1)
    cell = ij[:, 0] * G + ij[:, 1]
    ids = nf["near"][cell]
    source = np.maximum(ids, 0)
    codes = tables["codes"][salt_group, source]
    column = tables["G"] * tables["source_quartiles"][source] + np.abs(codes) - 1
    weights = (np.sign(codes) * (ids >= 0))[..., None] * (column[..., None] == np.arange(len(tables["columns"])))

    delta = (p[:, None, :2] - field.centers[source] + L / 2) % L - L / 2
    rho = np.concatenate((delta, np.zeros_like(delta[..., :1])), axis=-1)
    a, b = field.inner_radii[source], field.outer_radii[source]
    basis = hollow_cylinder_basis(rho, np.array([0., 0., 1.]), a, b)
    near = np.einsum("psc,psk->pck", weights, basis)

    off = wrapped / cs - (ij + 0.5)
    zeta = (off[:, 0] + 1j * off[:, 1])[:, None]
    coefficients = tables["coefficients"][cell, salt_group]
    series = coefficients[..., -1]
    for m in range(coefficients.shape[-1] - 2, -1, -1):
        series = series * zeta + coefficients[..., m]
    out = near + host_components(np.stack((series.real, series.imag), axis=-1)[..., None])[..., 0]
    return out[0] if single else out


def check_sealed_lumen_field(field, positions, source_indices, weights, actual):
    """Check compact per-pore fields (pores, C, 2) against signed closed-form neighbour sums.

    Positions are metres. Source indices name the sheathed cylinder containing each point. The
    source's nearest image contributes its analytic lumen term to the ordinary field. The weighted
    neighbour field includes all other cylinders and periodic images, including images of the same
    source. The error bound is 2**-12 times the sum of magnitude bounds for the weighted source terms.
    For a periodic cell the bound includes one inverse cell area per source for lattice cancellation.
    """
    import jax
    import jax.numpy as jnp
    from .hollow_cylinder import lattice_regular_part

    weights = weight_matrix(weights)
    positions = np.asarray(positions, np.float64)
    sources = np.asarray(source_indices)
    centers, a, b = field.centers, field.inner_radii, field.outer_radii
    if (positions.shape != (sources.size, 3) or sources.ndim != 1 or sources.dtype.kind not in "iu"
            or np.any(sources < 0) or np.any(sources >= len(centers)) or not np.isfinite(positions).all()
            or weights.shape[0] != len(centers)):
        raise ValueError("weighted_field_pore: expected one finite position and owning source per sealed lumen")
    actual = np.asarray(actual, dtype=np.float64)
    if actual.shape != (len(positions), weights.shape[1], 2):
        raise ValueError("weighted_field_pore: expected compact values of shape (pores, columns, 2)")
    area = b**2 - a**2
    weighted_area = area[:, None] * weights
    magnitudes = np.abs(weighted_area)
    for start in range(0, len(positions), _PORE_CHECK_ROWS):
        rows = slice(start, start + _PORE_CHECK_ROWS)
        offsets = positions[rows, None, :2] - centers
        if field.L is not None:
            offsets = ((offsets + field.L / 2) % field.L) - field.L / 2
        z = offsets[..., 0] + 1j * offsets[..., 1]
        own = np.arange(len(centers)) == sources[rows, None]
        radius = complex_abs(z)
        if np.any(radius[own] >= a[sources[rows]]) or np.any((radius < b) & ~own):
            raise ValueError("weighted_field_pore: each point must be in its stated lumen and outside all neighbours")
        safe_z = np.where(own, 1., z)
        neighbour = np.where(own, 0., 1 / complex_mul(safe_z, safe_z))
        magnitude = complex_abs(neighbour)
        if field.L is not None:
            with jax.enable_x64(True), jax.default_device(jax.devices("cpu")[0]):
                tail = np.asarray(lattice_regular_part(jnp.asarray(z), jnp.float64(field.L)))
            neighbour += tail
            # The regular lattice part itself can cancel to zero at a symmetry point.
            magnitude += complex_abs(tail) + field.L ** -2
        sums = neighbour @ weighted_area
        expected = np.stack((sums.real, sums.imag), axis=-1)
        scale = magnitude @ magnitudes
        if not np.all(np.abs(actual[rows] - expected) <= FLOAT_RTOL * scale[..., None]):
            raise ValueError("weighted_field_pore: values exceed the signed neighbour-sum tolerance")
