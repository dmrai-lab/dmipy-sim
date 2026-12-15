"""Frozen fixed near/far table reference from dmipy-sim de3e12c1.

Source dmipy_sim/fields/hollow_cylinder.py (SHA-256)
f26715b63c8258c281d508dd580a5ca90bcf12905017a87fd6959296ceff533c

The table arithmetic is copied verbatim, including the independent ordinary
grid build. The class retains only the table-building methods and uses an
uncached ordinary build. The local grid, magnitude and weight-validation
helpers are from the same revision's geometry/_grid.py, math/portable.py
and fields/weighted.py.
"""

import numpy as np


def complex_abs(z):
    """Return the float64 magnitude using a scaled, correctly rounded real square root.

    A power of two brings the larger component into [0.5, 1) for finite nonzero
    inputs so its square and the sum stay normal. A much smaller component may
    underflow during scaling or squaring below the precision of the sum.
    Scaling back preserves the float64 range of the magnitude. The separate real
    operations give fixed rounding across SIMD settings. Infinity takes precedence
    over NaN, and zero returns positive zero.
    """
    z = np.asarray(z, np.complex128)
    real, imag = np.abs(z.real), np.abs(z.imag)
    _, exponent = np.frexp(np.maximum(real, imag))
    with np.errstate(over="ignore", under="ignore"):
        real_scaled = np.ldexp(real, -exponent)
        imag_scaled = np.ldexp(imag, -exponent)
        squared = np.add(np.multiply(real_scaled, real_scaled), np.multiply(imag_scaled, imag_scaled))
        magnitude = np.ldexp(np.sqrt(squared), exponent)
    return np.where(np.isinf(real) | np.isinf(imag), np.inf, magnitude)[()]


def bucket_by_bbox(lo, hi, dims, cap=None):
    """Cell table ``(n_cells, C)`` of primitive ids from their cell-index bounding boxes.

    ``lo``/``hi`` are ``(n, 3)`` integer cell indices (inclusive) already clipped to ``dims``.
    Returns ``(cell_tri, C, max_occ, overflow)``: the padded table, its width (``max_occ`` or
    ``cap``), the fullest cell's count, and the number of ids dropped by ``cap``.
    """
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    dims = np.asarray(dims, np.int64)
    n = lo.shape[0]
    n_cells = int(np.prod(dims))
    if n == 0:
        C = 1 if cap is None else int(cap)
        return np.full((n_cells, C), -1, np.int32), C, 0, 0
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
    cid_s = cid[order]
    prim_s = prim[order]
    counts = np.bincount(cid_s, minlength=n_cells)
    max_occ = int(counts.max()) if counts.size else 0
    C = max_occ if cap is None else int(cap)
    C = max(C, 1)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    rank = np.arange(cid_s.size) - starts                         # position within the cell
    keep = rank < C
    overflow = int((~keep).sum())
    cell_tri = np.full((n_cells, C), -1, np.int32)
    cell_tri[cid_s[keep], rank[keep]] = prim_s[keep].astype(np.int32)
    return cell_tri, C, max_occ, overflow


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
    is the fullest cell's count."""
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


#: The rows ``j = 1 .. LATTICE_ROWS`` either side of the real axis that :func:`lattice_regular_part` sums. A row pair
#: contributes at most ``8 e^pi e^(-2 pi j)`` times the ``j = 0`` row's scale ``(pi / L)^2`` anywhere in the cell
#: (``|Im x| <= pi / 2``); the first omitted pair, ``j = 7``, is ``1.4e-17``, below float64's unit roundoff ``2^-53``
#: relative to the row's ``1 / 3``, and ``j = 6`` is the smallest count for which that holds.
LATTICE_ROWS = 6

#: The Taylor coefficients of ``1 / sin^2 x - 1 / x^2`` in powers of ``x^2`` (``c_n = (2n - 1) (-1)^(n+1) 2^(2n)
#: B_(2n) / (2n)!`` with the Bernoulli numbers ``B_(2n)``, ``n = 1 .. 6``; the term ``n = 0`` is the ``1 / x^2``
#: subtracted). DLMF 4.19.6 (the Laurent series of ``csc^2`` via ``cot``: ``csc^2 x = -d/dx cot x``).
SERIES = (1.0 / 3.0, 1.0 / 15.0, 2.0 / 189.0, 1.0 / 675.0, 2.0 / 10395.0, 1382.0 / 58046625.0)

#: ``|x|`` below which :func:`lattice_regular_part` evaluates ``1 / sin^2 x - 1 / x^2`` by :data:`SERIES` rather than
#: by the difference, per precision: the largest ``|x|`` (rounded down) at which the first omitted term,
#: ``4 / 1403325 |x|^12``, is at most the format's unit roundoff times the first term ``1 / 3`` (float32 ``0.661``,
#: float64 ``0.124``). The difference loses ``u / |x|^2`` relative to cancellation, so the switch is as far out as the
#: series allows.
SERIES_SWITCH = {"float32": 0.6, "float64": 0.12}

#: The number of cylinders from which a periodic cell is read near / far by default (``read=None``); below it, and
#: without a cell, the exact read.
NEAR_FAR_MIN_CYLINDERS = 512

#: The default tolerance of the near / far read: the largest remainder bound over the cells, per channel, is at most
#: this fraction of the exact field's rms in its largest channel (over :data:`NEAR_FAR_RMS_POINTS` points).
NEAR_FAR_TOLERANCE = 1e-6

#: The points (uniform in the cell, ``numpy.random.default_rng(0)``) over which the exact field's rms is taken.
NEAR_FAR_RMS_POINTS = 2048

#: The near width the order search starts at and the widest it reaches (cells): a cylinder is near a cell when its
#: outer wall is within this many cell sides of the cell.
NEAR_FAR_WIDTH = 2
NEAR_FAR_MAX_WIDTH = 4

#: The highest series order the order search tries at one near width.
NEAR_FAR_MAX_ORDER = 24

#: The far series' global part (:meth:`HollowCylinderField.near_far`): the images of a cylinder within
#: ``NEAR_FAR_EXPLICIT_RADIUS L`` of the cell's centre are summed as poles per cell, the rest as one function analytic
#: in that disc, sampled at ``NEAR_FAR_SAMPLES`` points on the circle of radius ``NEAR_FAR_SAMPLE_RADIUS L``.
NEAR_FAR_EXPLICIT_RADIUS = 1.2
NEAR_FAR_SAMPLE_RADIUS = 1.0
NEAR_FAR_SAMPLES = 512

#: The lattice rings summed one by one in the bound of the images other than the nearest (beyond them a closed-form
#: tail, :func:`image_tail_bound`).
NEAR_FAR_BOUND_RINGS = 16

#: The read names a :class:`HollowCylinderField` takes (``read=``) and the ``summation`` each records.
READS = {"exact": "lattice", "near_far": "lattice_near_far"}


def series_tail(x, order):
    """``sum_(n > order) (n + 1) x^n = x^(order + 1) ((order + 2) - (order + 1) x) / (1 - x)^2`` for ``0 <= x < 1``
    (numpy, elementwise): the Taylor remainder of ``1 / (1 + u)^2`` at ``|u| <= x``, term by term in modulus."""
    x = np.asarray(x, np.float64)
    return x ** (order + 1) * ((order + 2) - (order + 1) * x) / (1.0 - x) ** 2


def image_tail_bound(rho, L, order, rings=NEAR_FAR_BOUND_RINGS):
    """``E = sum_(w != 0) series_tail(rho / d_w, order) / d_w^2`` with ``d_w = L hypot((|m| - 1/2)_+, (|n| - 1/2)_+)``
    the distance from the lattice point ``w = (m + i n) L`` to the square ``[-L/2, L/2]^2`` (m^-2): a bound, for any
    ``delta`` in that square, of ``sum_(w != 0) series_tail(rho / |delta - w|, order) / |delta - w|^2``.

    The rings ``max(|m|, |n|) <= rings`` are summed one by one; beyond, ring ``s`` holds ``8 s <= 16 (s - 1/2)``
    points at ``d >= (s - 1/2) L``, and ``h(d) = series_tail(rho / d) / d^2`` falls at least as ``d^-(order + 3)``
    (``series_tail(x) / x^(order + 1)`` increases with ``x``), so the rest is at most ``16 h(d0) [(S + 1/2) + (S +
    1/2)^2 / (order + 1)]``, ``d0 = (S + 1/2) L``. Needs ``rho < L / 2``."""
    if not rho < 0.5 * L:
        raise ValueError(f"image_tail_bound: rho {rho:.6g} m is not below half the cell side {0.5 * L:.6g} m")
    m = np.arange(-rings, rings + 1)
    M, Nn = np.meshgrid(m, m, indexing="ij")
    keep = (M != 0) | (Nn != 0)
    d = L * np.hypot(np.maximum(np.abs(M[keep]) - 0.5, 0.0), np.maximum(np.abs(Nn[keep]) - 0.5, 0.0))
    inner = float(np.sum(series_tail(rho / d, order) / d ** 2))
    S = rings + 0.5
    d0 = S * L
    h0 = float(series_tail(rho / d0, order)) / d0 ** 2
    return inner + 16.0 * h0 * (S + S * S / (order + 1))


def _host():
    """The context of the host build: float64 JAX on the CPU device."""
    import contextlib
    import jax
    stack = contextlib.ExitStack()
    # The near / far cache key is independent of the caller's JAX precision and device.
    stack.enter_context(jax.enable_x64(True))
    stack.enter_context(jax.default_device(jax.devices("cpu")[0]))
    return stack


def lattice_regular_part(z, L, *, rows=LATTICE_ROWS):
    """``W(z) = P(z) - 1 / z^2``: the regular part at the origin of the Weierstrass function of the square lattice
    ``{(m + i n) L}``, ``P(z) = 1 / z^2 + sum'_w [1 / (z - w)^2 - 1 / w^2]``, at complex ``z`` (metres) in the cell
    ``|Re z|, |Im z| <= L / 2``; traceable (jax.numpy), in the precision of ``z`` (complex64 or complex128).

    The row-summed form (DLMF 23.8.3, half-periods ``omega_1 = L / 2``, ``omega_3 = i L / 2``)::

        P(z) = (pi / L)^2 sum_(j = -inf..inf) csc^2(pi (z - i j L) / L) - eta_1 / omega_1,   eta_1 / omega_1 = pi / L^2,

    each row ``sum_m 1 / (z - m L - i j L)^2 = (pi / L)^2 csc^2(pi (z - i j L) / L)`` summed in closed form. The
    constant: the square lattice is invariant under ``z -> i z``, so ``zeta(i z) = -i zeta(z)`` and ``eta_3 = -i
    eta_1``; Legendre's relation ``eta_1 omega_3 - eta_3 omega_1 = i pi / 2`` (DLMF 23.2.14) then gives ``eta_1 = pi /
    (4 omega_1) = pi / (2 L)``. Equivalently, the rows summed one after another give Eisenstein's ordered sum, which
    exceeds the symmetric one by ``G_2 = pi / L^2`` (``E_2(i) = 3 / pi``). By the same symmetry ``sum'_w w^-2 = 0`` over
    any square window, so ``P`` is also the limit of ``sum_w 1 / (z - w)^2`` over square windows about the origin.

    Evaluated as ``(pi / L)^2 [g(x) + sum_(j = 1..rows) (csc^2(x - i pi j) + csc^2(x + i pi j))] - pi / L^2`` with
    ``x = pi z / L`` and ``g(x) = csc^2 x - 1 / x^2``, regular at ``x = 0`` (``g(0) = 1 / 3``), by :data:`SERIES` for
    ``|x| <`` :data:`SERIES_SWITCH` and by the difference beyond. The omitted rows are below :data:`LATTICE_ROWS`'s
    bound. ``W`` is analytic in the open disc ``|z| < L`` and doubly periodic up to the pole it removes:
    ``W(z) + 1 / z^2`` is ``L``- and ``i L``-periodic."""
    import jax
    import jax.numpy as jnp
    z = jnp.asarray(z)
    if not jnp.issubdtype(z.dtype, jnp.complexfloating):
        raise TypeError(f"lattice_regular_part takes a complex z (complex64 or complex128), got {z.dtype}")
    real = jnp.real(z).dtype
    L = jnp.asarray(L, real)
    k = jnp.pi / L
    x = k * z
    switch = SERIES_SWITCH[jnp.dtype(real).name]
    small = jnp.abs(x) < switch
    s = x * x
    series = SERIES[-1]
    for c in SERIES[-2::-1]:
        series = c + s * series
    xd = jnp.where(small, jnp.ones_like(x), x)                    # the difference's branch, kept finite where unused
    sd = jnp.sin(xd)
    g = jnp.where(small, series, 1.0 / (sd * sd) - 1.0 / (xd * xd))
    shift = jax.lax.complex(jnp.zeros((rows,), real), jnp.pi * jnp.arange(1, rows + 1, dtype=real))
    xs = x[..., None]
    sm, sp = jnp.sin(xs - shift), jnp.sin(xs + shift)
    rest = jnp.sum(1.0 / (sm * sm) + 1.0 / (sp * sp), axis=-1)
    return k * k * (g + rest) - jnp.pi / (L * L)


def weight_matrix(weights):
    """Validate a finite signed float matrix and copy it to C-order little-endian float64."""
    weights = np.asarray(weights)
    if (weights.ndim != 2 or not all(weights.shape) or weights.dtype.kind != "f"
            or not np.isfinite(weights).all()):
        raise ValueError("field_weights requires a nonempty finite float matrix (sources, channels)")
    return np.array(weights, dtype="<f8", order="C", copy=True)


class HollowCylinderField:
    """Fixed-column host tables for a periodic cell of parallel hollow cylinders."""

    def __init__(self, centers, inner_radii, outer_radii, *, L=None, read=None, order=None, near_cells=None,
                 tolerance=NEAR_FAR_TOLERANCE):
        self.centers = np.asarray(centers, np.float64).reshape(-1, 2)
        self.inner_radii = np.asarray(inner_radii, np.float64).reshape(-1)
        self.outer_radii = np.asarray(outer_radii, np.float64).reshape(-1)
        if not (self.centers.shape[0] == self.inner_radii.shape[0] == self.outer_radii.shape[0]):
            raise ValueError("centers, inner_radii and outer_radii describe the same cylinders")
        for name, v in (("centers", self.centers), ("inner_radii", self.inner_radii), ("outer_radii", self.outer_radii)):
            if not np.all(np.isfinite(v)):
                raise ValueError(f"HollowCylinderField: {name} are not all finite")
        if not np.all((self.inner_radii > 0) & (self.outer_radii > self.inner_radii)):
            raise ValueError("every outer radius exceeds its inner radius, which is positive")
        if L is not None:
            L = float(L)
            if not (np.isfinite(L) and L > 0):
                raise ValueError(f"HollowCylinderField: the cell's side L is a positive finite length, got {L!r}")
            if not np.all(self.outer_radii < 0.5 * L):
                raise ValueError(f"HollowCylinderField: an outer radius ({self.outer_radii.max():.6g} m) reaches half the "
                                 f"cell's side ({0.5 * L:.6g} m): the sheath does not fit its nearest-image cell")
        self.L = L
        self.periodic = (self.L is not None, self.L is not None, False)
        if read is None:
            read = "exact" if (L is None or self.centers.shape[0] < NEAR_FAR_MIN_CYLINDERS) else "near_far"
        if read not in READS:
            raise ValueError(f"HollowCylinderField: read is None (the stated rule), 'exact' or 'near_far'; got {read!r}")
        if read == "near_far" and L is None:
            raise ValueError("HollowCylinderField(read='near_far') is refused: the near / far read is the series of a "
                             "periodic cell, and these cylinders have no cell (L is None)")
        if read == "exact" and (order is not None or near_cells is not None):
            raise ValueError("HollowCylinderField: order and near_cells set the near / far read; the exact read takes "
                             "neither")
        if order is not None and not (isinstance(order, (int, np.integer)) and 0 <= order):
            raise ValueError(f"HollowCylinderField: order is a non-negative integer, got {order!r}")
        if near_cells is not None and not (isinstance(near_cells, (int, np.integer)) and 1 <= near_cells):
            raise ValueError(f"HollowCylinderField: near_cells is a positive integer, got {near_cells!r}")
        tolerance = float(tolerance)
        if not (np.isfinite(tolerance) and tolerance > 0):
            raise ValueError(f"HollowCylinderField: tolerance is a positive fraction, got {tolerance!r}")
        self.read = read
        self._forced = (None if order is None else int(order), None if near_cells is None else int(near_cells))
        self.tolerance = tolerance

    @property
    def summation(self):
        """How the field sums the cylinders' images: ``"lattice"`` (a periodic cell, the exact read: every image,
        exactly, by :func:`lattice_regular_part` with :data:`LATTICE_ROWS` rows), ``"lattice_near_far"`` (a periodic
        cell, the near / far read: the near cylinders' closed form plus the per-cell series of the rest,
        :meth:`near_far`) or ``"none"`` (the cylinders alone)."""
        return "none" if self.L is None else READS[self.read]

    def near_far(self):
        """Return the ordinary grid, coefficients and bounds for the reference field."""
        return _build_near_far(self)

    def weighted_near_far(self, weights, *, sketch=()):
        """Return the host far series and dimensionless remainder bounds of the fixed columns.

        Weights are a float matrix (sources, columns) in field source and layout order. Sketch gives the
        layout indices of the key-dependent columns. The returned 'columns' tuple holds the remaining
        layout indices in ascending order. 'coefficients' is C-contiguous complex128 with shape
        (G * G, len(columns), order + 1). The cell axis is ix * G + iy. The last axis holds ascending
        powers of ((x - x0) + i (y - y0)) / cell_size, with positions and cell size in metres.
        Float32 consumers cast these coefficients to complex64. Grid, order and int32 near list are
        those of the ordinary near_far tables.

        'bound' is float64 with shape (G * G, len(columns)). For v_k = W_kc (b_k² - a_k²), the
        complex-series remainder bound is the sum of |v_k| series_tail(rho / d_k, order) / d_k² over
        the far nearest images, plus sum_k |v_k| image_tail_bound(rho, L, order). By positivity it is
        at most max_k |W_kc| times the ordinary bound. Divide by two for iso_P or twelve for aniso_G.
        """
        weights = weight_matrix(weights)
        if weights.shape[0] != len(self.centers):
            raise ValueError("field_weights requires one row per field source, in source order")
        nf = self.near_far()
        columns = tuple(c for c in range(weights.shape[1]) if c not in sketch)
        if columns:
            strengths = (self.outer_radii**2 - self.inner_radii**2)[:, None] * weights[:, columns]
            coefficients, bound = _build_near_far(self, ordinary=nf, strengths=strengths)
        else:
            cells = len(nf["near"])
            coefficients = np.empty((cells, 0, nf["order"] + 1), np.complex128)
            bound = np.empty((cells, 0), np.float64)
        return dict(columns=columns, coefficients=np.ascontiguousarray(coefficients), bound=bound)

def _exact_read(field, dtype):
    """:meth:`HollowCylinderField.device_read` of the exact read: every cylinder at its nearest image, plus every
    other image's tail through :func:`lattice_regular_part` in a cell."""
    import jax
    import jax.numpy as jnp
    from dmipy_analytic.jax.fields import hollow_cylinder_basis
    w = field.outer_radii ** 2 - field.inner_radii ** 2
    periodic = field.L is not None
    arrays = (jnp.asarray(field.centers, dtype), jnp.asarray(field.inner_radii, dtype),
              jnp.asarray(field.outer_radii, dtype), jnp.asarray(-0.5 * w, dtype), jnp.asarray(w / 12.0, dtype),
              jnp.asarray(field.L if periodic else 0.0, dtype))

    def read(arrays, r):
        c, a, b, tP, tA, L = arrays
        r = jnp.asarray(r).astype(c.dtype)
        d = r[:2][None, :] - c
        if periodic:
            d = ((d + 0.5 * L) % L) - 0.5 * L                              # (N, 2): each source's nearest image
        rho_vec = jnp.concatenate([d, jnp.zeros_like(d[:, :1])], axis=-1)
        u = jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], c.dtype), rho_vec.shape)
        F = jnp.sum(hollow_cylinder_basis(rho_vec, u, a, b), axis=0)
        if not periodic:
            return F
        W = lattice_regular_part(jax.lax.complex(d[:, 0], d[:, 1]), L)
        pr, pi_ = jnp.sum(tP * W.real), jnp.sum(tP * W.imag)
        ar, ai = jnp.sum(tA * W.real), jnp.sum(tA * W.imag)
        z0 = jnp.zeros((), c.dtype)
        return F + jnp.stack([z0, pr, -pr, -pi_, z0, z0, ar, -ar, z0, -ai, z0, z0])
    key = ("hollow_cylinder", field.centers.shape[0], field.summation, jnp.dtype(dtype).name)
    return arrays, read, key


def _exact_rms(field, n_points=NEAR_FAR_RMS_POINTS, chunk=64):
    """The exact field's rms per channel over ``n_points`` uniform points of the cell (``default_rng(0)``), float64."""
    import jax
    import jax.numpy as jnp
    P = np.random.default_rng(0).uniform(-0.5 * field.L, 0.5 * field.L, (n_points, 2))
    P = np.concatenate([P, np.zeros((n_points, 1))], 1)
    with _host():
        arrays, read, _ = _exact_read(field, jnp.float64)
        f = jax.jit(jax.vmap(lambda r: read(arrays, r)))
        F = np.concatenate([np.asarray(f(jnp.asarray(P[i:i + chunk]))) for i in range(0, n_points, chunk)])
    return np.sqrt(np.mean(F * F, axis=0))


def _wrap(v, L):
    return v - L * np.round(v / L)


def _build_near_far(field, *, ordinary=None, strengths=None):
    """The host build of :meth:`HollowCylinderField.near_far`, in float64 (JAX on the CPU device)."""
    import jax
    import jax.numpy as jnp
    L = field.L
    c = _wrap(field.centers, L)                                      # every source in [-L/2, L/2]^2
    cz = c[:, 0] + 1j * c[:, 1]
    b = field.outer_radii
    w = b * b - field.inner_radii ** 2
    n = c.shape[0]
    if ordinary is None:
        G = max(1, int(round(L / (2.0 * float(np.mean(b))))))
        cs = L / G
        rho = cs / np.sqrt(2.0)
    else:
        G, cs, rho = ordinary["cells_per_side"], ordinary["cell_size"], ordinary["half_diagonal"]
    x0 = -0.5 * L + (np.arange(G) + 0.5) * cs
    Z0 = (x0[:, None] + 1j * x0[None, :]).ravel()                   # cell id i * G + j, i along x
    if ordinary is None:
        rms = _exact_rms(field)
        tol_abs = field.tolerance * float(np.max(rms))
        max_order = NEAR_FAR_MAX_ORDER if field._forced[0] is None else max(NEAR_FAR_MAX_ORDER, field._forced[0])
        E0 = np.array([image_tail_bound(rho, L, N) for N in range(max_order + 1)])
        wabs = float(np.sum(np.abs(w)))
    else:
        w = strengths

    # the explicit poles: every image c_k + (m + i n) L, |m|, |n| <= 1, within NEAR_FAR_EXPLICIT_RADIUS L of the centre
    shifts = np.array([[m, k] for m in (-1, 0, 1) for k in (-1, 0, 1)])
    img = cz[:, None] + (shifts[None, :, 0] + 1j * shifts[None, :, 1]) * L          # (n, 9)
    inS = complex_abs(img) < NEAR_FAR_EXPLICIT_RADIUS * L
    pole_index = np.full((n, 9), -1, np.int64)
    pole_index[inS] = np.arange(int(inS.sum()))
    poles, pole_w = img[inS], w[np.nonzero(inS)[0]]

    def near_table(width):
        half = b + width * cs + 1e-9 * L
        cand = bucket_periodic_plane(c, half, L, G)
        valid = cand >= 0
        k = np.where(valid, cand, 0)
        dx = _wrap(Z0.real[:, None] - c[k, 0], L)
        dy = _wrap(Z0.imag[:, None] - c[k, 1], L)
        wall = np.hypot(np.maximum(np.abs(dx) - 0.5 * cs, 0.0), np.maximum(np.abs(dy) - 0.5 * cs, 0.0)) - b[k]
        near = valid & (wall <= width * cs)
        if np.any(near & (np.maximum(np.abs(dx), np.abs(dy)) + 0.5 * cs >= 0.5 * L)):
            raise ValueError(f"HollowCylinderField(read='near_far'): at a near width of {width} cells ({G} cells per "
                             f"side) a near cylinder's nearest image is not the same at every point of a cell; the cell "
                             f"of side {L:.6g} m is too small for this near set")
        M = max(1, int(near.sum(1).max()))
        pos = np.argsort(~near, axis=1, kind="stable")[:, :M]
        rows = np.arange(G * G)[:, None]
        table = np.where(near[rows, pos], cand[rows, pos], -1).astype(np.int32)
        return table, M

    def near_poles(table, width):
        ok = table >= 0
        kk = np.where(ok, table, 0)
        sx = np.round((Z0.real[:, None] - c[kk, 0]) / L).astype(np.int64)
        sy = np.round((Z0.imag[:, None] - c[kk, 1]) / L).astype(np.int64)
        own = np.where(ok, pole_index[kk, (sx + 1) * 3 + (sy + 1)], -1)
        if np.any(ok & (own < 0)):
            raise ValueError(f"HollowCylinderField(read='near_far'): at a near width of {width} cells a near cylinder's "
                             f"nearest image lies beyond {NEAR_FAR_EXPLICIT_RADIUS} L of the cell's centre, outside the "
                             f"explicit poles")
        return np.where(ok, own, -1)

    chunk = max(1, int(2 ** 22 // max(n, len(poles))))

    @jax.jit
    def _tail_sums(z0, far):
        dl = z0[:, None] - cz_j[None, :]
        dx = dl.real - L * jnp.round(dl.real / L)
        dy = dl.imag - L * jnp.round(dl.imag / L)
        d = jnp.hypot(dx, dy)
        x = jnp.where(far, rho / jnp.where(far, d, 1.0), 0.0)
        q = jnp.where(far, wabs_j / ((1.0 - x) ** 2 * jnp.where(far, d, 1.0) ** 2), 0.0)
        T = []
        for _ in range(max_order + 2):
            q = q * x
            T.append(jnp.sum(q, axis=1))
        return jnp.stack(T, 1)                                         # T_m, m = 1 .. max_order + 2

    @jax.jit
    def _pole_sums(z0, keep, order_arr):
        dl = z0[:, None] - poles_j[None, :]
        dl = jnp.where(keep, dl, 1.0)
        q = (jnp.where(keep, pw_j / (dl * dl), 0.0) if ordinary is None
             else jnp.where(keep, 1.0 / (dl * dl), 0.0))
        r = -cs / dl
        out = []
        for k in range(order_arr.shape[0]):
            term = (k + 1) * q
            out.append(jnp.sum(term, axis=1) if ordinary is None else term @ pw_j)
            q = q * r
        return jnp.stack(out, axis=-1)

    def bounds(table):
        """(G * G, max_order + 1): the remainder bound of S per cell at every order."""
        out = []
        for s0 in range(0, G * G, chunk):
            t = table[s0:s0 + chunk]
            far = np.ones((t.shape[0], n), bool)
            rr, cc = np.nonzero(t >= 0)
            far[rr, t[rr, cc]] = False
            out.append(np.asarray(_tail_sums(jnp.asarray(Z0[s0:s0 + chunk]), jnp.asarray(far))))
        T = np.concatenate(out)
        N = np.arange(max_order + 1)
        return (N + 2) * T[:, N] - (N + 1) * T[:, N + 1] + wabs * E0[None, :]

    def choose_grid():
        order_f, width_f = field._forced
        widths = [width_f] if width_f is not None else (
            [NEAR_FAR_WIDTH] if order_f is not None else list(range(NEAR_FAR_WIDTH, NEAR_FAR_MAX_WIDTH + 1)))
        tried, chosen = [], None
        for width in widths:
            table, M = near_table(width)
            own = near_poles(table, width)
            B = bounds(table)
            chan = B.max(0) / 2.0                                     # the largest channel bound at every order
            tried.append(dict(near_cells=width, list_length=M, bound_max=chan.tolist()))
            if order_f is not None:
                chosen = (order_f, width, table, M, own, B[:, order_f])
                break
            meets = np.flatnonzero(chan <= tol_abs)
            if meets.size:
                chosen = (int(meets[0]), width, table, M, own, B[:, int(meets[0])])
                break
        if chosen is None:
            raise ValueError(f"HollowCylinderField(read='near_far') is refused: no order up to {NEAR_FAR_MAX_ORDER} "
                             f"brings the largest remainder bound to the tolerance {tol_abs:.3e} ({field.tolerance:g} of "
                             f"the exact field's rms {float(np.max(rms)):.3e}) at near widths "
                             f"{[t['near_cells'] for t in tried]}; the bounds reached at the highest order: "
                             f"{[t['bound_max'][-1] for t in tried]}")
        return chosen, tried

    def weighted_bounds(table, order):
        absolute = np.abs(w)
        images = absolute.sum(axis=0) * image_tail_bound(rho, L, order)
        out = []
        for s0 in range(0, G * G, chunk):
            near = table[s0:s0 + chunk]
            delta = Z0[s0:s0 + chunk, None] - cz
            d = np.hypot(_wrap(delta.real, L), _wrap(delta.imag, L))
            rows, slots = np.nonzero(near >= 0)
            d[rows, near[rows, slots]] = np.inf
            out.append((series_tail(rho / d, order) / d**2) @ absolute + images)
        return np.concatenate(out)

    with _host():
        cz_j = jnp.asarray(cz)
        assert cz_j.device == jax.devices("cpu")[0]
        poles_j, pw_j = jnp.asarray(poles), jnp.asarray(pole_w)
        if ordinary is None:
            wabs_j = jnp.asarray(np.abs(w))
            (order, width, table, M, own, bound), tried = choose_grid()
        else:
            order, width, table = ordinary["order"], ordinary["near_cells"], ordinary["near"]
            own = near_poles(table, width)
            bound = weighted_bounds(table, order)

        # the global part: V(z) = sum_k w_k [P(z - c_k) - (its explicit poles)], analytic in |z| < R_EX L
        Rg = NEAR_FAR_SAMPLE_RADIUS * L
        zs = Rg * np.exp(2j * np.pi * np.arange(NEAR_FAR_SAMPLES) / NEAR_FAR_SAMPLES)

        @jax.jit
        def _global(zs, czk, wk, pik):
            u = zs[:, None] - czk[None, :]
            sx = jnp.round(u.real / L)
            sy = jnp.round(u.imag / L)
            us = u - (sx + 1j * sy) * L                               # the nearest image
            idx = ((sx + 1) * 3 + (sy + 1)).astype(jnp.int32)
            nearest_in = jnp.take_along_axis(jnp.broadcast_to(pik[None], (zs.shape[0],) + pik.shape),
                                             idx[..., None], axis=-1)[..., 0] >= 0
            val = lattice_regular_part(us, L) + jnp.where(nearest_in, 0.0, 1.0 / (us * us))
            for j, (m, k) in enumerate(shifts):
                e = u - (m + 1j * k) * L
                drop = (pik[None, :, j] >= 0) & (idx != j)
                val = val - jnp.where(drop, 1.0 / jnp.where(drop, e * e, 1.0), 0.0)
            return jnp.sum(wk[None, :] * val, axis=1) if ordinary is None else val @ wk

        f = np.zeros((NEAR_FAR_SAMPLES,) + w.shape[1:], complex)
        step = max(1, int(2 ** 21 // NEAR_FAR_SAMPLES))
        for s0 in range(0, n, step):
            f += np.asarray(_global(jnp.asarray(zs), jnp.asarray(cz[s0:s0 + step]), jnp.asarray(w[s0:s0 + step]),
                                    jnp.asarray(pole_index[s0:s0 + step])))
        alpha = np.fft.fft(f, axis=0).T / NEAR_FAR_SAMPLES             # V(Rg t) = sum_p alpha_p t^p
        tau = Z0 / Rg
        if ordinary is not None:
            tau = tau[:, None]
        a = np.broadcast_to(alpha, (G * G,) + alpha.shape).copy()
        deg = NEAR_FAR_SAMPLES - 1
        for i in range(order + 1):                                     # Taylor shift to tau (Knuth 4.6.4)
            for j in range(deg - 1, i - 1, -1):
                a[..., j] += tau * a[..., j + 1]
        coef = a[..., :order + 1] * (cs / Rg) ** np.arange(order + 1)

        # the explicit poles per cell, but each near cylinder's nearest image
        for s0 in range(0, G * G, chunk):
            o = own[s0:s0 + chunk]
            keep = np.ones((o.shape[0], len(poles)), bool)
            rr, cc = np.nonzero(o >= 0)
            keep[rr, o[rr, cc]] = False
            coef[s0:s0 + chunk] += np.asarray(_pole_sums(jnp.asarray(Z0[s0:s0 + chunk]), jnp.asarray(keep),
                                                         jnp.zeros(order + 1)))
    if ordinary is not None:
        return coef, bound
    assert (table.dtype, coef.dtype, bound.dtype, rms.dtype) == (
        np.dtype("int32"), np.dtype("complex128"), np.dtype("float64"), np.dtype("float64")
    )
    table_bytes = int(table.size * 4 + coef.size * 8)
    return dict(order=int(order), near_cells=int(width), cells_per_side=G, cell_size=cs, half_diagonal=rho,
                list_length=int(M), near=table, coefficients=coef, bound=bound, rms=rms, tolerance_abs=tol_abs,
                bound_max=float(bound.max() / 2.0), table_bytes=table_bytes, widths=tried,
                explicit_poles=int(len(poles)))
