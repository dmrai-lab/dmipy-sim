"""Elementary functions and products whose float64 bits do not depend on the CPU.

NumPy dispatches ``np.exp`` / ``np.expm1`` on float64 to a kernel chosen at import from the CPU's SIMD features
(an AVX-512 kernel where the CPU has it, another elsewhere). Each is accurate to about an ulp, but they are not the
same function: the same input gives a different last bit on different machines. A pack header that records per-walker
sums of such values (the contact tier's ``surface_quantisation_sums``) then differs in its bytes between machines.

The functions here use only operations IEEE 754 rounds correctly (``+``, ``-``, ``*``, ``/``, ``rint``, ``ldexp``,
``frexp``, ``sqrt``), in one fixed order, each a separate NumPy call so no compiler can fuse two of them. Their bits
are therefore the same on every CPU and every SIMD width. Measured against a 200-bit reference: ``portable_exp``
within 1.1 ulp over the float64 range, ``portable_expm1`` within 4 ulps. ``portable_log`` (positive normal arguments)
is within a few ulps of NumPy's.
"""
import numpy as np

# Cody-Waite split of ln 2 (fdlibm's): LN2_HI has 32 significant bits, so k * LN2_HI is exact for |k| < 2^21.
_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_INV_LN2 = 1.44269504088896338700e+00
#: The reduced argument's bound, ln 2 / 2: the Taylor series below is used on |r| <= _R_MAX only.
_R_MAX = 0.34657359027997264
#: Beyond these the float64 result is inf / 0 (exp(709.79) > max float64; exp(-745.14) < half the smallest subnormal).
_X_OVER = 709.782712893384
_X_UNDER = -745.1332191019412
#: Taylor coefficients 1/n!, n = 2..13. The truncation r^14 / 14! is 4e-18 at |r| = ln 2 / 2, below half an ulp of 1.
_COEFFS = tuple(1.0 / float(np.prod(np.arange(1, n + 1, dtype=np.float64))) for n in range(2, 14))


def _expm1_reduced(r):
    """``exp(r) - 1`` for ``|r| <= ln 2 / 2``, by the Taylor series in Horner's form, highest order first."""
    p = np.full_like(r, _COEFFS[-1])
    for c in reversed(_COEFFS[:-1]):
        p = np.add(np.multiply(p, r), c)
    p = np.add(np.multiply(p, r), 1.0)
    return np.multiply(p, r)


def portable_exp(x):
    """``exp(x)`` in float64 with the same bits on every CPU (module docstring). NaN gives NaN, ``-inf`` gives 0."""
    x = np.asarray(x, np.float64)
    xc = np.clip(x, _X_UNDER - 1.0, _X_OVER + 1.0)                     # keeps k finite and inside int32
    k = np.rint(np.multiply(xc, _INV_LN2))
    r = np.subtract(np.subtract(xc, np.multiply(k, _LN2_HI)), np.multiply(k, _LN2_LO))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        k_int = np.nan_to_num(k).astype(np.int32)
        out = np.ldexp(np.add(_expm1_reduced(r), 1.0), k_int)
        out = np.where(x > _X_OVER, np.inf, np.where(x < _X_UNDER, 0.0, out))
    return np.where(np.isnan(x), np.nan, out)


def portable_expm1(x):
    """``exp(x) - 1`` in float64 with the same bits on every CPU: the series itself where ``|x| <= ln 2 / 2``, so a
    small ``x`` keeps its relative precision, and ``portable_exp(x) - 1`` beyond, where nothing cancels."""
    x = np.asarray(x, np.float64)
    small = np.abs(x) <= _R_MAX
    with np.errstate(over="ignore", invalid="ignore"):
        near = _expm1_reduced(np.where(small, x, 0.0))
        far = np.subtract(portable_exp(np.where(small, 0.0, x)), 1.0)
    return np.where(small, near, far)


#: sqrt(1/2): the mantissa of a log argument is moved into [sqrt(1/2), sqrt(2)), where the series below converges fastest.
_SQRT_HALF = 0.7071067811865476
#: The atanh series' coefficients 1/(2n+1), n = 1..13: the truncation s^29 / 29 is below 1e-23 at |s| = 3 - 2 sqrt(2).
_LOG_COEFFS = tuple(1.0 / (2 * n + 1) for n in range(1, 14))


def portable_log(x):
    """``log(x)`` in float64 with the same bits on every CPU (module docstring), for positive normal ``x`` (anything
    else is refused by name): ``x = m 2^e`` by ``frexp`` (exact) with ``m`` in ``[sqrt(1/2), sqrt(2))``, then ``log m = 2
    atanh(s)``, ``s = (m - 1) / (m + 1)``, by its series in Horner's form, and ``e ln 2`` by the Cody-Waite split."""
    x = np.asarray(x, np.float64)
    if not np.all(np.isfinite(x) & (x >= np.finfo(np.float64).tiny)):
        raise ValueError("portable_log takes finite positive normal float64 arguments")
    m, e = np.frexp(x)
    low = m < _SQRT_HALF
    m = np.where(low, np.multiply(m, 2.0), m)                     # exact: a power-of-two scaling
    e = np.where(low, e - 1, e).astype(np.float64)
    s = np.divide(np.subtract(m, 1.0), np.add(m, 1.0))
    s2 = np.multiply(s, s)
    p = np.full_like(s, _LOG_COEFFS[-1])
    for c in reversed(_LOG_COEFFS[:-1]):
        p = np.add(np.multiply(p, s2), c)
    log_m = np.multiply(np.multiply(s, 2.0), np.add(np.multiply(p, s2), 1.0))
    return np.add(np.multiply(e, _LN2_HI), np.add(np.multiply(e, _LN2_LO), log_m))


def portable_log1p(x):
    """Return log(1 + x) for finite x > -1, including increments smaller than one ulp of 1."""
    x = np.asarray(x, np.float64)
    y = np.add(1.0, x)
    log_y = portable_log(y)
    correction = np.where(x < 1.0, np.subtract(x, np.subtract(y, 1.0)), np.subtract(1.0, np.subtract(y, x)))
    return np.add(log_y, np.divide(correction, y))


def portable_geomspace(lo, hi, n):
    """``n`` points from ``lo`` to ``hi`` (both positive), equally spaced in the logarithm, with the same bits on every
    CPU (``np.geomspace``'s ``log`` / ``power`` move with NumPy's SIMD dispatch): ``lo exp(i / (n - 1) log(hi / lo))``
    by :func:`portable_log` and :func:`portable_exp`, the two ends ``lo`` and ``hi`` exactly."""
    lo, hi, n = float(lo), float(hi), int(n)
    if n < 2:
        raise ValueError(f"portable_geomspace needs at least two points; got {n}")
    span = float(np.subtract(portable_log(np.float64(hi)), portable_log(np.float64(lo))))
    t = np.divide(np.arange(n, dtype=np.float64), float(n - 1))
    out = np.multiply(portable_exp(np.multiply(t, span)), lo)
    out[0], out[-1] = lo, hi
    return out


def complex_mul(a, b):
    """Multiply broadcastable complex inputs as complex128 with fixed IEEE 754 rounding.

    The real and imaginary parts are ar*br - ai*bi and ar*bi + ai*br. Each product
    rounds separately before the sum or difference, preventing fused multiply-add.
    Overflow and nonfinite inputs follow the componentwise real operations.
    """
    a = np.asarray(a, np.complex128)
    b = np.asarray(b, np.complex128)
    real = np.subtract(np.multiply(a.real, b.real), np.multiply(a.imag, b.imag))
    imag = np.add(np.multiply(a.real, b.imag), np.multiply(a.imag, b.real))
    out = np.empty(np.shape(real), np.complex128)
    out.real = real
    out.imag = imag
    return out[()]


def abs2(z):
    """Return the squared magnitude in float64, with two rounded squares followed by a rounded sum.

    The fixed operation order gives the same bits across SIMD settings. The input
    range is subject to float64 overflow and underflow of the squares and sum.
    """
    z = np.asarray(z, np.complex128)
    return np.add(np.multiply(z.real, z.real), np.multiply(z.imag, z.imag))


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


def ordered_sum(values, axis=0, *, xp=np):
    """Sum float64 values along one axis using a fixed tree of adjacent pairs.

    An unpaired value advances to the next level unchanged. An empty axis sums to zero.
    Pass the array namespace when tracing the same tree with JAX.
    """
    rows = xp.moveaxis(xp.asarray(values, xp.float64), axis, 0)
    if not len(rows):
        return xp.zeros(rows.shape[1:], xp.float64)
    while len(rows) > 1:
        end = len(rows) - len(rows) % 2
        pairs = xp.add(rows[:end:2], rows[1:end:2])
        rows = pairs if end == len(rows) else xp.concatenate((pairs, rows[end:]))
    return rows[0]


def ordered_matmul(a, b):
    """``a @ b`` in float64 with the same bits on every CPU and BLAS: the inner index summed in its own order, ``k = 0,
    1, ..., K - 1``, one multiply and one add per term as separate NumPy calls (a BLAS kernel picks its blocking, its
    FMA use and its thread split by CPU, so ``@`` is not). ``a`` is ``(..., K)``, ``b`` ``(K,)`` or ``(K, M)``."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    K = a.shape[-1]
    if b.ndim not in (1, 2) or b.shape[0] != K:
        raise ValueError(f"ordered_matmul: a {a.shape} and b {b.shape} do not share the inner dimension")
    out = np.zeros(a.shape[:-1] + b.shape[1:])
    for k in range(K):
        out = np.add(out, np.multiply(a[..., k], b[k]) if b.ndim == 1 else np.multiply(a[..., k, None], b[k]))
    return out
