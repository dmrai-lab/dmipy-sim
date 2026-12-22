"""The CPU-independent exp / expm1: accurate to a few ulps, and the same bits on every machine."""
from hashlib import sha256

import numpy as np

import pytest

from dmipy_sim.math.portable import (
    abs2, complex_abs, complex_mul, ordered_sum, portable_exp, portable_expm1, portable_geomspace, portable_log,
    portable_log1p,
)


def _inputs():
    """A fixed set of float64 arguments, each formed by one correctly rounded operation, so every machine has them."""
    return np.concatenate([np.arange(-745 * 64, 709 * 64 + 1) / 64.0,          # the whole range, dyadic steps
                           np.arange(-8192, 8193) / 16384.0,                     # the reduced interval and beyond
                           np.arange(1, 4001) * 1e-3, -np.arange(1, 4001) * 1e-3,  # non-dyadic arguments
                           np.arange(1, 1001) * 1e-12, -np.arange(1, 1001) * 1e-12])


#: sha256 of the float64 bytes of portable_exp / portable_expm1 on _inputs(): the bits every CPU must reproduce.
EXP_SHA256 = "85bbec05aafc3db48b5e9de94e309f59beefe8d94dfb0f97e0d6baa8903a3e35"
EXPM1_SHA256 = "c703c8a8bf15bf9e584816783e48f9464aaf147bb28f4f6acb335510144577db"


def test_portable_exp_bits_are_the_recorded_ones():
    assert sha256(portable_exp(_inputs()).tobytes()).hexdigest() == EXP_SHA256


def test_portable_expm1_bits_are_the_recorded_ones():
    assert sha256(portable_expm1(_inputs()).tobytes()).hexdigest() == EXPM1_SHA256


def test_portable_exp_is_within_two_ulps_of_numpy():
    x = _inputs()
    ref = np.exp(x)
    ok = ref > np.finfo(np.float64).tiny                       # normal results: an ulp is the spacing there
    assert np.all(np.abs(portable_exp(x)[ok] - ref[ok]) <= 2.0 * np.spacing(ref[ok]))


def test_portable_expm1_is_within_five_ulps_of_numpy():
    x = _inputs()
    ref = np.expm1(x)
    ok = ref != 0.0
    assert np.all(np.abs(portable_expm1(x)[ok] - ref[ok]) <= 5.0 * np.spacing(np.abs(ref[ok])))


def test_portable_exp_edges():
    x = np.array([0.0, -np.inf, np.inf, np.nan, 710.0, -746.0])
    y = portable_exp(x)
    assert y[0] == 1.0 and y[1] == 0.0 and y[2] == np.inf and np.isnan(y[3]) and y[4] == np.inf and y[5] == 0.0
    z = portable_expm1(np.array([0.0, -np.inf, 1e-300, -1e-20]))
    assert z[0] == 0.0 and z[1] == -1.0 and z[2] == 1e-300 and z[3] == -1e-20


def test_portable_log_is_within_three_ulps_of_numpy():
    x = np.concatenate([np.ldexp(np.arange(1, 4097, dtype=np.float64), -6), np.ldexp(1.0, np.arange(-1022, 1024)),
                        np.arange(1, 4001) * 1e-3, [np.finfo(np.float64).max, 1.0 + 2.0 ** -52, 1.0 - 2.0 ** -53]])
    ref = np.log(x)
    ok = ref != 0.0
    assert portable_log(1.0) == 0.0
    assert np.all(np.abs(portable_log(x)[ok] - ref[ok]) <= 3.0 * np.spacing(np.abs(ref[ok])))


def test_portable_log1p_keeps_increments_lost_by_adding_one():
    x = np.array([-0.75, -0.5, -2.0**-54, 0.0, 2.0**-54, 1.0, 31.0, 2.0**53])
    ref = np.log1p(x)
    actual = portable_log1p(x)
    np.testing.assert_array_equal(actual[2:5], x[2:5])
    assert np.all(np.abs(actual - ref) <= 3 * np.spacing(np.abs(ref)))


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan, 1e-310])
def test_portable_log_refuses_what_it_does_not_take(bad):
    with pytest.raises(ValueError, match="positive normal"):
        portable_log(bad)


def test_portable_geomspace_is_numpys_grid_to_rounding_with_exact_ends():
    for hi in (2.0, 185.0, 1850.0, 1e6):
        g = portable_geomspace(1.0, hi, 256)
        assert g[0] == 1.0 and g[-1] == hi and np.all(np.diff(g) > 0)
        np.testing.assert_allclose(g, np.geomspace(1.0, hi, 256), rtol=1e-14)


def test_ordered_sum_pairs_adjacent_values_and_keeps_an_odd_tail():
    large = float(2**54)
    values = np.array([[large, 2.0], [1.0, 3.0], [-large, 5.0], [-1.0, 7.0], [9.0, 11.0]])
    np.testing.assert_array_equal(ordered_sum(values), [9.0, 28.0])
    np.testing.assert_array_equal(ordered_sum(values.T, axis=1), [9.0, 28.0])
    np.testing.assert_array_equal(ordered_sum(values[:0]), [0.0, 0.0])


def test_complex_mul_matches_numpy_on_random_components():
    rng = np.random.default_rng(128)
    # Dominant products keep the componentwise ULP comparison meaningful even
    # when NumPy's kernel contracts a product and the sum or difference.
    a = rng.uniform(1, 2, (1024, 1)) + 1j * rng.uniform(1, 2, (1024, 1))
    b = rng.uniform(1, 2, (1, 4)) + 1j * rng.uniform(-0.0625, 0.0625, (1, 4))
    actual, expected = complex_mul(a, b), np.multiply(a, b)
    np.testing.assert_array_max_ulp(actual.real, expected.real, maxulp=1)
    np.testing.assert_array_max_ulp(actual.imag, expected.imag, maxulp=1)


def test_complex_mul_rounds_products_before_cancellation():
    # The exact real part is -2**-54. Rounding (1 + e)*(1 - e) first makes it zero.
    e = 2.0 ** -27
    assert complex_mul(complex(1 + e, 1), complex(1 - e, 1)) == 2j
    rng = np.random.default_rng(129)
    parts = rng.integers(-(2**24), 2**24, size=(4, 4096)) * 2.0 ** -24
    a, b = parts[0] + 1j * parts[1], parts[2] + 1j * parts[3]
    # The products and sums of these dyadic inputs all fit in 53 bits.
    np.testing.assert_array_equal(complex_mul(a, b), np.multiply(a, b))


def test_abs2_matches_numpy_real_squares_and_sum():
    rng = np.random.default_rng(130)
    components = rng.uniform(-2, 2, size=(4096, 2))
    z = components[:, 0] + 1j * components[:, 1]
    expected = np.square(components).sum(axis=-1)
    np.testing.assert_array_equal(abs2(z), expected)
    np.testing.assert_array_equal(abs2([3 + 4j, -1j, 0]), [25, 1, 0])


def test_complex_abs_is_within_one_ulp_of_numpy():
    rng = np.random.default_rng(131)
    exponent = rng.integers(-1020, 1020, size=8192)
    real, imag = np.ldexp(rng.uniform(-1, 1, size=(2, exponent.size)), exponent)
    z = real + 1j * imag
    # NumPy's complex abs kernel can be two ulps from the reference magnitude.
    np.testing.assert_array_max_ulp(complex_abs(z), np.hypot(real, imag), maxulp=1)


def test_complex_abs_scales_at_float64_limits():
    unit = np.ldexp(1.0, [-1074, -1022, -600, 0, 600, 1020])
    z = np.empty(unit.shape, dtype=np.complex128)
    z.real, z.imag = 3 * unit, 4 * unit
    np.testing.assert_array_equal(complex_abs(z), 5 * unit)
    maximum = np.finfo(np.float64).max
    assert complex_abs(complex(maximum, np.nextafter(0.0, 1.0))) == maximum
    assert complex_abs(complex(maximum, maximum)) == np.inf
    assert complex_abs(complex(np.inf, np.nan)) == np.inf
    assert np.isnan(complex_abs(complex(np.nan, 0.0)))
    assert not np.signbit(complex_abs(complex(-0.0, -0.0)))
