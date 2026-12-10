"""The CPU-independent exp / expm1: accurate to a few ulps, and the same bits on every machine."""
from hashlib import sha256

import numpy as np

from dmipy_sim.math.portable import portable_exp, portable_expm1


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
