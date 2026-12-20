"""Oracles of the bound-pool absorption lineshapes (``dmipy_sim.engine.mt``).

Convention under test: the offset ``delta`` is an ANGULAR frequency (rad/s), ``G`` is in seconds and
``integral G d(delta) = 1`` over the two-sided axis; the saturation rate is ``W = pi omega1^2 G``.

Independent oracles, none of which reuses the implementation's quadrature:

* Lorentzian and Gaussian: closed forms written out here.
* Super-Lorentzian: a direct orientation integral by ``scipy.integrate.quad`` in the polar angle (the
  implementation integrates in ``u = cos(theta)``), and the published time-domain form
  ``g(t) = int_0^1 exp(-(t/T2)^2 (3 z^2 - 1)^2 / 8) dz`` (Asslander et al., arXiv:2107.11000, Eq. 8),
  whose Fourier cosine transform is the lineshape.
"""
import numpy as np
import pytest
from scipy import integrate

from dmipy_sim.engine import mt

T2B = 12e-6  # s, the bound-pool T2 of white matter (order of the Morrison-Henkelman fits)


def _sl_direct(delta, T2):
    """Super-Lorentzian by quad over theta in (0, pi/2), breakpoint at the magic angle."""
    def f(th):
        a = abs(3 * np.cos(th) ** 2 - 1)
        if a < 1e-12:
            return 0.0
        Tp = T2 / a
        return np.sin(th) * np.sqrt(2 / np.pi) * Tp * np.exp(-2 * (delta * Tp) ** 2)
    magic = np.arccos(1 / np.sqrt(3))
    return sum(integrate.quad(f, a, b, limit=400, epsabs=0, epsrel=1e-11)[0]
               for a, b in [(0, magic), (magic, np.pi / 2)])


def test_lorentzian_closed_form():
    d = np.array([0.0, 1e3, 2 * np.pi * 5e3, 1e6])
    want = (T2B / np.pi) / (1 + (d * T2B) ** 2)
    np.testing.assert_allclose(mt.lorentzian_lineshape(d, T2B), want, rtol=1e-13)


def test_gaussian_closed_form():
    d = np.array([0.0, 1e4, 2 * np.pi * 5e3, 1e5])
    want = T2B / np.sqrt(2 * np.pi) * np.exp(-((d * T2B) ** 2) / 2)
    np.testing.assert_allclose(mt.gaussian_lineshape(d, T2B), want, rtol=1e-13)


@pytest.mark.parametrize("name", ["lorentzian", "gaussian"])
def test_normalisation_closed_lineshapes(name):
    fn = getattr(mt, name + "_lineshape")
    half = integrate.quad(lambda x: fn(x, T2B), 0, np.inf, epsabs=0, epsrel=1e-10, limit=500)[0]
    assert abs(2 * half - 1) < 1e-8


@pytest.mark.parametrize("hz", [1e3, 2e3, 5e3, 1e4, 5e4])
def test_super_lorentzian_matches_direct_orientation_integral(hz):
    d = 2 * np.pi * hz
    got = float(mt.super_lorentzian_lineshape(d, T2B))
    assert got == pytest.approx(_sl_direct(d, T2B), rel=1e-8)


def test_super_lorentzian_is_the_published_time_domain_form_transformed():
    # G(w) = (1/pi) int_0^inf g(t) cos(w t) dt, g from Asslander et al. Eq. 8 (t in units of T2).
    def g(t):
        return integrate.quad(lambda z: np.exp(-(t / T2B) ** 2 * (3 * z * z - 1) ** 2 / 8), 0, 1)[0]
    w = 2 * np.pi * 5e3
    tmax = 40 * T2B
    # the transform is an oscillatory tail integral; the g(t) ~ t^-1/2 tail is integrated by quad's weight
    head = integrate.quad(lambda t: g(t) * np.cos(w * t), 0, tmax, limit=2000)[0]
    tail = integrate.quad(lambda t: g(t), tmax, 4000 * T2B, weight="cos", wvar=w, limit=2000)[0]
    assert (head + tail) / np.pi == pytest.approx(float(mt.super_lorentzian_lineshape(w, T2B)), rel=2e-3)


def test_super_lorentzian_even_positive_decreasing_outside_cutoff():
    d = 2 * np.pi * np.array([1e3, 2e3, 4e3, 8e3, 16e3])
    g = mt.super_lorentzian_lineshape(d, T2B)
    assert np.all(g > 0) and np.all(np.diff(g) < 0)
    np.testing.assert_array_equal(mt.super_lorentzian_lineshape(-d, T2B), g)


def test_super_lorentzian_cutoff_extrapolation():
    # below the cutoff: finite, even, continuous with the integral at the cutoff; stated, not exact.
    wc = 2 * np.pi * 1e3
    inside = np.linspace(-0.99, 0.99, 9) * wc
    g = mt.super_lorentzian_lineshape(inside, T2B)
    assert np.all(np.isfinite(g)) and np.all(g > 0)
    np.testing.assert_allclose(g, g[::-1], rtol=1e-12)
    assert float(mt.super_lorentzian_lineshape(0.0, T2B)) > float(mt.super_lorentzian_lineshape(wc, T2B))
    eps = 1e-6 * wc
    assert float(mt.super_lorentzian_lineshape(wc - eps, T2B)) == pytest.approx(_sl_direct(wc, T2B), rel=1e-4)


def test_super_lorentzian_normalisation_and_extrapolation_deficit():
    # (a) the orientation integral itself is normalised: true core (log-singular, by quad) + outside + tail = 1;
    # (b) the extrapolated lineshape differs from it only by the stated core: the spline's area is less than
    #     the true core's, the whole deficit (measured 0.052 of 1 at T2b = 12 us, 1 kHz) being that core.
    wc = 2 * np.pi * 1e3
    true_core = integrate.quad(lambda x: _sl_direct(x, T2B), 0, wc, limit=400, epsrel=1e-6)[0]
    outer = integrate.quad(lambda x: _sl_direct(x, T2B), wc, 50 * wc, limit=400, epsrel=1e-9)[0]
    tail = _sl_direct(50 * wc, T2B) * 50 * wc  # G ~ w^-2 beyond, so int_W^inf = G(W) W
    assert abs(2 * (true_core + outer + tail) - 1) < 1e-3
    core = integrate.quad(lambda x: mt.super_lorentzian_lineshape(x, T2B), 0, wc)[0]
    deficit = 2 * (true_core - core)
    assert 0 < deficit < 0.08
    assert abs(2 * (core + outer + tail) - 1) == pytest.approx(deficit, abs=2e-3)


def test_saturation_rate():
    w1 = 2 * np.pi * 100.0
    d = 2 * np.pi * 5e3
    for name, fn in [("lorentzian", mt.lorentzian_lineshape), ("gaussian", mt.gaussian_lineshape),
                     ("super_lorentzian", mt.super_lorentzian_lineshape)]:
        assert float(mt.saturation_rate(d, w1, T2B, lineshape=name)) == pytest.approx(
            np.pi * w1 ** 2 * float(fn(d, T2B)), rel=1e-13)


@pytest.mark.parametrize("call, match", [
    (lambda: mt.lorentzian_lineshape(1e3, 0.0), "T2b"),
    (lambda: mt.gaussian_lineshape(1e3, -1e-5), "T2b"),
    (lambda: mt.super_lorentzian_lineshape(1e3, np.nan), "T2b"),
    (lambda: mt.super_lorentzian_lineshape(0.0, T2B, cutoff_hz=0.0), "cutoff_hz"),
    (lambda: mt.super_lorentzian_lineshape(1e3, T2B, cutoff_hz=-1.0), "cutoff_hz"),
    (lambda: mt.saturation_rate(1e3, 1.0, T2B, lineshape="voigt"), "voigt"),
    (lambda: mt.saturation_rate(1e3, -1.0, T2B, lineshape="gaussian"), "omega1"),
])
def test_refusals_by_name(call, match):
    with pytest.raises(ValueError, match=match):
        call()
