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


def _sl_log_distance(delta, T2):
    """Independent reference: quad in the logarithm of the distance from the magic angle (handles the singularity)."""
    u0 = 1 / np.sqrt(3)
    x0 = np.log(1 / (delta * T2))

    def f(s, side):
        x = np.exp(s)
        Tp = T2 / abs(3 * (u0 + side * x) ** 2 - 1)
        return np.sqrt(2 / np.pi) * Tp * np.exp(-2 * (delta * Tp) ** 2) * x
    tot = 0.0
    for side, span in ((-1, u0), (1, 1 - u0)):
        pts = [x0 + k for k in (-5, 0, 5) if np.log(1e-13) < x0 + k < np.log(span)]
        tot += integrate.quad(f, np.log(1e-13), np.log(span), args=(side,), limit=800, epsabs=0, epsrel=1e-11,
                              points=pts or None)[0]
    return tot


def test_super_lorentzian_area_is_the_stated_deficit():
    # area = 1 - (orientation average of the Gaussian core areas) + (spline core): pinned against direct integration
    # of the implemented lineshape (core by quad, outside by the independent integral, tail G ~ w^-2 beyond 50 wc).
    wc = 2 * np.pi * 1e3
    area = mt.super_lorentzian_area(T2B)
    assert area == pytest.approx(0.947963401749, abs=1e-6)  # documented: 0.948 at T2b = 12 us, 1 kHz
    core = integrate.quad(lambda x: mt.super_lorentzian_lineshape(x, T2B), 0, wc, epsabs=0, epsrel=1e-12)[0]
    outer = integrate.quad(lambda x: _sl_direct(x, T2B), wc, 50 * wc, limit=400, epsrel=1e-10)[0]
    tail = _sl_direct(50 * wc, T2B) * 50 * wc
    # the Gaussian mixture's tail is not delta^-2 exactly, hence the loose tolerance on the direct sum
    assert 2 * (core + outer + tail) == pytest.approx(area, abs=2e-3)
    assert mt.super_lorentzian_area(T2B, cutoff_hz=0) == 1.0


def test_super_lorentzian_area_varies_with_T2b_and_cutoff():
    a = [mt.super_lorentzian_area(T2B, cutoff_hz=c) for c in (250.0, 1e3, 4e3)]
    assert all(0.5 < x < 1 for x in a) and a[0] != a[1] != a[2]
    assert mt.super_lorentzian_area(2 * T2B) != pytest.approx(mt.super_lorentzian_area(T2B), abs=1e-3)


def test_raw_integral_supported_range_accuracy():
    # relative 1e-6 against the log-distance reference from the stated minimum up
    for x in (mt.SUPER_LORENTZIAN_RAW_MIN_DT, 1e-6, 1e-3):
        d = x / T2B
        got = float(mt.super_lorentzian_lineshape(d, T2B, cutoff_hz=0))
        assert got == pytest.approx(_sl_log_distance(d, T2B), rel=1e-6)


def test_raw_refused_below_supported_range_and_at_zero():
    d = 0.5 * mt.SUPER_LORENTZIAN_RAW_MIN_DT / T2B
    with pytest.raises(ValueError, match="supported only"):
        mt.super_lorentzian_lineshape(d, T2B, cutoff_hz=0)
    with pytest.raises(ValueError, match="supported only"):
        mt.super_lorentzian_lineshape(np.array([1e5, 0.0]), T2B, cutoff_hz=0)
    with pytest.raises(ValueError, match="cutoff_hz"):  # a cutoff whose spline nodes fall below the range
        mt.super_lorentzian_lineshape(1e5, T2B, cutoff_hz=1e-12)


def test_saturation_rate_forwards_cutoff_and_raw():
    w1, d = 2 * np.pi * 100.0, 2 * np.pi * 400.0  # inside the default 1 kHz core
    default = float(mt.saturation_rate(d, w1, T2B, lineshape="super_lorentzian"))
    narrow = float(mt.saturation_rate(d, w1, T2B, lineshape="super_lorentzian", cutoff_hz=200.0))
    assert default != pytest.approx(narrow, rel=1e-3)
    assert narrow == pytest.approx(np.pi * w1 ** 2 * float(mt.super_lorentzian_lineshape(d, T2B, cutoff_hz=200.0)), rel=1e-13)
    raw = float(mt.saturation_rate(d, w1, T2B, lineshape="super_lorentzian", cutoff_hz=0))
    assert raw == pytest.approx(np.pi * w1 ** 2 * _sl_direct(d, T2B), rel=1e-8)
    with pytest.raises(ValueError, match="supported only"):
        mt.saturation_rate(0.0, w1, T2B, lineshape="super_lorentzian", cutoff_hz=0)
    with pytest.raises(TypeError, match="takes no options"):
        mt.saturation_rate(d, w1, T2B, lineshape="gaussian", cutoff_hz=0)


def test_citation_is_the_three_author_paper():
    doc = mt.__doc__
    assert "Morrison C, Stanisz G, Henkelman RM" in doc and "1995;108:103-113" in doc
    assert "Morrison C, Henkelman RM. J Magn Reson B 1995;108:103" not in doc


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
    (lambda: mt.super_lorentzian_area(-1.0), "T2b"),
    (lambda: mt.super_lorentzian_lineshape(1e3, T2B, cutoff_hz=-1.0), "cutoff_hz"),
    (lambda: mt.saturation_rate(1e3, 1.0, T2B, lineshape="voigt"), "voigt"),
    (lambda: mt.saturation_rate(1e3, -1.0, T2B, lineshape="gaussian"), "omega1"),
])
def test_refusals_by_name(call, match):
    with pytest.raises(ValueError, match=match):
        call()
