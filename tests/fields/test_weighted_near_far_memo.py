"""The weighted near / far tables are built once per process for the same content, never per object.

A second call with a new field object of equal content does no build (builds are counted, no clock); one changed bit of
any input the function reads (a source's centre or radius, the cell side, the weight matrix, the sketch columns) is a
miss; the kept result equals a fresh build byte for byte and is read-only.
"""
import numpy as np
import pytest

import dmipy_sim.fields.hollow_cylinder as hc
from dmipy_sim.fields.hollow_cylinder import HollowCylinderField, clear_near_far_cache


def _inputs(n=600, seed=0):
    rng = np.random.default_rng(seed)
    L = 60e-6
    centres = rng.uniform(-0.5 * L, 0.5 * L, (n, 2))
    outer = np.full(n, 0.5e-6)
    inner = 0.7 * outer
    weights = rng.normal(size=(n, 6))
    return centres, inner, outer, L, weights


def _field(centres, inner, outer, L):
    return HollowCylinderField(centres, inner, outer, L=L, read="near_far")


@pytest.fixture
def builds(monkeypatch):
    """Count the weighted builds (ordinary tables are not counted)."""
    clear_near_far_cache()
    count = {"n": 0}
    real = HollowCylinderField._weighted_near_far_uncached

    def counted(self, weights, sketch):
        count["n"] += 1
        return real(self, weights, sketch)

    monkeypatch.setattr(HollowCylinderField, "_weighted_near_far_uncached", counted)
    yield count
    clear_near_far_cache()


def test_equal_content_new_object_hits_and_bytes_equal(builds):
    c, a, b, L, w = _inputs()
    first = _field(c, a, b, L).weighted_near_far(w, sketch=(5,))
    second = _field(c.copy(), a.copy(), b.copy(), L).weighted_near_far(w.copy(), sketch=(5,))
    assert builds["n"] == 1
    for k in ("coefficients", "bound"):
        assert first[k].tobytes() == second[k].tobytes()
        assert not second[k].flags.writeable
    assert first["columns"] == second["columns"] == (0, 1, 2, 3, 4)
    clear_near_far_cache()
    fresh = _field(c, a, b, L).weighted_near_far(w, sketch=(5,))
    for k in ("coefficients", "bound"):
        assert first[k].tobytes() == fresh[k].tobytes()


def _bump(x):
    x = x.copy()
    x.flat[0] = np.nextafter(x.flat[0], np.inf)
    return x


@pytest.mark.parametrize("what", ["centres", "inner", "outer", "L", "weights", "sketch"])
def test_one_changed_bit_rebuilds(builds, what):
    c, a, b, L, w = _inputs()
    _field(c, a, b, L).weighted_near_far(w, sketch=(5,))
    sketch = (5,)
    if what == "centres":
        c = _bump(c)
    elif what == "inner":
        a = _bump(a)
    elif what == "outer":
        b = _bump(b)
    elif what == "L":
        L = float(np.nextafter(L, np.inf))
    elif what == "weights":
        w = _bump(w)
    else:
        sketch = (4,)
    _field(c, a, b, L).weighted_near_far(w, sketch=sketch)
    assert builds["n"] == 2


def test_at_most_two_results_kept(builds):
    c, a, b, L, w = _inputs()
    f = _field(c, a, b, L)
    for i in range(3):
        f.weighted_near_far(w + i, sketch=(5,))
    assert len(hc._weighted_cache) == 2
    f.weighted_near_far(w, sketch=(5,))  # evicted: rebuilt
    assert builds["n"] == 4
