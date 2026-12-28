"""A file whose waters move at different diffusivities, on a geometry that walks them all at one: refused by name on every
route, never walked at one of the two; a pool no walker reaches does not count, and the reached one's own value is walked."""
import dataclasses

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_replay.sequences import pgse
from dmipy_sim import Compartments, Pool, walk
from dmipy_sim.spec.build import as_geometry, spec_of, walked_diffusivity
from tests._envelope import walk_envelope

FAST, SLOW = 2.5e-9, 0.7e-9


def _file(geometry, outside=FAST, inside=SLOW, seeded=("extra", "intra")):
    """The spec of ``geometry`` with each water's own D and the pools the walkers start in."""
    spec = spec_of(geometry, id="two-waters")
    value = {"extra": outside, "intra": inside}
    return dataclasses.replace(spec, pools=[dataclasses.replace(p, D=value[p.name]) for p in spec.pools],
                               seeding=dataclasses.replace(spec.seeding, pools=[p.id for p in spec.pools if p.name in seeded]))


def _cylinders(kappa=None):
    return d.PackedCylinders([2e-6], [[0.0, 0.0]], 6e-6, permeability=kappa)


def _walk(spec, n=1500):
    return walk(spec, n_walkers=n, T_max=2e-3, block_h=1e-3, seed=1, envelope=walk_envelope(), require_gpu=False, n_probe=200, raw_subset=n)


@pytest.mark.parametrize("geometry", [_cylinders(), _cylinders(1e-5), d.PackedSpheres([2e-6], [[0.0, 0.0, 0.0]], 6e-6),
                                      d.PermeableSlab1D(1e-5, 1e-5)], ids=["closed", "leaking", "spheres", "slab"])
def test_two_diffusivities_on_a_walk_at_one_are_refused_with_both_values(geometry):
    spec = _file(geometry)
    for route in (lambda: as_geometry(spec), lambda: _walk(spec),
                  lambda: d.simulate(10, FAST, pgse([[1, 0, 0]], 5e-3, 1e-2, bvalues=[1e8]), spec, require_gpu=False)):
        with pytest.raises(ValueError, match=r"different diffusivities .*extra 2\.5e-09.*intra 7e-10"):
            route()


def test_a_leaking_wall_counts_the_pool_no_walker_starts_in():
    with pytest.raises(ValueError, match="different diffusivities"):
        as_geometry(_file(_cylinders(1e-5), seeded=("extra",)))


@pytest.mark.parametrize("seeded, D", [("extra", FAST), ("intra", SLOW)])
def test_closed_walls_and_one_seeded_pool_walk_at_that_pools_own_value(seeded, D):
    w = _walk(_file(_cylinders(), seeded=(seeded,)))
    assert w.diffusivity == pytest.approx(D)
    z = np.asarray(w.raw_positions, float)[:, -1, 2] - np.asarray(w.raw_positions, float)[:, 0, 2]   # the free axis
    n = len(z)
    assert (z ** 2).mean() / (2 * 2e-3) == pytest.approx(D, rel=5 * np.sqrt(2 / n))


def test_equal_values_a_single_precision_copy_and_a_pool_at_rest_pass():
    for outside, inside in ((SLOW, SLOW), (float(np.float32(SLOW)), SLOW), (SLOW, 0.0), (None, SLOW)):
        spec = _file(_cylinders(), outside, inside)
        assert walked_diffusivity(spec, as_geometry(spec)) == pytest.approx(SLOW)
    spec = _file(_cylinders(), None, None)
    assert walked_diffusivity(spec, as_geometry(spec)) is None


def test_a_geometry_that_steps_each_pool_at_its_own_value_passes():
    pools = Compartments(extra=Pool(D=FAST), intra=Pool(D=SLOW), myelin=Pool(D=0.0))
    cell = d.PackedMyelinatedCylinders([1.4e-6], [0.7], np.zeros((1, 2)), 6e-6, N_max=1, compartments=pools)
    spec = spec_of(cell, id="sheathed")
    assert walked_diffusivity(spec, as_geometry(spec)) is None
