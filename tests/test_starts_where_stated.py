"""``walk(spec)`` starts the water in the pools ``seeding.pools`` states, or refuses by name (``seeding_pools_unavailable``).

Every single and packed round form that a spec builds is asked for every choice of its pools. The starts are judged by their
PLACE against the radii of the spec, not by the walk's own labels. A cylinder or sphere with a layer round it started all its
water in the core whatever the spec asked, one with water outside started it inside, and a sheathed cylinder in all three."""
from itertools import combinations

import numpy as np
import pytest

from dmipy_replay.spec.substrate import SpecError, SubstrateSpec
from dmipy_sim import walk
from dmipy_sim.engine.physics import seed_keys
from dmipy_sim.geometry.base import placement
from dmipy_sim.spec import geometry_from_spec
from dmipy_sim.spec.build import refuse_other_starts
from dmipy_sim.spec.walk import plan_position_integrals, walk_cost
from tests._envelope import walk_envelope

UM = 1e-6
NAMES = ("extra", "intra", "myelin")
BOX = 20 * UM
CENTRES = [[-5 * UM, -5 * UM, 0.0], [5 * UM, 5 * UM, 0.0]]
#: walls from the outermost in: (radius, inside pool, outside pool)
ONE, LAYER, SHEATH = [(3 * UM, 1, 0)], [(6 * UM, 0, None), (3 * UM, 1, 0)], [(3.5 * UM, 2, 0), (2 * UM, 1, 2)]
FORMS = {f"{kind}-{name}": (kind, walls, packed)
         for kind in ("cylinder", "sphere")
         for name, walls, packed in (("alone", ONE, False), ("core-and-layer", LAYER, False), ("packed", ONE, True))}
FORMS |= {"cylinder-sheath": ("cylinder", SHEATH, False), "cylinder-sheath-packed": ("cylinder", SHEATH, True)}


def _choices(form):
    pools = sorted({p for _, i, o in FORMS[form][1] for p in (i, o) if p is not None})
    return [list(c) for n in range(1, len(pools) + 1) for c in combinations(pools, n)]


CASES = [(form, pools) for form in FORMS for pools in _choices(form)]
#: the choices a form that stands alone can walk; a packed one walks them all
ALONE = {"cylinder-alone": [1], "sphere-alone": [1], "cylinder-core-and-layer": [1], "sphere-core-and-layer": [1],
         "cylinder-sheath": [0, 1, 2]}


def _spec(form, pools):
    kind, walls, packed = FORMS[form]
    none = {"in_to_out": 0.0, "out_to_in": 0.0}
    side = {"inside": 0.0, "outside": 0.0}
    ids = sorted({p for _, i, o in walls for p in (i, o) if p is not None})
    axis = {"axis": [0, 0, 1]} if kind == "cylinder" else {}
    shape = lambda r: ({"instances": {"centers": CENTRES, "radii": [r, r]}} if packed else {"radius": r}) | axis
    free = "open" if kind == "cylinder" else "periodic"
    return SubstrateSpec.from_dict({
        "id": f"substrate/{form}", "substrate_spec_version": "0.1", "description": form,
        "domain": {"box_min": [-BOX / 2] * 3, "box_max": [BOX / 2] * 3, "surface_relaxivity": 0.0,
                   "boundary": ["periodic", "periodic", free] if packed else ["open"] * 3},
        "pools": [{"id": i, "name": NAMES[i], "D": 2e-9, "water_fraction": 1.0} for i in ids],
        "walls": [{"name": f"wall-{n}", "surface": {"kind": kind, **shape(r)}, "inside_pool": i, "outside_pool": o,
                   "permeability": none, "surface_relaxivity": side, "mt_reactivity": side}
                  for n, (r, i, o) in enumerate(walls)],
        "seeding": {"pools": pools, "rule": "uniform_by_volume", "weights": "water_fraction", "positions": None},
        "validity": {"smallest_feature": min(r for r, _, _ in walls), "tiers": ["gradient"]},
        "frame": {"axis": [0.0, 0.0, 1.0]}, "provenance": {"source": "file"}})


def _pools_by_place(form, x):
    """The pool of each place ``x`` (n, 3), from the walls' radii alone."""
    kind, walls, packed = FORMS[form]
    axes = 2 if kind == "cylinder" else 3
    pool = np.zeros(len(x), int)
    for r, inside, _ in walls:                                        # the outermost first: an inner wall overrules it
        for centre in CENTRES if packed else [[0.0, 0.0, 0.0]]:
            y = np.asarray(x, float)[:, :axes] - np.asarray(centre)[:axes]
            if packed:
                y = (y + BOX / 2) % BOX - BOX / 2
            pool[np.linalg.norm(y, axis=1) < r] = inside
    return pool


@pytest.mark.parametrize("form,pools", CASES, ids=[f"{f}-{''.join(map(str, p))}" for f, p in CASES])
def test_the_water_starts_in_the_stated_pools_or_the_walk_is_refused(form, pools):
    spec = _spec(form, pools)
    geometry = geometry_from_spec(spec)
    starts = np.asarray(placement(geometry, 2048, seed_keys(3)[1], 0)[0])
    found = set(_pools_by_place(form, starts))
    if form not in ALONE or pools == ALONE[form]:
        refuse_other_starts(spec, geometry)
        assert found == set(pools)
    else:
        assert found != set(pools), "the refusal must have a reason"
        for door in (walk, walk_cost):
            with pytest.raises(SpecError, match="^seeding_pools_unavailable: "):
                door(spec, n_walkers=64, T_max=1e-3, envelope=walk_envelope())


def test_the_walk_that_is_let_through_starts_where_it_says():
    for form in ("sphere-core-and-layer", "cylinder-sheath"):
        w = walk(_spec(form, ALONE[form]), n_walkers=512, T_max=1e-3, envelope=walk_envelope(), seed=1)
        starts = np.asarray(w.position_coeffs)[..., 0, :].reshape(-1, 3)
        assert set(_pools_by_place(form, starts)) == set(ALONE[form])


def test_the_idealised_route_refuses_it_too():
    plan = dict(entries=[dict(kind="instant", time_s="0"), dict(kind="instant", time_s="0.001")], anchor_s="0")
    with pytest.raises(SpecError, match="^seeding_pools_unavailable: "):
        plan_position_integrals(_spec("sphere-alone", [0]), "0.001", plan)


def test_the_refusal_names_both_waters_and_the_way_out():
    spec = _spec("cylinder-core-and-layer", [0])
    with pytest.raises(SpecError, match=r"pool 0 \(extra\), and PermeableShell starts it in pool 1 \(intra\).*periodic box"):
        refuse_other_starts(spec, geometry_from_spec(spec))


def test_a_curved_tube_an_ellipsoid_a_slab_and_plates_start_one_water():
    from dataclasses import replace

    from dmipy_sim.geometry import Box1D, CurvedCylinder, CurvedMyelinatedCylinder, Ellipsoid, PermeableSlab1D
    from dmipy_sim.spec import spec_of

    line = np.linspace([0.0, 0.0, 0.0], [0.0, 0.0, 20 * UM], 20)
    for geometry, own, other in ((CurvedMyelinatedCylinder(line, 1 * UM, 1.5 * UM, pool="myelin"), [2], [0, 2]),
                                 (CurvedCylinder(line, 1 * UM), [1], [0]), (Ellipsoid((1 * UM, 2 * UM, 3 * UM)), [1], [0]),
                                 (PermeableSlab1D(10 * UM, 1e-5), [1], [0]), (Box1D(5 * UM), [1], [0, 1])):
        spec = spec_of(geometry)
        assert spec.seeding.pools == own
        refuse_other_starts(spec, geometry)
        starts = np.asarray(placement(geometry, 512, seed_keys(3)[1], 0)[0])
        assert set(np.asarray(geometry.start_pool_ids(starts)).tolist()) == set(own)
        with pytest.raises(SpecError, match="^seeding_pools_unavailable: "):
            refuse_other_starts(replace(spec, seeding=replace(spec.seeding, pools=other)), geometry)
