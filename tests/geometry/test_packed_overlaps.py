"""Refusals and sub-resolution diagnostics for packed cells."""
import warnings

import numpy as np
import pytest
from dmipy_replay.spec.substrate import SpecError, SubstrateSpec, load_spec

from dmipy_sim import (
    Compartments,
    PackedCylinders,
    PackedMyelinatedCylinders,
    PackedSpheres,
    Pool,
    SphereUnion,
)
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.geometry._boundary import bounce_budget
from dmipy_sim.geometry.packing import packed_clearance
from dmipy_sim.spec.build import geometry_from_spec, spec_of
from dmipy_sim.spec.validation import validate

D = 2e-9


def _compartments():
    return Compartments(intra=Pool(D=D), extra=Pool(D=D), myelin=Pool(D=0.0))


# ---------------------------------------------------------------------------
# the refusal, at the constructors
# ---------------------------------------------------------------------------

def test_overlapping_pair_across_the_periodic_boundary_is_refused():
    """Two cylinders near opposite edges whose minimum-image distance is below r1 + r2: the pair the
    periodic images make across the boundary is refused by name, with its overlap in metres."""
    L = 20e-6
    centers = np.array([[L / 2 - 1e-6, 0.0], [-L / 2 + 1e-6, 0.0]])   # minimum-image distance 2e-6
    radii = np.array([2e-6, 2e-6])                                     # the walls need 4e-6
    with pytest.raises(ValueError, match="PackedCylinders") as e:
        PackedCylinders(radii, centers, L)
    msg = str(e.value)
    assert "1 object pair overlaps" in msg
    assert "objects 0 and 1" in msg
    assert "overlap 2.000e-06 m" in msg


def test_overlapping_pair_of_unequal_radii_is_refused():
    """A pair of unequal radii: the refusal names the pair and the overlap, not just the narrowest gap."""
    L = 20e-6
    radii = np.array([1e-6, 3e-6])
    centers = np.array([[0.0, 0.0], [3.5e-6, 0.0]])                    # 3.5e-6 < 1e-6 + 3e-6
    with pytest.raises(ValueError, match="PackedCylinders") as e:
        PackedCylinders(radii, centers, L)
    msg = str(e.value)
    assert "objects 0 and 1" in msg
    assert "overlap 5.000e-07 m" in msg


def test_three_spheres_of_which_two_overlap_are_refused():
    """Three spheres, two of them overlapping: the count is one pair, the overlapping pair is named and
    the innocent third sphere is not."""
    L = 20e-6
    radii = np.array([1e-6, 1e-6, 1e-6])
    centers = np.array([[0.0, 0.0, 0.0], [1.5e-6, 0.0, 0.0], [0.0, 8e-6, 0.0]])
    with pytest.raises(ValueError, match="PackedSpheres") as e:
        PackedSpheres(radii, centers, L)
    msg = str(e.value)
    assert "1 object pair overlaps" in msg
    assert "objects 0 and 1" in msg
    assert "overlap 5.000e-07 m" in msg
    assert "objects 0 and 2" not in msg and "objects 1 and 2" not in msg


def test_object_overlapping_its_own_periodic_image_is_refused():
    """One cylinder wider than half the cell overlaps its own periodic image; the pair is listed as such."""
    with pytest.raises(ValueError, match="PackedCylinders") as e:
        PackedCylinders(np.array([11e-6]), np.array([[0.0, 0.0]]), 20e-6)
    assert "object 0 against its own periodic image" in str(e.value)
    assert "overlap 2.000e-06 m" in str(e.value)


def test_refusal_lists_the_first_ten_pairs_and_the_count():
    """Six coincident cylinders make 15 overlapping pairs: the message states the count, lists the first
    ten and says how many more there are."""
    radii = np.full(6, 1e-6)
    centers = np.zeros((6, 2))
    with pytest.raises(ValueError, match="PackedCylinders") as e:
        PackedCylinders(radii, centers, 20e-6)
    msg = str(e.value)
    assert "15 object pairs overlap" in msg
    assert "first ten:" in msg
    assert "and 5 more" in msg


def test_bounce_budget_refuses_a_negative_gap_by_name():
    """The budget a negative clear gap used to floor silently at 2 is refused where it is read."""
    with pytest.raises(ValueError, match="min_gap"):
        bounce_budget(1e-6, 1e-10, -3e-6, 1.7e-7)


def test_exact_contact_uses_the_bounce_cap():
    geom = PackedCylinders([2**-19, 2**-19], [[0., 0.], [2**-18, 0.]], 2**-14)
    assert geom.min_gap == 0
    assert geom.gap_report.n_below == 0
    assert geom.bounce_loop.budget == 32


# ---------------------------------------------------------------------------
# the refusal, where a cell enters through a spec
# ---------------------------------------------------------------------------

def _spec_dict_with_centers(centers):
    """The spec dict of a valid two-cylinder cell, its stated centres replaced."""
    radii = np.array([2e-6, 2e-6])
    good = np.array([[0.0, 0.0], [8e-6, 0.0]])
    spec = spec_of(PackedCylinders(radii, good, 20e-6))
    d = spec.to_dict()
    for wall in d["walls"]:
        if wall["surface"].get("instances"):
            wall["surface"]["instances"]["centers"] = [list(c) + [0.0] for c in centers]
    return d


def test_spec_with_stated_overlapping_centres_is_refused_at_the_door():
    """A specification that states overlapping centres is refused by name at validate(), and building a
    geometry from it refuses too."""
    d = _spec_dict_with_centers([[0.0, 0.0], [3e-6, 0.0]])             # 3e-6 < 2e-6 + 2e-6
    spec = SubstrateSpec.from_dict(d)
    with pytest.raises(SpecError, match="object 0.*object 1"):
        validate(spec)
    with pytest.raises(SpecError, match="object 0.*object 1"):
        geometry_from_spec(spec)


def test_stored_overlapping_substrate_is_refused(tmp_path):
    spec = SubstrateSpec.from_dict(_spec_dict_with_centers([[0.0, 0.0], [1e-6, 0.0]]))
    path = tmp_path / "overlap.sub.json"
    path.write_text(spec.to_json())
    with pytest.raises(SpecError, match="wall 'objects' object 0.*object 1.*3.000e-06 m"):
        geometry_from_spec(load_spec(path))


def test_spec_of_a_valid_cell_still_validates():
    """The door accepts what the constructor accepted: a valid cell's spec round-trips."""
    radii = np.array([2e-6, 2e-6])
    centers = np.array([[0.0, 0.0], [8e-6, 0.0]])
    spec = spec_of(PackedCylinders(radii, centers, 20e-6))
    validate(SubstrateSpec.from_dict(spec.to_dict()))
    g = geometry_from_spec(SubstrateSpec.from_dict(spec.to_dict()))
    assert isinstance(g, PackedCylinders)


def test_mixed_cell_cross_surface_overlap_is_refused():
    """A myelinated cylinder's outer wall and a plain cylinder's wall are separate tables bounding the same
    outside water: an overlap between them is refused, at the constructor and at the spec door."""
    inner = np.array([1e-6, 2e-6])
    g_ratios = np.array([0.5, 1.0])                                    # outer radii 2e-6 and 2e-6
    centers = np.array([[0.0, 0.0], [3e-6, 0.0]])                       # outer walls overlap by 1e-6
    with pytest.raises(ValueError, match="PackedMyelinatedCylinders") as e:
        PackedMyelinatedCylinders(inner, g_ratios, centers, 20e-6, N_max=4, compartments=_compartments())
    assert "objects 0 and 1" in str(e.value)
    assert "overlap 1.000e-06 m" in str(e.value)

    good = np.array([[0.0, 0.0], [10e-6, 0.0]])
    cell = PackedMyelinatedCylinders(inner, g_ratios, good, 20e-6, N_max=4, compartments=_compartments())
    d = spec_of(cell).to_dict()
    sheath = next(w for w in d["walls"] if w["name"] == "sheath")
    membrane = next(w for w in d["walls"] if w["name"] == "membrane")
    membrane["surface"]["instances"]["centers"][0] = list(sheath["surface"]["instances"]["centers"][0])
    with pytest.raises(SpecError, match="wall 'sheath' object 0 and wall 'membrane' object 0"):
        validate(SubstrateSpec.from_dict(d))


def test_inner_wall_inside_its_own_outer_wall_is_not_an_overlap():
    """Every myelinated cylinder's axolemma lies inside its own sheath -- a naive all-walls check would
    refuse every such cell. A thin-sheath cell builds, unwarned."""
    inner = np.array([1e-6, 1e-6])
    g_ratios = np.array([0.999, 0.5])
    centers = np.array([[0.0, 0.0], [10e-6, 0.0]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cell = PackedMyelinatedCylinders(inner, g_ratios, centers, 20e-6, N_max=4, compartments=_compartments())
        validate(spec_of(cell))
    assert cell.gap_report.n_below == 0
    assert not [x for x in w if "clear gap" in str(x.message)]


# ---------------------------------------------------------------------------
# sub-resolution gaps: accepted and stated
# ---------------------------------------------------------------------------

def test_subresolution_gap_is_accepted_and_stated():
    """A positive gap below what float32 coordinates resolve in the cell is accepted: the constructor warns
    with the count and the narrowest, and records the report on the cell."""
    L = 20e-6
    res = L * 2.0 ** -24
    gap = 1e-15
    radii = np.array([2e-6, 2e-6])
    centers = np.array([[0.0, 0.0], [4e-6 + gap, 0.0]])
    with pytest.warns(UserWarning, match="below what float32 coordinates resolve") as w:
        geom = PackedCylinders(radii, centers, L)
    assert len(w) == 1
    assert "1 object pair has" in str(w[0].message)
    assert geom.gap_report.resolution == res
    assert geom.gap_report.n_below == 1
    assert geom.gap_report.narrowest == pytest.approx(gap, rel=1e-6, abs=0)
    assert geom.min_gap == pytest.approx(gap, rel=1e-6, abs=0)
    with pytest.warns(UserWarning, match="below what float32 coordinates resolve"):
        rebuilt = geometry_from_spec(SubstrateSpec.from_json(spec_of(geom).to_json()))
    # the spec holds float32 centres, which turn this 1e-15 m gap into a rounding-sized overlap: contact, not refusal
    assert rebuilt.gap_report.n_below == geom.gap_report.n_below
    assert rebuilt.min_gap == 0.0


def test_subresolution_report_counts_every_pair_and_the_narrowest():
    """Three cylinders with two sub-resolution contacts: the report counts both and names the narrower."""
    L = 20e-6
    radii = np.array([2e-6, 2e-6, 2e-6])
    centers = np.array([[0.0, 0.0], [4e-6 + 1e-15, 0.0], [0.0, 4e-6 + 5e-13]])
    with pytest.warns(UserWarning, match="2 object pairs have"):
        geom = PackedCylinders(radii, centers, L)
    assert geom.gap_report.n_below == 2
    assert geom.gap_report.narrowest == pytest.approx(1e-15, rel=1e-6, abs=0)


@pytest.mark.parametrize("factor", [1, 4])
def test_gap_at_or_above_the_resolution_is_not_stated(factor):
    """A gap at or above the resolution yields an empty report."""
    L = 2.0**-14
    res = L * 2.0 ** -24
    radius = 2.0**-19
    radii = [radius, radius]
    centers = [[0.0, 0.0], [2 * radius + factor * res, 0.0]]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        geom = PackedCylinders(radii, centers, L)
    assert geom.gap_report.n_below == 0
    assert geom.gap_report.narrowest is None
    assert not [x for x in w if "clear gap" in str(x.message)]


def _outside_every_cylinder(pos, centers, radii, L):
    """Whether every kept position lies outside every cylinder (minimum image)."""
    for k in range(len(radii)):
        dq = pos[:, :2] - centers[k]
        dq -= L * np.round(dq / L)
        if np.any(np.sum(dq * dq, axis=1) < radii[k] ** 2):
            return False
    return True


def _stated_not_silent(msgs, count, what):
    """Whether a walk that spent ``count`` steps on ``what`` said so by name."""
    return count == 0 or any(m.startswith(f"{count} walker-steps {what}") for m in msgs)


def test_no_walker_crosses_a_subresolution_contact():
    """Every saved position of walkers started near a 1e-15 m contact stays outside both sealed walls."""
    L = 20e-6
    gap = 1e-15
    radii = np.array([2e-6, 2e-6])
    centers = np.array([[0.0, 0.0], [4e-6 + gap, 0.0]])
    with pytest.warns(UserWarning, match="below what float32 coordinates resolve"):
        geom = PackedCylinders(radii, centers, L, pool="extra")
    assert geom.bounce_loop.budget == 32
    geom.count_walls = True

    # Start on both sides of the contact, in the narrow corridor between the walls.
    ys = np.linspace(1e-7, 1e-6, 32)
    r0 = np.concatenate([np.column_stack([np.full(32, 2e-6), ys, np.zeros(32)]),
                         np.column_stack([np.full(32, 2e-6), -ys, np.zeros(32)])])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        walk = _walk_geometry(len(r0), D, geom, 4e-3, 4e-4, seed=0, require_gpu=False,
                              r0=r0, raw_subset=len(r0))
    msgs = [str(x.message) for x in w]
    assert walk.work["n_hits"] > 0                 # the walkers really met the walls at the contact
    assert walk.work["n_crossings"] == 0           # not one crossing was granted
    pos = np.asarray(walk.raw_positions, np.float64).reshape(-1, 3)
    assert _outside_every_cylinder(pos, centers, radii, L)   # no walker got inside either object
    assert _stated_not_silent(msgs, walk.work["exhausted_steps"], "exhausted the bounce budget")
    assert _stated_not_silent(msgs, walk.illegal_crossings, "were refused")


def test_exhaustion_near_a_subresolution_contact_is_reported_without_wall_counting():
    gap = 1e-15
    with pytest.warns(UserWarning, match="below what float32 coordinates resolve"):
        geom = PackedCylinders([2e-6, 2e-6], [[0., 0.], [4e-6 + gap, 0.]], 20e-6, pool="extra")
    # Starts in the narrow external corridor. One bounce leaves path untested.
    r0 = np.column_stack([np.full(16, 2e-6), np.linspace(1e-7, 5e-7, 16), np.zeros(16)])
    with pytest.warns(RuntimeWarning, match=r"\d+ walker-steps exhausted the bounce budget of 1") as caught:
        walk = _walk_geometry(len(r0), D, geom, 2e-4, 1e-4, seed=0, require_gpu=False, r0=r0, bounce_budget=1)
    exhausted = walk.work["exhausted_steps"]
    assert exhausted > 0
    assert any(str(item.message).startswith(f"{exhausted} walker-steps") for item in caught)
    assert walk.work["n_hits"] is None


def test_sphere_union_overlaps_are_not_touched():
    """An intersecting sphere union builds from its spec without a clearance warning."""
    centers = np.array([[0.0, 0.0, 0.0], [1e-6, 0.0, 0.0]])   # radii 2e-6: half of each sphere inside the other
    radii = np.array([2e-6, 2e-6])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        union = SphereUnion(centers, radii, pool="intra", feature_radius=1e-6)
        assert isinstance(geometry_from_spec(spec_of(union)), SphereUnion)
    assert not [x for x in w if "clear gap" in str(x.message)]


def test_ten_thousand_objects_use_one_tree(monkeypatch):
    import scipy.spatial

    sizes = []

    class TracedTree(scipy.spatial.cKDTree):
        def __init__(self, data, **kwargs):
            sizes.append(len(data))
            super().__init__(data, **kwargs)

    monkeypatch.setattr(scipy.spatial, "cKDTree", TracedTree)
    L = 1e-3
    axis = (np.arange(100) + 0.5) * (L / 100) - L / 2
    centers = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    minimum, report = packed_clearance("grid", centers, np.full(len(centers), 4e-6), L)
    assert sizes == [10_000]
    assert minimum == pytest.approx(2e-6, rel=1e-12, abs=0)
    assert report.n_below == 0


# ---------------------------------------------------------------------------
# every other way a cell enters: producers, drivers, spaces that are not periodic
# ---------------------------------------------------------------------------

def _mixed_spec_dict(sheathed_centers):
    """The spec dict of a valid cell of one myelinated and one plain cylinder (three walls), the centres of
    the myelinated cylinder's walls replaced."""
    inner = np.array([1e-6, 2e-6])
    cell = PackedMyelinatedCylinders(inner, np.array([0.5, 1.0]), np.array([[0.0, 0.0], [10e-6, 0.0]]), 20e-6,
                                     N_max=4, compartments=_compartments())
    d = spec_of(cell).to_dict()
    for wall in d["walls"]:
        if wall["name"] in ("axolemma", "sheath"):
            wall["surface"]["instances"]["centers"] = [list(sheathed_centers[0]) + [0.0]]
    return d


def test_packed_request_refuses_a_packer_that_returns_an_overlap(monkeypatch):
    """The producer builds its geometry through the constructor, so a placement that overlaps is refused
    there and never returned as a spec."""
    from dmipy_sim.spec import producers

    def overlapping(radii, target_vf=None, seed=0, max_attempts=0):
        return np.array([[0.0, 0.0], [3e-6, 0.0]]), 20e-6, 0.1

    monkeypatch.setattr(producers, "_PACKERS", {"cylinder": (overlapping, PackedCylinders),
                                                "sphere": (overlapping, PackedSpheres)})
    law = {"law": "gamma_quantile", "cv": 0.0, "r_mean": 2e-6, "water_floor": 1e-7}
    with pytest.raises(ValueError, match="PackedCylinders: 1 object pair overlaps"):
        producers.packed_request("cylinder", 2, law, 0.1)


def test_densified_request_with_a_valid_gap_still_builds():
    """The densified path holds its gap, so its snapshots are accepted (the gap here is above float32 resolution)."""
    from dmipy_sim.spec.producers import packed_request
    law = {"law": "gamma_quantile", "cv": 0.0, "r_mean": 2e-6, "water_floor": 1e-7}
    spec = packed_request("cylinder", 40, law, 0.65, method="densify", min_gap=2e-8, seed=1)
    assert spec.validity.min_gap >= 2e-8
    validate(spec)


def test_walk_of_a_spec_with_an_overlap_is_refused_before_walking():
    """``walk(spec)`` is a way in too: it validates the spec before any seeding or walking."""
    from dmipy_replay import envelope_of
    from dmipy_sim.spec.walk import walk
    spec = SubstrateSpec.from_dict(_spec_dict_with_centers([[0.0, 0.0], [3e-6, 0.0]]))
    with pytest.raises(SpecError, match="1 object pair overlaps"):
        walk(spec, 100, 1e-3, envelope=envelope_of("connectom", max_refocusing_pulses=1))


def test_spec_refusal_says_what_to_change():
    spec = SubstrateSpec.from_dict(_spec_dict_with_centers([[0.0, 0.0], [3e-6, 0.0]]))
    with pytest.raises(SpecError, match="Move the centres of the named objects apart"):
        validate(spec)


def test_mixed_spec_overlap_between_sheathed_and_plain_walls_is_refused_at_every_door():
    """A stored spec of a myelinated and a plain cylinder whose outer walls overlap: refused by validate, by
    geometry_from_spec and by the spec_of door of a driver."""
    from dmipy_sim.spec.build import as_geometry
    d = _mixed_spec_dict([[6.5e-6, 0.0]])        # outer radius 2e-6 against the plain one at 10e-6 (r 2e-6): 3e-6 apart
    spec = SubstrateSpec.from_dict(d)
    for door in (validate, geometry_from_spec, as_geometry):
        with pytest.raises(SpecError, match="wall 'sheath' object 0 and wall 'membrane' object 0"):
            door(spec)


def test_object_larger_than_its_cell_overlaps_its_own_image_in_a_spec():
    d = _spec_dict_with_centers([[0.0, 0.0], [10e-6, 0.0]])
    for wall in d["walls"]:
        if wall["surface"].get("instances"):
            wall["surface"]["instances"]["radii"] = [11e-6, 1e-6]   # 2 x 11e-6 > the cell side of 20e-6
    with pytest.raises(SpecError, match="object 0 against its own periodic image"):
        validate(SubstrateSpec.from_dict(d))


def test_spec_of_a_cell_that_is_not_periodic_has_no_images():
    """Objects 2 um from opposite faces overlap through the periodic image only. In a periodic cell that is
    refused; in a cell whose in-plane faces are not periodic there is no image, and the spec is accepted."""
    d = _spec_dict_with_centers([[-9e-6, 0.0], [9e-6, 0.0]])   # 18e-6 apart, image distance 2e-6 < r + r
    with pytest.raises(SpecError, match="1 object pair overlaps"):
        validate(SubstrateSpec.from_dict(d))
    d["domain"]["boundary"] = ["reflect", "reflect", "open"]
    validate(SubstrateSpec.from_dict(d))
    d["domain"]["boundary"] = ["reflect", "reflect", "open"]
    d["walls"][0]["surface"]["instances"]["centers"] = [[-1e-6, 0.0, 0.0], [1e-6, 0.0, 0.0]]
    with pytest.raises(SpecError, match="1 object pair overlaps"):
        validate(SubstrateSpec.from_dict(d))


def test_touching_and_nearly_touching_cells_stay_valid():
    """Exact contact (gap 0) and a gap well above float32 resolution build without a refusal, and their specs
    validate. A gap of 5e-9 m in a 20 um cell is above 20e-6 x 2^-24 = 1.2e-12 m, so no warning either."""
    L = 20e-6
    radii = np.array([2e-6, 2e-6])
    for gap in (0.0, 5e-9):
        centers = np.array([[0.0, 0.0], [4e-6 + gap, 0.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            geom = PackedCylinders(radii, centers, L)
        assert geom.min_gap == pytest.approx(gap, abs=1e-15)
        validate(spec_of(geom))


def test_touching_myelinated_cell_derives_a_finite_bounce_budget():
    """Outer walls in exact contact (min_gap 0): the sheathed-cylinder budget is the capped one, not an overflow
    of a step divided by a zero passage."""
    from dmipy_sim.geometry.myelin import concentric_bounce_budget
    inner = np.array([1e-6, 1e-6])
    cell = PackedMyelinatedCylinders(inner, np.array([0.5, 0.5]), np.array([[0.0, 0.0], [4e-6, 0.0]]), 20e-6,
                                     N_max=2, compartments=_compartments())
    assert cell.min_gap == pytest.approx(0.0, abs=1e-15)
    assert concentric_bounce_budget(inner, inner * 2.0, 1e-10, 0.0, 1e-7) == 32


def test_overlap_beyond_float32_rounding_is_refused_but_rounding_alone_is_not():
    """An overlap of ten resolutions is refused; one of a tenth of a resolution (what float32 rounding of the
    centres makes of a contact) is read as contact."""
    L = 20e-6
    res = L * 2.0 ** -24
    radii = np.array([2e-6, 2e-6])
    with pytest.raises(ValueError, match="1 object pair overlaps"):
        PackedCylinders(radii, np.array([[0.0, 0.0], [4e-6 - 10 * res, 0.0]]), L)
    with pytest.warns(UserWarning, match="below what float32 coordinates resolve"):
        geom = PackedCylinders(radii, np.array([[0.0, 0.0], [4e-6 - 0.1 * res, 0.0]]), L)
    assert geom.min_gap == 0.0
