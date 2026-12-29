"""Periodic stated cells, with real-space and reciprocal-space checks."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import j1

from dmipy_analytic.constants import GAMMA
from dmipy_replay.sequences import pgse
from dmipy_replay.spec.substrate import SpecError, SubstrateSpec, Susceptibility
from dmipy_sim.engine._fused import simulate_fused
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.geometry import PackedCylinders
from dmipy_sim.spec import cylinder_lattice, geometry_from_spec, stated_pack, validate
from tests.backends.test_backend_hook import _Still
from tests.conftest import z_family

UM = 1e-6
D = 2e-9
R = UM
SOURCE = "synthetic periodic cell"


def test_stated_cylinders_keep_the_inputs_and_use_the_measured_gap():
    centers = np.array([[0, -2.000000013], [0, 2.0]]) * UM
    radii = [UM, 0.9 * UM]
    sides = np.array([9.0, 6.0]) * UM
    fraction = np.pi * np.dot(radii, radii) / np.prod(sides)
    spec = stated_pack("cylinder", centers, radii, sides, source=SOURCE, packing_fraction=fraction,
                       surface_relaxivity_t2=5e-6, permeability=[1e-6, 2e-6], pool="extra")
    assert spec.provenance == {"source": "stated by the caller", "cite": SOURCE}
    wall = spec.walls[0]
    np.testing.assert_array_equal(np.asarray(wall.surface.instances["centers"])[:, :2], centers)
    np.testing.assert_array_equal(wall.surface.instances["radii"], radii)
    np.testing.assert_array_equal(spec.domain.box_max[:2], sides / 2)
    assert spec.domain.boundary == ["periodic", "periodic", "open"]
    assert spec.seeding.pools == [0]
    assert wall.surface_relaxivity.inside == 5e-6
    geom = geometry_from_spec(spec)
    assert geom.spec == spec
    assert geom.length_scales.min_gap == pytest.approx((0.1 - 0.000000013) * UM)
    assert spec.validity.min_gap == geom.length_scales.min_gap
    assert geom.volume_fraction() == pytest.approx(fraction)
    np.testing.assert_array_equal(geom.permeability_table.values, [[1e-6, 2e-6]])


def test_refuses_overlap_across_y_seam_in_stated_and_stored_cells():
    sides = np.array([9.0, 6.0]) * UM
    spec = stated_pack("cylinder", [[0, -2 * UM], [0, 1.9 * UM]], [R, R], sides, source=SOURCE)
    centers = [[0, -2 * UM], [0, 2.1 * UM]]
    with pytest.raises(ValueError, match=r"objects 0 and 1, overlap 1.000e-07 m"):
        stated_pack("cylinder", centers, [R, R], sides, source=SOURCE)
    wall = spec.walls[0]
    surface = replace(wall.surface, instances={"radii": [R, R], "centers": [c + [0.0] for c in centers]})
    with pytest.raises(SpecError, match=r"object 0 and .*object 1, overlap 1.000e-07 m"):
        validate(replace(spec, walls=[replace(wall, surface=surface)]))


def test_refuses_a_fraction_two_percent_off():
    sides = np.array([8.0, 5.0]) * UM
    fraction = np.pi * R**2 / np.prod(sides)
    with pytest.raises(SpecError, match="packing_fraction.*disagrees"):
        stated_pack("cylinder", [[0, 0]], [R], sides, source=SOURCE, packing_fraction=1.02 * fraction)
    spec = stated_pack("cylinder", [[0, 0]], [R], sides, source=SOURCE, packing_fraction=fraction)
    request = dict(spec.request, packing_fraction=1.02 * fraction)
    with pytest.raises(SpecError, match="packing_fraction.*disagrees"):
        validate(replace(spec, request=request))


def test_rectangular_classifier_and_wall_use_the_y_period():
    import jax.numpy as jnp

    geom = PackedCylinders([R], [[0, 2.4 * UM]], [9 * UM, 6 * UM])
    # The image centre is at -3.6 um, and its upper wall at -2.6 um.
    assert int(geom.classify_position(jnp.array([0, -3.6 * UM, 0]))) == 1
    start = jnp.array([0, -2.56 * UM, 0])
    step = jnp.array([0, -0.1 * UM, 0])
    hit = geom.interact(start, step)
    assert float(hit.r[1]) == pytest.approx(-2.54 * UM, abs=2e-4 * UM)
    # Start on the inside of that same image. The side sentinel must keep it there.
    hit = geom.interact(jnp.array([0, -2.64 * UM, 0]), -step)
    assert float(hit.r[1]) == pytest.approx(-2.66 * UM, abs=2e-4 * UM)


def test_wall_can_hit_the_image_beyond_the_minimum_image_bisector():
    import jax.numpy as jnp

    geom = PackedCylinders([R], [[0, 0]], [2.1 * UM, 6 * UM])
    start = jnp.array([1.051 * UM, 0, 0])
    step = jnp.array([-0.1 * UM, 0, 0])
    assert float(geom.interact(start, step).r[0]) == pytest.approx(1.049 * UM, abs=2e-4 * UM)


def test_lattice_seed_uses_both_periods_and_binned_membership():
    import jax

    for lattice, motif in (("square", 1), ("hexagonal", 2)):
        spec = cylinder_lattice(lattice, R, area_fraction=0.4, repeats=(3, 4), pool="intra")
        geom = geometry_from_spec(spec)
        assert len(geom.radii) == motif * 12
        assert geom.volume_fraction() == pytest.approx(0.4)
        sides = np.asarray(geom.cell_sides)
        starts = np.asarray(geom.init_positions(1024, jax.random.PRNGKey(16)))[:, :2]
        offsets = starts[:, None, :] - geom.centers
        offsets -= sides * np.rint(offsets / sides)
        assert np.all(np.min(np.linalg.norm(offsets, axis=2), axis=1) < R)
        assert np.max(np.abs(starts[:, 1])) > sides[0] / 2


def test_mt_reference_uses_the_rectangular_area():
    from dmipy_sim.engine.mt import equilibrium_bound_fraction

    geom = PackedCylinders([R], [[0, 0]], [9 * UM, 5 * UM], permeability=1e-5)
    kappa, dwell = 1e-5, 0.1
    # In a cell containing one permeable cylinder, both wall faces bind.
    ratio = kappa * dwell * (4 * np.pi * R) / (45 * UM**2)
    assert equilibrium_bound_fraction(geom, kappa, dwell) == pytest.approx(ratio / (1 + ratio))


def test_myelinated_rectangular_spec_refuses_the_square_only_route():
    from dmipy_sim.compartments import Compartments, Pool
    from dmipy_sim.geometry import PackedMyelinatedCylinders

    compartments = Compartments(intra=Pool(D=D), extra=Pool(D=D), myelin=Pool(D=D))
    cell = PackedMyelinatedCylinders([R], [0.75], [[0, 0]], 8 * UM, N_max=2, compartments=compartments)
    spec = cell.spec
    half = [4 * UM, 5 * UM, 4 * UM]
    domain = replace(spec.domain, box_min=[-x for x in half], box_max=half)
    with pytest.raises(SpecError, match="PackedMyelinatedCylinders requires a square periodic cross-section"):
        geometry_from_spec(replace(spec, domain=domain))


def test_native_backend_refuses_rectangular_packed_cell():
    spec = cylinder_lattice("hexagonal", R, spacing=3 * UM)
    with pytest.raises(ValueError, match="backend.*rectangular periodic packed cell"):
        _walk_geometry(4, D, geometry_from_spec(spec), 1e-3, 0.5e-3, tiers=(), backend=_Still())


def test_a_backend_that_declares_unequal_sides_is_given_the_cell():
    """The request holds the cell itself, both sides; what is refused beside it stays refused."""
    from dmipy_sim.engine import backends

    class Sides(_Still):
        name = "sides"
        capabilities = frozenset({backends.RECTANGULAR_CELL})

    assert backends.RECTANGULAR_CELL in backends.JAX_CAPABILITIES
    cell = geometry_from_spec(cylinder_lattice("hexagonal", R, spacing=3 * UM))
    assert cell.rectangular_periodic_cell
    backend = Sides()
    walk = _walk_geometry(4, D, cell, 1e-3, 0.5e-3, tiers=(), backend=backend)
    assert walk.work["backend"] == "sides" and all(r.geometry is cell for r in backend.requests) and backend.requests
    assert cell.cell_sides[0] != cell.cell_sides[1]
    with pytest.raises(ValueError, match="this walk uses the compartment guard, which only"):
        _walk_geometry(4, D, cell, 1e-3, 0.5e-3, tiers=(), backend=Sides(), enforce_compartment=True)


def test_unsupported_field_names_its_packed_cylinder_wall():
    from dmipy_sim.spec.walk import field_raster_plan

    spec = cylinder_lattice("hexagonal", R, spacing=3 * UM)
    pools = [spec.pools[0], replace(spec.pools[1], susceptibility=Susceptibility(1e-6, None, None))]
    spec = replace(spec, pools=pools, validity=replace(spec.validity, tiers=[*spec.validity.tiers, "field"]))
    with pytest.raises(SpecError, match="magnetic.*cylinder.*no field route"):
        field_raster_plan(spec, field_res=0.25 * UM)


def test_phase_integrates_the_unwrapped_y_position():
    geom = PackedCylinders([R], [[3 * UM, 0]], [9 * UM, 6 * UM])
    starts = np.tile([0, 3 * UM, 0], (32, 1))
    seq = pgse([[0, 1, 0]], 0.1e-3, 0.3e-3, gradient_strengths=1.0, n_t=40, slew_rate=np.inf)
    _, positions, _, phase = simulate_fused(len(starts), D, seq, geom, seed=13, r0=starts,
                                           sub_steps=1, require_gpu=False, return_positions="full",
                                           return_walker_signals=True)
    y = positions[..., 1].astype(float)
    assert np.any(y > 3 * UM) and np.any(y < 3 * UM)
    gradient = np.asarray(seq.G_eff[0, :, 1], float)
    # sample i of the gradient is held over the step that ends at position i + 1; the last sample over nothing
    expected = GAMMA * seq.dt * (y[:, 1:] @ gradient[:-1])
    np.testing.assert_allclose(phase[:, 0], expected, atol=1e-6, rtol=0.0)


def _mean_error(samples):
    return samples.mean(axis=0), samples.std(axis=0, ddof=1) / np.sqrt(len(samples))


def _hex_diffusivity(fraction):
    """Dipole and first hexagonal multipole term of the insulating-disc series.

    k_eff/k = 1 - 2f/(1 + f - 5 S6² (sqrt(3)/(2π))⁶ f⁶ + O(f¹²)).
    S6 is sum_(i,j)≠(0,0) (i+j exp(iπ/3))⁻⁶ at unit separation. A uniform
    sample of the conducting phase divides the effective conductivity by 1-f.
    """
    ij = np.indices((17, 17)).reshape(2, -1) - 8
    z = ij[0] + np.exp(1j * np.pi / 3) * ij[1]
    s6 = np.sum(z[z != 0] ** -6).real
    correction = 5 * s6**2 * (np.sqrt(3) / (2 * np.pi))**6 * fraction**6
    return (1 - 2 * fraction / (1 + fraction - correction)) / (1 - fraction)


@pytest.mark.parametrize("fraction", [0.30, 0.55])
def test_hexagonal_long_time_diffusivity_and_cell_replication(fraction):
    spacing = R * np.sqrt(2 * np.pi / (np.sqrt(3) * fraction))
    # At this lag the first reciprocal mode has free decay exp(-8π²/3).
    # The MSD slope uses the ensuing equal lag to remove the cell transient.
    lag = spacing**2 / (2 * D)
    n_sub = int(np.ceil(6 * D * lag / (R / 6)**2))
    n = 1024
    moments = []
    for repeats, seed in [((1, 1), 18), ((3, 2), 25)]:
        spec = cylinder_lattice("hexagonal", R, spacing=spacing, repeats=repeats, pool="extra")
        walk = _walk_geometry(n, D, geometry_from_spec(spec), 2 * lag, lag, seed=seed, sub_steps=n_sub,
                              tiers=(), K=2, raw_subset=n, require_gpu=False)
        xy = np.asarray(walk.raw_positions, dtype=float)[..., :2]
        mid = xy[:, 1] - xy[:, 0]
        end = xy[:, 2] - xy[:, 0]
        # The slope of MSD between the two times cancels its constant cell offset.
        moments.append(_mean_error((np.sum(end**2, axis=1) - np.sum(mid**2, axis=1)) / (4 * D * lag)))
    (d1, se1), (d2, se2) = moments
    z = z_family(6)
    theory = _hex_diffusivity(fraction)
    # f^12 bounds the scale of the omitted hexagonal term at these two fractions.
    assert abs(d1 - theory) < z * se1 + fraction**12
    assert abs(d2 - theory) < z * se2 + fraction**12
    assert abs(d1 - d2) < z * np.hypot(se1, se2)


def _directions(degrees):
    angles = np.deg2rad(degrees)
    return np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))


def test_hexagonal_diffraction_uses_continuous_positions_and_has_sixty_degree_symmetry():
    radius, spacing = 9.5 * UM, 19.1 * UM
    spec = cylinder_lattice("hexagonal", radius, spacing=spacing, pool="extra")
    k2 = 4 * np.pi / spacing
    k1 = k2 / np.sqrt(3)
    # Short probes on the same walk resolve the narrow-pulse peak separately
    # from the 2 ms experiment, for which D*delta*k² is of order one.
    widths = np.array([2e-3] * 6 + [0.2e-3] * 3)
    angles = _directions([0, 60, 30, 30, 0, 0, 0, 60, 30])
    k = np.array([k2, k2, k1, k2, k1, GAMMA * widths[5] * 1.2, k2, k2, k1])
    waveform = pgse(angles, widths, 200e-3, gradient_strengths=k / (GAMMA * widths),
                    TE=202e-3, n_t=1010, slew_rate=np.inf)
    # 50 us steps give sqrt(6 D dt) = 0.775 um (R/12.3). The wall kernel
    # traces repeated impacts within a step and the 0.1 um passage is explicit.
    _, _, phase = simulate_fused(2048, D, waveform, geometry_from_spec(spec), seed=21,
                                   sub_steps=4, require_gpu=False, return_walker_signals=True)
    fraction = spec.realisation["packing_fraction"]
    extra = (1 - fraction) * np.cos(phase)
    mean, se = _mean_error(extra)
    z = z_family(10)
    # For nonzero reciprocal vectors, the extracellular Fourier integral is
    # minus the integral over the disc. The decorrelated narrow-pulse signal,
    # weighted by the extracellular water share, is |f 2 J1(kR)/(kR)|²/(1-f).
    expected = (fraction * 2 * j1(k * radius) / (k * radius))**2 / (1 - fraction)
    # A finite pulse averages over an additional diffusion length sqrt(D delta).
    # Its leading phase-variance scale is D*delta*k². Allow that fraction of
    # the peak, in addition to the family-wise sampling error.
    pulse_error = expected * D * widths * k**2
    for i in (0, 1, 2, 6, 7, 8):
        assert abs(mean[i] - expected[i]) < z * se[i] + pulse_error[i]
    for i, j in ((0, 1), (0, 3), (2, 4)):
        diff, diff_se = _mean_error(extra[:, i] - extra[:, j])
        if (i, j) == (0, 1):
            assert abs(diff) < z * diff_se
        else:
            assert diff > z * diff_se

    # At the detuned 1.2 T/m point, add the signal of a single impermeable
    # disc. The Neumann-mode propagator includes the finite gradient lobes.
    from dmipy_analytic.restricted.matrix_method import matrix_restricted_signal

    gradient = waveform.G_eff[5, :, 0]
    intra_coarse, intra = [
        fraction * matrix_restricted_signal("cylinder", gradient, waveform.dt, D, 2 * radius, n_modes=modes)
        for modes in ((8, 6), (12, 8))
    ]
    reference_error = abs(intra - intra_coarse)
    assert abs(intra + mean[5] - 0.053) < z * se[5] + reference_error + 0.0005


def test_stated_sphere_cell_uses_three_distinct_periods():
    import jax
    import jax.numpy as jnp

    radius = 2.4 * UM
    center = [0, 0, 2.1 * UM]
    sides = np.array([9.0, 7.0, 5.2]) * UM
    fraction = (4 * np.pi * radius**3 / 3) / np.prod(sides)
    spec = stated_pack("sphere", [center], [radius], sides, source=SOURCE,
                       packing_fraction=fraction, pool="extra")
    spec = SubstrateSpec.from_dict(spec.to_dict())
    geom = geometry_from_spec(spec)
    assert geom.spec == spec
    assert spec.domain.boundary == ["periodic"] * 3
    np.testing.assert_array_equal(geom.cell_sides, sides)
    np.testing.assert_array_equal(geom.centers, [center])
    assert geom.volume_fraction() == pytest.approx(fraction)
    assert spec.validity.min_gap == pytest.approx(0.4 * UM)
    assert geom.length_scales.min_gap == spec.validity.min_gap

    assert int(geom.classify_position(jnp.array([0, 0, -3.1 * UM]))) == 1
    hit = geom.interact(jnp.array([0, 0, -0.6 * UM]), jnp.array([0, 0, -0.2 * UM]))
    assert float(hit.r[2]) == pytest.approx(-0.6 * UM, abs=3e-4 * UM)
    starts = np.asarray(geom.init_positions(512, jax.random.PRNGKey(16)))
    assert np.all(np.abs(starts) <= sides / 2)
    offsets = starts - center
    offsets -= sides * np.rint(offsets / sides)
    assert np.all(np.linalg.norm(offsets, axis=1) > radius)


@pytest.mark.parametrize("radius_um", [2.4, 2.58])
def test_stated_sphere_repeats_keep_cubic_lattice_clearance(radius_um):
    spacing, radius = 5.2 * UM, radius_um * UM
    one = stated_pack("sphere", [[0, 0, 0]], [radius], [spacing] * 3, source=SOURCE)
    two = stated_pack("sphere", [[-spacing / 2, 0, 0], [spacing / 2, 0, 0]],
                      [radius, radius], [2 * spacing, spacing, spacing], source=SOURCE)
    assert one.validity.min_gap == two.validity.min_gap == pytest.approx(spacing - 2 * radius)
    assert one.realisation["packing_fraction"] == pytest.approx(two.realisation["packing_fraction"])


def test_refuses_sphere_overlap_across_z_seam_and_against_own_image():
    from dmipy_sim.geometry import PackedSpheres

    sides = np.array([9.0, 7.0, 5.2]) * UM
    with pytest.raises(ValueError, match=r"objects 0 and 1, overlap 2.000e-07 m"):
        stated_pack("sphere", [[0, 0, -2.2 * UM], [0, 0, 2.2 * UM]], [0.5 * UM] * 2, sides, source=SOURCE)
    with pytest.raises(ValueError, match=r"object 0 against its own periodic image, overlap 1.000e-07 m"):
        PackedSpheres([2.65 * UM], [[0, 0, 0]], sides)

def test_sphere_z_period_does_not_wrap_the_coefficient_walk():
    spec = stated_pack("sphere", [[3 * UM, 0, 0]], [R], [9 * UM, 7 * UM, 5 * UM], source=SOURCE)
    n = 32
    starts = np.tile([0, 0, 2.5 * UM], (n, 1))
    geom = geometry_from_spec(spec)
    with pytest.raises(ValueError, match="backend.*rectangular periodic packed cell"):
        _walk_geometry(n, D, geom, 0.2e-3, 0.1e-3, tiers=(), backend=_Still())
    walk = _walk_geometry(n, D, geom, 0.2e-3, 0.1e-3, tiers=(), K=2, seed=13, sub_steps=60,
                          r0=starts, raw_subset=n, require_gpu=False)
    assert np.any(walk.raw_positions[:, -1, 2] > 2.5 * UM)
    np.testing.assert_allclose(walk.position_coeffs[:, 0, 1, 2],
                               walk.raw_positions[:, -1, 2] - walk.raw_positions[:, 0, 2],
                               atol=1e-11, rtol=0.0)


def test_a_wall_met_at_an_image_keeps_its_own_permeability():
    """Two cylinders in a cell so narrow that their images along x are searched too: one sealed, one leaky. Water that
    starts outside enters the leaky one only, whichever image of a wall it meets, and whichever row it is stated in."""
    sides, centers = np.array([2.1, 6.0]) * UM, np.array([[0.0, -1.5], [0.0, 1.5]]) * UM
    for leaky in (0, 1):
        kappa = [0.0, 0.0]
        kappa[leaky] = 5e-5
        geom = geometry_from_spec(stated_pack("cylinder", centers, [R, R], sides, source=SOURCE,
                                              permeability=kappa, pool="extra"))
        walk = _walk_geometry(1024, D, geom, 4e-3, 2e-3, tiers=(), K=2, seed=31, sub_steps=432, raw_subset=1024,
                              require_gpu=False)
        end = np.asarray(walk.raw_positions, float)[:, -1, None, :2] - centers
        end -= sides * np.rint(end / sides)
        inside = np.count_nonzero(np.hypot(end[..., 0], end[..., 1]) < R, axis=0)
        assert inside[1 - leaky] == 0
        assert inside[leaky] > 100
