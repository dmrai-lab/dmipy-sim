"""Analytic single-object geometries: sphere, cylinder, ellipsoid, slab, shell.

One closed surface each, with a closed-form ray intersection. The boundary rules
themselves live in `_boundary`; these supply only the surface parametrisation.
"""
from __future__ import annotations
from dmipy_sim._lazy_jax import jax, jnp
import numpy as np

from ..math.step_law import LONGEST_STEP, SPHERE_K1, SPHERE_WALL_COEFFICIENT, CYLINDER_K1, CYLINDER_WALL_COEFFICIENT

#: The slowest mode of each pore, ``k_1 * R``: the first root of ``j_1'`` (sphere) and ``J_1'`` (cylinder), and the
#: wall coefficient of its specular reflection measured with the stepped matrix method (step_law: the sphere's
#: 0.65 to 0.83 over ``delta_0 / a`` 0.1 to 0.5, the cylinder's 0.41 to 0.51).
from ._boundary import (vdot, bounce_budget, BounceLoop, WallHit, wall_hit, keep_side_radial, keep_side_planar, keep_side_quadric,
                        ray_sphere_t, ray_quadric_t, specular,
                        transmit_probability, off_wall, step_off_wall, wall_push, path_piece_moment)
from .base import permeability_of, Geometry, LengthScales, acquisition_rotation, placement_seed


def _radial_rule(R, EPS, NUDGE, u, kappa_over_D, rho_over_D, path_start=None):
    """The single-collision rule of a wall at radius ``R`` about the origin, in the plane or in space: the ray
    ``r + t d`` is tested against the sphere of that radius (the circle when ``r`` and ``d`` are 2-vectors), the
    walker reflects specularly and is set ``NUDGE`` off the wall on its own side, and the FIRST hit of the step
    may cross with the membrane's probability at the one draw ``u``. The rule a :class:`BounceLoop` runs to
    exhaustion; its state is the crossing decision.
    """
    def rule(rr, dd, remaining, state, i):
        decided = state if path_start is None else state[0]
        t_entry, t_exit, disc = ray_sphere_t(rr, dd, R)
        disc_s = jnp.maximum(disc, jnp.float32(0.0))
        inside = vdot(rr, rr) < R * R
        t_hit  = jnp.where(inside, t_exit, t_entry)
        any_hit = ((disc > 0) & (t_hit > EPS) & (t_hit < remaining) & (remaining > 0))
        t_safe = jnp.where(any_hit, t_hit, jnp.float32(0.0))
        raw    = rr + t_safe * dd
        n_out  = raw / jnp.maximum(jnp.linalg.norm(raw), jnp.float32(1e-30))
        r_hit  = R * n_out                                                # snapped: |r_hit| = R exactly
        rem    = remaining - t_safe
        cos_a  = jnp.sqrt(disc_s) / R
        d_perp = jnp.where(any_hit, rem * cos_a, jnp.float32(0.0))
        first    = any_hit & (~decided)
        transmit = first & (u < transmit_probability(kappa_over_D, d_perp))
        d_refl = specular(dd, n_out)
        d_refl = d_refl / jnp.maximum(jnp.linalg.norm(d_refl), jnp.float32(1e-30))
        r_off  = off_wall(r_hit, n_out, inside, NUDGE)                     # off the wall on the side the walker stays on
        r_off, _ = keep_side_radial(r_off, r_off, R, inside, NUDGE, active=~transmit)
        reflecting = any_hit & (~transmit)
        r_new  = jnp.where(reflecting, r_off, rr + remaining * dd)
        d_new  = jnp.where(reflecting, d_refl, dd)
        rem_n  = jnp.where(reflecting, jnp.maximum(rem - NUDGE, jnp.float32(0.0)), jnp.float32(0.0))
        # the encounter's local time, reflected or transmitted (_boundary.wall_push)
        dlw = jnp.where(any_hit, -rho_over_D * wall_push(transmit, d_perp, NUDGE, cos_a, rem), jnp.float32(0.0))
        decision = decided | first
        if path_start is not None:
            nudge_length = jnp.where(reflecting, rem - rem_n, jnp.float32(0))
            decision = (decision, path_piece_moment(state[1], path_start, rr, dd, remaining,
                                                    t_safe, r_new, reflecting, nudge_length))
        return r_new, d_new, rem_n, decision, dlw, transmit, reflecting
    return rule


def _radial_loop(self):
    """The loop of a wall at one radius: the reflections a grazing walker can need in the longest step of the
    R/6 rule (:func:`bounce_budget`), as a :class:`BounceLoop`."""
    R = self.length_scales.min_feature
    return BounceLoop(self.bounce_budget or bounce_budget(R, 1e-4 * R, float('inf'), LONGEST_STEP * R / 6.0), count=self.count_walls)


def _radial_path(loop, radius, r, step, key):
    """The ordinary sealed radial walk with the time-averaged displacement of its flights."""
    R, eps, nudge = (jnp.float32(radius * scale) for scale in (1, 1e-7, 1e-4))
    length = jnp.linalg.norm(step)
    direction = step / jnp.maximum(length, eps)
    zero = jnp.float32(0)
    rule = _radial_rule(R, eps, nudge, jax.random.uniform(key, dtype=jnp.float32), zero, zero, path_start=r)
    b = loop(rule, r, direction, length, state_init=(jnp.bool_(False), jnp.zeros_like(r)))
    end, _ = keep_side_radial(b.r, b.r, R, vdot(r, r) < R * R, nudge)
    mean = jnp.where(length > 0, b.state[1] / jnp.maximum(length, jnp.float32(1e-30)), jnp.zeros_like(r))
    return end, mean, b.exhausted


class Sphere(Geometry):
    """Reflecting sphere of given radius centred at the origin.

    Parameters
    ----------
    radius : float
        Sphere radius in metres.
    surface_relaxivity_t2 : float, optional
        Surface relaxivity ρ₂ in m/s.  When set, boundary collisions reduce
        the walker magnetisation weight by exp(-2·ρ₂·d_perp/D).
        T2_surface = R / (3·ρ) for a sphere (S/V = 3/R).  Default None.
    permeability : float or PermeabilitySchedule, optional
        Membrane permeability κ in m/s, or a :class:`~dmipy_sim.geometry.PermeabilitySchedule` of numbers (κ
        piecewise constant in time).  When set, each boundary crossing is
        probabilistic: the walker transmits with p = x/(1+x), x = 2κ·d_perp/D
        (:func:`~dmipy_sim.geometry._boundary.transmit_probability`), and
        reflects otherwise.  Enables bidirectional exchange — walkers may be
        inside or outside the sphere at any time.  Default None (fully
        reflecting wall).  Exchange time τ = R / (3κ).
    """

    only_start_pools = (1,)
    replay_parity = True
    supports_path_step = True

    def path_step(self, r, step, key, label):
        return _radial_path(self.bounce_loop, self.radius, r, step, key)

    bounce_loop = property(_radial_loop)

    supports_permeability = True   #: has a membrane a walker can cross

    def __init__(self, radius: float, surface_relaxivity_t2=None,
                 permeability=None):
        self.radius = float(radius)
        self.surface_relaxivity_t2 = (
            float(surface_relaxivity_t2) if surface_relaxivity_t2 is not None else None
        )
        self.permeability, self.permeability_table = permeability_of(permeability, 1, "Sphere")

    @property
    def length_scales(self):
        return LengthScales(min_feature=self.radius, pore_rate=(SPHERE_K1 / self.radius) ** 2, wall_coefficient=SPHERE_WALL_COEFFICIENT)

    def volume(self) -> float:
        """Volume of the sphere: (4/3)·π·R³ (m³)."""
        return (4.0 / 3.0) * np.pi * self.radius ** 3

    def surface_area(self) -> float:
        """Surface area of the sphere: 4·π·R² (m²)."""
        return 4.0 * np.pi * self.radius ** 2

    def classify_position(self, r: jnp.ndarray) -> jnp.ndarray:
        """Compartment id: 1 intra (|r| < R), 0 extra (|r| >= R)."""
        R = jnp.float32(self.radius)
        inside = vdot(r, r) < R * R
        return jnp.where(inside, jnp.int32(1), jnp.int32(0))

    def init_positions(self, n_walkers, key):
        """Uniform sampling inside sphere via rejection (CPU numpy), each accepted point then
        pulled strictly onto the inside of the wall's own nudge band (:func:`keep_side_radial`,
        the same decision the walk's first step makes). The accept test above runs in float64;
        a draw within half a float32 ulp of |r| = R can round onto or past the wall once cast,
        and the first step then reads it as the far compartment for good (#627)."""
        rng = np.random.default_rng(placement_seed(key))
        # Sphere fill factor ≈ π/6 ≈ 52%; batch of 4× is enough for one pass.
        accepted = []
        while sum(len(a) for a in accepted) < n_walkers:
            pts = rng.uniform(-self.radius, self.radius, (n_walkers * 4, 3))
            accepted.append(pts[np.linalg.norm(pts, axis=1) < self.radius])
        positions = jnp.array(np.concatenate(accepted, axis=0)[:n_walkers], dtype=jnp.float32)
        R = jnp.float32(self.radius)
        nudge = jnp.float32(1e-4 * self.radius)
        positions, _ = jax.vmap(keep_side_radial, in_axes=(0, 0, None, None, None))(
            positions, positions, R, True, nudge)
        return positions

    def _wall(self, r, step, kappa_over_D, rho_over_D, perm_key):
        """Wall interaction on the sphere: reflect, or cross if the membrane grants it.

        Multi-bounce -- a step longer than the chord needs more than one reflection, and
        resolving only the first lets the walker exit the far side (#88). The crossing
        decision is still made at most once per step, because permeation is a single-event
        approximation while reflection is not.
        """
        R     = jnp.float32(self.radius)
        EPS   = jnp.float32(1e-7 * self.radius)
        NUDGE = jnp.float32(1e-4 * self.radius)
        step_l = jnp.linalg.norm(step)
        d_hat = jnp.where(step_l > 0, step / jnp.maximum(step_l, EPS),
                          jnp.zeros(3, jnp.float32))
        u = jax.random.uniform(perm_key, dtype=jnp.float32)

        b = self.bounce_loop(_radial_rule(R, EPS, NUDGE, u, kappa_over_D, rho_over_D), r, d_hat, step_l)
        r_out, crossed = b.r, b.crossed
        # Final-position sentinel (#86): a step whose exit time marginally exceeds its length
        # fires no collision -- correctly, it never reaches the wall -- so the raw step is
        # kept and float32 can round the endpoint onto |r| = R, where the strict test reads
        # the OTHER compartment. The side that matters is the one at the START of the whole
        # step, not per bounce, and a granted crossing is the only thing that may change it.
        inside0 = vdot(r, r) < R * R
        r_out, _ = keep_side_radial(r_out, r_out, R, inside0, NUDGE, active=~crossed)
        return wall_hit(b, r=r_out)


class Cylinder(Geometry):
    """Reflecting infinite cylinder along +z of its own frame.

    Restriction acts in the x-y plane; walkers move freely along z.

    Parameters
    ----------
    radius : float
        Cylinder inner radius in metres.
    orientation : array-like of shape (3,)
        The axis's direction in the lab: the POSE of the substrate for :func:`~dmipy_sim.simulate`. The walk runs
        in the substrate's own frame (the axis along +z) and the engine rotates the acquisition into it
        (``_orient_R``, as for a Mesh), so the walkers and the wall rules never see the pose and a tilted
        substrate costs what an upright one does. A pack built from a walk of this geometry is in the substrate
        frame; a pose is given at replay.
    surface_relaxivity_t2 : float, optional
        Surface relaxivity ρ₂ in m/s.  When set, each boundary collision
        reduces the walker magnetisation weight by exp(-2·ρ₂·d_out/D),
        where d_out is the step length that would have exited the cylinder.
        This implements the surface-T2 model: 1/T2_eff = 1/T2_bulk + ρ₂·S/V
        with S/V = 2/R for a cylinder.  Default None (no surface relaxation).
    permeability : float or PermeabilitySchedule, optional
        Membrane permeability κ in m/s, or a :class:`~dmipy_sim.geometry.PermeabilitySchedule` of numbers.
        When set, each boundary crossing
        is probabilistic: the walker transmits through the wall with
        probability p = x/(1+x), x = 2κ·d_perp/D, and reflects otherwise.
        Enables bidirectional exchange — walkers may be inside or outside
        the cylinder at any time.  Default None (fully reflecting wall).
    """

    only_start_pools = (1,)
    replay_parity = True
    supports_path_step = True

    def path_step(self, r, step, key, label):
        end, mean, exhausted = _radial_path(self.bounce_loop, self.radius, r[:2], step[:2], key)
        return jnp.append(end, r[2] + step[2]), jnp.append(mean, step[2] / 2), exhausted

    bounce_loop = property(_radial_loop)

    supports_permeability = True   #: has a membrane a walker can cross

    def __init__(self, radius: float, orientation, surface_relaxivity_t2=None,
                 permeability=None):
        self.radius = float(radius)
        orientation = np.asarray(orientation, dtype=np.float64)
        self.orientation = (orientation / np.linalg.norm(orientation)).astype(np.float32)
        self._orient_R = acquisition_rotation(self.orientation)
        self.surface_relaxivity_t2 = (
            float(surface_relaxivity_t2) if surface_relaxivity_t2 is not None else None
        )
        self.permeability, self.permeability_table = permeability_of(permeability, 1, "Cylinder")

    @property
    def length_scales(self):
        return LengthScales(min_feature=self.radius, pore_rate=(CYLINDER_K1 / self.radius) ** 2, wall_coefficient=CYLINDER_WALL_COEFFICIENT)

    def init_positions(self, n_walkers, key):
        """Uniform sampling in circular cross-section, each accepted point then pulled
        strictly onto the inside of the wall's own nudge band (see Sphere.init_positions,
        #627): the float64 accept test above can round onto |r_xy| = R once cast to float32,
        and the first step would then read the walker as outside for good."""
        rng = np.random.default_rng(placement_seed(key))
        # Circle fill factor = π/4 ≈ 78%; batch of 2× is enough for one pass.
        accepted = []
        while sum(len(a) for a in accepted) < n_walkers:
            xy = rng.uniform(-self.radius, self.radius, (n_walkers * 2, 2))
            accepted.append(xy[np.linalg.norm(xy, axis=1) < self.radius])
        xy = jnp.array(np.concatenate(accepted, axis=0)[:n_walkers], dtype=jnp.float32)
        R = jnp.float32(self.radius)
        nudge = jnp.float32(1e-4 * self.radius)
        xy, _ = jax.vmap(keep_side_radial, in_axes=(0, 0, None, None, None))(xy, xy, R, True, nudge)
        # the substrate frame: the cross-section is the x-y plane, z is free
        return jnp.stack([xy[:, 0], xy[:, 1], jnp.zeros(n_walkers, jnp.float32)], axis=1)

    def _wall(self, r, step, kappa_over_D, rho_over_D, perm_key):
        """Wall interaction on the cylinder: reflect, or cross if the membrane grants it.

        Multi-bounce. A step longer than the chord needs more than one reflection, and
        resolving only the first lets the walker exit the far side -- measured at 58x the
        radius on a 1 um cylinder (#88). The crossing decision is still made at most once
        per step (`decided`), because permeation is a single-event approximation while
        reflection is not.

        `reflect` and `reflect_with_log_weight` are the kappa = 0 and rho > 0 cases of this.
        """
        R     = jnp.float32(self.radius)
        EPS   = jnp.float32(1e-7 * self.radius)
        NUDGE = jnp.float32(1e-4 * self.radius)
        r_c, step_c = r, step
        step_xy, step_z = step_c[:2], step_c[2]
        step_l_xy = jnp.linalg.norm(step_xy)
        d_hat_xy = jnp.where(step_l_xy > 0, step_xy / jnp.maximum(step_l_xy, EPS),
                             jnp.zeros(2, jnp.float32))
        u = jax.random.uniform(perm_key, dtype=jnp.float32)

        b = self.bounce_loop(_radial_rule(R, EPS, NUDGE, u, kappa_over_D, rho_over_D), r_c[:2], d_hat_xy, step_l_xy)
        xy_final, crossed = b.r, b.crossed
        # Final-position sentinel (#86) -- see Sphere.permeate. The side is the one at the
        # START of the whole step; only a granted crossing may change it.
        inside0 = vdot(r_c[:2], r_c[:2]) < R * R
        xy_final, _ = keep_side_radial(xy_final, xy_final, R, inside0, NUDGE,
                                       active=~crossed)
        r_c_new = jnp.stack([xy_final[0], xy_final[1], r_c[2] + step_z])
        return wall_hit(b, r=r_c_new)

    def classify_position(self, r: jnp.ndarray) -> jnp.ndarray:
        """Compartment id: 1 intra (|r_xy| < R), 0 extra (|r_xy| >= R), with r_xy the component
        perpendicular to the cylinder axis."""
        R = jnp.float32(self.radius)
        r_xy_sq = vdot(r[:2], r[:2])
        inside = r_xy_sq < R * R
        return jnp.where(inside, jnp.int32(1), jnp.int32(0))

    def volume(self, L: float = 1.0) -> float:
        """Volume of the cylinder: π·R²·L (m³).

        Parameters
        ----------
        L : float, optional
            Cylinder length in metres. Default 1.0 (returns per-unit-length
            volume, i.e. the cross-sectional area π·R²).
        """
        return np.pi * self.radius ** 2 * float(L)

    def surface_area(self, L: float = 1.0, include_caps: bool = False) -> float:
        """Lateral surface area of the cylinder: 2π·R·L (m²).

        Caps are excluded by default because the cylinder is modelled as
        infinite (periodic along its axis) and caps are irrelevant for
        permeability and relaxivity calculations.

        Parameters
        ----------
        L : float, optional
            Cylinder length in metres. Default 1.0 (returns per-unit-length
            lateral area, i.e. the circumference 2·π·R).
        include_caps : bool, optional
            If True, add the two circular end caps 2·π·R². Default False.
        """
        lateral = 2.0 * np.pi * self.radius * float(L)
        if include_caps:
            lateral += 2.0 * np.pi * self.radius ** 2
        return lateral


class Ellipsoid(Geometry):
    """Reflecting axis-aligned ellipsoid with semi-axes (a, b, c) along (x, y, z).

    The ellipsoid surface is defined by x²/a² + y²/b² + z²/c² = 1.
    When a = b = c = r the geometry is identical to Sphere(r).
    """

    only_start_pools = (1,)
    replay_parity = True

    bounce_loop = property(_radial_loop)

    supports_permeability = True   #: has a membrane a walker can cross

    def __init__(self, semiaxes, surface_relaxivity_t2=None, permeability=None):
        """
        Parameters
        ----------
        semiaxes : array-like of shape (3,)
            Semi-axes [a, b, c] in metres along x, y, z respectively.
        surface_relaxivity_t2 : float, optional
            Surface relaxivity ρ₂ in m/s. When set, boundary collisions reduce
            walker magnetisation by exp(-2·ρ₂·d_perp/D). Default None.
        permeability : float or PermeabilitySchedule, optional
            Membrane permeability κ in m/s, or a :class:`~dmipy_sim.geometry.PermeabilitySchedule` of numbers.
            When set, each boundary crossing
            is probabilistic: p = x/(1+x), x = 2κ·d_perp/D.  Bidirectional.
            Default None (fully reflecting wall).
        """
        self.semiaxes = np.asarray(semiaxes, dtype=np.float64)
        self._semi_f32 = jnp.array(self.semiaxes, dtype=jnp.float32)
        self.surface_relaxivity_t2 = (
            float(surface_relaxivity_t2) if surface_relaxivity_t2 is not None else None
        )
        self.permeability, self.permeability_table = permeability_of(permeability, 1, "Ellipsoid")

    @property
    def length_scales(self):
        return LengthScales(min_feature=float(np.min(self.semiaxes)))   # the tightest semi-axis

    def init_positions(self, n_walkers, key):
        """Uniform sampling inside ellipsoid.

        Samples uniformly from the unit ball then scales by semiaxes.  The
        linear map (u_x, u_y, u_z) → (a*u_x, b*u_y, c*u_z) has constant
        Jacobian a*b*c, so the result is uniform inside the ellipsoid.

        Each accepted point is then pulled strictly onto the inside of the wall's own nudge
        band (:func:`keep_side_quadric`, see Sphere.init_positions, #627): the float64 accept
        test above can round onto the surface once cast to float32, and the first step would
        then read the walker as outside for good.
        """
        rng = np.random.default_rng(placement_seed(key))
        # Unit-ball fill factor ≈ π/6 ≈ 52%; batch of 4× usually suffices.
        accepted = []
        while sum(len(a) for a in accepted) < n_walkers:
            pts = rng.uniform(-1.0, 1.0, (n_walkers * 4, 3))
            accepted.append(pts[np.linalg.norm(pts, axis=1) < 1.0])
        pts = np.concatenate(accepted, axis=0)[:n_walkers]
        positions = jnp.array(pts * self.semiaxes, dtype=jnp.float32)  # scale each axis independently
        inv_semi_sq = jnp.float32(1.0) / (self._semi_f32 * self._semi_f32)
        Q = jnp.sum(positions * positions * inv_semi_sq, axis=-1)
        rel_nudge = jnp.float32(1e-4)   # == (1e-4 * min_semi) / min_semi, the wall's own NUDGE fraction
        positions, _ = jax.vmap(keep_side_quadric, in_axes=(0, 0, None, None))(
            positions, Q, True, rel_nudge)
        return positions

    def _wall(self, r, step, kappa_over_D, rho_over_D, perm_key):
        """Wall interaction on the ellipsoid: reflect, or cross if the membrane grants it.

        The surface is the quadric ``r.D.r = 1`` with ``D = diag(1/a², 1/b², 1/c²)``; the ray
        ``r + t d`` meets it where ``A t² + 2 B t + C = 0`` (``A = d.D.d``, ``B = r.D.d``,
        ``C = r.D.r − 1``), the outward normal at the hit is ``D r_hit`` normalised, and the
        penetration depth is ``remaining · |d · n|``. Multi-bounce, with the crossing decision
        made at most once per step, like :meth:`Sphere.permeate`.
        """
        semi        = self._semi_f32
        inv_semi_sq = jnp.float32(1.0) / (semi * semi)
        _min_semi   = float(np.min(self.semiaxes))
        EPS         = jnp.float32(1e-7 * _min_semi)
        NUDGE       = jnp.float32(1e-4 * _min_semi)
        rel_nudge   = NUDGE / jnp.float32(_min_semi)
        step_l = jnp.linalg.norm(step)
        d_hat  = jnp.where(step_l > 0, step / jnp.maximum(step_l, EPS), jnp.zeros(3, jnp.float32))
        u = jax.random.uniform(perm_key, dtype=jnp.float32)

        def _Q(x):
            return vdot(x * inv_semi_sq, x)

        def rule(rr, dd, remaining, decided, i):
            A = vdot(dd * inv_semi_sq, dd)
            B = vdot(rr * inv_semi_sq, dd)
            C = _Q(rr) - jnp.float32(1.0)
            t_entry, t_exit, disc = ray_quadric_t(A, B, C)
            inside = C < jnp.float32(0.0)
            t_hit  = jnp.where(inside, t_exit, t_entry)
            any_hit = (disc > 0) & (t_hit > EPS) & (t_hit < remaining) & (remaining > 0)
            t_safe = jnp.where(any_hit, t_hit, jnp.float32(0.0))
            r_hit  = rr + t_safe * dd
            n_raw  = r_hit * inv_semi_sq
            n_out  = n_raw / jnp.maximum(jnp.linalg.norm(n_raw), jnp.float32(1e-30))
            rem    = remaining - t_safe
            cos_a  = jnp.abs(vdot(dd, n_out))
            d_perp = jnp.where(any_hit, rem * cos_a, jnp.float32(0.0))
            first    = any_hit & (~decided)
            transmit = first & (u < transmit_probability(kappa_over_D, d_perp))
            d_refl = specular(dd, n_out)
            d_refl = d_refl / jnp.maximum(jnp.linalg.norm(d_refl), jnp.float32(1e-30))
            r_off  = off_wall(r_hit, n_out, inside, NUDGE)
            r_off, _ = keep_side_quadric(r_off, _Q(r_off), inside, rel_nudge, active=~transmit)
            reflecting = any_hit & (~transmit)
            r_new  = jnp.where(reflecting, r_off, rr + remaining * dd)
            d_new  = jnp.where(reflecting, d_refl, dd)
            rem_n  = jnp.where(reflecting, jnp.maximum(rem - NUDGE, jnp.float32(0.0)),
                               jnp.float32(0.0))
            dlw = jnp.where(any_hit, -rho_over_D * wall_push(transmit, d_perp, NUDGE, cos_a, rem), jnp.float32(0.0))
            return r_new, d_new, rem_n, decided | first, dlw, transmit, reflecting

        b = self.bounce_loop(rule, r, d_hat, step_l)
        r_out, crossed = b.r, b.crossed
        # The side is the one at the START of the step; only a granted crossing may change it.
        inside0 = _Q(r) < jnp.float32(1.0)
        r_out, _ = keep_side_quadric(r_out, _Q(r_out), inside0, rel_nudge, active=~crossed)
        return wall_hit(b, r=r_out)

    def classify_position(self, r: jnp.ndarray) -> jnp.ndarray:
        """Compartment id: 1 intra (x²/a² + y²/b² + z²/c² < 1), 0 extra."""
        inv_semi_sq = jnp.float32(1.0) / (self._semi_f32 * self._semi_f32)
        inside = vdot(r * inv_semi_sq, r) < jnp.float32(1.0)
        return jnp.where(inside, jnp.int32(1), jnp.int32(0))

    def volume(self) -> float:
        """Volume of the ellipsoid: (4/3)·π·a·b·c (m³)."""
        a, b, c = self.semiaxes
        return (4.0 / 3.0) * np.pi * a * b * c

    def surface_area(self) -> float:
        """Surface area of the ellipsoid using the Thomsen approximation (m²).

        Thomsen (2004) approximation:
            S ≈ 4π · ((a^p·b^p + a^p·c^p + b^p·c^p) / 3)^(1/p)
        with p = 1.6075.  Relative error < 1.061% for all ellipsoids.
        """
        p = 1.6075
        a, b, c = self.semiaxes
        ap, bp, cp = a ** p, b ** p, c ** p
        return 4.0 * np.pi * ((ap * bp + ap * cp + bp * cp) / 3.0) ** (1.0 / p)


class PermeableSlab1D(Geometry):
    """Closed 1-D slab of compartments separated by permeable membranes, reflecting outer walls at x=0 and x=L
    (y, z free). The cleanest first-principles benchmark for membrane permeability -- no curvature and no exterior
    re-entry (a closed reservoir). With one membrane at x=L/2 (the default):

        compartment A = {x < L/2} (id 1), B = {x > L/2} (id 0); start all walkers in A ->
        f_A(t) = 1/2 + 1/2 exp(-4 kappa t / L)   (closed two-compartment exchange).

    With several membranes at ``membranes`` the layers between them alternate between the pools, the first (from
    x=0) pool 1 as A is: layer ``k`` is pool 1 for even ``k`` and pool 0 for odd ``k``. Each membrane is an object of
    the slab with its own permeability; a walk seeds pool 1, uniformly over its layers. The 1-D Bloch-Torrey
    equation on the same layers (``dmipy_analytic.bloch_torrey.BlochTorrey1D``) is its exact reference.

    The membrane transmission is the SAME rule as the curved geometries
    (:func:`~dmipy_sim.geometry._boundary.transmit_probability`), so this isolates the planar membrane from curvature.

    Parameters
    ----------
    length : float
        Slab length L (m).
    permeability : float, array-like (n_membranes,) or PermeabilitySchedule
        Membrane permeability kappa (m/s): one for every membrane, one per membrane (the order of ``membranes``), or a
        :class:`~dmipy_sim.geometry.PermeabilitySchedule` (piecewise constant in time, each value one number or one per
        membrane). A step meeting a membrane is a trial at that membrane's kappa.
    membranes : sequence of float, optional
        The membranes' positions in (0, L), strictly increasing. Default one membrane at L/2: two compartments of
        width L/2.
    surface_relaxivity_t2 : float, optional
        Surface relaxivity (m/s), applied at every encounter that touches a membrane, reflected or transmitted.
    """

    only_start_pools = (1,)

    supports_permeability = True   #: has a membrane a walker can cross

    def __init__(self, length, permeability, surface_relaxivity_t2=None, membranes=None):
        self.length = float(length)
        xs = np.asarray([self.length / 2.0] if membranes is None else membranes, dtype=np.float64).ravel()
        if xs.size == 0 or not np.all(np.isfinite(xs)) or np.any(xs <= 0.0) or np.any(xs >= self.length) \
                or np.any(np.diff(xs) <= 0.0):
            raise ValueError(f"PermeableSlab1D.membranes are positions strictly inside (0, {self.length}) and strictly "
                             f"increasing; got {membranes!r}")
        self.membranes = tuple(float(x) for x in xs)
        self.permeability, self.permeability_table = permeability_of(permeability, len(self.membranes), "PermeableSlab1D")
        self.surface_relaxivity_t2 = (float(surface_relaxivity_t2)
                                      if surface_relaxivity_t2 is not None else None)
        edges = np.concatenate([[0.0], xs, [self.length]])
        self._widths = np.diff(edges)
        self._pool_of_layer = np.array([1 if k % 2 == 0 else 0 for k in range(len(self._widths))], np.int32)
        self.radius = float(np.min(self._widths))     # the narrowest compartment's width
        self._xs_f32 = jnp.asarray(xs, jnp.float32)
        if len(self.membranes) > 1:
            # the events one step can meet: the longest step the step law's first-order regime allows,
            # LONGEST_STEP times half the narrowest layer, meets at most floor(LONGEST_STEP / 2) + 1 boundaries, and
            # the loop's last iteration is the miss that flies the rest
            self._layer_loop_budget = int(np.floor(LONGEST_STEP / 2.0)) + 2

    @property
    def length_scales(self):
        # the narrowest compartment's width; flat walls
        w = float(np.min(self._widths))
        return LengthScales(min_feature=w, pore_rate=(np.pi / w) ** 2, wall_coefficient=0.0)

    @property
    def bounce_loop(self):
        if len(self.membranes) == 1:
            return None                       # the one-membrane rule resolves one event per step
        return BounceLoop(self.bounce_budget or self._layer_loop_budget, count=self.count_walls)

    def volume(self) -> float:
        return float(np.sum(self._widths[self._pool_of_layer == 1]))   # pool 1, per unit membrane area

    def surface_area(self) -> float:
        return float(len(self.membranes))      # unit membrane area, one face of each membrane in pool 1

    def init_positions(self, n_walkers, key):
        if len(self.membranes) == 1:
            x = jax.random.uniform(key, (n_walkers,), dtype=jnp.float32,
                                   minval=0.0, maxval=jnp.float32(self.membranes[0]))  # start in A
        else:
            # uniform over pool 1's layers: a uniform draw over their summed width, laid out layer by layer
            edges = np.concatenate([[0.0], np.asarray(self.membranes), [self.length]])
            lo = edges[:-1][self._pool_of_layer == 1]
            w = self._widths[self._pool_of_layer == 1]
            cum = np.concatenate([[0.0], np.cumsum(w)])
            u = np.asarray(jax.random.uniform(key, (n_walkers,), dtype=jnp.float32), np.float64) * cum[-1]
            j = np.clip(np.searchsorted(cum, u, side="right") - 1, 0, len(w) - 1)
            x = jnp.asarray(lo[j] + (u - cum[j]), jnp.float32)
            x = self._inside_layer(x, jnp.asarray(np.flatnonzero(self._pool_of_layer == 1)[j], jnp.int32))
        z = jnp.zeros((n_walkers,), dtype=jnp.float32)
        return jnp.stack([x, z, z], axis=1)

    def _layer(self, x):
        """The layer of ``x``: the membranes at or below it (a point on a membrane is in the layer above it)."""
        return jnp.sum((x >= self._xs_f32).astype(jnp.int32))

    def _inside_layer(self, x, k):
        """``x`` set strictly inside layer ``k``'s membranes (a nudge of 1e-4 of the narrowest layer off the one it
        sits on or past): a float32 coordinate on a membrane belongs to the layer above it."""
        M = len(self.membranes)
        nudge = jnp.float32(1e-4 * float(np.min(self._widths)))
        xs = self._xs_f32
        right = xs[jnp.minimum(k, M - 1)]
        left = xs[jnp.maximum(k - 1, 0)]
        over = (k < M) & (x >= right)
        under = (k > 0) & (x < left)
        return jnp.where(over, right - nudge, jnp.where(under, left + nudge, x))

    def classify_position(self, r):
        """Compartment id: the pool of the layer ``r`` is in -- 1 for A (below the membrane, the seeded pool) and 0
        for B with one membrane; 1 for the even layers and 0 for the odd ones with several."""
        if len(self.membranes) == 1:
            return jnp.int32(jnp.where(r[0] < jnp.float32(self.membranes[0]), 1, 0))
        return jnp.asarray(self._pool_of_layer)[self._layer(r[0])]

    def _fold(self, x):
        """Reflect x into [0, L] at the outer walls (modular mirror)."""
        L = jnp.float32(self.length)
        xf = jnp.mod(x, 2.0 * L)
        return jnp.where(xf > L, 2.0 * L - xf, xf)

    def _wall(self, r, step, kappa_over_D, rho_over_D, perm_key):
        """The slab's wall: a membrane met is a trial at its own kappa (``kappa_over_D`` one number, or one per
        membrane), reflecting specularly otherwise; the outer walls reflect."""
        if len(self.membranes) == 1:
            k = kappa_over_D[0] if jnp.ndim(kappa_over_D) == 1 else kappa_over_D
            return self._wall_one(r, step, k, rho_over_D, perm_key)
        return self._wall_layers(r, step, kappa_over_D, rho_over_D, perm_key)

    def _wall_layers(self, r, step, kappa_over_D, rho_over_D, perm_key):
        """Several membranes: the step's normal path ray-traced through the layers by :class:`BounceLoop`, one event
        per iteration -- the boundary ahead of the walker in its layer, reached within the path left, is a reflection
        at an outer wall, or a trial at a membrane (``d_perp`` the path left beyond it, one uniform per event) that
        crosses into the next layer or reflects. The layer is the loop's state, changed only by a granted crossing;
        the end is set strictly inside it (the sentinel)."""
        M = len(self.membranes)
        loop = self.bounce_loop
        xs = self._xs_f32
        L = jnp.float32(self.length)
        f0 = jnp.float32(0.0)
        per_membrane = jnp.ndim(kappa_over_D) == 1
        us = jax.random.uniform(perm_key, (loop.budget,), dtype=jnp.float32)   # one draw per event
        x0 = r[0]
        k0 = self._layer(x0)

        def rule(xx, dd, rem, k, i):
            x, sgn = xx[0], dd[0]
            up = sgn > 0
            right = jnp.where(k < M, xs[jnp.minimum(k, M - 1)], L)
            left = jnp.where(k > 0, xs[jnp.maximum(k - 1, 0)], f0)
            b = jnp.where(up, right, left)
            t = jnp.abs(b - x)
            hit = (rem > t) & (rem > 0)
            outer = jnp.where(up, k == M, k == 0)
            m = jnp.clip(jnp.where(up, k, k - 1), 0, M - 1)
            d_perp = jnp.where(hit, rem - t, f0)
            kap = kappa_over_D[m] if per_membrane else kappa_over_D
            transmit = hit & (~outer) & (us[i] < transmit_probability(kap, d_perp))
            reflecting = hit & (~transmit)
            x_new = jnp.where(hit, b, x + sgn * rem)
            rem_new = jnp.where(hit, rem - t, f0)
            d_new = jnp.where(reflecting, -sgn, sgn)
            k_new = jnp.where(transmit, k + jnp.where(up, 1, -1), k)
            dlw = jnp.stack([jnp.where(hit & (~outer), -jnp.float32(2.0) * rho_over_D * d_perp, f0),
                             transmit.astype(jnp.float32)])
            return x_new[None], d_new[None], rem_new, k_new, dlw, transmit, reflecting & (~outer)

        dx = step[0]
        b = loop(rule, x0[None], jnp.where(dx >= 0, jnp.float32(1.0), jnp.float32(-1.0))[None], jnp.abs(dx),
                 dlog_init=jnp.zeros(2, jnp.float32), state_init=k0)
        k_f = b.state
        x_f = jnp.clip(b.r[0], f0, L)
        x_set = self._inside_layer(x_f, k_f)
        illegal = x_set != x_f
        crossed = (self._pool_of_layer_jnp(k_f) != self._pool_of_layer_jnp(k0))
        n_hits = None if b.n_reflections is None else b.n_reflections + jnp.round(b.dlog_w[1]).astype(jnp.int32)
        r_out = jnp.stack([x_set, r[1] + step[1], r[2] + step[2]])
        return WallHit(r_out, b.dlog_w[0], crossed, illegal, n_hits, b.exhausted)

    def _pool_of_layer_jnp(self, k):
        return jnp.asarray(self._pool_of_layer)[k]

    def _wall_one(self, r, step, kappa_over_D, rho_over_D, perm_key):
        """The one-membrane slab's rule: at most one membrane event per step (a step shorter than a compartment),
        the outer walls folded."""
        xm = jnp.float32(self.membranes[0])
        x = r[0]; x_new = x + step[0]
        crossed = (x - xm) * (x_new - xm) < 0.0
        d_perp = jnp.where(crossed, jnp.abs(x_new - xm), jnp.float32(0.0))
        p = transmit_probability(kappa_over_D, d_perp)
        u = jax.random.uniform(perm_key, dtype=jnp.float32)
        transmit = crossed & (u < p)
        x1 = jnp.where(crossed & ~transmit, 2.0 * xm - x_new, x_new)   # reflect at membrane
        x1 = self._fold(x1)

        # ── Compartment sentinel: no granted crossing => no change of side ────────
        # `crossed` is a STRICT sign change, so a step landing exactly on the membrane
        # (x_new == xm) gives a zero product and fires no reflection -- while
        # classify_position's strict `x < L/2` reads that same coordinate as the far
        # compartment. The walker changes compartment without crossing. This was the
        # worst of the family on the boundary-landing probe: 80.9% of walkers flipped,
        # with the engine correcting none of them.
        x1, _ = keep_side_planar(x1, xm, x < xm, jnp.float32(1e-4) * xm,
                                 active=~transmit)

        r_out = jnp.array([x1, r[1] + step[1], r[2] + step[2]])
        dlog_w = jnp.where(crossed, -jnp.float32(2.0) * rho_over_D * d_perp, jnp.float32(0.0))
        zero_b = jnp.zeros((), bool)
        # one event per step: the membrane met is the one hit, reflected or crossed
        return WallHit(r_out, dlog_w, transmit, zero_b, crossed.astype(jnp.int32) if self.count_walls else None, zero_b)


class PermeableShell(Geometry):
    """Closed radial two-compartment shell for first-principles permeability validation in
    2D/3D: a PERMEABLE membrane at r=R_in inside a REFLECTING outer wall at r=R_out.

    ``kind='sphere'`` -> r = |x| (3D);  ``kind='cylinder'`` -> r = |x_perp| to ``orientation``
    (2D radial, free along the axis).  Compartment A = {r < R_in} (id 1), B = {R_in < r < R_out} (id 0).
    Closed (no exterior re-entry) and finite-diffusion-exact: the exchange time is the lowest
    (spherical-)Bessel eigenvalue, the clean analog of ``PermeableSlab1D`` for curved membranes.
    """

    only_start_pools = (1,)

    supports_permeability = True   #: has a membrane a walker can cross

    def __init__(self, r_inner, r_outer, permeability, kind='sphere',
                 orientation=(0.0, 0.0, 1.0), surface_relaxivity_t2=None):
        assert kind in ('sphere', 'cylinder')
        self.r_inner = float(r_inner); self.r_outer = float(r_outer)
        self.permeability, self.permeability_table = permeability_of(permeability, 1, "PermeableShell")
        self.kind = kind
        self.surface_relaxivity_t2 = (float(surface_relaxivity_t2)
                                      if surface_relaxivity_t2 is not None else None)
        self.radius = float(r_inner)
        o = np.asarray(orientation, dtype=np.float64); self._o = o / np.linalg.norm(o)
        self._axis = jnp.array(self._o, dtype=jnp.float32)

    @property
    def length_scales(self):
        return LengthScales(min_feature=self.r_inner)

    def _radial(self, r):
        """Radial vector used for the membranes (full r for sphere, perpendicular for cyl)."""
        if self.kind == 'sphere':
            return r
        return r - vdot(r, self._axis) * self._axis     # component perpendicular to axis

    def volume(self):
        if self.kind == 'sphere':
            return (4.0 / 3.0) * np.pi * self.r_inner ** 3          # compartment A
        return np.pi * self.r_inner ** 2

    def surface_area(self):
        if self.kind == 'sphere':
            return 4.0 * np.pi * self.r_inner ** 2
        return 2.0 * np.pi * self.r_inner                          # per unit length

    def init_positions(self, n_walkers, key):
        # uniform inside compartment A (r < R_in)
        # Keep placement's fold_in(key, 1) permutation stream separate from these draws.
        keys = jax.random.split(jax.random.fold_in(key, 0), 3 if self.kind == 'cylinder' else 2)
        v = jax.random.normal(keys[0], (n_walkers, 3), dtype=jnp.float32)
        if self.kind == 'cylinder':
            v = v - (v @ self._axis)[:, None] * self._axis[None, :]
        vhat = v / jnp.linalg.norm(v, axis=1, keepdims=True)
        dim = 3.0 if self.kind == 'sphere' else 2.0
        u = jax.random.uniform(keys[1], (n_walkers,), dtype=jnp.float32) ** (1.0 / dim)
        pos = vhat * (u * jnp.float32(self.r_inner))[:, None]
        if self.kind == 'cylinder':
            zc = jax.random.uniform(keys[2], (n_walkers,), dtype=jnp.float32) * jnp.float32(self.r_inner)
            pos = pos + zc[:, None] * self._axis[None, :]
        return pos

    def classify_position(self, r):
        """Compartment id: 1 for A (r < R_in), 0 for the shell B."""
        rad = jnp.linalg.norm(self._radial(r))
        return jnp.int32(jnp.where(rad < jnp.float32(self.r_inner), 1, 0))

    def _wall(self, r, step, kappa_over_D, rho_over_D, perm_key):
        Rin = jnp.float32(self.r_inner); Rout = jnp.float32(self.r_outer)
        EPS = jnp.float32(1e-7 * self.r_inner); BIG = jnp.float32(1e30)
        step_l = jnp.linalg.norm(step)
        d = step / jnp.maximum(step_l, EPS)
        # work in the radial subspace (sphere: full; cylinder: perpendicular)
        rr = self._radial(r); dd = self._radial(d)
        b = vdot(dd, rr); r2 = vdot(rr, rr)
        dd2 = jnp.maximum(vdot(dd, dd), EPS)      # |perp(d)|^2: 1 for sphere, sin^2(theta) for cylinder

        def first_t(Rk):
            # perpendicular trajectory rr + t*dd hits radius Rk: dd2*t^2 + 2b*t + (r2-Rk^2)=0
            c = r2 - Rk * Rk
            t1, t2, disc = ray_quadric_t(dd2, b, c)
            t1 = jnp.where((disc > 0) & (t1 > EPS) & (t1 < step_l), t1, BIG)
            t2 = jnp.where((disc > 0) & (t2 > EPS) & (t2 < step_l), t2, BIG)
            return jnp.minimum(t1, t2)

        t_in = first_t(Rin); t_out = first_t(Rout)
        hit_in = t_in < t_out
        t_hit = jnp.minimum(t_in, t_out)
        any_hit = t_hit < jnp.float32(1e29)

        r_hit = r + t_hit * d
        rad_hit = self._radial(r_hit)
        n = rad_hit / jnp.maximum(jnp.linalg.norm(rad_hit), EPS)   # outward radial normal
        remaining = step_l - t_hit
        cos_a = jnp.abs(vdot(d, n))
        d_perp = remaining * cos_a                     # the one penetration-depth estimator

        p = transmit_probability(kappa_over_D, d_perp)
        u = jax.random.uniform(perm_key, dtype=jnp.float32)
        transmit = hit_in & any_hit & (u < p)                     # R_out never transmits
        reflect_here = any_hit & (~transmit)

        d_refl = specular(d, n)
        # nudge the reflected walker OFF the membrane onto its own side, so it never
        # straddles the surface (straddling biases the next step's crossing -> breaks
        # detailed balance).  Side: walkers with radius < the hit radius stay inside it.
        NUDGE = jnp.float32(1e-4 * self.r_inner)
        r_rad_mag = jnp.linalg.norm(self._radial(r))
        Rk = jnp.where(hit_in, Rin, Rout)
        r_refl = step_off_wall(r_hit, n, r_rad_mag < Rk, d_refl, remaining, NUDGE)
        r_straight = r + step
        r_out = jnp.where(reflect_here, r_refl, r_straight)

        # safety: never let a walker sit outside the reflecting wall R_out
        rad_out = self._radial(r_out); rmag = jnp.linalg.norm(rad_out)
        over = rmag - Rout
        r_out = jnp.where(over > 0.0, r_out - 2.0 * over * (rad_out / jnp.maximum(rmag, EPS)), r_out)

        # ── Compartment sentinel: no granted crossing => no change of side ────────
        # Compartments here are split at R_inner (classify_position: rad < R_inner). A step
        # landing exactly on R_inner fires no collision and the strict test then reads the
        # far compartment -- the walker changes compartment without crossing. Scaling only
        # the RADIAL part keeps the axial coordinate untouched, so this is correct for the
        # cylinder kind as well as the sphere. O(1) on values already computed.
        _side0 = jnp.linalg.norm(self._radial(r)) < Rin
        r_out, _ = keep_side_radial(r_out, self._radial(r_out), Rin, _side0, NUDGE,
                                    active=~transmit)

        dlog_w = jnp.where(hit_in & any_hit,
                           -rho_over_D * wall_push(transmit, d_perp, NUDGE, cos_a, remaining), jnp.float32(0.0))
        zero_b = jnp.zeros((), bool)
        # one event per step: the wall met is the one hit, reflected or crossed
        return WallHit(r_out, dlog_w, transmit, zero_b, any_hit.astype(jnp.int32) if self.count_walls else None, zero_b)

