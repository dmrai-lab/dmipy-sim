"""Magnetization transfer (MT): the walk's microscopic bound-pool physics.

This module holds the *host-side* MT physics that the Monte-Carlo walk and the
vector-Bloch forward simulation build on. The two-region exchange relations and the
analytic two-pool Bloch--McConnell oracle they are validated against are
dmipy-analytic's (:mod:`dmipy_analytic.relaxation`).

Design: MT is modelled the way Cottaar's MCMRSimulator models it -- **emergently,
from the random walk** -- but the binding event uses *this* codebase's impact-angle
boundary-local-time rule, NOT an angle-blind per-collision count.  A free (liquid)
spin that hits a reactive surface **sticks** with a probability set by the
penetration depth ``d_perp`` of that hit:

    p_stick = min(1, 2 * (kappa_MT / D) * d_perp)                         (1)

the penetration-depth form the engine uses for permeability
(``p_transmit = x / (1 + x)``, ``x = 2 (kappa/D) d_perp``) and surface relaxivity
(``dlog_w = -2 (rho/D) d_perp``).  ``kappa_MT`` (m/s) is therefore a *surface
reactivity* -- a third member of the (rho, kappa, kappa_MT) reactive-velocity
family -- and it is consumed through the SAME per-hit ``d_perp`` channel, so it
inherits that channel's timestep-independence (``Sum 2 d_perp`` converges to the
boundary local time) with no separate ``sqrt(dt)`` factor.

A stuck spin (a) stops diffusing and (b) takes the bound pool's relaxation
(``T2_bound`` -- very short -- ``T1_bound``, ``off_resonance_bound``).  It is
released after an exponentially-distributed dwell time of mean ``dwell_time``.
RF pulses rotate bound spins too, so MT saturation and its transfer to the free
pool are emergent (no super-Lorentzian lineshape is hard-coded).

Two-region exchange bookkeeping (Brownstein--Tarr-style, S/V = surface-to-volume
ratio of the reactive surface):

    k_f = kappa_MT * (S/V)          forward (free -> bound) pseudo-first-order rate
    k_r = 1 / dwell_time            backward (bound -> free) rate
    f_bound = k_f / (k_f + k_r)     equilibrium bound-pool fraction

``k_f = kappa_MT * (S/V)`` is the exact analogue of the surface-relaxation rate
``1/T2_surf = rho * (S/V)``.  These relations (:func:`dmipy_analytic.relaxation.forward_rate`,
:func:`~dmipy_analytic.relaxation.bound_fraction`, ...) are the conversion between the
microscopic ``(kappa_MT, dwell_time)`` knobs and the macroscopic ``(f_bound, k)``
qMT parameterization.

References
----------
Henkelman RM et al. Magn Reson Med 1993;29:759 (two-pool MT).
Sled JG, Pike GB. J Magn Reson 2000/2001 (pulsed MT, super-Lorentzian).
Graham SJ, Henkelman RM. JMRI 1997;7:903 (pulsed MT).
Morrison C, Stanisz G, Henkelman RM. Modeling magnetization transfer for biological-like systems using a semi-solid pool
  with a super-Lorentzian lineshape and dipolar reservoir. J Magn Reson B 1995;108:103-113, doi:10.1006/jmrb.1995.1111
  (super-Lorentzian bound pool).
Gloor M, Scheffler K, Bieri O. Magn Reson Med 2008;60:691 (cut-off of the super-Lorentzian near resonance).
Portnoy S, Stanisz GJ. Magn Reson Med 2007;58:144 (MT-in-simulation).
Stanisz GJ et al. Magn Reson Med 2005;54:507 (qMT tissue parameters).
Cottaar M et al. Imaging Neuroscience 2026, DOI 10.1162/IMAG.a.1177 (MCMRSimulator).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = ["stick_probability", "refuse_unsupported_permeable_mt", "surface_to_volume", "resolve_equilibrate_mode", "equilibrate_burnin_plateau",
           "equilibrium_bound_fraction", "equilibrium_domains", "EquilibriumDomains", "burnin_criterion",
           "BurnInCriterion", "lorentzian_lineshape", "gaussian_lineshape", "super_lorentzian_lineshape",
           "saturation_rate", "super_lorentzian_area", "SUPER_LORENTZIAN_CUTOFF_HZ", "SUPER_LORENTZIAN_RAW_MIN_DT"]


# ── per-hit binding probability (the binding clock on the local time) ─────────────
def stick_probability(d_perp, kappa_MT, D):
    """Probability a free spin sticks at a wall hit of penetration ``d_perp``.

    ``p = 1 - exp(-2 (kappa_MT / D) d_perp)``: the binding clock, of rate ``kappa_MT / D`` per unit boundary local
    time, ringing within the hit's local time ``2 d_perp`` (:func:`~dmipy_sim.geometry._boundary.bind_probability`,
    the walk's own, whose bind carries its geminate rebinds in the dwell, ``dwell_scale``). ``d_perp`` (m) is the
    perpendicular penetration of the residual step past the surface (``remaining * cos_alpha`` in the engine), so a
    grazing hit sticks less than a normal one. Works on scalars or numpy arrays.

    Parameters
    ----------
    d_perp : float or array   penetration depth of the hit (m), >= 0.
    kappa_MT : float          MT surface reactivity (m/s), >= 0.
    D : float                 local diffusivity (m^2/s), > 0.
    """
    # a host-side (numpy) entry point for the analytic oracles, which run off-device.
    return -np.expm1(-2.0 * (kappa_MT / D) * np.asarray(d_perp, dtype=float))


def refuse_unsupported_permeable_mt(geometry, where, *, schedule=True):
    """Refuse the permeable geometries the MT walk does not walk, by name; walk the rest.

    The MT walk binds at a permeable wall by the cross-first rule: at each encounter that touches a wall the crossing
    is decided first (the transmission rule ``p = x / (1 + x)``), then the walker binds with ``p = 1 - exp(-kappa_MT /
    D * l)`` for the encounter's local time ``l = 2 d_perp``, whether it crossed or was reflected (on the near or the
    far face, half each, when it crossed: :data:`~dmipy_sim.geometry._boundary.NEAR_FACE_SHARE`), and freezes at the
    step's end for a dwell that carries the encounter's geminate rebinds (dmrai-lab/dmipy-sim#909, #921, #926). It
    walks every geometry with walls and a
    permeability of one number, one per object, or a :class:`~dmipy_sim.geometry.base.PermeabilitySchedule` (a
    geometry that carries the walker's side carries it through the walk, and the burn-in that equilibrates the bound
    pool before t = 0 reads the first interval of a schedule). The forward vector-Bloch walk takes a permeability
    constant in time, as its walk without binding does (``schedule=False``).

    Raises
    ------
    NotImplementedError
        For a Mesh with a permeable wall (its crossing directions are not walked with binding), and, with
        ``schedule=False``, for a permeability that varies in time; ``where`` names the entry point refusing.
    """
    if geometry._is_packed_myelinated:
        return
    k = getattr(geometry, "permeability", None)
    if k is None or not float(k) > 0.0:
        return
    table = geometry.permeability_table
    why = None
    if not schedule and table is not None and np.asarray(table.breakpoints).size:
        why = "its permeability varies in time (a PermeabilitySchedule), which the vector-Bloch walk does not take"
    elif type(geometry).__name__ == "Mesh":
        why = "a Mesh's crossing directions are not yet walked with binding"
    if why is not None:
        raise NotImplementedError(
            f"{where}: magnetization transfer (kappa_MT > 0) on a permeable {type(geometry).__name__} (permeability "
            f"up to {float(k):.3g} m/s) is not supported: {why}. Walk it impermeable (permeability=None) or with "
            f"kappa_MT=0.0. See dmrai-lab/dmipy-sim#909.")


# ── bound-pool equilibration for the MT walk generator ──────────────────────────
# Shared by ``mt_walk.simulate_mt_trajectories`` (and the packed-myelin MT walk in
# ``core._walk_geometry``).  The saved walk carries no RF/gradient (those are
# replay knobs), so equilibration is purely of the bound-pool OCCUPANCY (and the
# equilibrated spatial state): an all-free start under-fills the macromolecular pool
# and biases the transfer whenever ``1/k_f`` is not ``<<`` the walk duration. The three
# helpers below are the ONE implementation; the forward vector-Bloch engine (``bloch``) and
# the MT trajectory producer (``mt_walk``) both read them.
def surface_to_volume(geometry):
    """S/V (1/m) for the analytic closed shapes used by the 'fast' equilibrium seed;
    None otherwise, so the caller falls back to the geometry-agnostic burn-in."""
    from .physics import _geometry_radius
    name = type(geometry).__name__
    R = _geometry_radius(geometry)
    if R is not None and R > 0.0:
        if name == "Sphere":
            return 3.0 / R
        if name == "Cylinder":
            return 2.0 / R                       # infinite cylinder, lateral wall
    return None


EQUILIBRATE_MODES = ("burnin", "fast", "off")


def resolve_equilibrate_mode(equilibrate_binding, geometry, *, G=None, T2=None, T2_bound=None):
    """Check ``equilibrate_binding`` -> 'burnin' | 'fast' | 'off' for every MT driver.

    Exactly ``'burnin'`` (the default when MT is on: safe, geometry-agnostic), ``'fast'`` or ``'off'``; every other
    value (``'auto'``, ``True``, ``False``, ``None``) is a ValueError naming the three. 'fast' seeds the equilibrium
    occupancy mid-air, so it needs a known S/V (:func:`surface_to_volume`) or, for a
    :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders` cell, its water domains (:func:`equilibrium_domains`), and
    is a ValueError without them, naming the reason the cell's domains are not derived. A driver with a readout passes
    ``G``, ``T2`` and ``T2_bound``: mid-air bound positions are position-invariant only when no gradient is on
    (``G == 0``) or the bound pool is MR-dark (``T2_bound << T2``), and 'fast' is a ValueError otherwise. A driver
    that only records positions (the MT trajectory producer) has no readout and passes none.
    """
    eb = equilibrate_binding
    if not isinstance(eb, str) or eb not in EQUILIBRATE_MODES:
        raise ValueError(f"equilibrate_binding must be exactly 'burnin' | 'fast' | 'off', got {eb!r}; "
                         f"'burnin' is the default, 'off' is spelled 'off' (not False or None), and 'auto' is 'burnin'")
    if eb == "fast":
        if surface_to_volume(geometry) is None:
            from ..geometry import PackedMyelinatedCylinders
            if isinstance(geometry, PackedMyelinatedCylinders):
                reason = _domains_refusal(geometry)
                if reason is not None:
                    raise ValueError(f"equilibrate_binding='fast' seeds each walker with its water domain's equilibrium "
                                     f"bound fraction, which this cell does not have: {reason}: use 'burnin'")
            else:
                raise ValueError("equilibrate_binding='fast' needs a known surface-to-volume (an analytic Sphere or "
                                 "Cylinder); this geometry has none: use 'burnin'")
        if G is not None:
            no_gradient = not bool(np.any(np.asarray(G)))
            dark = (T2 is None) or (T2_bound is not None and float(T2_bound) <= 0.02 * float(T2))
            if not (no_gradient or dark):
                raise ValueError("equilibrate_binding='fast' is unsafe here: a gradient is present and the bound pool "
                                 "is not MR-dark (T2_bound not << T2), so the mid-air bound positions would bias the "
                                 "signal: use 'burnin'")
    return eb


BURNIN_TOLERANCE = 0.01
"""The burn-in's relative tolerance: the bound fraction is at equilibrium when it is within ``0.01 P_eq`` plus two
standard errors of the ensemble's mean (never less than the binomial error of ``P_eq`` in the ensemble's walkers); with no known equilibrium the occupancy has plateaued when the two halves of the
window differ by no more than ``0.01`` of the occupancy plus two standard errors of their difference."""

BURNIN_RELAXATIONS = 5.0
"""Relaxation times a burn-in with a known equilibrium runs at least: ``exp(-5) = 0.7 %`` of the all-free start's
deficit is left, below the standard error of any ensemble that resolves the bound fraction."""

BURNIN_WINDOW = 8
"""Chunks (one dwell each) of the plateau window when no equilibrium is known: at least eight exchange times, the
exchange time ``1 / (k_f + k_r)`` being at most the dwell."""

BURNIN_MIN_CHUNKS = 40
"""The burn-in's cap in chunks, raised to the minimum plus twenty where the relaxation time asks for more."""


def _first_permeabilities(geometry, n_objects):
    """The permeability (m/s) of each of the geometry's ``n_objects`` walls at the first interval of time."""
    table = geometry.permeability_table
    if table is not None:
        return np.broadcast_to(np.asarray(table.values[0], float), (n_objects,))
    k = geometry.permeability
    return np.full(n_objects, 0.0 if k is None else float(k))


_DOMAINS_REFUSAL = ("only a sheath that is unseeded and sealed from every seeded pool (the reach of "
                    "placement_is_stationary) has a closed form")


def _domains_refusal(geometry):
    """Why a :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders` cell has no water domains of its own here, or None."""
    if not geometry.sheath_in_reach:
        return None
    if "myelin" in geometry.seeded_pools:
        return f"the myelin pool is seeded: {_DOMAINS_REFUSAL}"
    return f"the myelin pool is reachable from a seeded pool through an open face: {_DOMAINS_REFUSAL}"


class EquilibriumDomains(NamedTuple):
    """The equilibrium bound fraction of a cell, per water domain (:func:`equilibrium_domains`): ``domains`` the
    records, or None with ``reason`` stating why the cell has none."""
    domains: tuple | None
    reason: str | None

    @property
    def p_eq(self):
        """The seeded ensemble's equilibrium bound fraction, ``sum_d weight_d p_eq_d``; None with no domains."""
        if self.domains is None:
            return None
        return float(sum(d["weight"] * d["p_eq"] for d in self.domains))


def equilibrium_domains(geometry, kappa_MT, dwell_time):
    """The equilibrium bound fraction of a :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders` cell, per water domain.

    The two-pool model of the bound pool (Henkelman et al. 1993): a free spin binds at a wall at the rate
    ``k_f = kappa_MT S / V`` per unit free time and a bound one leaves at ``k_r = 1 / dwell_time``, so a closed domain
    of surface ``S`` and volume ``V`` holds the stationary bound fraction ``P = x / (1 + x)``,
    ``x = kappa_MT dwell_time S / V`` (``dmipy_analytic.relaxation.bound_fraction``). The walk binds at every
    encounter with a wall, from whichever side the walker comes and whether it crosses or is reflected, so ``S``
    counts every face a walker of the domain meets, once per face and side. The domains are the cell's
    (:meth:`~dmipy_sim.geometry.PackedMyelinatedCylinders.water_domains`): the lumen of each myelinated cylinder,
    whose sealed axolemma is its own wall (``S / V = 2 / a_k``); the lumen of each sealed plain cylinder, its own
    wall (``2 / b_k``); the exterior, the extra pool and the lumina of the open plain cylinders, whose ``S`` holds
    the outer face of each myelinated and each sealed plain cylinder once and both faces of each open plain wall.

    A walker starts in the domain of its start position, and the placement is uniform by area over the seeded
    pools, so domain ``d`` holds the share ``weight_d`` = its seeded area over the seeded area of the cell; the seeded
    ensemble's equilibrium is ``sum_d weight_d P_d`` (:attr:`EquilibriumDomains.p_eq`).

    Parameters
    ----------
    geometry : PackedMyelinatedCylinders
    kappa_MT : float          MT surface reactivity (m/s).
    dwell_time : float        mean dwell of a bound spin (s).

    Returns
    -------
    EquilibriumDomains
        ``domains``: one record per domain holding seeded water, lumina first in the cylinders' order and the
        exterior last, each ``{pools, cylinders, volume (m^2), surface (m), surface_to_volume (1/m), weight, p_eq}``
        (per unit length; ``pools`` the pools whose water it holds, ``cylinders`` the cylinders whose lumen it
        holds). Or ``domains`` None and ``reason`` the reason, when a sheath is seeded or reachable from a seeded
        pool through an open face (:attr:`~dmipy_sim.geometry.PackedMyelinatedCylinders.reachable_pools`, the
        predicate of ``placement_is_stationary``): the sheath's water then joins a domain this form does not count.

    Raises
    ------
    TypeError
        For any other geometry (:func:`equilibrium_bound_fraction` states theirs).
    """
    from ..geometry import PackedMyelinatedCylinders
    if not isinstance(geometry, PackedMyelinatedCylinders):
        raise TypeError(f"equilibrium_domains takes a PackedMyelinatedCylinders cell, got {type(geometry).__name__}; "
                        f"equilibrium_bound_fraction states the equilibrium of the other geometries")
    reason = _domains_refusal(geometry)
    if reason is not None:
        return EquilibriumDomains(None, reason)
    kappa, tau = float(kappa_MT), float(dwell_time)
    p = lambda sv: (kappa * tau * sv) / (1.0 + kappa * tau * sv)
    cells = geometry.water_domains()
    total = sum(c.seeded_area for c in cells)
    domains = tuple(dict(pools=list(c.pools), cylinders=list(c.cylinders), volume=c.volume, surface=c.surface,
                         surface_to_volume=c.surface_to_volume, weight=c.seeded_area / total,
                         p_eq=p(c.surface_to_volume)) for c in cells)
    return EquilibriumDomains(domains, None)


def equilibrium_bound_fraction(geometry, kappa_MT, dwell_time):
    """The bound fraction of the walkers a geometry seeds once the walk has equilibrated, or ``None`` where the
    geometry has no closed form here.

    A free spin binds at a wall at the rate ``k_f = kappa_MT S / V`` per unit free time and a bound one leaves at
    ``k_r = 1 / dwell_time``, so the stationary bound fraction of a closed domain of surface ``S`` (every face a
    walker reaches, counted once per face) and volume ``V`` is ``P_eq = x / (1 + x)``, ``x = kappa_MT dwell_time S / V``
    (``dmipy_analytic.relaxation.bound_fraction``; with the bound pool on each face of area density
    ``kappa_MT dwell_time`` times the free water's, the continuum slab of ``BlochTorrey1D``). ``S`` and ``V`` are the
    geometry's own:

    * a sealed :class:`~dmipy_sim.geometry.Sphere` or :class:`~dmipy_sim.geometry.Cylinder`: ``S / V = 3 / R``, ``2 / R``;
    * a :class:`~dmipy_sim.geometry.PermeableSlab1D` whose membranes all let water through: both faces of each of its
      ``n`` membranes in the length ``L``, ``S / V = 2 n / L``;
    * :class:`~dmipy_sim.geometry.PackedCylinders` / :class:`~dmipy_sim.geometry.PackedSpheres` seeded over the whole
      cell, all walls permeable: both faces of every object in the cell, ``S / V = 2 surface_area() / L^d``
      (``d = 2`` per unit length, ``3``); all walls sealed: each pool at its own ``S / V`` (an object's interior, the
      interstitial space with its one face of every object) weighted by the walkers it is seeded with, its volume
      fraction.

    * :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders` whose sheaths are unseeded and sealed from every seeded
      pool: the sum over its water domains of each domain's equilibrium weighted by its seeded share
      (:func:`equilibrium_domains`), ``None`` where the cell has no domains.

    Mixed sealed and permeable walls of a plain packing, a pool seeded alone in a permeable pack, a Mesh and the rest:
    ``None``.
    """
    from ..geometry import PackedCylinders, PackedMyelinatedCylinders, PackedSpheres, PermeableSlab1D
    if isinstance(geometry, PackedMyelinatedCylinders):
        return equilibrium_domains(geometry, kappa_MT, dwell_time).p_eq
    from ..geometry.analytic import Cylinder, Sphere
    kappa, tau = float(kappa_MT), float(dwell_time)
    p = lambda sv: (kappa * tau * sv) / (1.0 + kappa * tau * sv)
    if isinstance(geometry, (Sphere, Cylinder)):
        if _first_permeabilities(geometry, 1)[0] > 0.0:
            return None
        return p((3.0 if isinstance(geometry, Sphere) else 2.0) / float(geometry.radius))
    if isinstance(geometry, PermeableSlab1D):
        if np.all(_first_permeabilities(geometry, len(geometry.membranes)) > 0.0):
            return p(2.0 * len(geometry.membranes) / geometry.length)
        return None
    if isinstance(geometry, (PackedCylinders, PackedSpheres)) and geometry.pool is None:
        spheres = isinstance(geometry, PackedSpheres)
        radii = np.asarray(geometry._radii_np, float) if spheres else geometry.radii
        cell = geometry._L_float ** 3 if spheres else geometry.cell_measure
        volume = geometry.volume()                         # per unit length for cylinders
        k = _first_permeabilities(geometry, radii.size)
        if np.all(k > 0.0):
            return p(2.0 * geometry.surface_area() / cell)
        if np.all(k == 0.0):
            inside = (3.0 if spheres else 2.0) / radii
            v_k = ((4.0 / 3.0) * np.pi * radii ** 3) if spheres else (np.pi * radii ** 2)
            outside = geometry.surface_area() / (cell - volume)
            return float(np.sum(v_k / cell * p(inside)) + (cell - volume) / cell * p(outside))
        return None
    return None


class BurnInCriterion(NamedTuple):
    """The stopping rule of the MT burn-in, as the walk records it (``CoefficientWalk.work["mt_equilibration"]``).

    ``kind`` is ``"equilibrium"`` (``p_eq`` known: stop when the ensemble's bound fraction is within ``tolerance
    * p_eq`` plus two standard errors of it, after at least ``min_chunks`` chunks of the relaxation time) or
    ``"plateau"`` (stop when the two halves of the last ``window`` chunks differ by no more than ``tolerance`` of the
    occupancy plus two standard errors of the difference). ``chunk_s`` is a chunk's duration, ``max_chunks`` the cap.
    For a :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders` cell, ``equilibrium_domains`` holds the records of
    :func:`equilibrium_domains` (``p_eq`` their seeded-weight sum) or ``p_eq_reason`` the reason it has none; both are
    None for every other geometry and the record then carries neither."""
    kind: str
    p_eq: float | None
    tolerance: float
    window: int
    min_chunks: int
    max_chunks: int
    chunk_s: float
    equilibrium_domains: tuple | None = None
    p_eq_reason: str | None = None


def burnin_criterion(geometry, kappa_MT, dwell_time, diffusivity, chunk_s):
    """The :class:`BurnInCriterion` of a walk: the equilibrium of :func:`equilibrium_bound_fraction` where it exists,
    else the plateau. The relaxation time is the larger of the dwell (the exchange time is at most it) and the pore's
    slowest diffusive time ``1 / (D pore_rate)`` (``LengthScales.pore_rate``, a sphere of the smallest feature when the
    geometry declares none). A :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders` cell's criterion carries its
    water domains (:func:`equilibrium_domains`) or the reason it has none."""
    from ..geometry import PackedMyelinatedCylinders
    from .physics import length_scales_of
    domains = reason = None
    if isinstance(geometry, PackedMyelinatedCylinders):
        table = equilibrium_domains(geometry, kappa_MT, dwell_time)
        domains, reason, p_eq = table.domains, table.reason, table.p_eq
    else:
        p_eq = equilibrium_bound_fraction(geometry, kappa_MT, dwell_time)
    if p_eq is None:
        return BurnInCriterion("plateau", None, BURNIN_TOLERANCE, BURNIN_WINDOW, BURNIN_WINDOW,
                               BURNIN_MIN_CHUNKS, float(chunk_s), None, reason)
    ls = length_scales_of(geometry)
    rate = ls.pore_rate if ls.pore_rate is not None else (
        (2.0816 / ls.min_feature) ** 2 if ls.min_feature else 0.0)
    t_relax = max(float(dwell_time), 1.0 / (float(diffusivity) * rate) if rate > 0.0 else 0.0)
    n_min = max(1, int(np.ceil(BURNIN_RELAXATIONS * t_relax / float(chunk_s))))
    return BurnInCriterion("equilibrium", float(p_eq), BURNIN_TOLERANCE, 1, n_min,
                           max(BURNIN_MIN_CHUNKS, n_min + 20), float(chunk_s), domains, None)


def equilibrate_burnin_plateau(chunk_fn, r0, keys, brem0, criterion):
    """Adaptive burn-in of the bound pool (geometry-agnostic), stopped by a stated :class:`BurnInCriterion`.

    ``chunk_fn(r, keys, brem)`` advances the whole ensemble one chunk (~one dwell) and returns ``(r, keys, brem,
    occupancy)``, ``occupancy`` the walkers' chunk-mean bound fractions. The preamble is discarded and the equilibrated
    ``(r, keys, brem, record)`` returned; ``record`` is the criterion, the chunks run, the occupancy and whether it
    held (``converged``), and the criterion's ``equilibrium_domains`` or ``p_eq_reason`` where it states one."""
    r, k, brem = r0, keys, brem0
    history, converged, occ, n_run = [], False, float("nan"), 0
    for n_run in range(1, int(criterion.max_chunks) + 1):
        r, k, brem, bf = chunk_fn(r, k, brem)
        bf = np.asarray(bf, np.float64)
        history.append(bf)
        occ = float(bf.mean())
        se = float(bf.std() / np.sqrt(bf.size))
        if criterion.kind == "equilibrium":
            # the ensemble of n walkers resolves P_eq to the binomial error at best, however few of them are bound
            se = max(se, float(np.sqrt(criterion.p_eq * (1.0 - criterion.p_eq) / bf.size)))
            if n_run >= criterion.min_chunks and abs(occ - criterion.p_eq) <= criterion.tolerance * criterion.p_eq + 2.0 * se:
                converged = True
                break
        elif n_run >= 2 * (criterion.window // 2):
            a = np.mean(history[-criterion.window:-criterion.window // 2], axis=0)
            b = np.mean(history[-criterion.window // 2:], axis=0)
            diff = float(b.mean() - a.mean())
            se_diff = float(np.hypot(a.std(), b.std()) / np.sqrt(bf.size))
            if abs(diff) <= criterion.tolerance * occ + 2.0 * se_diff:
                converged = True
                break
    record = dict(kind=criterion.kind, p_eq=criterion.p_eq, tolerance=criterion.tolerance, window=criterion.window,
                  min_chunks=criterion.min_chunks, max_chunks=criterion.max_chunks, chunk_s=criterion.chunk_s,
                  chunks_run=n_run, occupancy=occ, converged=converged)
    if criterion.equilibrium_domains is not None:
        record["equilibrium_domains"] = [dict(d) for d in criterion.equilibrium_domains]
    if criterion.p_eq_reason is not None:
        record["p_eq_reason"] = criterion.p_eq_reason
    return r, k, brem, record


# ---------------------------------------------------------------------------------------------------
# Bound-pool absorption lineshapes G(Delta) and the saturation rate W = pi omega1^2 G(Delta)
#
# Convention (stated once): ``delta`` is the ANGULAR offset from resonance in rad/s, ``G`` is in seconds, and
# each lineshape is normalised over the two-sided axis, ``integral G d(delta) = 1``.  ``omega1`` is the RF
# amplitude in rad/s and ``W`` is in 1/s.  (Papers quoting the offset in Hz write G(2 pi Delta).)
# ---------------------------------------------------------------------------------------------------

SUPER_LORENTZIAN_CUTOFF_HZ = 1000.0
"""Default offset (Hz) below which the super-Lorentzian is extrapolated, not integrated."""

SUPER_LORENTZIAN_RAW_MIN_DT = 1e-9
"""Smallest ``|delta| T2b`` (dimensionless) at which the raw orientation integral is supported: there it agrees with an
independent integration in the logarithmic distance from the magic angle to better than 1e-6 relative (measured 2e-9
at 1e-10; the fixed panels start closing on the magic angle at 1e-10 and are 3e-4 off at 1e-12, 1.7 % at
``delta = 1e-8`` rad/s for ``T2b = 12 us``)."""

_SL_NODE_FACTORS = (1.0, 1.5, 2.0, 2.5, 3.0)  # spline nodes, in cutoffs, on each side of resonance
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def _check_T2b(T2b):
    t = float(T2b)
    if not (np.isfinite(t) and t > 0.0):
        raise ValueError(f"T2b must be a finite, positive time in seconds, got {T2b!r}")
    return t


def lorentzian_lineshape(delta, T2b):
    """Lorentzian ``G(delta) = (T2b / pi) / (1 + (delta T2b)^2)`` (s; ``delta`` in rad/s)."""
    T = _check_T2b(T2b)
    d = np.asarray(delta, dtype=np.float64)
    return (T / np.pi) / (1.0 + (d * T) ** 2)


def gaussian_lineshape(delta, T2b):
    """Gaussian ``G(delta) = T2b / sqrt(2 pi) exp(-(delta T2b)^2 / 2)`` (s; ``delta`` in rad/s)."""
    T = _check_T2b(T2b)
    d = np.asarray(delta, dtype=np.float64)
    return T / np.sqrt(2.0 * np.pi) * np.exp(-0.5 * (d * T) ** 2)


def _super_lorentzian_integral(delta, T):
    """``G(delta) = int_0^1 du sqrt(2/pi) T' exp(-2 (delta T')^2)``, ``T' = T / |3 u^2 - 1|``, ``delta > 0``.

    The integrand is smooth except where ``3 u^2 = 1`` (the magic angle), where it falls to 0 over a width
    set by ``delta T``; the integral is taken in composite Gauss-Legendre panels whose edges close
    geometrically on ``u0 = 1/sqrt(3)`` from both sides.
    """
    u0 = 1.0 / np.sqrt(3.0)
    d = np.asarray(delta, dtype=np.float64)[..., None]
    out = np.zeros(d.shape[:-1])
    # offsets from the magic angle: 0, then geometric from far below the peak width up to the interval
    reach = np.concatenate([[0.0], np.geomspace(1e-10, 1.0, 48)])
    for lo_edge, hi_edge, side in ((0.0, u0, -1.0), (u0, 1.0, 1.0)):
        span = (u0 - lo_edge) if side < 0 else (hi_edge - u0)
        r = np.minimum(reach * span, span)
        r[-1] = span
        for a, b in zip(r[:-1], r[1:]):
            if b <= a:
                continue
            x = 0.5 * (b - a) * _GL_X + 0.5 * (b + a)  # distance from u0
            w = 0.5 * (b - a) * _GL_W
            u = u0 + side * x
            a3 = np.abs(3.0 * u * u - 1.0)
            Tp = T / a3
            f = np.sqrt(2.0 / np.pi) * Tp * np.exp(-2.0 * (d * Tp) ** 2)
            out = out + f @ w
    return out


def _check_cutoff(cutoff_hz, T):
    cutoff = float(cutoff_hz)
    if not (np.isfinite(cutoff) and cutoff >= 0.0):
        raise ValueError(f"cutoff_hz must be a finite non-negative frequency in Hz, got {cutoff_hz!r}")
    if cutoff > 0.0 and 2.0 * np.pi * cutoff * T < SUPER_LORENTZIAN_RAW_MIN_DT:
        raise ValueError(f"cutoff_hz={cutoff_hz!r} Hz puts the spline nodes below the supported range of the raw integral "
                         f"(2 pi cutoff_hz T2b >= {SUPER_LORENTZIAN_RAW_MIN_DT:g})")
    return cutoff


def _extrapolation_spline(wc, T):
    from scipy.interpolate import CubicSpline

    nodes = wc * np.asarray(_SL_NODE_FACTORS)
    vals = _super_lorentzian_integral(nodes, T)
    return CubicSpline(np.concatenate([-nodes[::-1], nodes]), np.concatenate([vals[::-1], vals]))


def super_lorentzian_lineshape(delta, T2b, *, cutoff_hz=SUPER_LORENTZIAN_CUTOFF_HZ):
    """Super-Lorentzian ``G(delta)``: Gaussians of width ``T2b / |3 cos^2 th - 1|`` averaged over orientation.

    ``G = int_0^{pi/2} sin th d th sqrt(2/pi) T' exp(-2 (delta T')^2)`` with ``T' = T2b / |3 cos^2 th - 1|`` (a
    time, the Gaussian's ``T2``; Morrison, Stanisz & Henkelman 1995), ``delta`` in rad/s, result in seconds.

    **Two modes, chosen by ``cutoff_hz``.**

    * ``cutoff_hz > 0`` (default 1 kHz, ``SUPER_LORENTZIAN_CUTOFF_HZ``), *extrapolated*: for ``|delta| < 2 pi cutoff_hz``
      the lineshape is an EVEN cubic spline through the integral's values at ``+-{1, 1.5, 2, 2.5, 3} x`` the cutoff,
      evaluated across the gap.  The integral diverges logarithmically at ``delta -> 0`` (the magic angle) and the
      spin system is not in the regime the lineshape describes there, so replacing the core is the practice of the
      qMT literature (Gloor et al. 2008 extrapolate below 1 kHz; Malik et al. fit a spline across +-1 kHz).  The
      knot rule here is this module's own choice and is not claimed to match any one toolbox's knots.
      **The result is NOT unit-normalised**: the replacement core is smaller than the true core and nothing is
      renormalised, so the total area is below 1 and depends on ``T2b`` and the cutoff through
      ``2 pi cutoff_hz T2b`` (0.948 at ``T2b = 12 us``, 1 kHz).  ``super_lorentzian_area`` gives it.
    * ``cutoff_hz == 0``, *raw*: the orientation integral itself, unit area, no extrapolation.  Supported only for
      ``|delta| T2b >= SUPER_LORENTZIAN_RAW_MIN_DT`` (1e-9; relative accuracy 1e-6 there); below it, and at
      ``delta = 0`` where it is infinite, it is refused by name.
    """
    T = _check_T2b(T2b)
    cutoff = _check_cutoff(cutoff_hz, T)
    d = np.abs(np.asarray(delta, dtype=np.float64))
    wc = 2.0 * np.pi * cutoff
    if cutoff == 0.0 and np.any(d * T < SUPER_LORENTZIAN_RAW_MIN_DT):
        raise ValueError(f"the raw super-Lorentzian (cutoff_hz=0) is supported only for |delta| T2b >= "
                         f"{SUPER_LORENTZIAN_RAW_MIN_DT:g} (diverges at delta = 0); give a positive cutoff_hz to extrapolate "
                         f"across resonance")
    inside = d < wc
    out = np.empty(d.shape)
    if np.any(~inside):
        out[~inside] = _super_lorentzian_integral(d[~inside], T)
    if np.any(inside):
        out[inside] = _extrapolation_spline(wc, T)(d[inside])
    return out


def super_lorentzian_area(T2b, *, cutoff_hz=SUPER_LORENTZIAN_CUTOFF_HZ):
    """Total two-sided area ``integral G d(delta)`` of ``super_lorentzian_lineshape(., T2b, cutoff_hz=)``.

    ``1 - C_raw + C_spline``: the raw core is the orientation average of the Gaussian core areas,
    ``C_raw = int_0^1 du erf(sqrt(2) wc T')`` with ``wc = 2 pi cutoff_hz``, ``T' = T2b / |3 u^2 - 1|``, and
    ``C_spline`` the integral of the replacement spline over ``[-wc, wc]``.  Exactly 1 for ``cutoff_hz = 0``.
    """
    from scipy import integrate
    from scipy.special import erf

    T = _check_T2b(T2b)
    cutoff = _check_cutoff(cutoff_hz, T)
    if cutoff == 0.0:
        return 1.0
    wc = 2.0 * np.pi * cutoff
    u0 = 1.0 / np.sqrt(3.0)
    raw = sum(integrate.quad(lambda u: erf(np.sqrt(2.0) * wc * T / max(abs(3.0 * u * u - 1.0), 1e-300)), a, b,
                             limit=400, epsabs=0, epsrel=1e-12)[0] for a, b in ((0.0, u0), (u0, 1.0)))
    return float(1.0 - raw + _extrapolation_spline(wc, T).integrate(-wc, wc))


_LINESHAPES = {"lorentzian": lorentzian_lineshape, "gaussian": gaussian_lineshape,
               "super_lorentzian": super_lorentzian_lineshape}


def saturation_rate(delta, omega1, T2b, *, lineshape, **options):
    """Bound-pool saturation rate ``W(delta) = pi omega1^2 G(delta)`` in 1/s (Henkelman et al. 1993).

    ``delta`` (offset) and ``omega1`` (RF amplitude, ``gamma B1``) are in rad/s; ``lineshape`` is required and
    one of ``"lorentzian"``, ``"gaussian"``, ``"super_lorentzian"``.  ``options`` go to the lineshape: for the
    super-Lorentzian ``cutoff_hz`` (default 1 kHz extrapolated; ``0`` the raw integral, supported range stated at
    ``super_lorentzian_lineshape``); the other two take none.
    """
    if lineshape not in _LINESHAPES:
        raise ValueError(f"unknown lineshape {lineshape!r}; one of {sorted(_LINESHAPES)}")
    w1 = np.asarray(omega1, dtype=np.float64)
    if np.any(w1 < 0) or not np.all(np.isfinite(w1)):
        raise ValueError(f"omega1 must be finite and non-negative (rad/s), got {omega1!r}")
    if options and lineshape != "super_lorentzian":
        raise TypeError(f"lineshape {lineshape!r} takes no options, got {sorted(options)}")
    return np.pi * w1 ** 2 * _LINESHAPES[lineshape](delta, T2b, **options)


def __getattr__(name):
    from .._moved import refuse
    raise refuse(__name__, name)
