"""Shared boundary primitives: one implementation of each rule, for every geometry.

Why this module exists
----------------------
The compartment sentinel (dmrai-lab/dmipy-sim#86) was written seven times, once per
geometry, and the copies drifted into three different spellings of the same rule:

    Sphere/Cylinder/Ellipsoid/PackedSpheres   jnp.where(inside, d >= R, d <= R)
    PackedCylinders                           geo_in != want_in
    PermeableSlab1D/PermeableShell            (x < wall) != side0

Those are not equivalent. The `!=` forms leave the tie unresolved: a walker landing
EXACTLY on the surface is on neither side, and in float32 that tie is real -- |q| - R
evaluates to exactly 0.0 for such endpoints, and two equally-correct-looking spellings
of "is it inside" then disagree depending on how XLA fuses them. That cost a debugging
cycle on PackedCylinders and left the slab and the shell with the defective form still
in place after the others were fixed.

A rule that must hold identically for every geometry belongs in one function. The
geometry supplies its own surface parametrisation; the DECISION lives here.

The invariant, stated once
--------------------------
A walker may change compartment only where a crossing was granted. Everywhere else its
side is fixed, and equality counts as the wrong side for BOTH compartments -- an interior
walker must be strictly inside, an exterior walker strictly outside. That is what makes
the rule total: there is no coordinate for which it declines to decide.
"""
from __future__ import annotations
from typing import NamedTuple

from dmipy_sim._lazy_jax import jax, jnp
import numpy as np

# Plain Python floats, NOT jnp scalars. A module-level jnp value is a DEVICE buffer created
# at import, and `gpu.py` calls `jax.clear_caches()` on session teardown -- after which every
# use raises "Array has been deleted with shape=float32[]". As weak-typed Python floats these
# promote against float32 operands without changing the arithmetic.
_TINY = 1e-30

# Half-width of the "too close to call" band around a surface, RELATIVE to the radius.
# float32 has ~1.2e-7 relative precision, so a point within a few ulps of |q| = R is
# classified differently by mathematically identical spellings: `norm(q) < R` takes a
# sqrt, `dot(q,q) < R*R` does not, and near the wall they disagree. The geometries do not
# even agree among themselves -- Sphere and the packed classes compare squares, while
# PermeableShell compares the norm -- so there is no single spelling to match. Treat
# anything inside this band as ON the wall and move it off. 1e-6 is ~8x float32 eps and
# ~100x tighter than a typical NUDGE (1e-4 R), so a corrected point is unambiguous under
# every spelling while the band itself is far too thin to perturb the physics.
_SURF_EPS = 1e-6



def vdot(a, b):
    """``sum_i a[..., i] b[..., i]`` over the last axis, as elementwise products added in index order. A contraction
    (``jnp.dot``, ``@``) of a walker's vectors becomes, under the batch's ``vmap``, a matrix product whose kernel the
    compiler picks from the batch's shape (a fused multiply-add kernel for a large batch, plain loops for a small
    one); this sum is the walker's own, so the walk's arithmetic does not depend on how its walkers are batched."""
    a, b = jnp.asarray(a), jnp.asarray(b)
    acc = a[..., 0] * b[..., 0]
    for i in range(1, int(a.shape[-1])):
        acc = acc + a[..., i] * b[..., i]
    return acc

def representable_nudge(nudge, extent):
    """The larger of ``nudge`` and eight float32 ulps at ``extent`` (the largest coordinate magnitude a walker
    can have): a nudge a float32 coordinate can carry. A geometry's nudge is a fraction of its smallest feature
    (``1e-4 R``), and in a domain much larger than the feature that is below the coordinate's own resolution --
    on the 1 mm DiSCo strands ``1e-4 R_min`` is 72 pm against a 116 pm ulp -- so a walker set "just inside" its
    wall rounds onto it and reads as outside at the next classification."""
    import numpy as _np
    return max(float(nudge), 8.0 * float(_np.spacing(_np.float32(abs(float(extent))))))


def keep_side_radial(pos, q, R, want_inside, nudge, active=True):
    """Force ``pos`` strictly onto ``want_inside``'s side of the surface |q| = R.

    Covers every geometry whose boundary is a level set of a distance: Sphere and
    Cylinder (object at the frame origin, so ``q`` is the position itself, 3-D or the
    2-D in-plane part), PackedCylinders and PackedSpheres (``q`` the minimum-image
    offset to the relevant object), and PermeableShell (``q`` the radial component, so
    the axial coordinate is untouched).

    Parameters
    ----------
    pos : the proposed end-of-step position, in whatever frame ``q`` is measured.
    q : offset from the surface's centre to ``pos``; ``|q| = R`` is the wall.
    R : the wall radius.
    want_inside : bool, the side the walker must be on.
    nudge : how far off the wall to place a corrected walker.

    Returns
    -------
    (pos_corrected, wrong) -- ``wrong`` is the sentinel-fired flag, worth counting.
    """
    d2 = jnp.sum(q * q, axis=-1)
    R2 = R * R
    # decide on SQUARED distances against a tie-band (see _SURF_EPS): a point closer to the
    # wall than float32 can resolve belongs to neither side and is moved off it
    wrong = jnp.where(want_inside, d2 >= R2 * (1.0 - _SURF_EPS),
                                   d2 <= R2 * (1.0 + _SURF_EPS))
    wrong = jnp.logical_and(active, wrong)
    d = jnp.sqrt(jnp.maximum(d2, jnp.float32(0.0)))
    target = jnp.where(want_inside, R - nudge, R + nudge)
    # move ALONG q, so components orthogonal to it (e.g. a cylinder's axial coordinate)
    # are preserved exactly
    return jnp.where(wrong, pos + q * (target / jnp.maximum(d, _TINY) - jnp.float32(1.0)),
                     pos), wrong


def keep_side_radial_host(pos, q, R, want_inside, nudge, active=True):
    """:func:`keep_side_radial` of float32 rows in NumPy, bit for bit the eager JAX operations it replaces: ``pos`` and
    ``q`` ``(n, ndim)``, ``R`` ``(n,)``, ``want_inside`` a bool, ``nudge`` a float32 scalar and ``active`` a bool or
    a bool ``(n,)``. Returns the corrected
    positions (the seeding pulls a point onto its side of the nearest wall without JAX)."""
    pos, q, R = (np.asarray(a, np.float32) for a in (pos, q, R))
    nudge = np.float32(nudge)
    with np.errstate(over="ignore", invalid="ignore"):
        sq = q * q
        # XLA's float32 reduction of a short row adds the even lanes first, ((s0 + s2) + s1) for three
        d2 = (sq[:, 0] + sq[:, 2]) + sq[:, 1] if sq.shape[-1] == 3 else np.sum(sq, axis=-1, dtype=np.float32)
        R2 = R * R
        if want_inside:
            wrong = d2 >= R2 * np.float32(1.0 - _SURF_EPS)
        else:
            wrong = d2 <= R2 * np.float32(1.0 + _SURF_EPS)
        wrong = np.logical_and(active, wrong)
        d = np.sqrt(np.maximum(d2, np.float32(0.0)))
        target = R - nudge if want_inside else R + nudge
        moved = pos + q * (target / np.maximum(d, np.float32(_TINY)) - np.float32(1.0))[:, None]
    return np.where(wrong[:, None], moved, pos).astype(np.float32)


def keep_side_planar(x, x_wall, want_below, nudge, active=True):
    """Force scalar coordinate ``x`` strictly onto ``want_below``'s side of ``x_wall``.

    For PermeableSlab1D, whose membrane is a plane rather than a curved surface. The
    crossing test there is a STRICT sign change, so a step landing exactly on the
    membrane fires no reflection while the classifier reads the far compartment.
    """
    wrong = jnp.logical_and(active, jnp.where(want_below, x >= x_wall, x <= x_wall))
    return jnp.where(wrong, jnp.where(want_below, x_wall - nudge, x_wall + nudge), x), wrong


def keep_side_quadric(pos, Q, want_inside, rel_nudge, active=True):
    """Force ``pos`` strictly onto ``want_inside``'s side of the quadric Q = 1.

    For Ellipsoid, where the surface is ``r.D.r = 1`` rather than a constant distance.
    Scaling by sqrt(target/Q) moves along the ray from the centre, which is the
    ellipsoid's own radial direction, so the corrected point stays on the same ray.
    ``rel_nudge`` is the offset as a FRACTION of the semiaxis, since "distance off the
    wall" is direction-dependent here.
    """
    wrong = jnp.where(want_inside, Q >= jnp.float32(1.0) - _SURF_EPS,
                                   Q <= jnp.float32(1.0) + _SURF_EPS)
    target = jnp.where(want_inside, (jnp.float32(1.0) - rel_nudge) ** 2,
                                    (jnp.float32(1.0) + rel_nudge) ** 2)
    wrong = jnp.logical_and(active, wrong)
    return jnp.where(wrong, pos * jnp.sqrt(target / jnp.maximum(Q, _TINY)), pos), wrong


# ─────────────────────────────────────────────────────────────────────────────
# Ray/surface intersection and reflection.
#
# Before this, `geometries.py` carried 12 hand-written hit computations, 16 copies of the
# specular formula and 5 of the transmit probability. Four classes (Sphere, Cylinder,
# PackedCylinders, PackedSpheres) computed the SAME discriminant, differing only in 2-D vs
# 3-D and scalar vs batched -- distinctions jnp handles for free. Ellipsoid and
# PermeableShell used the general quadric, of which the other four are the A = 1 case.
#
# One implementation each means a fix lands once instead of nine times, which is the whole
# point: the compartment sentinel had to be fixed in seven places and two were missed.
# ─────────────────────────────────────────────────────────────────────────────


def ray_sphere_t(q, d, R):
    """Entry/exit parameters of the ray ``q + t d`` against ``|x| = R``, for UNIT ``d``.

    Works scalar or batched: ``q`` and ``d`` are reduced over their last axis, so a
    single 3-vector, a 2-D in-plane vector, or an (N, k) stack of offsets to N objects
    all go through unchanged.

    Returns ``(t_entry, t_exit, disc)``. ``disc < 0`` means the ray misses; the roots are
    computed from the clipped discriminant so they stay finite either way, and callers
    decide what a miss means using ``disc``.
    """
    dp = jnp.sum(d * q, axis=-1)
    disc = dp * dp - (jnp.sum(q * q, axis=-1) - R * R)
    sq = jnp.sqrt(jnp.maximum(disc, jnp.float32(0.0)))
    return -dp - sq, -dp + sq, disc


def ray_quadric_t(A, B, C):
    """Entry/exit parameters for ``A t^2 + 2 B t + C = 0`` (the general quadric).

    ``ray_sphere_t`` is the ``A = 1`` case. Used where the surface is an ellipsoid, or a
    cylinder whose ray direction is not normalised in the radial subspace.
    """
    disc = B * B - A * C
    sq = jnp.sqrt(jnp.maximum(disc, jnp.float32(0.0)))
    A_safe = jnp.maximum(A, _TINY)
    return (-B - sq) / A_safe, (-B + sq) / A_safe, disc


def specular(d, n):
    """Mirror direction ``d`` about the surface whose unit normal is ``n``."""
    return d - jnp.float32(2.0) * vdot(d, n) * n


def transmit_probability(kappa_over_D, d_perp):
    """The probability that a step meeting a membrane of permeability ``kappa`` crosses it, ``x / (1 + x)`` with
    ``x = 2 (kappa / D) d_perp`` and ``d_perp`` the normal depth the step's straight path would reach past the
    membrane (Fieremans et al. 2010, NMR Biomed 23:711, eq. [43]; Lee et al. 2021, J Neurosci Methods 350:109018,
    eq. (C.1): ``P / (1 - P) = 2 kappa h / D``). A walker that does not cross reflects specularly.

    Why this form and not its linearisation ``2 (kappa / D) d_perp``: a crossing leaves the walker ``d_perp`` past
    the membrane, where the exact process puts a crossed walker anywhere between the membrane and that depth.
    For the membrane condition ``D c' = kappa [c]`` the walk's one-step operator must satisfy, at every starting
    distance ``x0``, ``E[p (1 + 2 (kappa/D) y)] = 2 (kappa/D) E[d_perp]`` (``y`` the distance at the end of the
    step, the depth ``d_perp`` itself for a crossing step); the exact propagator of the membrane satisfies it, and
    ``p = x / (1 + x)`` is the one probability of ``d_perp`` alone that does. The linear rule leaves the term
    ``-2 (kappa/D)^2 E[d_perp^2]``, an effective permeability too large by ``1.2 kappa h / D`` at the step
    ``h = sqrt(6 D dt)``: a first-order error that sub-stepping alone removes, at a cost growing as ``kappa^2``.
    With ``x / (1 + x)`` the error of the walk's exchange is second order in ``h`` (:data:`~dmipy_sim.engine.physics.MEMBRANE_COEFFICIENT`)."""
    x = jnp.minimum(jnp.float32(2.0) * kappa_over_D * d_perp, jnp.float32(1e30))   # an infinite kappa transmits: 1
    return x / (jnp.float32(1.0) + x)


#: The number of 32-bit words a transmission trial draws from: a trial's threshold is a count of words out of these.
TRIAL_WORDS = 2 ** 32


def _trial_threshold(p):
    """The threshold of a transmission trial of probability ``p``: ``(always, inside, t)``.

    ``p`` is cast to float32. ``always`` is ``p >= 1``; ``inside`` is ``0 < p < 1``; ``t`` is the ``uint32``
    ``floor(p 2^32)`` where ``inside`` and ``0`` elsewhere (a NaN ``p`` is neither ``always`` nor ``inside``). The one
    definition :func:`trial_granted` decides with and :func:`realised_acceptance` reads."""
    p = jnp.asarray(p, jnp.float32)
    inside = (p > jnp.float32(0.0)) & (p < jnp.float32(1.0))
    t = jnp.floor(jnp.where(inside, p, jnp.float32(0.0)) * jnp.float32(2.0 ** 32)).astype(jnp.uint32)
    return p >= jnp.float32(1.0), inside, t


def trial_granted(word, p):
    """Whether a transmission trial of probability ``p`` is granted by the 32-bit word ``word``.

    ``word`` is a ``uint32`` (``jax.random.bits(key, shape, dtype=jnp.uint32)``) and ``p`` the probability
    :func:`transmit_probability` returns, cast to float32 here. The trial is granted when ``word < t`` with
    ``t = floor(p 2^32)`` (a float32 product by a power of two is exact, and for ``p < 1`` it is at most
    ``2^32 - 2^8``, which a ``uint32`` holds), always when ``p >= 1`` (an infinite permeability transmits) and never
    when ``p <= 0`` or ``p`` is NaN. Over a uniform word the realised probability is therefore ``floor(p 2^32) / 2^32``
    (:func:`realised_acceptance` returns its numerator): within ``2^-32`` of the float32 ``p`` and never above it, and
    equal to it from ``p = 2^-9`` on, where ``p 2^32`` is an integer.

    The word is the one a float32 uniform of the same key is made of (``uniform = (word >> 9) 2^-23``), so drawing
    words in place of uniforms moves no other draw; the trial decided by ``uniform < p`` realised
    ``ceil(p 2^23) / 2^23``, above ``p`` by up to ``2^-23``.

    **The distance from the formula.** With ``p = x / (1 + x)``, ``x = 2 kappa_over_D d_perp`` in exact arithmetic of
    the float32 inputs, the realised probability ``r`` of the trial :func:`transmit_probability` and this function
    decide satisfies

        ``|r - p| < 2^-32 + eps p``,  ``eps = (3 u + u^2) / (1 - u)``,  ``u = 2^-24``  (``eps = 3 u`` to first order),

    on the domain: ``kappa_over_D`` and ``d_perp`` each zero or a positive normal finite float32, and
    ``kappa_over_D < 2^127``. Where the product ``2 kappa_over_D d_perp`` is normal (``x >= 2^-126``) the float32 ``p``
    alone is within ``eps p`` of the formula: the product, the sum ``1 + x`` and the quotient round once each, the
    product's rounding damped by ``1 / (1 + x)``; the floor adds less than ``2^-32``. Below that the product may
    underflow (to zero on a platform that flushes), the realised probability is ``0`` and the distance ``p < 2^-32``. A relative statement alone holds nowhere near ``p = 2^-32``: just below it the realised
    probability is ``0``. Outside the domain the trial is the same arithmetic and the bound is not claimed: a
    subnormal operand may be flushed to zero (``(1e37, 1e-40)`` realises ``0`` where the formula gives ``2e-3``);
    ``kappa_over_D >= 2^127`` makes ``2 kappa_over_D`` infinite and the trial always granted (``(2^127, 2^-126)``,
    ``x = 4``, realises ``1``); an infinite input with a positive other operand transmits; ``inf x 0`` and a NaN input
    give a NaN ``p``, never granted; a negative ``x`` gives ``p`` outside ``[0, 1]``, never granted below ``0`` and
    always above ``1``."""
    always, inside, t = _trial_threshold(p)
    return always | (inside & (jnp.asarray(word, jnp.uint32) < t))


COIN64_DOMAIN = 0xA0761D6478BD642F

def require_coin64():
    if not jax.config.x64_enabled:
        raise ValueError("coin_bits=64 requires JAX float64 (jax_enable_x64)")


def trial_k(rung_per_m, radius, factor):
    """The dimensionless permeability, in binary64, in the order used by the walk."""
    require_coin64()
    return (jnp.float64(rung_per_m) * jnp.float64(radius)) * jnp.float64(factor)


def trial_probability64(u, k):
    """Powles probability from the recorded binary32 overshoot and a binary64 k."""
    require_coin64()
    u = jnp.float32(u)
    # Some XLA targets flush a subnormal in a float32-to-float64 conversion.
    bits = jax.lax.bitcast_convert_type(u, jnp.uint32)
    depth = jnp.where(bits < jnp.uint32(0x00800000), bits.astype(jnp.float64) * 2.0 ** -149, u.astype(jnp.float64))
    k = jnp.float64(k)
    x = k * depth
    p = x / (jnp.float64(1.0) + x)
    return jnp.where((depth > 0) & (k > 0), jnp.where(jnp.isposinf(x), jnp.float64(1), p), jnp.float64(0))


def trial_tie_word(seed, walker, step, encounter):
    """The crossing coin's counter word, in its own domain."""
    require_coin64()
    def mix(x):
        x = (x ^ (x >> jnp.uint64(30))) * jnp.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> jnp.uint64(27))) * jnp.uint64(0x94D049BB133111EB)
        return x ^ (x >> jnp.uint64(31))

    w = mix(jnp.uint64(seed) * jnp.uint64(0x9E3779B97F4A7C15) + jnp.uint64(walker))
    s = mix(w + jnp.uint64(step) * jnp.uint64(0xD1B54A32D192ED03))
    return (mix((s + jnp.uint64(encounter)) ^ jnp.uint64(COIN64_DOMAIN)) >> jnp.uint64(32)).astype(jnp.uint32)


def trial_coin_key(seed, key, step):
    words = jax.random.key_data(key)
    walker = (jnp.uint64(words[0]) << jnp.uint64(32)) | jnp.uint64(words[1])
    return seed, walker, step


def trial_granted64(word, u, k, tie_word):
    """Compare the first word and consult the supplied second word on a threshold tie."""
    p = trial_probability64(u, k)
    scaled = jnp.where((p > 0) & (p < 1), p * 2.0 ** 32, jnp.float64(0))
    hi = scaled.astype(jnp.uint32)

    def tie():
        lo = ((scaled - hi.astype(jnp.float64)) * 2.0 ** 32).astype(jnp.uint32)
        return tie_word() < lo

    below = jax.lax.cond((word == hi) & (p > 0) & (p < 1), tie, lambda: word < hi)
    return (p >= 1) | below


def realised_acceptance(kappa_over_D, d_perp, dtype=np.float32):
    """The realised acceptance of a membrane trial as the integer threshold ``t`` in ``[0, 2^32]``: a 32-bit word ``w``
    is granted if and only if ``w < t`` (``t = 2^32``: every word), so the realised probability of the trial is
    exactly ``Fraction(t, 2**32)``.

    ``kappa_over_D`` (1/m) and ``d_perp`` (m) are cast to ``dtype`` and passed to :func:`transmit_probability`, whose
    probability goes through the threshold :func:`trial_granted` decides with, cast to float32 where it casts: the
    arithmetic of a walk's trial, so a consumer that re-weights a walk and holds a trial's own inputs recomputes its
    threshold bit for bit. ``dtype`` is ``numpy.float32`` (the walk's) or ``numpy.float64`` (the inputs and the
    formula in float64, which needs JAX's x64 mode and is refused by name without it; a walk under x64 still forms
    its probability from float32 inputs). Returns a Python ``int`` for scalar inputs and a ``numpy.uint64`` array of
    the broadcast shape otherwise. Its distance from ``x / (1 + x)`` and the behaviour at the edges of the inputs are
    stated in :func:`trial_granted`; with float64 arguments that are float32 values (the product then exact, the sum
    and the quotient rounded in float64, the probability cast to float32 once) the bound there holds with
    ``eps = u + (1 + u) 2 v / (1 - v)``, ``v = 2^-53``."""
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"realised_acceptance: dtype must be numpy.float32 or numpy.float64, not {dt}")
    if dt == np.dtype(np.float64) and not jax.config.read("jax_enable_x64"):
        raise ValueError("realised_acceptance: dtype=numpy.float64 needs JAX's x64 mode (jax_enable_x64); without "
                         "it the inputs would be float32")
    k = np.asarray(kappa_over_D, dt)
    d = np.asarray(d_perp, dt)
    always, _, t = _trial_threshold(transmit_probability(jnp.asarray(k, dt), jnp.asarray(d, dt)))
    out = np.where(np.asarray(always), np.uint64(TRIAL_WORDS), np.asarray(t).astype(np.uint64))
    return int(out) if out.ndim == 0 else out


def off_wall(r_hit, n_out, stay_inside, nudge):
    """Move a point sitting exactly ON a surface to ``nudge`` clear of it, correct side.

    ``r_hit`` is snapped to the surface, so it is precisely the coordinate the strict
    containment tests cannot classify. Stepping off along the outward normal is what
    makes the reflected walker unambiguously its own compartment's.

    Frame-agnostic: pass a lab position with its outward normal, or a local offset
    ``q_hit`` relative to an object's centre (the packed geometries do the latter, which
    is what guarantees ``|q| = R +/- nudge`` exactly).
    """
    return r_hit + jnp.where(stay_inside, -nudge, nudge) * n_out


def nudge_push(nudge, cos_a, rem_a):
    """The displacement a nudge adds to a reflection, along the wall's normal, away from the wall.

    A reflecting wall sets the walker ``nudge`` off the wall and takes ``nudge`` off the rest of the step: ``rem_a``,
    what is left after the hit, becomes ``rem_a - min(nudge, rem_a)``. The walker ends ``nudge - cos_a min(nudge,
    rem_a)`` further from the wall than the ideal specular reflection leaves it (``cos_a = |d . n|``, the same before
    and after a specular reflection). That displacement is the wall's push as much as the ideal reflection's
    ``2 d_perp`` is, and the boundary local time is the sum of the pushes: a nudge that is not counted is a deficit of
    about ``nudge / step`` in the local time of every curved wall. A rule that does not shorten the step passes
    ``rem_a = 0`` and its push is the nudge itself.
    """
    return nudge - cos_a * jnp.minimum(nudge, jnp.maximum(rem_a, jnp.float32(0.0)))


#: The rule the boundary local time follows, stated by a walk (``work["local_time_rule"]``): every encounter that
#: touches a wall adds its own geometric increment, reflected or transmitted (:func:`wall_push`).
LOCAL_TIME_RULE = "every_touching_encounter"


def wall_push(transmit, d_perp, nudge, cos_a, rem_a):
    """The local time of one wall encounter, ``2 d_perp`` plus the nudge's push when the walker is reflected.

    Every encounter that touches the wall adds its own geometric increment, reflected or transmitted: the walker that
    crosses has met the membrane exactly as the one that bounces has, and the surface relaxation of the continuum acts
    on the contact, not on its outcome. A reflection adds the displacement its nudge gives (:func:`nudge_push`); a
    transmission is not nudged and adds ``2 d_perp`` alone. Counting the reflections only leaves the local time low by
    the transmitted share of the contacts, about 5 % at ``kappa* = 0.5``.
    """
    return jnp.float32(2.0) * d_perp + jnp.where(transmit, jnp.float32(0.0), nudge_push(nudge, cos_a, rem_a))


def step_off_wall(r_hit, n_out, stay_inside, d_refl, remaining, nudge):
    """``off_wall`` then travel the remaining path along ``d_refl``.

    The remaining distance is reduced by the nudge, so total path length is preserved.
    """
    return (off_wall(r_hit, n_out, stay_inside, nudge)
            + d_refl * jnp.maximum(remaining - nudge, jnp.float32(0.0)))


def dwell_left(dwell_draw, moving, u_when):
    """The dwell left, in steps, at the end of the step a walker binds in.

    ``dwell_draw`` is the exponential dwell in steps; the encounter falls uniformly in the ``moving`` part of the step
    (``u_when`` a uniform draw), so the walker has been bound for ``moving * u_when`` of the step already; a dwell
    shorter than that is over within the step (0). Counted at the block ends the bound time is then the draw, without
    bias: the number of ends it is found bound at has the dwell's mean."""
    return jnp.maximum(dwell_draw - moving * u_when, jnp.float32(0.0))


def bind_probability(kappa_over_D, local_time):
    """Probability a spin binds at a wall encounter of boundary local time ``l``: ``1 - exp(-kappa/D * l)``.

    Binding is a Poisson clock on the boundary local time, of rate ``kappa_MT / D`` per unit of it (the continuum's
    binding flux ``kappa_MT c`` at the face); this is the probability that the clock rings within the encounter's
    ``l``. Distinct from :func:`transmit_probability`, which is driven by the penetration depth of a single hit and
    carries the Powles factor of 2. With :func:`dwell_scale` on the dwell of the bind it makes, the walk's binding is
    second order in the step: the bound fraction, the bound pool's signal and the exchange through the wall
    (dmrai-lab/dmipy-sim#921).
    """
    return -jnp.expm1(-kappa_over_D * local_time)


def dwell_scale(kappa_over_D, local_time):
    """The factor on the mean dwell of a bind made at an encounter of local time ``l``: ``exp(kappa/D * l / 2)``.

    A walker released after a bind resumes the encounter it bound in: half of the encounter's local time is still to
    come on average, and the binding clock may ring again in it before the walker moves on (a geminate rebind, at the
    same place). Each release retries with ``p = 1 - exp(-kappa/D * l / 2)``, so the dwells of one bind and its
    rebinds are a geometric number of exponential dwells, whose sum is exponential with the mean scaled by
    ``1 / (1 - p)``. The bound time a contact makes is then ``tau (1 - exp(-x)) exp(x / 2) = 2 tau sinh(x / 2)``, ``x =
    kappa/D * l``: the linear law's ``tau x`` to third order, now carried in bursts as the continuum's rebinding
    carries it. On the walk's exact chain against the continuum (two layers, one membrane, a bound pool on each face)
    the bound fraction, the bound pool's signal and the exchange are second order in the step with it, and the bound
    pool's signal first order without it (dmrai-lab/dmipy-sim#921). The exponent is held below 80 (float32's range;
    ``x`` that large binds a walker for good either way)."""
    return jnp.exp(jnp.minimum(jnp.float32(0.5) * kappa_over_D * local_time, jnp.float32(80.0)))


NEAR_FACE_SHARE = 0.5
"""The share of the binds made at a transmitted encounter that are on the face the walker came from.

A walker that crosses a membrane meets it from both faces within the one encounter: in the continuum its local time
there is on the near face until it crosses and on the far face after, and a bind falls on the face it is on when the
binding clock rings. Given that the encounter crosses and binds, the bind is on the near face with probability 1/2 to
first order in the step (the crossing falls uniformly in the encounter's local time), so this share leaves each face's
bound pool second order in the step. The far face alone (the face the walker ends on) puts every such bind on the far
face, a first-order error in each face's pool from any start out of equilibrium (the total is unchanged); a near face
alone, the same error the other way. Measured on the walk's exact chain against
``dmipy_analytic.bloch_torrey.BlochTorrey1D`` (two layers, one membrane, a bound pool on each face, free walkers on one
side at the start): the far face's error halves with the step under the far-face rule and falls by three to four with
this share, which is the only one whose first-order term vanishes; at ``kappa h / D`` of 5 and 50 each face's error is
then half the total's. The second-order remainder is largest at a low permeability, where the binding clock's ringing
early in the encounter tilts the share towards the near face (dmrai-lab/dmipy-sim#926)."""


# ─────────────────────────────────────────────────────────────────────────────
# The wall-interaction contract.
#
# `reflect`, `reflect_with_log_weight` and `permeate` are one function at different argument values: one
# implementation here serves every geometry. They are not even an optimisation apart: `reflect` and
# `permeate(kappa=0)` both cost 0.11 ms / 40k walkers, because XLA constant-folds kappa = 0 and drops the dead
# transmit branch. Two implementations may disagree (a per-geometry `reflect` that expels intra-axonal walkers
# at kappa = 0, where nothing may cross and a walker must reflect whichever side it is on, against
# `permeate(kappa=0)` that confines them), so there is one.
# ─────────────────────────────────────────────────────────────────────────────


class WallHit(NamedTuple):
    """Outcome of one wall interaction.

    A NamedTuple so it is a JAX pytree: it passes through `scan`/`vmap` unchanged, and a
    caller that only wants the position writes `.r` instead of unpacking a tuple.
    """
    r: jnp.ndarray        #: new position
    dlog_w: jnp.ndarray   #: surface log-weight increment (<= 0; exactly 0 when rho = 0)
    crossed: jnp.ndarray  #: bool -- a crossing was GRANTED (never true at kappa <= 0)
    illegal: jnp.ndarray  #: bool -- the compartment sentinel fired and corrected the step
    n_hits: object        #: int32 -- wall encounters resolved in this step (reflections and granted crossings);
                          #: None unless the geometry counts (`Geometry.count_walls`), since counting costs
    exhausted: jnp.ndarray  #: bool -- the bounce budget ran out with path left untested
    trials: object = None   #: the step's plain-wall transmission trials (:class:`TrialLog`); None unless the
                            #: geometry logs them (`Geometry.log_trials`)


class TrialLog(NamedTuple):
    """The transmission trials of one step at a plain wall, one entry per iteration of the bounce loop
    (``(budget,)`` each): whether the iteration was a trial (an encounter of a plain wall), the object met, its
    overshoot ``u = 2 d_perp / R`` (``d_perp`` the normal depth of the step's path past the wall at the encounter,
    ``R`` the object's radius) and whether the crossing was granted."""
    valid: jnp.ndarray    #: bool -- the iteration met a plain wall (a trial)
    obj: jnp.ndarray      #: int32 -- the object met (its index in the geometry's object order)
    u: jnp.ndarray        #: float32 -- the overshoot ``2 d_perp / R``
    granted: jnp.ndarray  #: bool -- the crossing was granted


def no_hit(r_new, counting=False):
    """A `WallHit` for a step that met no wall (free diffusion, or a missed gather)."""
    f = jnp.zeros((), jnp.float32)
    b = jnp.zeros((), bool)
    return WallHit(r_new, f, b, b, jnp.zeros((), jnp.int32) if counting else None, b)


def wall_hit(b, r=None, illegal=None):
    """The `WallHit` of a loop's :class:`Bounces`: ``r`` when a sentinel moved the end of the step after the loop,
    ``illegal`` when a refusal was decided there. The hit count is the reflections plus the granted crossing, or
    None when the loop did not count."""
    zero_b = jnp.zeros((), bool)
    n = None if b.n_reflections is None else b.n_reflections + b.crossed.astype(jnp.int32)
    return WallHit(b.r if r is None else r, b.dlog_w, b.crossed, zero_b if illegal is None else illegal, n, b.exhausted)


def bounce_budget(R_min, nudge, min_gap, step_max, *, cap: int | None = 32):
    """Reflections one step of length ``step_max`` can need: ``step / passage + 1``.

    The passage is the narrowest thing the step can zig-zag across -- the smallest clear gap
    between two walls, or the shortest chord a ray nudged ``nudge`` off the smallest object can
    make when it grazes it, ``2 sqrt(2 nudge R_min)`` (a grazing reflection keeps its angle, so
    every following chord is that long too). The default cap is 32. Without a cap,
    the timed nudge also bounds the count, including at a contact.

    This is the loop's cap for the worst lane, not a tuning constant: a fixed-length scan costs
    every lane the same, so the budget is spent on the most adversarial walker and the average
    one pays for it. (A ``while`` that exits when the batch is done was measured 2.6x slower on a
    sphere and 5x on a mesh under ``vmap``, at identical output -- the dynamic trip count defeats
    XLA's fusion of the outer scan.)

    A negative ``min_gap`` is refused by name: it is an overlap, which the packed cells refuse where
    they enter, and read here it would divide the step by a negative passage and silently floor the
    budget at 2.
    """
    import numpy as _np
    gap = float(min_gap)
    if not gap >= 0.0:
        raise ValueError(f"bounce_budget: min_gap must be non-negative, got {gap!r} m")
    if gap == 0.0 and cap is not None:
        return cap
    chord_floor = 2.0 * _np.sqrt(2.0 * float(nudge) * float(R_min))
    passage = min(gap, chord_floor)
    if cap is not None:
        return int(_np.clip(_np.ceil(float(step_max) / passage) + 1, 2, cap))
    return max(2, int(_np.ceil(float(step_max) / max(passage, float(nudge)))) + 1)


class Bounces(NamedTuple):
    """What one wall interaction resolved: the result of a :class:`BounceLoop`."""
    r: jnp.ndarray              #: end position; the leftover path is flown when the last iteration met nothing
    dlog_w: jnp.ndarray         #: the rule's channels summed over the bounces (the surface log-weight by default)
    crossed: jnp.ndarray        #: bool -- a crossing was granted
    n_reflections: object       #: int32 -- reflections resolved in this step; None unless the loop counts
    exhausted: jnp.ndarray      #: bool -- the budget ran out with path left untested
    state: object               #: the rule's state after its last iteration
    log: object = None          #: the rule's per-iteration log stacked over the budget; None unless the loop logs


def path_piece_moment(total, start, before, direction, length, contact_length, after, reflecting, nudge_length):
    """Accumulate the midpoint moment of a flight and its timed wall displacement."""
    flight = jnp.where(reflecting, contact_length, length)
    before = before - start
    contact = before + flight * direction
    return (total + flight * ((before + contact) / 2)
            + nudge_length * ((contact + (after - start)) / 2))


class BounceLoop:
    """The wall interaction of every substrate: one single-collision rule, run to exhaustion.

    A step longer than the chord of the object needs more than one reflection. Handle only the
    first and fly the remainder and the walker exits the far side -- measured at 58x the radius
    on a 1 um cylinder, and invisible on a 5 um one, which is why it survived until an impact
    table swept step length against object size (#88). The loop that runs a rule to exhaustion
    was then written once per substrate, and the copies disagreed on what a hit is and on how a
    step that ends on the wrong side is treated (#624). This is the one loop; a geometry supplies
    the rule and declares its budget, and every wall reports the same things.

    The rule, ``rule(r, d, remaining, state, i) -> (r, d, remaining, state, dlog, crossed,
    reflected)``, resolves ONE collision of the ray ``r + t d`` within ``remaining`` of ``r``:
    on a hit it returns the point set off the wall, the outgoing direction, the path left after
    the hit, and ``reflected``; where the membrane grants a crossing it returns ``crossed`` and
    flies the remainder instead. On a miss it either flies the remainder (``remaining`` becomes
    zero) or leaves the ray as it is -- the loop flies what is left when the last iteration met
    nothing. ``state`` is the rule's own, carried between its iterations: the crossing decision
    (made at most once per step, because permeation is a single-event approximation while
    reflection is not), the facet just bounced off, the voxel the traversal is in. ``i`` is the
    iteration index, so a rule that draws one uniform per encounter indexes its draws by it.
    ``dlog`` is one scalar channel by default, or an array when the rule reports several per hit
    (``dlog_init`` is its zero); the channels are summed over the bounces.

    ``budget`` is the loop's cap, for the worst lane (:func:`bounce_budget`): with ``fixed``
    it is the length of a ``lax.scan`` that costs every lane the same -- a ``while`` that exits
    when the batch is done was measured 2.6x slower on a sphere and 5x on a mesh under ``vmap``,
    its dynamic trip count defeating XLA's fusion of the outer scan. A ``while_loop``
    (``fixed=False``) is for a traversal whose events per step are few and whose budget is
    large, such as the voxel faces of a label volume; its rule must spend the path itself on a
    miss, since the loop runs while path is left.

    The leftover path is flown only if the last iteration found no hit -- which is exactly the
    statement that nothing lies within ``remaining`` of there, so it has already been tested. If
    it DID hit, the budget ran out mid-step and the remainder is untested: stopping loses a
    sliver of path length, flying it walks the walker through whatever it was about to bounce
    off. That case is reported as ``exhausted``, at no cost: both terms are already in hand.

    ``count`` adds the number of reflections to the result. It is a carried integer in the inner
    loop and it is not free: measured on the L40S, +5 % on the analytic sphere (4.8e9 walker-steps,
    3.99 s against 4.19 s), whose rule is a few dozen flops. Off by default, so a production walk
    pays nothing; a pilot walk that calibrates the cost of a substrate turns it on.

    ``log`` (a fixed loop only) makes the rule return an eighth value, a pytree describing its iteration, which the
    loop stacks over the budget into ``Bounces.log``: the per-encounter record a walk that records its membrane trials
    reads. Off by default, so a loop that does not log is the same program as before.
    """

    def __init__(self, budget, *, fixed=True, count=False, log=False):
        self.budget = int(budget)
        self.fixed = bool(fixed)
        self.count = bool(count)
        self.log = bool(log)
        if self.budget < 1:
            raise ValueError(f"a bounce loop needs a budget of at least one collision, got {budget!r}")
        if self.log and not self.fixed:
            raise ValueError("a bounce loop logs its iterations on a fixed budget (a lax.scan) only")

    def __repr__(self):
        return f"BounceLoop(budget={self.budget}, fixed={self.fixed}, count={self.count}, log={self.log})"

    def __call__(self, rule, r0, d_hat, step_l, *, dlog_init=None, state_init=None):
        dlog0 = jnp.zeros((), jnp.float32) if dlog_init is None else dlog_init
        st0 = jnp.zeros((), bool) if state_init is None else state_init
        zero_i = jnp.zeros((), jnp.int32)
        counting = self.count
        # the carried count is the one thing in the loop that is not free, so it exists only when asked for
        init = (r0, d_hat, step_l, st0, dlog0, jnp.zeros((), bool), zero_i if counting else None)

        logging = self.log

        def step(carry, i):
            r, d, rem, state, dlogw, crossed, nref = carry
            out = rule(r, d, rem, state, i)
            r_n, d_n, rem_n, st_n, dlw, cr, refl = out[:7]
            nref_n = nref + refl.astype(jnp.int32) if counting else None
            return (r_n, d_n, rem_n, st_n, dlogw + dlw, crossed | cr, nref_n), (rem_n, out[7] if logging else None)

        if self.fixed:
            def body(carry, i):
                carry_n, (rem_n, entry) = step(carry, i)
                return carry_n, ((rem_n < carry[2]), entry)

            (r_f, d_f, rem_f, st_f, dlogw, crossed, nref), (progressed, log) = jax.lax.scan(
                body, init, jnp.arange(self.budget))
            last = progressed[-1]
            r_out = r_f + d_f * jnp.where(last, jnp.float32(0.0), jnp.maximum(rem_f, jnp.float32(0.0)))
            return Bounces(r_out, dlogw, crossed, nref, last & (rem_f > 0), st_f, log)

        budget = jnp.int32(self.budget)

        def cond(c):
            return (c[0][2] > 0) & (c[1] < budget)

        def body(c):
            carry_n, _ = step(c[0], c[1])
            return carry_n, c[1] + 1

        (r_f, _d_f, rem_f, st_f, dlogw, crossed, nref), _n = jax.lax.while_loop(cond, body, (init, zero_i))
        # the rule spent the path itself unless the budget stopped it, and then the leftover is untested
        return Bounces(r_f, dlogw, crossed, nref, rem_f > 0, st_f)
