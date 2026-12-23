"""Packing helpers -- generate non-overlapping object positions for the packed geometries."""
from typing import NamedTuple
import warnings

import numpy as np


def _rsa_place(radii_s, L, dim, rng, max_attempts, what):
    """Random sequential addition of ``radii_s`` (largest first) in a periodic box of side ``L``.

    One uniform candidate per trial, exactly as before, so a seed gives the same packing; the
    overlap test against every placed object is one minimum-image distance array rather than a
    Python loop, which is what made ``pack_cylinders(N=1000)`` take half a minute.
    """
    n = len(radii_s)
    centers = np.zeros((n, dim))
    for i in range(n):
        r_new = radii_s[i]
        placed = False
        placed_c = centers[:i]
        reach = r_new + radii_s[:i]
        for _ in range(max_attempts):
            c_new = rng.uniform(-L / 2.0, L / 2.0, dim)
            if i:
                dq = c_new - placed_c
                dq -= L * np.round(dq / L)                     # minimum image
                if np.any(np.einsum("ij,ij->i", dq, dq) < reach * reach):
                    continue
            centers[i] = c_new
            placed = True
            break
        if not placed:
            raise RuntimeError(
                f"RSA failed after {max_attempts} attempts placing {what} {i} "
                f"(r = {r_new * 1e6:.2f} µm). The target packing fraction may exceed what RSA can "
                f"achieve; try reducing target_vf or increasing max_attempts.")
    return centers


class GapReport(NamedTuple):
    """Count and minimum of the clear gaps below the cell's float32 coordinate resolution (an overlap below it, the
    rounding of a contact, counts as a gap of zero; an exact contact is not counted)."""

    resolution: float  #: Longest cell side times 2**-24, in metres.
    n_below: int
    narrowest: float | None  #: Metres, or None when no gap is below resolution.


class ExteriorNeck(NamedTuple):
    """Length of a packed-cell neck and the clearance at that neck, both in metres."""

    length: float
    gap: float


def periodic_min_neck(centers, radii, L, min_gap) -> ExteriorNeck:
    """Return the narrowest neck of a non-overlapping periodic cell, including self images.

    At transverse distance x from the closest points, the leading gap profile is
    g + x² / R, where R is the harmonic mean of the two radii. Its neck length is sqrt(R g).
    The previously checked minimum gap (m) bounds the search.
    """
    from scipy.spatial import cKDTree

    r = np.asarray(radii, np.float64)
    c = np.asarray(centers, np.float64)
    gaps = np.maximum(float(np.min(L)) - 2 * r, 0)
    i = int(np.argmin(r * gaps))
    best = float(r[i] * gaps[i])
    gap = float(gaps[i])
    if len(r) > 1:
        # The minimum-gap pair bounds the smallest neck from above.
        upper = min(best, float(r.max() * min_gap))
        margin = 8 * np.finfo(np.float64).eps * float(np.max(L))
        wrapped = np.mod(c + L / 2.0, L)
        tree = cKDTree(np.where(wrapped == L, 0.0, wrapped), boxsize=L)
        for i, neighbors in enumerate(tree.query_ball_point(tree.data, r + r.max() + upper / r.min() + margin)):
            j = np.asarray(neighbors, dtype=np.intp)
            j = j[j > i]
            if j.size:
                delta = c[i] - c[j]
                delta -= L * np.round(delta / L)
                clear = np.maximum(np.linalg.norm(delta, axis=1) - r[i] - r[j], 0)
                neck2 = clear * (2 * r[i] * r[j] / (r[i] + r[j]))
                k = int(np.argmin(neck2))
                if (neck2[k], clear[k]) < (best, gap):
                    best, gap = float(neck2[k]), float(clear[k])
    return ExteriorNeck(float(np.sqrt(best)), gap)


def _periodic_gaps(centers, radii, L, *, below: float,
                   find_minimum: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """Search one periodic tree for gaps below a threshold and optionally for the exact minimum."""
    from scipy.spatial import cKDTree

    c = np.asarray(centers, np.float64)
    r = np.asarray(radii, np.float64)
    L = np.asarray(L, np.float64)
    shortest = float(np.min(L))
    self_gaps = shortest - 2.0 * r
    minimum = float(self_gaps.min(initial=np.inf))
    ids = np.flatnonzero(self_gaps < below)
    rows = [np.column_stack((ids, ids))]
    gaps = [self_gaps[ids]]
    if len(r) > 1:
        wrapped = np.mod(c + L / 2.0, L)
        tree = cKDTree(np.where(wrapped == L, 0.0, wrapped), boxsize=L)
        diameter = 2.0 * float(r.max())
        reach = diameter + max(0.0, below)
        # Allow for rounding in the tree's wrapped coordinates. A pair's actual gap is
        # evaluated below in the original coordinates using its minimum-image displacement.
        margin = 8.0 * np.finfo(np.float64).eps * float(np.max(L))
        limit = float(np.linalg.norm(np.broadcast_to(L, (c.shape[1],)))) / 2.0
        first = True
        while True:
            radius = reach + margin if (first and below > 0) or reach >= limit else reach
            pairs = tree.query_pairs(radius, output_type="ndarray")
            if pairs.size:
                i, j = pairs.T
                dq = c[i] - c[j]
                dq -= L * np.round(dq / L)
                dist = np.sqrt(np.einsum("ij,ij->i", dq, dq))
                gap = dist - r[i] - r[j]
                minimum = min(minimum, float(gap.min()))
                if first:
                    near = gap < below
                    rows.append(pairs[near])
                    gaps.append(gap[near])
            if not find_minimum or radius - margin - diameter >= minimum or reach >= limit:
                break
            first = False
            reach = min((minimum + diameter) * (1.0 + 1e-9) + 2.0 * margin, 2.0 * reach, limit)
    pairs = np.concatenate(rows)
    gap = np.concatenate(gaps)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    return minimum, pairs[order], gap[order]


def periodic_min_gap(centers, radii, L):
    """Smallest clear gap in metres, including each object's nearest periodic image.

    The periodic neighbour search expands until the distance to every omitted
    pair exceeds the smallest gap found plus twice the largest radius.
    """
    minimum, _, _ = _periodic_gaps(centers, radii, L, below=-np.inf, find_minimum=True)
    return minimum


def _checked_gaps(what, centers, radii, L, *, find_minimum: bool,
                  names: list[str] | None = None, hint: str = "") -> tuple[float, GapReport]:
    resolution = float(np.max(L)) * 2.0 ** -24
    minimum, pairs, gaps = _periodic_gaps(centers, radii, L, below=resolution, find_minimum=find_minimum)
    # The walk reads float32 centres, and a spec records them so: float32 rounding of a contact moves it by up to
    # the resolution. An overlap below it is that rounding of a valid cell, not an overlap; it counts as contact.
    limit = -resolution
    overlaps = int(np.count_nonzero(gaps < limit))
    if overlaps:
        parts = []
        negative = np.flatnonzero(gaps < limit)
        for k in negative[:10]:
            i, j = pairs[k]
            if names is not None:
                name = (f"{names[i]} against its own periodic image" if i == j
                        else f"{names[i]} and {names[j]}")
            else:
                name = f"object {i} against its own periodic image" if i == j else f"objects {i} and {j}"
            parts.append(f"{name}, overlap {-gaps[k]:.3e} m")
        listing = "; ".join(parts)
        if overlaps > 10:
            listing = f"first ten: {listing}; and {overlaps - 10} more"
        count = "1 object pair overlaps" if overlaps == 1 else f"{overlaps} object pairs overlap"
        raise ValueError(f"{what}: {count} (periodic images included); {listing}." + (f" {hint}" if hint else ""))
    near = np.maximum(gaps[(gaps != 0) & (gaps < resolution)], 0.0)
    return max(minimum, 0.0) if minimum > limit else minimum, GapReport(
        resolution, int(near.size), float(near.min()) if near.size else None)


def check_packed_gaps(what, centers, radii, L, *, names: list[str] | None = None, hint: str = "") -> GapReport:
    """Refuse overlaps and report positive gaps below float32 resolution.

    Centres, radii and the periodic cell side lengths are in metres. Each object is
    checked against its own nearest periodic image. Optional names identify
    objects by their wall and row in a spec.
    """
    _, report = _checked_gaps(what, centers, radii, L, find_minimum=False, names=names, hint=hint)
    return report


def packed_clearance(what, centers, radii, L, *, hint="") -> tuple[float, GapReport]:
    """Return the minimum clear gap in metres and warn about sub-resolution gaps."""
    minimum, report = _checked_gaps(what, centers, radii, L, find_minimum=True, hint=hint)
    if report.narrowest is not None:
        count = "1 object pair has" if report.n_below == 1 else f"{report.n_below} object pairs have"
        warnings.warn(
            f"{what}: {count} a clear gap below what float32 coordinates resolve "
            f"in this cell ({report.resolution:.3e} m). The narrowest is {report.narrowest:.3e} m.",
            UserWarning, stacklevel=3)
    return minimum, report


def pack_cylinders(radii, target_vf=None, L=None, seed=0, max_attempts=100_000):
    """Pack N parallel cylinders in a periodic 2-D square domain using RSA.

    Random Sequential Addition (RSA) places cylinders one by one, rejecting
    positions that would cause overlap with any previously placed cylinder
    (including periodic images).  Large cylinders are placed first to maximise
    the achievable packing fraction.  RSA typically reaches VF ≈ 0.45 for
    monodisperse and ≈ 0.55 for polydisperse populations.

    The returned centres are in the 2-D cross-section plane (the plane
    perpendicular to the cylinder axis).  Pass them to ``PackedCylinders``
    together with the same radii, L, and orientation.

    Parameters
    ----------
    radii : array-like, shape (N,)
        Cylinder radii in metres.  All must be positive.
    target_vf : float, optional
        Target intra-cylindrical volume fraction Σπrᵢ²/L².  Used to derive L.
        Mutually exclusive with ``L``.
    L : float, optional
        Side-length of the periodic square domain in metres.
        Mutually exclusive with ``target_vf``.
    seed : int
        NumPy RNG seed for reproducible packing.
    max_attempts : int
        Maximum random placement trials per cylinder before raising
        ``RuntimeError``.  Increase for high target_vf.

    Returns
    -------
    centers : np.ndarray, shape (N, 2)
        Cylinder centre positions in the 2-D cross-section plane, metres.
    L : float
        Side-length actually used.
    achieved_vf : float
        Achieved intra-cylindrical volume fraction = Σπrᵢ² / L².

    Raises
    ------
    ValueError
        On invalid inputs (conflicting L/target_vf, non-positive radii, radii
        exceeding L/2).
    RuntimeError
        If RSA cannot place a cylinder within ``max_attempts`` trials.  Try
        reducing ``target_vf`` or increasing ``max_attempts``.
    """
    radii = np.asarray(radii, dtype=np.float64).ravel()
    if len(radii) == 0:
        raise ValueError("radii must contain at least one element.")
    if np.any(radii <= 0):
        raise ValueError("All radii must be positive.")
    if (target_vf is None) == (L is None):
        raise ValueError("Provide exactly one of target_vf or L.")

    if target_vf is not None:
        if not 0.0 < float(target_vf) < 1.0:
            raise ValueError(f"target_vf must be in (0, 1), got {target_vf}.")
        L = float(np.sqrt(np.pi * np.sum(radii ** 2) / float(target_vf)))
    else:
        L = float(L)

    if np.any(radii > L / 2.0):
        raise ValueError(
            f"Largest radius ({np.max(radii) * 1e6:.2f} µm) exceeds L/2 "
            f"({L / 2.0 * 1e6:.2f} µm).  Reduce target_vf or supply a larger L.")

    rng = np.random.default_rng(int(seed))
    # Place largest cylinders first — improves RSA packing fraction.
    order = np.argsort(radii)[::-1]
    centers_s = _rsa_place(radii[order], L, 2, rng, max_attempts, "cylinder")

    # Restore original cylinder ordering
    centers_out = np.empty_like(centers_s)
    centers_out[order] = centers_s
    achieved_vf = float(np.pi * np.sum(radii ** 2) / L ** 2)
    return centers_out, L, achieved_vf


def pack_spheres(radii, target_vf=None, L=None, seed=0, max_attempts=100_000):
    """Pack N spheres in a periodic 3-D cubic domain using RSA.

    Random Sequential Addition (RSA) places spheres one by one, rejecting
    positions that would cause overlap with any previously placed sphere
    (including periodic images).  Large spheres are placed first.  RSA
    typically reaches VF ≈ 0.38 for monodisperse spheres.

    Parameters
    ----------
    radii : array-like, shape (N,)
        Sphere radii in metres.  All must be positive.
    target_vf : float, optional
        Target intra-sphere volume fraction Σ(4/3)πrᵢ³/L³.  Used to derive L.
        Mutually exclusive with ``L``.
    L : float, optional
        Side-length of the periodic cubic domain in metres.
        Mutually exclusive with ``target_vf``.
    seed : int
        NumPy RNG seed for reproducible packing.
    max_attempts : int
        Maximum random placement trials per sphere before raising RuntimeError.

    Returns
    -------
    centers : np.ndarray, shape (N, 3)
        Sphere centre positions in metres.
    L : float
        Side-length actually used.
    achieved_vf : float
        Achieved volume fraction = Σ(4/3)πrᵢ³ / L³.

    Raises
    ------
    ValueError
        On invalid inputs.
    RuntimeError
        If RSA cannot place a sphere within ``max_attempts`` trials.
    """
    radii = np.asarray(radii, dtype=np.float64).ravel()
    if len(radii) == 0:
        raise ValueError("radii must contain at least one element.")
    if np.any(radii <= 0):
        raise ValueError("All radii must be positive.")
    if (target_vf is None) == (L is None):
        raise ValueError("Provide exactly one of target_vf or L.")

    if target_vf is not None:
        if not 0.0 < float(target_vf) < 1.0:
            raise ValueError(f"target_vf must be in (0, 1), got {target_vf}.")
        L = float(((4.0 / 3.0) * np.pi * np.sum(radii ** 3) / float(target_vf))
                  ** (1.0 / 3.0))
    else:
        L = float(L)

    if np.any(radii > L / 2.0):
        raise ValueError(
            f"Largest radius ({np.max(radii) * 1e6:.2f} µm) exceeds L/2 "
            f"({L / 2.0 * 1e6:.2f} µm).  Reduce target_vf or supply a larger L.")

    rng = np.random.default_rng(int(seed))
    order = np.argsort(radii)[::-1]   # largest first
    centers_s = _rsa_place(radii[order], L, 3, rng, max_attempts, "sphere")

    centers_out = np.empty_like(centers_s)
    centers_out[order] = centers_s
    achieved_vf = float((4.0 / 3.0) * np.pi * np.sum(radii ** 3) / L ** 3)
    return centers_out, L, achieved_vf


def pack_myelinated_cylinders(inner_radii, g_ratios, target_packing,
                               cell_size=None, seed=0, max_attempts=100_000):
    """Place myelinated cylinders in a periodic square RVE using RSA.

    Each cylinder has an inner (axon) radius and an outer (myelin) radius
    given by outer_radius = inner_radius / g_ratio.  Placement ensures that
    outer boundaries do not overlap each other (including periodic images).

    Parameters
    ----------
    inner_radii : array-like, shape (N,)
        Axon radii in metres.
    g_ratios : array-like, shape (N,) or scalar
        g-ratio per cylinder (outer = inner / g_ratio).  Scalar is broadcast.
    target_packing : float
        Target packing fraction = sum(pi*R_outer^2) / cell_size^2.  Used to
        derive cell_size when ``cell_size`` is None.
    cell_size : float, optional
        Side-length of the periodic square cell in metres.  If provided,
        ``target_packing`` is ignored.
    seed : int
        NumPy RNG seed.
    max_attempts : int
        RSA placement attempts per cylinder.

    Returns
    -------
    inner_radii : np.ndarray, shape (N,)
    g_ratios    : np.ndarray, shape (N,)
    centers     : np.ndarray, shape (N, 2)
        Cylinder centers in metres, ``[-L/2, L/2)`` convention.
    """
    inner_radii = np.asarray(inner_radii, dtype=np.float64).ravel()
    N = len(inner_radii)
    g_ratios_arr = np.broadcast_to(
        np.asarray(g_ratios, dtype=np.float64).ravel(), (N,)).copy()
    outer_radii = inner_radii / g_ratios_arr

    if cell_size is None:
        if target_packing is None:
            raise ValueError("Provide either cell_size or target_packing.")
        cell_size = float(np.sqrt(np.pi * np.sum(outer_radii ** 2) / target_packing))
    L = float(cell_size)

    rng = np.random.default_rng(int(seed))
    order = np.argsort(outer_radii)[::-1]   # place largest first
    centers_s = _rsa_place(outer_radii[order], L, 2, rng, max_attempts, "myelinated cylinder")

    centers_out = np.empty_like(centers_s)
    centers_out[order] = centers_s
    return inner_radii, g_ratios_arr, centers_out
