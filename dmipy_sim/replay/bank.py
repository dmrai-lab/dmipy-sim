"""Replay-pack assembler — walk once, compress, self-certify, freeze into a ``.rpk``.

:func:`build_replay_pack` turns a **master walk** (from
:func:`dmipy_sim.engine.core._walk_geometry`) into a compressed,
self-describing replay pack: the position ensemble is compressed by a :mod:`dmipy_sim.replay.compression`
codec (``bridge_dst``), the tier channels the certified envelope needs are carried
(bulk relaxation via the compartment map, surface relaxivity via the boundary-local-time channel,
magnetization transfer via the bound-fraction channel), and the pack MEASURES its own replay
fidelity against the split-half Monte-Carlo floor before it is written. The result is a single
``safetensors`` file readable by :func:`dmipy_replay.replay.replay.read_rpk` and replayable by the
:mod:`dmipy_replay.replay.replay` / :mod:`dmipy_sim.replay.trajectories` operators.

:func:`build_to_floor` is the bank's default generation policy: size the walker count so the
Monte-Carlo floor meets a target ``sigma_star``, then build a pack whose codec error meets it too.

This is the *producer* side of the substrate bank. Publishing/pulling packs to a HuggingFace
dataset (the federation layer) lives separately. The susceptibility (field) replay tier needs the
per-walker susceptibility-basis channel and its ``Q(H)`` contraction (a separate module) and is not
assembled here yet.
"""
from __future__ import annotations
from copy import deepcopy
import dmipy_replay.replay.compression as _r_compression
import functools
import json
import re
import types
import logging
from typing import NamedTuple
from dmipy_replay.replay.field import (
    _refuse_trace_component, frame_from_axis, iso_weights, q_of_H, susc_path_coeffs, susc_path_field,
)
from dmipy_replay.replay.storage import mode_count

log = logging.getLogger(__name__)

import numpy as np

from ..run import Run, _code
from ..math.portable import (
    abs2, complex_abs, complex_mul, ordered_matmul, ordered_sum, portable_exp, portable_expm1, portable_geomspace,
)
from ..coefficient_walk import _window_t0
from ..engine.accumulate import field_read_term, field_read_limit_B0_chi, field_rule_scale
from ..engine.physics import packed_exterior_step

from . import compression as _cx
from dmipy_replay.acquisition.rf import RFEvent
from .container import write_rpk
from .field_roundoff import spin_weights_f32, combine_roundoff, field_roundoff_term, validate_field_roundoff, walk_roundoff_term
from .reencode import stated_envelope
from dmipy_replay import ReplayPack, read_rpk
from dmipy_replay.replay.field import CHANNEL_NAMES as _PATH_CHANNELS, ISO_CHANNEL_NAMES as _ISO_PATH_CHANNELS
from dmipy_replay.spec.substrate import susceptibility_field_of

__all__ = ["build_replay_pack", "build_to_floor", "frame_from_bundles", "frame_of_spec", "check_frame_against_walk",
           "check_frame_against_geometry", "read_rpk", "write_rpk", "RPK_SCHEMA_VERSION"]

RPK_SCHEMA_VERSION = "0.7"


# --------------------------------------------------------------- master-walk normalisation
def seed_value(seed):
    """A walk's seed as provenance: an int for a walk, the list of shard seeds for a pack merged from a fill.

    A merged pack has no single seed, so the list is what its provenance carries and what every derived
    pack (a prefix, a re-encoding) carries on."""
    if seed is None:
        return 0
    if isinstance(seed, (list, tuple, np.ndarray)):
        return [int(v) for v in np.asarray(seed).reshape(-1)]
    return int(seed)


def frame_of_spec(spec):
    """The substrate frame a spec declares, as the 3x3 basis: ``frame.axis`` (and ``frame.in_plane`` when
    given) through :func:`frame_from_axis`."""
    fr = getattr(spec, "frame", None)
    if fr is None:
        return None
    return frame_from_axis(fr.axis, in_plane=getattr(fr, "in_plane", None))


def _frame_eigenpairs(covariance):
    """Ascending eigenvalues and corresponding column eigenvectors of a symmetric, unit-trace 3×3 covariance."""
    # The lower triangle is authoritative, as it is for eigh. Cyclic Jacobi rotations avoid LAPACK dispatch
    # when the eigenvalue ratio is used to decide whether to reject the frame.
    A = np.tril(covariance) + np.tril(covariance, -1).T
    V = np.eye(3)
    for _ in range(8):
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            off = A[i, j]
            if off == 0.0:
                continue
            gap = (A[j, j] - A[i, i]) / 2.0
            scale = max(abs(gap), abs(off))
            u, v = gap / scale, off / scale
            t = np.copysign(1.0, u) * v / (abs(u) + np.sqrt(u * u + v * v))
            c = 1.0 / np.sqrt(1.0 + t * t)
            s = t * c
            A[i, i] -= t * off
            A[j, j] += t * off
            A[i, j] = A[j, i] = 0.0
            aki, akj = A[k, i], A[k, j]
            A[k, i] = A[i, k] = c * aki - s * akj
            A[k, j] = A[j, k] = s * aki + c * akj
            vi, vj = V[:, i].copy(), V[:, j].copy()
            V[:, i] = c * vi - s * vj
            V[:, j] = s * vi + c * vj
    values = A.diagonal()
    order = np.argsort(values, kind="stable")
    return values[order], V[:, order]


def check_frame_against_walk(traj, F, *, w=None, bundle_axes=None, tol_deg=5.0, anisotropy=1.1):
    """Refuse a HAND-DECLARED substrate frame the walk contradicts (RPK.md 4.2, dmipy-sim#194): the principal axis
    of the walkers' end-to-end displacements must lie within ``tol_deg`` of the span of the declared bundle
    axes (``bundle_axes``, default the frame's ``z``). A walk whose displacement covariance has no dominant
    axis declares nothing and passes: dominant means an eigenvalue ratio above ``anisotropy`` AND above the
    spread finite sampling gives an isotropic walk -- each eigenvalue of an isotropic sample covariance
    fluctuates by ``sqrt(2 / n_eff)``, the ratio of the largest to the next by about ``2.4 / sqrt(n_eff)`` at
    one sigma, so ``1 + 10 / sqrt(n_eff)`` is the four-sigma allowance the angle tolerance also uses -- so a
    small walk of free water is not read as oriented by its noise (113 free walkers gave a ratio of 1.56 on
    one platform's realisation and passed on another's). A walk with two comparable axes is checked against the plane only when
    two or more bundles are declared. A walker that did not move (held still over the walk or the window, as a branch
    before its start or after its end) says nothing about the frame and is not read: it would count toward ``n_eff``
    without a displacement. Returns the angle (degrees)."""
    X = np.asarray(traj)                                          # only the two endpoints of each walker are read
    d = np.asarray(X[:, -1, :], np.float64) - np.asarray(X[:, 0, :], np.float64)
    w = np.ones(d.shape[0]) if w is None else np.asarray(w, np.float64)
    # a walker with no position at the end, or one that did not move, says nothing
    ok = np.isfinite(d).all(1) & np.isfinite(w) & (w > 0) & (d != 0.0).any(1)
    d, w = d[ok], w[ok]
    if d.shape[0] < 4:
        return 0.0
    d = d - (w[:, None] * d).sum(0) / w.sum()
    weighted = d * w[:, None]
    C = (weighted[:, :, None] * d[:, None, :]).sum(axis=0) / w.sum()
    tr = float(np.trace(C))
    if tr <= 0:
        return 0.0                                                # nobody moved
    lam, V = _frame_eigenpairs(C / tr)
    lam, V = lam[::-1], V[:, ::-1]
    n_eff = float(w.sum() ** 2 / (w ** 2).sum())
    dominant = max(float(anisotropy), 1.0 + 10.0 / np.sqrt(max(n_eff, 1.0)))
    if lam[1] <= 0 or lam[0] / lam[1] < dominant:
        if lam[2] <= 0 or lam[1] / lam[2] < dominant or bundle_axes is None or len(bundle_axes) < 2:
            return 0.0                                            # no dominant axis: nothing to contradict
        probe = V[:, :2]                                          # a plane of two comparable axes
    else:
        probe = V[:, :1]
    F = np.asarray(F, np.float64).reshape(3, 3)
    B = np.asarray(bundle_axes if bundle_axes is not None else [F[:, 2]], np.float64)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    Q, _ = np.linalg.qr(B.T)                                      # an orthonormal basis of the declared span
    Q = Q[:, :np.linalg.matrix_rank(B)]
    worst = 0.0
    for k in range(probe.shape[1]):
        v = probe[:, k]
        r = v - ordered_matmul(Q, ordered_matmul(Q.T, v))
        worst = max(worst, float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(r))))))
    # the principal axis of n_eff samples is itself uncertain by ~ sqrt(l1 l2) / (l1 - l2) / sqrt(n_eff) radians
    # (Anderson): a small walk is refused only beyond four of those, never for its own sampling noise
    k = probe.shape[1]
    sigma = np.degrees(np.sqrt(lam[k - 1] * lam[k]) / max(lam[k - 1] - lam[k], 1e-300) / np.sqrt(n_eff))
    if worst > max(float(tol_deg), 4.0 * float(sigma)):
        raise ValueError(f"the walk's principal displacement axis {np.round(V[:, 0], 3).tolist()} is {worst:.1f} deg from "
                         f"the declared substrate frame (axis {np.round(F[:, 2], 3).tolist()}"
                         f"{'' if bundle_axes is None else f', bundles {np.round(B, 3).tolist()}'}): the frame does not "
                         f"describe this substrate (RPK.md 4.2). Declare it from the substrate's own structure -- "
                         f"substrate_frame=frame_from_axis(axis) or the spec's frame -- not from a guess")
    return worst


def check_frame_against_geometry(sub, F, *, tol_deg=5.0):
    """Refuse a STRUCTURAL substrate frame (``frame.source == "structural"``, dmipy-sim#538) that disagrees with
    the shape it was derived from: the principal axis of the length-weighted tangent dyadic of every
    ``swept_polyline`` wall's centerline(s) in the spec ``sub`` must lie within ``tol_deg`` of the frame's ``z``.
    This reads only the spec's wall geometry, never a walk's trajectory, so it is cheap and needs no walk at all
    -- the right test for a frame :func:`dmipy_sim.spec.build.spec_of` derived from the substrate's own structure,
    where :func:`check_frame_against_walk` is the wrong one: a curved tube's walkers' principal displacement axis
    depends on the walk duration and the finite tube length, and need not agree with the structural axis at any
    tolerance. Returns the angle (degrees), or 0.0 when ``sub`` declares no ``swept_polyline`` wall to check
    against."""
    centerlines = []
    for w in sub.get("walls") or []:
        surf = (w.get("surface") or {}) if isinstance(w, dict) else {}
        if surf.get("kind") != "swept_polyline":
            continue
        if surf.get("centerline") is not None:
            centerlines.append(np.asarray(surf["centerline"], np.float64))
        for cl in (surf.get("instances") or {}).get("centerlines") or []:
            centerlines.append(np.asarray(cl, np.float64))
    D = np.zeros((3, 3))
    for cl in centerlines:
        if cl.ndim != 2 or cl.shape[0] < 2:
            continue
        t = np.diff(cl, axis=0)
        length = np.linalg.norm(t, axis=1)
        ok = length > 0
        if not ok.any():
            continue
        u = t[ok] / length[ok, None]
        D += ((u * length[ok, None])[:, :, None] * u[:, None, :]).sum(axis=0)
    tr = float(np.trace(D))
    if tr <= 0:
        return 0.0                                                    # no swept_polyline wall: nothing to check
    _, V = _frame_eigenpairs(D / tr)
    axis = V[:, -1]
    z = np.asarray(F, np.float64).reshape(3, 3)[:, 2]
    z = z / np.linalg.norm(z)
    angle = float(np.degrees(np.arccos(np.clip(abs(float(ordered_matmul(axis, z))), 0.0, 1.0))))
    if angle > float(tol_deg):
        raise ValueError(f"the substrate's own length-weighted tangent axis {np.round(axis, 3).tolist()} is "
                         f"{angle:.1f} deg from the declared structural frame (axis {np.round(z, 3).tolist()}): "
                         f"this frame was derived from the substrate's own shape by spec_of, and now disagrees "
                         f"with it -- it was edited by hand after. Rebuild it from the geometry (spec_of), do "
                         f"not hand-edit frame.axis on a structural frame")
    return angle


def frame_from_bundles(axes, *, primary=0, weights=None, tol=1e-3):
    """Substrate frame for a MULTI-bundle (e.g. crossing) substrate, anchored to a PRIMARY bundle.

    Do NOT use a PCA over all positions here: for two crossing bundles PCA returns the *bisector*,
    which is no real bundle's axis and rotates as the crossing angle opens. Instead pin the primary
    bundle (z) and let the most-transverse secondary define the plane (-> +y); x = y x z. With one
    bundle / all parallel it degrades to :func:`frame_from_axis`. `axes` is (n_bundles, 3) of
    per-bundle mean tangents (NOT a vertex PCA)."""
    A = np.asarray(axes, float)
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    if primary is None:
        primary = int(np.argmax(weights)) if weights is not None else 0
    z = A[primary]
    perp = A - (A @ z)[:, None] * z[None, :]
    mag = np.linalg.norm(perp, axis=1); mag[primary] = 0.0
    j = int(np.argmax(mag))
    if mag[j] < tol:
        return frame_from_axis(z)
    y = perp[j] / mag[j]
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


# --------------------------------------------------------------- fidelity helpers
def _envelope_summary(envelope, env, T, stored_band_hz):
    """``replay_envelope.acquisition`` of a pack certified for ``envelope`` (an
    :class:`~dmipy_replay.replay.envelope.Envelope`) under the settings ``env`` (:func:`compression.certified_envelope`)
    over a window ``T``: the envelope (:meth:`~dmipy_replay.replay.envelope.Envelope.header_acquisition`), its band at
    most the band the pack stores, ``stored_band_hz`` (a pack stored with fewer bands states the band it stores: its
    bands narrow the envelope, never widen it); beside it the largest b of any refocused encoding within ``G_max``
    (:func:`compression.class_b_max`) and the battery's OGSE periods."""
    out = envelope.replace(band_hz=min(float(envelope.band_hz), float(stored_band_hz))).header_acquisition()
    out.update(b_max=_cx.class_b_max(envelope.G_max, T), ogse_periods=list(env.get("ogse_periods", [])))
    return out


def _envelope_tissue(env, D, *, contact, field):
    """The served surface bound ``rho2_over_D_max`` (m⁻¹) and, when stored, the field scale ``chi_max``.

    A pack without contact storage serves zero surface relaxivity.
    """
    out = {"rho2_over_D_max": _cx.envelope_rho2_max(env) / float(D) if contact else 0.0}  # lab: fallback-ok no contact tier
    if field:
        out["chi_max"] = _cx.envelope_chi_max(env)
    return out


#: rho2 / D values a window's contact envelope is read on: log-spaced from 1 m^-1 to the battery's largest
SURFACE_ENVELOPE_POINTS = 256


def surface_envelope(ell, w, *, rho2_over_D_hi, reference=None, tol=2.0, n_grid=SURFACE_ENVELOPE_POINTS):
    """The contact tier's envelope on one window: the largest ``rho2 / D`` up to which the window's decoded contact
    ``ell`` ``(n_w, n_t)`` serves a physical signal within its certificate. ``(edge, err, floor)``.

    On a log grid from 1 m^-1 to ``rho2_over_D_hi``, at every point: the floor is the standard deviation of the
    split-half difference of the ungated attenuation ``<w exp(rho2/D s)>``, ``2 sd_w / sqrt(n_eff)`` (``s`` the
    window's summed contact; the reference's when one is given) -- the spread of the certificate's split-half
    floor rather than one draw of it, so that the edge does not move with the luck of one split; the error is the
    larger of the attenuation's distance from the reference's (``reference``, the same window's per-walker summed
    contact from the walk the channel was encoded from) and the unphysical gain ``<w (exp(rho2/D r) - 1)>``, with
    ``r`` each walker's largest rise of the cumulative contact over any stretch of the window -- a contact only
    ever lowers the weight, so a rise is band ripple, and it is what a gate over that stretch would turn into a
    weight above one. The edge is the largest grid point below which every point is finite, has its error within
    ``tol`` floors and its gain within one floor; ``err`` and ``floor`` are the largest of each up to it. 0 when
    even the first point fails. The grid is :func:`~dmipy_sim.math.portable.portable_geomspace`, so the edge it
    returns is the same number on every CPU."""
    ell = np.asarray(ell, np.float64)
    w = np.asarray(w, np.float64)
    n_w = ell.shape[0]
    B = np.cumsum(ell[:, 1:], axis=1)                              # the window's first save ends no step of it
    B = np.concatenate([np.zeros((n_w, 1)), B], axis=1)
    s = B[:, -1]
    rise = np.max(B - np.minimum.accumulate(B, axis=1), axis=1)
    s_ref = s if reference is None else np.asarray(reference, np.float64)
    p = w / w.sum()
    n_eff = 1.0 / float(np.sum(p ** 2))
    edge = err = floor = 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for rd in portable_geomspace(1.0, float(rho2_over_D_hi), int(n_grid)):
            # the readings and their means in CPU-independent bits (portable exp, NumPy's fixed pairwise sum in place of
            # a BLAS dot), so the edge this decides is every machine's
            a_ref = portable_exp(rd * s_ref)
            m_ref = float(np.sum(p * a_ref))
            fl = 2.0 * float(np.sqrt(np.sum(p * (a_ref - m_ref) ** 2))) / np.sqrt(n_eff)
            gain = float(np.sum(p * portable_expm1(rd * rise)))
            e = max(abs(m_ref - float(np.sum(p * portable_exp(rd * s)))), gain)
            if not (np.isfinite(fl) and np.isfinite(e)) or e > tol * fl or gain > fl:
                break
            edge, err, floor = float(rd), max(err, e), max(floor, fl)
    return edge, float(err), float(floor)


def restate_maxima(fid):
    """A certificate's ``err_max`` / ``floor_max`` re-read from its terms -- every ``err_*`` / ``floor_*`` row and the
    positions' per-family rows -- and ``within_2x_floor`` from them."""
    errs = [v for k, v in fid.items() if k.startswith("err_") and k != "err_max" and isinstance(v, (int, float))]
    floors = [v for k, v in fid.items() if k.startswith("floor_") and k != "floor_max" and isinstance(v, (int, float))]
    for f in (fid.get("per_family") or {}).values():
        errs.append(f["err_max"]); floors.append(f["floor_max"])
    if errs:
        fid["err_max"] = float(max(errs))
    if floors:
        fid["floor_max"] = float(max(floors))
    if "err_max" in fid and "floor_max" in fid:
        fid["within_2x_floor"] = bool(fid["err_max"] <= 2.0 * fid["floor_max"])
    return fid


def pool_standard_errors(floors, weights):
    """The planner's PREDICTION of the standard error of the weighted mean over several independent shards of one walk's
    walkers, before anything is walked, from the shards' own: ``sqrt(sum_i (W_i / W)^2 se_i^2)`` with ``se_i`` the
    shard's standard error (a planned floor, ``1 / sqrt(N)``, ...), ``W_i`` its total walker weight (its walker count when
    unweighted) and ``W = sum_i W_i``. Per measurement this is the standard error of the pooled mean when the shards
    share one walker law. A walked union is read exactly instead (:func:`merge_packs`, :func:`_union_floor`).
    ``floors`` and ``weights`` are equally long."""
    f, w = np.asarray(floors, np.float64).reshape(-1), np.asarray(weights, np.float64).reshape(-1)
    if f.shape != w.shape or f.size == 0 or not (w > 0).all():
        raise ValueError("pool_standard_errors takes one positive weight per floor")
    return float(np.sqrt(np.sum((w / w.sum()) ** 2 * f ** 2)))


FLOOR_COMBINED_EXACT = "exact_union"        #: ``fidelity.floor_combined`` of a merged pack: the floor of the union's own walkers


def _walker_ranges(pk):
    """``[(seed, first, stop), ...]`` of the walker ranges a pack holds, or ``None`` when its provenance does not state them (such a
    shard is not checked for shared walkers)."""
    wp = pk.meta["walk_params"]
    seed, first = wp.get("seed"), wp.get("first_walker")
    if seed is None or first is None:
        return None
    if not isinstance(seed, (list, tuple)) and not isinstance(first, (list, tuple)):
        return [(int(seed), int(first), int(first) + int(wp["n_walkers"]))]
    sh = (pk.meta.get("provenance") or {}).get("shards")
    seeds, firsts = (list(seed) if isinstance(seed, (list, tuple)) else None), (list(first) if isinstance(first, (list, tuple)) else None)
    if seeds is None or firsts is None or sh is None or not (len(seeds) == len(firsts) == len(sh)):
        return None
    return [(int(a), int(b), int(b) + int(s["n_walkers"])) for a, b, s in zip(seeds, firsts, sh)]


def _refuse_shared_walkers(pks):
    """Refuse two shards that hold the same walker of the same seed (ranges of one seed's walkers; a shard whose
    provenance states no ranges is not checked): a merge counts each walker once."""
    ranges = [_walker_ranges(pk) for pk in pks]
    for i in range(len(pks)):
        for j in range(i):
            for a in ranges[i] or []:
                for b in ranges[j] or []:
                    if a[0] == b[0] and a[1] < b[2] and b[1] < a[2]:
                        raise ValueError(f"shards {j} and {i} both hold walkers {max(a[1], b[1])}..{min(a[2], b[2]) - 1} of seed {a[0]}; "
                                         "a merge counts each walker once")


def _union_floor(pks, w, env, *, device="auto"):
    """The floor of the walkers of shards ``pks`` (in walker order) as one population with the weights ``w``: the sums
    :func:`compression.floor_sums` of each walker range at a time from the shards' own tensors (the union is never
    decoded whole), added, and read by :func:`compression.floor_from_sums` -- the pack-level floor
    (:func:`compression.measure_floor_coded`) of the union, exactly, over the battery of ``env``."""
    from .weighted_field import ordinary_tensors
    pieces = [ordinary_tensors(pk.arrays) for pk in pks]
    dithers = [position_dither_of(pk) for pk in pks]
    bounds = np.cumsum([0] + [_r_compression.position_shape(p)[0] for p in pieces]); n_w = int(bounds[-1])
    dt, n_t = float(pks[0].dt), int(pks[0].n_t)
    G, meta = _cx.acquisition_battery(n_t, dt, env)
    W2 = _cx.coded_projection(dt, G, n_t, _r_compression.position_shape(pieces[0])[1] - 2)
    chunk = _cx.slice_walkers(pieces[0])
    w = np.asarray(w, np.float64)
    sums = None
    for i in range(0, n_w, chunk):
        j = min(i + chunk, n_w)
        phi = _cx.coded_phases(_walker_coeffs(pieces, bounds, i, j, dithers), dt, G, n_t, device=device, projection=W2)
        part = _cx.floor_sums(phi, w[i:j])
        sums = part if sums is None else _cx.add_floor_sums(sums, part)
    return _cx.floor_from_sums(sums, meta)


def position_dither_of(pk):
    """Return ``(record, window)`` for host-dithered position bands, or ``None`` for undithered bands.

    A window view supplies its zero-based index. A whole dithered pack must declare exactly one window.
    """
    d = (pk.meta.get("compression") or {}).get("dither")
    if d is None:
        return None
    window = getattr(pk, "window", None)
    if window is not None and not callable(window):
        return d, int(window)
    if int(pk.meta["walk_params"]["windows"]["n"]) != 1:
        raise ValueError("position_dither_of: read a multi-window pack's position dither per window view")
    return d, 0


def _census_rows(ijk_all, inside):
    """The occupied voxels (unique rows of ``ijk_all[inside]``) and every walker's row into them, ``-1`` outside:
    the per-(voxel, pool) census as one vectorised ``np.unique`` inverse lookup -- no per-walker Python dict probe
    (``ijk_all`` of 157k walkers cost 1.2 s that way)."""
    n_w = ijk_all.shape[0]
    row = np.full(n_w, -1, np.int64)
    if not inside.any():
        return np.zeros((0, ijk_all.shape[1]), ijk_all.dtype), row
    ijk, inv = np.unique(ijk_all[inside], axis=0, return_inverse=True)
    row[inside] = inv.reshape(-1)
    return ijk, row


def _walker_coeffs(pieces, bounds, start, stop, dithers=None):
    """``(stop - start, K + 2, n_axes)`` float64: the coefficients of walkers ``start:stop`` of a walk held as
    consecutive ``pieces`` (position tensors; ``bounds`` their cumulative walker counts), decoded from each piece it
    spans; ``dithers`` per piece ``None`` or ``(record, window)`` of a piece whose bands carry the host dither, which
    is subtracted by :func:`dmipy_replay.replay.host_dither.decode_position_coeffs`."""
    from .host_dither import read_positions

    out = []
    for i, (p, lo, hi) in enumerate(zip(pieces, bounds[:-1], bounds[1:])):
        if lo < stop and hi > start:
            a, b = max(start, lo) - lo, min(stop, hi) - lo
            dither = None if dithers is None else dithers[i]
            if dither is None:
                C = _r_compression.read_position_coeffs(_r_compression.walker_rows(p, a, b), dtype=np.float64)
            else:
                record, window = dither
                C = read_positions(p, record, window=window, rows=(a, b))
            out.append(C)
    return out[0] if len(out) == 1 else np.concatenate(out)


def voxel_floor_coded(positions, dt, n_t, grid, comp, env, *, w=None, device="auto", chunk=None, start_positions=None,
                      dithers=None, cell_wide=False):
    """The per-(voxel, pool) Monte-Carlo floor of a walk meant to be partitioned, from its bridge coefficients over the
    window of ``n_t`` block ends ``dt`` apart (:func:`voxel_fidelity` without the dense oracle: the same binning by start position -- the exact first
    endpoint -- and pool (``comp`` a track, its first sample, or one label per walker), the phases by
    :func:`compression.coded_phases`, computed once). Each cell's floor is the battery maximum of the standard error of the cell's weighted mean signal
    (:func:`compression.measure_floor_coded`'s estimator over the cell's walkers; ``nan`` for a cell of fewer than two
    walkers). ``positions`` are the walk's position tensors (a pack's arrays), or a
    list of them for a walk held in consecutive pieces (a merge's shards, in walker order). If given,
    ``start_positions`` (m, shape ``(n_walkers, 3)``) supplies the walk's first endpoints for binning later windows.
    ``chunk`` walkers are decoded at a time (default :func:`~dmipy_sim.replay.compression.slice_walkers`).
    ``dithers`` per piece (``None`` or ``(record, window)``) subtracts the host dither of a piece's bands.
    With ``cell_wide=True``, one domain voxel counts every walker, including starts outside an open face.
    Returns ``(ijk, pools, n, floor,
    err)`` with ``err`` all ``nan``: the codec error is the certifying pack's, or the walk-free certificate's."""
    from .weighted_field import ordinary_tensors
    shards = positions if isinstance(positions, (list, tuple)) else [positions]
    pieces = [ordinary_tensors(p) for p in shards]
    bounds = np.cumsum([0] + [_r_compression.position_shape(p)[0] for p in pieces]); n_w = int(bounds[-1])
    chunk = _cx.slice_walkers(pieces[0]) if chunk is None else int(chunk)
    G, _ = _cx.acquisition_battery(int(n_t), float(dt), env); n_m = G.shape[0]
    W2 = _cx.coded_projection(dt, G, n_t, _r_compression.position_shape(pieces[0])[1] - 2)
    if cell_wide:
        ijk_all, inside = np.zeros((n_w, 3), np.int64), np.ones(n_w, bool)
    elif start_positions is None:
        start_positions = np.concatenate([_r_compression.position_starts(p) for p in pieces])
    elif np.shape(start_positions) != (n_w, 3):
        raise ValueError(f"start_positions must have shape ({n_w}, 3), one xyz position per walker")
    if not cell_wide:
        ijk_all, inside = grid.bin(start_positions)
    pid = None if comp is None else (np.asarray(comp) if np.ndim(comp) == 1 else np.asarray(comp)[:, 0]).astype(np.int64)
    pools = sorted(set(np.unique(pid).tolist())) if pid is not None else [0]
    pid = pid if pid is not None else np.zeros(n_w, np.int64)
    ijk, row = _census_rows(ijk_all, inside)
    col = np.searchsorted(pools, pid)
    ww = np.ones(n_w) if w is None else np.asarray(w, np.float64)
    n_v, n_p = ijk.shape[0], len(pools)
    A = np.zeros((n_v, n_p, n_m), complex); B = np.zeros_like(A)          # sum w s, sum w^2 s
    W = np.zeros((n_v, n_p)); Q = np.zeros((n_v, n_p)); N = np.zeros((n_v, n_p), np.int64)
    for i in range(0, n_w, chunk):
        idx = np.arange(i, min(i + chunk, n_w)); idx = idx[row[idx] >= 0]
        if not len(idx):
            continue
        C = _walker_coeffs(pieces, bounds, i, min(i + chunk, n_w), dithers)
        e = np.exp(1j * _cx.coded_phases(C if len(idx) == len(C) else C[idx - i], dt, G, n_t, device=device, projection=W2))
        r, c, wi = row[idx], col[idx], ww[idx]
        np.add.at(A, (r, c), e * wi[:, None]); np.add.at(B, (r, c), e * (wi ** 2)[:, None])
        np.add.at(W, (r, c), wi); np.add.at(Q, (r, c), wi ** 2); np.add.at(N, (r, c), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        S = A / W[..., None]                                       # sum_w w^2 |s - S|^2, |s| = 1
        var = Q[..., None] * (1.0 + abs2(S)) - 2.0 * complex_mul(np.conj(S), B).real
        floor = (np.sqrt(np.clip(var, 0.0, None)) / W[..., None]).max(-1)
    floor[N < 2] = np.nan
    return ijk, pools, N, floor, np.full_like(floor, np.nan)


def _merged_start_pool(pks):
    """The pool each walker of shards ``pks`` (in walker order) starts in, ``(n, 1)``; ``None`` without an occupancy
    channel."""
    cols = [_start_pool(pk.arrays, pk.meta) for pk in pks]
    return None if any(c is None for c in cols) else np.concatenate(cols)


def _start_pool(arrays, meta):
    """The pool each walker starts in (a column ``(n, 1)``), from the occupancy channel; ``None`` without one."""
    ch = (meta["compression"].get("channels") or {}).get("compartment")
    if ch is None:
        return None
    col = next(c for c in ch["columns"] if c["name"] == "comp")
    return _r_compression.occupancy_events(arrays, col)[0][:, None]


def per_voxel_summary(grid_meta, pools, cert, **extra):
    """``fidelity.per_voxel`` for the certificate rows ``cert`` ``(n_voxels, n_pools, 3)`` (walkers, floor, error per
    voxel and pool) on the grid ``grid_meta``: the counts and the floors' and errors' extremes, with ``extra`` keys
    (``shards``, ``recertified``) beside them. ``thin_voxels`` counts occupied (voxel, pool) pairs with fewer
    than two walkers, the minimum needed to estimate a floor."""
    c = np.asarray(cert, np.float64)
    n, floor, err = c[:, :, 0], c[:, :, 1], c[:, :, 2]; ok = np.isfinite(floor)
    return dict(grid=grid_meta, pools=[int(p) for p in pools], n_voxels=int(c.shape[0]),
                walkers_min=int(n[n > 0].min()) if (n > 0).any() else 0,
                floor_max=float(np.nanmax(floor)) if ok.any() else None,
                floor_median=float(np.nanmedian(floor)) if ok.any() else None,
                err_max=float(np.nanmax(err)) if np.isfinite(err).any() else None,
                within_2x_floor_fraction=(float(np.mean(err[ok & np.isfinite(err)] <= 2.0 * floor[ok & np.isfinite(err)]))
                                          if (ok & np.isfinite(err)).any() else None),
                thin_voxels=int(((n > 0) & (n < 2)).sum()), **extra)


def spatial_voxel_summary(meta):
    """The measured grid's summary, or None for a pack with only a whole-cell declaration."""
    summary = (meta.get("fidelity") or {}).get("per_voxel")
    return None if summary is None or summary.get("scope") == "whole_cell" else summary


def cell_grid(domain):
    """The substrate-attached grid of one voxel spanning the domain's box in metres."""
    from dmipy_replay.phantom.grid import Grid

    lo, hi = domain["box_min"], domain["box_max"]
    return Grid(shape=(1, 1, 1), voxel_size_m=tuple(b - a for a, b in zip(lo, hi, strict=True)),
                origin_m=tuple((a + b) / 2 for a, b in zip(lo, hi, strict=True)), attach="substrate")


def is_cell_grid(grid_meta, domain):
    """Whether a grid record spans the entire substrate as one cell."""
    reference = cell_grid(domain).to_meta()
    return grid_meta == reference or grid_meta == _round_floats(reference, 6)


def measure_voxel_rows(packs, grid, comp, envelope, *, weights, device, start_positions=None, cell_wide=False):
    """Measure rows from one window's coefficient packs in walker order, using the supplied starting census."""
    first = packs[0]
    ijk, pools, counts, floors, errors = voxel_floor_coded(
        [pk.arrays for pk in packs], float(first.dt), int(first.n_t), grid, comp, envelope,
        w=weights, device=device, start_positions=start_positions, cell_wide=cell_wide,
        dithers=[position_dither_of(pk) for pk in packs])
    return ijk, pools, np.stack([counts, floors, errors], axis=-1)


def store_voxel_rows(arrays, fidelity, grid, rows, *, cell_wide=False, **extra):
    """Store one tensor of measured rows and its summary, with an optional cell-wide floor bound."""
    ijk, pools, cert = rows
    arrays["voxel_ijk"] = ijk.astype(np.int32)
    arrays["voxel_certificate"] = cert.astype(np.float32)
    summary = per_voxel_summary(grid.to_meta(), pools, cert, **extra)
    if cell_wide:
        bound_cell_floor(summary, fidelity["floor_max"])
    fidelity["per_voxel"] = summary


def bound_cell_floor(summary, pooled_floor):
    """Keep the one-cell summary at least as conservative as the pack-wide floor.

    Keep the largest measured pool floor separately when the pack-wide floor is higher or every pool is thin.
    The tensor and its median continue to describe the actual pool measurements.
    """
    measured = summary.get("floor_max_measured", summary["floor_max"])
    if measured is None or measured < pooled_floor:
        summary.update(floor_max=pooled_floor, floor_max_measured=measured)
    else:
        summary["floor_max"] = measured
        summary.pop("floor_max_measured", None)


def recertify_voxel_windows(pack, previous_summary, *, device="auto"):
    """Measure retained windows on the walk's original starting census and store their combined table.

    Use the previous measured grid when available. With no per-walker labels or measured table, retain the
    pack-wide pooled declaration. The pack's arrays and metadata are updated in place.
    """
    from dmipy_replay.phantom.grid import Grid

    domain = pack.meta["substrate"]["domain"]
    comp = _start_pool(pack.arrays, pack.meta)
    if comp is None and previous_summary is None:
        declare_whole_cell_fidelity(pack.meta)
        return
    cell_wide = previous_summary is None or is_cell_grid(previous_summary["grid"], domain)
    grid = cell_grid(domain) if cell_wide else Grid.from_meta(previous_summary["grid"])
    starts = _r_compression.position_starts(pack.arrays)
    weights = np.asarray(pack.spin_weights, np.float64)
    fidelity = pack.meta["fidelity"]
    fids = fidelity.get("windows") or [fidelity]
    views = [_window_view(pack, i, pack.n_windows) for i in range(pack.n_windows)]
    envelope = stated_envelope(pack)
    rows = []
    for view, fid in zip(views, fids, strict=True):
        settings = dict(envelope, **(fid.get("battery") or {}))
        table = measure_voxel_rows([view], grid, comp, settings, weights=weights, device=device,
                                   start_positions=starts, cell_wide=cell_wide)
        rows.append(table)
        store_voxel_rows({}, fid, grid, table, cell_wide=cell_wide)
    store_voxel_rows(pack.arrays, fidelity, grid, _combine_window_certificates(rows), cell_wide=cell_wide,
                     **({"windows_combined": "worst over windows"} if len(rows) > 1 else {}))


def declare_whole_cell_fidelity(meta):
    """State the pack-wide certificate when no comparable per-pool table is available.

    In a ``scope="whole_cell"`` row, label 0 represents all pools pooled. The row carries the census,
    floor and error of the pack or window, with no voxel-table tensors. A measured certificate takes precedence.
    """
    if spatial_voxel_summary(meta) is not None:
        return
    grid = cell_grid(meta["substrate"]["domain"])
    fidelity = meta["fidelity"]
    n = meta["walk_params"]["n_walkers"]
    for fid in (fidelity, *fidelity.get("windows", ())):
        if spatial_voxel_summary({"fidelity": fid}) is None:
            cert = [[[n, fid["floor_max"], fid["err_max"]]]]
            fid["per_voxel"] = per_voxel_summary(grid.to_meta(), [0], cert, scope="whole_cell")


def voxel_certificate(pack, grid, *, envelope=None, device="auto"):
    """The per-voxel certificate of a pack that carries none, as its arrays and its summary: a shard whose writer
    measures no floor (the grid is the recipe's, not the shard's). The walkers are binned on ``grid`` by where they
    start and by pool and the split-half floor of each (voxel, pool) is read from the coefficients
    (:func:`voxel_floor_coded`, under the certificate settings ``envelope``, default the pack's own,
    :meth:`~dmipy_replay.replay.replay.ReplayPack.stated_envelope`, as its build measured them), the
    codec-error column ``nan``: the pack's error is ``fidelity.err_max`` and its terms. Returns
    ``({"voxel_ijk": ..., "voxel_certificate": ...}, per_voxel)``, the pair a pack built with ``voxel_grid=``
    carries."""
    arrays, meta = pack.arrays, pack.meta
    w = None if "spin_weights" not in arrays else np.asarray(arrays["spin_weights"], np.float64)
    comp = _start_pool(arrays, meta)
    settings = envelope or stated_envelope(pack)
    if meta["compression"].get("dither") is None:
        ijk, pools, n, floor, err = voxel_floor_coded(arrays, float(pack.dt), int(pack.n_t), grid, comp,
                                                      settings, w=w, device=device)
        cert = np.stack([n.astype(np.float64), floor, err], axis=-1)
    else:
        starts = _r_compression.position_starts(arrays)
        rows = []
        for i in range(pack.n_windows):
            view = _window_view(pack, i, pack.n_windows)
            rows.append(measure_voxel_rows([view], grid, comp, settings, weights=w, device=device,
                                           start_positions=starts))
        ijk, pools, cert = _combine_window_certificates(rows)
    return (dict(voxel_ijk=ijk.astype(np.int32), voxel_certificate=cert.astype(np.float32)),
            per_voxel_summary(grid.to_meta(), pools, cert, shards=1, recertified=False))


def voxel_floor(pack, grid, waveform, *, shells=None, **replay_knobs):
    """The per-voxel, per-pool split-half Monte-Carlo floor of a pack's replay of ``waveform`` -- the acquisition
    the pack is meant for, rather than the envelope battery the build certifies against -- as dense volumes on
    ``grid`` (substrate-attached): ``(floors, counts)`` with ``floors[pool name][shell]`` the rms over the shell's
    measurements of ``|S_a - S_b| / 2`` from a fixed split of each voxel's walkers of that pool (the rms, not the
    max: a max over 90 directions of a few-walker difference sits ~2 sigma above the error of any one
    measurement, and the plan would over-count by 5x), and
    ``counts[pool name]`` the walkers per voxel. ``shells`` groups the measurements (``{name: index array}``;
    default one group, ``"all"``). Walkers are binned by where they started (``pack.r0``, the partition's rule).
    The input of :func:`dmipy_sim.spec.seeding.plan_seeding` for a target acquisition."""
    from dmipy_replay.replay.compression import occupancy_events
    if pack.substrate is None:
        raise ValueError("this pack embeds no spec, so its pools have no names")
    names = {p.id: p.name for p in pack.substrate.pools}
    ch = pack.meta.get("compression", {}).get("channels", {}) or {}
    if "compartment" not in ch:
        raise ValueError("the per-pool floor needs the pack's compartment channel")
    col = next(c for c in ch["compartment"]["columns"] if c["name"] == "comp")
    ids = occupancy_events(pack.arrays, col)[0]                                  # the pool at the walk's start
    w, ew, E = pack.walker_signals(waveform, tol=None, **replay_knobs)
    n_w, n_m = E.shape
    ijk, inside = grid.bin(pack.r0)
    flat = np.where(inside, np.ravel_multi_index(tuple(np.clip(ijk, 0, np.asarray(grid.shape) - 1).T), grid.shape), -1)
    half = (np.random.default_rng(0).permutation(n_w) % 2).astype(bool)
    shells = shells or {"all": np.arange(n_m)}
    floors, counts = {}, {}
    n_v = grid.n_voxels
    for pid, name in names.items():
        m = (ids.astype(int) == int(pid)) & (flat >= 0)
        cnt = np.bincount(flat[m], minlength=n_v)
        counts[name] = cnt.reshape(grid.shape).astype(float)
        floors[name] = {}
        S_a = np.zeros((n_v, n_m), complex); S_b = np.zeros_like(S_a); W_a = np.zeros(n_v); W_b = np.zeros(n_v)
        ma, mb = m & half, m & ~half
        np.add.at(S_a, flat[ma], ew[ma, None] * E[ma]); np.add.at(W_a, flat[ma], w[ma])
        np.add.at(S_b, flat[mb], ew[mb, None] * E[mb]); np.add.at(W_b, flat[mb], w[mb])
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = 0.5 * complex_abs(S_a / W_a[:, None] - S_b / W_b[:, None])
        diff[(W_a == 0) | (W_b == 0)] = np.nan
        for sh, idx in shells.items():
            floors[name][sh] = (np.nan_to_num(np.sqrt(np.nanmean(diff[:, np.asarray(idx)] ** 2, axis=1)), nan=0.0).reshape(grid.shape)
                                if len(idx) else np.zeros(grid.shape))
    return floors, counts


def voxel_fidelity_volumes(pack, *, grid=None):
    """Return the measured per-pool certificate as ``(grid, floors, counts)`` of dense volumes.

    With ``grid``, require a certificate on that seeding grid for :func:`dmipy_sim.spec.seeding.plan_seeding`.
    When omitted, return volumes on the certified grid. Floor and walker-count volumes are keyed by pool
    name from the embedded spec. A pooled whole-cell declaration has no per-pool volumes.
    """
    from dmipy_replay.phantom.grid import Grid
    pv = (pack.meta.get("fidelity") or {}).get("per_voxel")
    if pv is not None and pv.get("scope") == "whole_cell":
        raise ValueError("whole_cell: the pooled certificate cannot supply per-pool seeding volumes; build with voxel_grid=")
    if pv is None or "voxel_certificate" not in pack.arrays:
        raise ValueError("this pack carries no per-voxel certificate; build it with voxel_grid=")
    certified = Grid.from_meta(pv["grid"])
    if grid is not None:
        requested = grid.to_meta()
        stored = certified.to_meta()
        if not (_agree(stored, requested) or _agree(stored, _round_certificate(requested))):
            finer = grid.n_voxels > certified.n_voxels or any(
                want < have and not _agree(want, have)
                for want, have in zip(grid.voxel_size_m, certified.voxel_size_m, strict=True)
            )
            reason = "voxel_finer_than_certified" if finer else "voxel_grid_mismatch"
            raise ValueError(f"{reason}: seeding grid {requested!r} differs from certified grid {stored!r}; "
                             "build with voxel_grid= on the seeding grid")
    if pack.substrate is None:
        raise ValueError("this pack embeds no spec, so its pools have no names")
    names = {p.id: p.name for p in pack.substrate.pools}
    ijk = np.asarray(pack.arrays["voxel_ijk"], np.int64)
    cert = np.asarray(pack.arrays["voxel_certificate"], np.float64)              # (n_v, n_pools, 3): n, floor, err
    floors, counts = {}, {}
    for j, pid in enumerate(pv["pools"]):
        fl = np.zeros(certified.shape); n = np.zeros(certified.shape)
        fl[tuple(ijk.T)] = np.nan_to_num(cert[:, j, 1], nan=0.0); n[tuple(ijk.T)] = cert[:, j, 0]
        floors[names[int(pid)]] = fl; counts[names[int(pid)]] = n
    return certified, floors, counts


_ISO_P_NAMES = ("xx", "yy", "zz", "xy", "xz", "yz")


def _cpmg_gate(n_t, n_pulses, t=None):
    """Transverse-phase gate for a CPMG train of ``n_pulses`` 180s at the usual (k+1/2)*TE/n times, on ``n_t`` samples
    at the fractions ``t`` of the window (uniform by default)."""
    t = np.arange(n_t) / max(n_t - 1, 1) if t is None else np.asarray(t, np.float64)
    s = np.ones(n_t)
    for k in range(n_pulses):                       # each 180 flips the accumulated-phase sign
        s[t >= (k + 0.5) / n_pulses] *= -1.0
    return s


def _ste_gate(n_t, t=None):
    """Transverse-phase gate of a stimulated echo filling the window: transverse for its first quarter, stored along
    z (accruing nothing) for the half between the store and the recall, then transverse with the recall's sign."""
    t = np.arange(n_t) / max(n_t - 1, 1) if t is None else np.asarray(t, np.float64)
    return np.where(t < 0.25, 1.0, np.where(t < 0.75, 0.0, -1.0))


def _surface_gates(n_t, n_pulses=4):
    """The gates the contact tier is certified under on an ``n_t``-sample window: the battery's
    (:func:`_battery_gates`) TRANSVERSE ON-TIME, ``|chi|``. The surface weight ``exp(-(rho / D) l)`` is a positive,
    monotone functional of the local time ``l`` and a 180 degree pulse does not change its sign, so a refocusing
    pulse leaves the gate on: a gradient echo, a spin echo and a CPMG train read the whole window, and a stimulated
    echo is off while its magnetisation is stored along B0. Each distinct gate once."""
    out = []
    for g in _battery_gates(n_t, n_pulses):
        g = np.abs(g)
        if not any(np.array_equal(g, o) for o in out):
            out.append(g)
    return out


def _battery_gates(n_t, n_pulses, t=None):
    """The gates the field tier is certified under on an ``n_t``-sample window (at the fractions ``t`` of it, uniform
    by default): a gradient echo, a spin echo, the CPMG train at the tier's depth ``n_pulses``, and a stimulated echo
    (its mixing time stored)."""
    return [np.ones(n_t), _cpmg_gate(n_t, 1, t), _cpmg_gate(n_t, n_pulses, t), _ste_gate(n_t, t)]


def _echo_times(n_t, K_band):
    """The echo times of the field tier's query domain on an ``n_t``-sample window, as sample counts ``k`` (the
    acquisition read at the end of sample ``k``): ``(gre, se)``. A gradient echo at every multiple of the band's
    resolution ``T / K_band`` on the grid and at the window's end; a spin echo (its 180 at ``k / 2``) at the same
    times, the step even so that the 180 falls on a sample boundary, and at the last even count. The envelope admits
    any echo time in ``(0, T]``; these are the ones the band resolves."""
    step = 2 * max(1, int(round(int(n_t) / (2.0 * int(K_band)))))
    on_grid = np.arange(step, int(n_t) + 1, step)
    return np.unique(np.r_[on_grid, int(n_t)]), np.unique(np.r_[on_grid, int(n_t) - int(n_t) % 2])


def _echo_errors(f_raw, f_dec, dt, gre, se, w):
    """The replay error and the standard error of every gradient echo and spin echo of the query domain
    (:func:`_echo_times`) between two per-walker field series ``(n_w, n_t)`` on samples of the lengths ``dt``:
    ``(err, se)``, each ``(len(gre) + len(se),)``. ``err`` is ``|S_raw - S_dec|`` of the weighted complex mean signals
    ``S = <exp(i phi)>``, the phase of a gradient echo at ``k`` being ``gamma int_0^t_k dB`` and of a spin echo
    ``gamma (2 int_0^t_{k/2} dB - int_0^t_k dB)``; ``se`` is the standard error of ``S_raw`` over the walkers
    (``sqrt(sum_w W_w^2 |z_w - S|^2)``, ``W`` the normalised weights)."""
    from dmipy_analytic.constants import GAMMA
    dt = np.broadcast_to(np.asarray(dt, np.float64), (np.shape(f_raw)[1],))
    W = np.asarray(w, np.float64) / float(np.sum(w))

    def phases(f):
        F = GAMMA * np.cumsum(np.asarray(f, np.float64) * dt[None, :], axis=1)
        return np.concatenate([F[:, gre - 1], 2.0 * F[:, se // 2 - 1] - F[:, se - 1]], axis=1)

    z_raw, z_dec = np.exp(1j * phases(f_raw)), np.exp(1j * phases(f_dec))
    S_raw = np.sum(W[:, None] * z_raw, axis=0)
    S_dec = np.sum(W[:, None] * z_dec, axis=0)
    err = complex_abs(S_raw - S_dec)
    return err, np.sqrt(ordered_matmul(W * W, abs2(z_raw - S_raw[None, :])))


def _echo_name(i, gre, se, dt_s):
    """The acquisition of entry ``i`` of :func:`_echo_errors`: ``(kind, TE in seconds)``."""
    return ("gradient echo", float(gre[i]) * dt_s) if i < len(gre) else ("spin echo", float(se[i - len(gre)]) * dt_s)


#: the bands the field tier is tried at, in order, when its band is derived on the walk
SUSC_PATH_LADDER = (16, 32, 64, 128, 256, 512, 1024, 2048)


def _field_signal_bound(raw, decoded, weights, scale, target_floor, absolute_floor, z):
    """Simultaneous normal-approximation ratio bounds from paired walker signals."""
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(decoded)):
        raise ValueError("field confidence signals must be finite")
    W = weights / weights.sum()
    centered = raw - (W[:, None] * raw).sum(axis=0)
    residual = abs2(centered)
    W2 = W * W
    sum_W2 = W2.sum()
    Q = W2 / sum_W2
    variance = ordered_matmul(Q, residual)
    influence = Q[:, None] * (residual - variance)
    weighted_center = (Q[:, None] * centered).sum(axis=0)
    influence -= 2 * complex_mul(np.conj(weighted_center) * W[:, None], centered).real
    variance_se = np.sqrt(np.sum(influence ** 2, axis=0))
    relative_se = np.divide(variance_se, variance, out=np.zeros_like(variance), where=variance > 0)
    lower_variance = variance * np.exp(-z * relative_se)
    delta = raw - decoded
    mean_delta = (W[:, None] * delta).sum(axis=0)
    error = complex_abs(mean_delta)
    error_se = np.sqrt(ordered_matmul(W2, abs2(delta - mean_delta)))
    if target_floor is None:
        threshold = 2 * scale * np.sqrt(ordered_matmul(W2, residual))
        lower = 2 * scale * np.sqrt(lower_variance * sum_W2)
        terms = np.where(threshold > absolute_floor, "mc", "absolute")
        threshold = np.maximum(threshold, absolute_floor)
        lower = np.maximum(lower, absolute_floor)
    else:
        threshold = np.full(error.shape, target_floor)
        lower = threshold
        terms = np.full(error.shape, "absolute")
    upper_error = error + z * error_se
    bound = np.divide(upper_error, lower, out=np.full(error.shape, np.inf), where=lower > 0)
    bound[(upper_error == 0) & (lower == 0)] = 0.0
    return error, threshold, bound, terms


def derive_field_band(series, names, h, env=None, *, K_max, B0=None, chi=None, w=None, ladder=SUSC_PATH_LADDER,
                      floor_scale=1.0, target_floor=None, evaluate_all=False, confidence_level=0.99):
    """The smallest field band with a simultaneous approximate upper error ratio at most one.

    ``series`` contains paired pilot block means, shaped (walkers, blocks, channels).
    Each rung's truncated DCT and derived quantisation container are replayed against
    every GRE/SE echo at the position band's resolution, a CPMG train and a stimulated
    echo, at every envelope setting. An uncertified codec is retried at 16 bits.
    An all-failing ladder selects its top rung, records an uncertified bound and warns.
    ``confidence_level`` is the family level (0.99 by default).

    The error bound is the paired mean difference plus a normal standard-error
    margin. The denominator is a log-delta-method lower bound on twice the raw
    signal's standard error, scaled by ``floor_scale = sqrt(n_pilot/n_production)``.
    Both the threshold and its lower bound are floored at the float32 resolution
    of the codec scales. This replaces the noisy single split-half train floor.
    ``target_floor`` instead supplies a fixed numerical budget, with no denominator
    uncertainty. Bonferroni covers real/imaginary components, variance, every gate,
    setting, rung and both codec candidates before selection. It therefore bounds
    the maximum and accounts for selection and the extreme-value effect without
    treating the observed worst gate as a preselected acquisition. The normal and
    log-variance approximations are asymptotic, not finite-sample guarantees.

    ``evaluate_all`` records later rungs too without changing the first passing choice.
    The record flags an all-failing ladder with ``field_band_uncertified`` and
    includes each visited rung's point ratio, upper ratio bound, level,
    method, codec and binding echo, and whether the band exceeds ``K_max``.
    The pack's codec is derived again on the production modes; this certificate
    describes the pilot codec and the block-grid query domain only.
    """
    from scipy.fft import idct
    if target_floor is not None:
        target_floor = float(target_floor)
        if not np.isfinite(target_floor) or target_floor <= 0 or float(floor_scale) != 1.0:
            raise ValueError("an explicit field error budget is positive and is not scaled by a walker count")
    series = np.asarray(series, np.float64)
    n_w, n_t, n_ch = series.shape
    if n_w < 2 or not np.all(np.isfinite(series)):
        raise ValueError("field confidence bounds require at least two finite walker series")
    if not np.isfinite(floor_scale) or floor_scale <= 0:
        raise ValueError("field floor_scale must be finite and positive")
    names = list(names)
    env = _cx.certified_envelope(env)
    depth = env.get("max_refocus_pulses")                     # None: the envelope certifies no refocusing depth
    min_K = 0 if depth is None else 2 * int(depth)
    rungs = sorted(set([min(int(k), n_t) for k in ladder if k < n_t] + [n_t] + ([min(min_K, n_t)] if min_K else [])))
    rungs = [k for k in rungs if k >= min_K] or [n_t]
    top = rungs[-1]
    arrays_top, meta_top = susc_path_encode_series(series, names, K=top, container=None, layout="wtc", dtype=np.float64,
                                                   device="numpy", T=float(h) * n_t)
    coeffs = np.asarray(arrays_top["susc_path_dct"], np.float64) / np.sqrt(float(h))    # the DCT-II of the means: the series' own grid
    has_aniso = any(n.startswith("aniso_G") for n in meta_top["channels"])
    w = np.ones(n_w) if w is None else np.asarray(w, np.float64)
    if w.shape != (n_w,) or not np.all(np.isfinite(w)) or np.any(w < 0) or np.count_nonzero(w) < 2 or not np.isfinite(w.sum()):
        raise ValueError("field confidence weights require at least two positive finite entries")
    chi_i = float(chi) if chi is not None else _cx.envelope_chi_max(env)
    ca = 0.1 * chi_i if has_aniso else 0.0
    B0 = float(B0) if B0 is not None else _cx.envelope_B0_max(env)
    settings = [(B0, th) for th in (env.get("theta_deg") or [0, 90])]
    raw = {}
    from dmipy_replay.replay.field import contract
    for b0, th in settings:
        t = np.deg2rad(float(th)); d = [np.sin(t), 0.0, np.cos(t)]
        raw[(b0, th)] = np.asarray(contract(series, d, B0=b0, chi_iso=chi_i, chi_aniso=ca), np.float64)         # (n_w, n_t)
    stored = meta_top["channels"]

    gre, se_t = _echo_times(n_t, K_max)
    scale = float(floor_scale)
    from scipy.special import ndtri
    from dmipy_analytic.constants import GAMMA
    confidence_level = float(confidence_level)
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("field confidence_level must lie strictly between zero and one")
    comparisons = 2 * len(rungs) * len(settings) * (len(gre) + len(se_t) + 2)
    z = float(ndtri(1 - (1 - confidence_level) / (5 * comparisons)))
    if not np.isfinite(z):
        raise ValueError("field confidence level is too close to one for this battery")
    # Integer field codecs store their scales in float32, including on the NumPy path.
    absolute_floor = float(np.finfo(np.float32).resolution)
    bounds, point_ratios, threshold_terms = {}, {}, {}

    def signal_bounds(f, decoded, gates):
        """Paired walker errors across the complete acquisition battery."""
        def signals(values):
            phase = GAMMA * np.cumsum(values * float(h), axis=1)
            echo = np.concatenate([phase[:, gre - 1],
                                   2 * phase[:, se_t // 2 - 1] - phase[:, se_t - 1]], axis=1)
            train = np.stack([np.cos(GAMMA * (values * g).sum(1) * float(h)) for g in gates], axis=1)
            return np.concatenate([np.exp(1j * echo), train], axis=1)
        return _field_signal_bound(signals(f), signals(decoded), w, scale, target_floor, absolute_floor, z)

    def read(a_k, m_k, k, gates):
        """Worst paired replay statistics and simultaneous bounds over all settings."""
        C, _names = susc_path_coeffs(a_k, m_k)
        e_max = f_max = 0.0
        e_echo = s_echo = None
        upper = point_ratio = 0.0
        threshold_term = None
        for b0, th in settings:
            t = np.deg2rad(float(th)); d = [np.sin(t), 0.0, np.cos(t)]
            cd = susc_path_field(C, d, B0=b0, chi_iso=chi_i, chi_aniso=ca, has_aniso=has_aniso)       # (n_w, k)
            f_dec = idct(np.pad(cd, ((0, 0), (0, n_t - k))), type=2, norm="ortho", axis=1)
            errors, thresholds, ub, terms = signal_bounds(raw[(b0, th)], f_dec, gates)
            if np.any(np.isnan(ub)):
                raise ValueError("field simultaneous upper bound cannot be computed: NaN upper_bound")
            ratios = np.divide(errors, thresholds, out=np.full(errors.shape, np.inf), where=thresholds > 0)
            ratios[(errors == 0) & (thresholds == 0)] = 0.0
            point_ratio = max(point_ratio, float(np.max(ratios)))
            e = float(np.max(errors[-2:]))
            binding = int(np.argmax(ub))
            if threshold_term is None or ub[binding] > upper:
                threshold_term = str(terms[binding])
            upper = max(upper, float(ub[binding]))
            f = float(np.max(thresholds[-2:]))
            e_max, f_max = max(e_max, e), max(f_max, f)
            ee, ss = _echo_errors(raw[(b0, th)], f_dec, float(h), gre, se_t, w)
            if e_echo is None:
                e_echo, s_echo = ee, ss
            else:                                          # each echo held at its worst setting: the largest err / se
                worse = ee * np.maximum(s_echo, 1e-300) > e_echo * np.maximum(ss, 1e-300)
                e_echo, s_echo = np.where(worse, ee, e_echo), np.where(worse, ss, s_echo)
        bounds[k], point_ratios[k], threshold_terms[k] = upper, point_ratio, threshold_term
        return e_max, f_max, e_echo, s_echo

    err, floor, trunc, cont, worst, order = {}, {}, {}, {}, {}, []
    chosen = None
    for k in rungs:
        n_p = _depth(k, depth)
        gates = [_cpmg_gate(n_t, max(1, n_p)), _ste_gate(n_t)]
        meta_k = dict(meta_top, K=k, max_refocus_pulses=n_p)
        c_k = np.asarray(coeffs[:, :, :k], np.float64)
        e_tr, f_max, ee_tr, se_e = read({"susc_path_dct": c_k}, dict(meta_k, bits=None, dtype="float64"), k, gates)   # the band alone, modes in float
        fl = f_max if target_floor is None else target_floor
        fl_e = np.maximum(2.0 * se_e * scale, absolute_floor) if target_floor is None else np.full(len(se_e), target_floor)
        ends = [len(gre) - 1, len(gre) + len(se_t) - 1]                                    # the window's own echoes
        ranges = DerivedFieldContainer(floor=min([fl] + [float(fl_e[i]) for i in ends]), B0=B0, chi_iso=chi_i,
                                       chi_aniso=ca).ranges(np.abs(c_k).max(axis=0), stored, float(h) * n_t)
        a_k, m_k = _quantise_susc_path(c_k, meta_k, ranges)
        e_max, _, ee, _ = read(a_k, m_k, k, gates)
        if bounds[k] > 1.0 and any(r["bits"] < 16 for r in ranges):
            ranges = [dict(modes=[0, k], bits=16)]
            a_k, m_k = _quantise_susc_path(c_k, dict(meta_top, K=k, max_refocus_pulses=n_p), ranges)
            e_max, _, ee, _ = read(a_k, m_k, k, gates)
        ratio = ee / np.maximum(fl_e, 1e-300)
        i = int(np.argmax(ratio))
        kind, te = _echo_name(i, gre, se_t, float(h))
        worst[k] = dict(acquisition=kind, TE=te, err=float(ee[i]), floor=float(fl_e[i]), ratio=float(ratio[i]),
                        err_truncation=float(ee_tr[i]))
        err[k], floor[k], trunc[k], cont[k] = (max(e_max, float(ee.max())), max(fl, float(fl_e.max())),
                                                        max(e_tr, float(ee_tr.max())), ranges)
        order.append(k)
        if bounds[k] <= 1.0:
            if chosen is None:
                chosen = k
            if not evaluate_all:
                break
    uncertified = chosen is None
    if uncertified:
        chosen = top
        if not np.isfinite(bounds[chosen]):
            raise ValueError("field simultaneous upper bound cannot be computed: non-finite upper_bound at top rung")
        import warnings
        warnings.warn(
            f"field band uncertified: top rung K={chosen} has simultaneous upper bound "
            f"{bounds[chosen]:.17g} > 1 at confidence level {confidence_level:.17g}",
            UserWarning, stacklevel=2)

    K = chosen
    record = dict(rule="pilot", field_band_uncertified=uncertified,
                  confidence_level=confidence_level, upper_bound=float(bounds[K]),
                  threshold_term=threshold_terms[K], absolute_floor=absolute_floor,
                  confidence_method="paired-walker normal approximation; Bonferroni over all rungs, settings, gates, both codec candidates, "
                                    "complex error components and log-variance lower bounds; ratio uses upper error / lower threshold",
                  confidence_comparisons=int(comparisons), confidence_tails_per_comparison=5,
                  confidence_scope="pilot codec and block-grid replay; temporal refinement and production codec excluded",
                  worst_ratio=float(point_ratios[K]), confidence_is_approximate=True,
                  pilot_walkers=int(n_w), codec_refinement="derived container, then 16-bit if uncertified",
                  criterion="the first rung in ascending band whose codec error, in the container derived for its mode scales, is "
                            "within max(twice the production standard error, float32 resolution) at every acquisition, "
                            "with simultaneous upper confidence ratio at most one",
                  domain=dict(echo_times_s=dict(gradient_echo=[float(k * h) for k in gre], spin_echo=[float(k * h) for k in se_t]),
                              resolution_s=float(h) * n_t / int(K_max), gates_per_setting=len(gre) + len(se_t) + 2,
                              settings=len(settings), rungs_read=len(order)),
                  ladder=[dict(K=int(k), err=float(err[k]), err_truncation=float(trunc[k]), floor=float(floor[k]),
                               upper_bound=float(bounds[k]), confidence_level=confidence_level, threshold_term=threshold_terms[k],
                               worst_ratio=float(point_ratios[k]), within_floor=bool(bounds[k] <= 1.0),
                               worst=dict(worst[k]), container=[dict(r) for r in cont[k]]) for k in order],
                  K=int(K), K_max=int(K_max), min_K=int(min_K), depth=(int(depth) if depth else None), above_position_band=bool(K > int(K_max)),
                  within_floor=bool(bounds[K] <= 1.0),
                  err=float(err[K]), err_truncation=float(trunc[K]), floor=float(floor[K]), worst=dict(worst[K]),
                  container=[dict(r) for r in cont[K]],
                  floor_is=("the explicit numerical field error budget" if target_floor is not None else
                            "max(twice the per-walker standard error scaled to the production count (x floor_scale), float32 resolution)"),
                  floor_scale=float(floor_scale), target_floor=(None if target_floor is None else float(target_floor)), B0_list=[B0], chi_iso=chi_i, chi_aniso=float(ca), n_blocks=int(n_t))
    return int(K), record


def derive_field_band_per_pool(series, pools, names, h, env=None, *, K_max, B0=None, chi=None, floor_scale=1.0, target_floor=None):
    """The field channel's band on a pilot spread over the walk's pools: :func:`derive_field_band` on each pool's
    walkers (``pools`` ``{name: index array into series}``), the walk taking the widest band any pool needs -- a pool
    whose field is smooth (a uniform lumen, a far extra space) must not set the band of one whose field is not.
    ``(K_c3, record)``: the record is the binding pool's (its ladder, its error and floor at the band; ``binding_pool``),
    with every pool's own under ``pools``. Bonferroni across populated pools preserves
    an overall approximate 99% confidence level."""
    per, recs = {}, {}
    tested_pools = sum(np.asarray(idx).size >= 2 for idx in pools.values())
    pool_level = 1 - .01 / tested_pools if tested_pools else .99
    for name, idx in pools.items():
        idx = np.asarray(idx)
        if idx.size < 2:
            continue
        k_p, rec = derive_field_band(np.asarray(series)[idx], names, h, env, K_max=K_max, B0=B0, chi=chi, floor_scale=floor_scale, target_floor=target_floor, confidence_level=pool_level)
        recs[str(name)] = (int(k_p), rec)
        per[str(name)] = dict({k: v for k, v in rec.items() if k != "ladder"}, walkers=int(idx.size))
    if not recs:
        return derive_field_band(series, names, h, env, K_max=K_max, B0=B0, chi=chi, floor_scale=floor_scale, target_floor=target_floor)
    binding = max(recs, key=lambda nm: (recs[nm][0], recs[nm][1]["err"] / max(recs[nm][1]["floor"], 1e-300)))
    return int(recs[binding][0]), dict(recs[binding][1], binding_pool=binding, pools=per, overall_confidence_level=.99,
                                       per_pool="each pool's band by its own pilot walkers, the widest taken")


def _gate_battery(f_raw, f_dec, gates, w, A, B, dt):
    """The worst gated-phase replay error between two per-walker field series over ``gates``, and the split-half
    floor of the reference: ``(err, floor)``."""
    from dmipy_analytic.constants import GAMMA
    wmean = lambda c, idx: float(np.sum(w[idx] * c[idx]) / np.sum(w[idx]))
    err = floor = 0.0
    dt = np.broadcast_to(np.asarray(dt, np.float64), (f_raw.shape[1],))                # a sample's interval (s)
    for g in gates:
        cr = np.cos(GAMMA * (f_raw * (g * dt)[None, :]).sum(1))
        cd = np.cos(GAMMA * (f_dec * (g * dt)[None, :]).sum(1))
        err = max(err, abs(wmean(cr, slice(None)) - wmean(cd, slice(None))))
        floor = max(floor, abs(wmean(cr, A) - wmean(cr, B)))
    return err, floor


def path_codec(bits):
    """The path channel's storage knob in its one normal form: ``None`` (the float form), an ``int`` 8 or 16 (one
    native depth over every mode, the registry's single-depth container), or the tuple ``((upto, bits), ...)`` of a
    container of ranges of modes (:func:`compression.band_curve`'s list is accepted, its ranges naming ``modes`` or
    ``bands``) at depths 3..16."""
    if bits is None:
        return None
    if isinstance(bits, (int, np.integer)):
        if int(bits) not in (8, 16):
            raise ValueError(f"susc_path bits must be 8, 16 or a container of ranges (got {bits!r})")
        return int(bits)
    c = _container(bits)
    if isinstance(c, _cx.BandCurve):
        return c
    if len(c) == 1 and c[0][1] in _r_compression.NATIVE_BITS:
        return int(c[0][1])
    return c


def path_codec_of(pm):
    """:func:`path_codec` of a path channel's metadata: its ``container`` when it has one, else its ``bits``."""
    if pm.get("container") is not None:
        return path_codec(pm["container"])
    return path_codec(pm.get("bits") or None)


#: the field directions the container is derived and certified for: the cube's three axes, six face diagonals and four
#: body diagonals (the contraction is quadratic in the direction, so its worst case over the sphere sits among them)
FIELD_DIRECTIONS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
                             [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]], np.float64)


def field_channel_weights(stored, *, B0, chi_iso, chi_aniso=0.0, directions=FIELD_DIRECTIONS):
    """The weight of each STORED channel in the field ``dB`` (T) a replay contracts, per direction: ``(n_dir,
    n_stored)`` (the contraction weights in canonical order, twelve
    with an ``aniso_G`` channel stored, else six; ``iso_P_zz`` is formed from the trace inside the contraction, so its
    weight is already carried by ``iso_local``, ``iso_P_xx`` and ``iso_P_yy``). A component the pack leaves out has
    no weight to carry."""
    stored = list(stored)
    full = list(_PATH_CHANNELS if any(n.startswith("aniso_G") for n in stored) else _ISO_PATH_CHANNELS)
    directions = np.asarray(directions, np.float64)
    W = np.stack([iso_weights(d) for d in directions]) * float(chi_iso)
    if full == list(_PATH_CHANNELS):
        aniso = np.stack([q_of_H(d) for d in directions]) * float(chi_aniso)
        W = np.concatenate([W, aniso], axis=1)
    W *= float(B0)
    return W[:, [full.index(c) for c in stored]]


def stored_field_weights(stored, *, B0, chi_iso, chi_aniso=0.0, linked=None, directions=FIELD_DIRECTIONS):
    """The weights ``(n_dir, n_stored)`` of the STORED channels of a field layout, ``linked`` its pairs (a
    descriptor's ``linked`` entries, or ``(channel, source)`` tuples): with none, :func:`field_channel_weights`;
    with some, the weights over the stored and linked channels, each source taking ``W_src + f W_link``
    (:func:`host_dither.effective_weights`), since a linked channel's value IS ``f`` times its source's."""
    from . import host_dither as _hd
    if not linked:
        return field_channel_weights(stored, B0=B0, chi_iso=chi_iso, chi_aniso=chi_aniso, directions=directions)
    pairs = (_hd.declared_pairs(dict(linked=linked)) if isinstance(linked[0], dict)
             else [(c, s_, float(_hd.LINK_FACTOR)) for c, s_ in linked])
    from dmipy_replay.replay.field import CHANNEL_NAMES
    names = _hd.canonical_order(list(stored) + [c for c, _, _ in pairs], CHANNEL_NAMES)
    W = field_channel_weights(names, B0=B0, chi_iso=chi_iso, chi_aniso=chi_aniso, directions=directions)
    Weff = _hd.effective_weights(W, names, pairs)
    kept = [n for n in names if n not in {c for c, _, _ in pairs}]
    return Weff[:, [kept.index(n) for n in stored]]


def _contracted_modes(X, W):
    """``(n_dir, K)``: the amplitude per mode ``X`` ``(n_ch, K)`` of the stored channels (their maximum, or their
    quantisation step) as the contracted field sees it, the channels' weights ``W`` ``(n_dir, n_ch)`` added in
    quadrature."""
    return np.sqrt(np.einsum("dc,ck->dk", np.asarray(W, np.float64) ** 2, np.asarray(X, np.float64) ** 2))


#: the bits of mode 0 of the field along a path, which all water of one pore shares: sheaths of a packing stored in 4 bits turned by
#: 1.2 per cent too much, 26 errors, and no grouping of the molecules showed it
SHARED_FIELD_BITS = 16


class DerivedFieldContainer:
    """The default container of the field channel, derived per pack by :meth:`ranges` from the mode scales the encoder
    measures and the floor the pack is ordered at (``floor`` None is filled by the builder). The step is common to
    the modes in the contracted field ``dB`` at the envelope's largest ``B0`` and the worst field direction: a mode
    of maximum ``a_k`` (the stored channels contracted, :func:`field_channel_weights`) at ``b`` bits has step ``a_k /
    (2^(b-1) - 1)``, and a gate of unit modulus weighs the modes by ``g_k`` with ``sum_k g_k^2 <= T``, so one step
    ``s`` costs a phase variance of at most ``gamma^2 T s^2 / 12`` whatever the gate:
    :func:`compression.derive_container` with ``phase = gamma^2 T`` holds it to the pack's quantisation budget,
    ``bits_k = ceil(log2(a_k / s)) + 1`` clipped to 3..16, equal-bit runs grown to whole bytes. The depth is the
    mode's, not the band's: the field is nearly white above its mean, so the modes' depths sit within a few bits
    of one another and the byte count is carried by the floor.

    That reckons the rounding as one molecule's own, which the mean over the molecules carries off. For mode 0, the mean
    of the field along the path, it is not: molecules that see the whole of one pore share that mean, all round to the
    same side, and their number does not help. So mode 0 always has :data:`SHARED_FIELD_BITS` bits. The higher modes of
    water that starts evenly in its pores have mean nought in every pore, and round up as often as down."""

    def __init__(self, floor=None, B0=None, chi_iso=None, chi_aniso=0.0, budget=_cx.BUDGET):
        self.floor, self.B0, self.chi_iso, self.chi_aniso, self.budget = floor, B0, chi_iso, chi_aniso, float(budget)

    def bound(self, **kw):
        d = dict(floor=self.floor, B0=self.B0, chi_iso=self.chi_iso, chi_aniso=self.chi_aniso, budget=self.budget); d.update(kw)
        return DerivedFieldContainer(**d)

    def ranges(self, amax, stored, T, linked=None):
        """``[{"modes": [k0, k1], "bits": b}, ...]`` for the stored channels' per-mode maxima ``amax`` ``(n_ch, K)``;
        with ``linked`` pairs, against the stored channels' effective weights (:func:`stored_field_weights`)."""
        if self.floor is None or self.B0 is None or self.chi_iso is None:
            raise ValueError("a derived field container needs the pack's floor and the field's B0 and chi; the builder supplies them")
        from dmipy_analytic.constants import GAMMA
        W = stored_field_weights(stored, B0=self.B0, chi_iso=self.chi_iso, chi_aniso=self.chi_aniso, linked=linked)
        a = _contracted_modes(amax, W).max(axis=0)
        r = _cx.derive_container(a, a.shape[0], max(float(self.floor), 1e-300), phase=GAMMA ** 2 * float(T), budget=self.budget)
        bits = np.concatenate([np.full(x["bands"][1] - x["bands"][0], x["bits"]) for x in r])
        bits[0] = SHARED_FIELD_BITS
        return [{"modes": [int(x["bands"][0]), int(x["bands"][1])], "bits": int(x["bits"])} for x in _cx._group_bits(bits)]

    def __repr__(self):
        return f"DerivedFieldContainer(floor={self.floor}, B0={self.B0}, budget={self.budget:g})"


class FieldCodec:
    """A stated layout of the field channel: its container (``None``: float) and the channels stored. What a shard of a
    fill and a window of a pack take from the pack they belong to, so that every piece of one pack has the same
    tensors; built from a pack's descriptor ``compression.channels.susc_field_basis``
    (``build_replay_pack(field_container=descriptor)``)."""

    def __init__(self, container, channels, linked=None, linked_refused=None):
        self.container, self.channels = container, list(channels)
        self.linked = None if linked is None else [(e["channel"], e["source"]) for e in linked]
        self.linked_refused = [(r["channel"], r["source"]) for r in (linked_refused or [])]

    @classmethod
    def of(cls, pm):
        from .host_dither import declared_pairs
        declared_pairs(pm)                                     # a declaration this revision does not read is refused
        return cls(path_codec_of(pm), pm["channels"], pm.get("linked"), pm.get("linked_refused"))

    def __repr__(self):
        return f"FieldCodec({self.container!r}, channels={self.channels}, linked={self.linked})"


def _field_container(spec):
    """The field channel's container from the builder's knob: ``None`` (the float container), ``"derived"`` (the
    default, :class:`DerivedFieldContainer`), a :class:`DerivedFieldContainer`, a pack's field descriptor (a
    :class:`FieldCodec`: its container and channels), or an explicit container of ranges of modes
    (:func:`path_codec`)."""
    if spec is None or isinstance(spec, (DerivedFieldContainer, FieldCodec)):
        return spec
    if isinstance(spec, dict) and "channels" in spec:
        return FieldCodec.of(spec)
    if isinstance(spec, str):
        if spec != "derived":
            raise ValueError(f"the field container is None, 'derived', or ranges of modes; got {spec!r}")
        return DerivedFieldContainer()
    return path_codec(spec)


class FieldContainerTerm(NamedTuple):
    """The field container's term of a pack: ``eps`` the rms phase (rad) of the worst block's own steps and ``block``
    the index of that block (0 for a pack of one block)."""
    eps: float
    block: int


def field_quantisation(arrays, pm, env, *, T, h, B0, chi_iso, chi_aniso=0.0):
    """The rms phase (rad) the stored field container adds, as a :class:`FieldContainerTerm`. A block's own term is its
    realised steps of ``susc_path_scale`` (a step is its own width, noise ``step^2 / 12``), contracted at the field
    strength ``B0`` and the worst direction (:func:`field_channel_weights`), weighted by the battery's gates
    (:func:`_battery_gates` at the depth the pack advertises, their cosine projections on the window) -- the worst
    gate of the worst direction. A merged pack's table has one ``(n_ch, K)`` slab per block, each block's coefficients
    are decoded with its own steps, and the pack's term is the largest block's. 0 for the float container."""
    from dmipy_analytic.constants import GAMMA
    if "susc_path_scale" not in arrays:
        return FieldContainerTerm(0.0, 0)
    K = int(pm["K"])
    table = np.asarray(arrays["susc_path_scale"], np.float64)
    table = table[None] if table.ndim == 2 else table
    W = stored_field_weights(pm["channels"], B0=B0, chi_iso=chi_iso, chi_aniso=chi_aniso, linked=pm.get("linked"))
    n_t = int(round(float(T) / float(h))) + 1
    gates = np.stack(_battery_gates(n_t, max(1, int(pm.get("max_refocus_pulses") or K // 2))))
    g = _r_compression.cosine_projection(gates[:, :, None], float(h), float(T), K)[:, :, 0]               # (n_g, K)
    g2 = g ** 2
    eps = np.array([GAMMA * np.sqrt(np.einsum("gk,dk->gd", g2, _contracted_modes(step, W) ** 2 / 12.0).max()) for step in table])
    block = int(np.argmax(eps))
    return FieldContainerTerm(float(eps[block]), block)


def _merged_field_term(fids, pks, env):
    """The field container's bias ``eps^2 / 2`` (and ``eps``) of the union of shards ``pks`` (one window of each): the
    worst block's own term over the shards' blocks, read from the shards' own scale tables, or None where a shard
    has no field container."""
    if any("err_quantisation_field" not in f or "susc_path_scale" not in pk.arrays for f, pk in zip(fids, pks)):
        return None
    spec = pks[0].substrate
    pm = pks[0].meta["compression"]["channels"]["susc_field_basis"]
    B0, _ = field_rule_scale(spec, env)
    chi_i, chi_a = _field_scale(env, spec)
    table = np.concatenate([np.asarray(pk.arrays["susc_path_scale"], np.float64)[None] if np.asarray(pk.arrays["susc_path_scale"]).ndim == 2
                            else np.asarray(pk.arrays["susc_path_scale"], np.float64) for pk in pks])
    eps = field_quantisation({"susc_path_scale": table}, pm, env, T=float(pm["T"]), h=float(pks[0].dt), B0=B0, chi_iso=chi_i, chi_aniso=chi_a).eps
    return eps, 0.5 * eps ** 2


_ZERO_STEP = float(np.finfo(np.float32).tiny)


def _quantise_susc_path(coeffs, meta, container, *, device="numpy", dither=None):
    """The integer container of the path-field coefficients: a per-(channel, mode) scale (the quantisation step; a
    mode that is zero in every walker has the smallest float32 for a step, which decodes it to zero) -- for a
    container of ranges (:func:`path_codec`), each range of modes at its own depth, bit-packed along the modes
    below or between the native depths (:func:`compression.quantise_bands`' layout), under ``susc_path_dct_b<i>[u<bits>]``
    with the ranges in ``meta["container"]``; or, for the single-depth form, one native depth over every mode. In the single-depth form the
    reduction (the scale's max-abs over every walker) and the round/clip run on the JAX device when ``device``
    resolves to one (float32: the container is already lossy, so this loses nothing the quantisation does not),
    host numpy (float64, the reference) otherwise.

    ``dither`` ``(n_w, n_ch, K)`` (uniform on ``[-1/2, 1/2)``) stores the modes with SUBTRACTIVE dither at the same
    container: ``q = rint(c / step + u)``, the step :func:`host_dither.dither_step` (``max |c| / (lim - 1/2)``
    rounded up to float32), on the host in float64, so nothing clips."""
    bits = path_codec(container)
    if dither is not None:
        from .host_dither import dither_step, quantise
        if np.shape(dither) != np.shape(coeffs):
            raise ValueError(f"the field dither's shape {np.shape(dither)} is not the modes' {np.shape(coeffs)}")
        coeffs = np.asarray(coeffs, np.float64)
        K = coeffs.shape[2]
        single = isinstance(bits, (int, np.integer))
        ranges = [(0, K, int(bits))] if single else _r_compression._band_ranges(bits, K)
        amax = np.abs(coeffs).max(axis=0)                            # (n_ch, K)
        scale = np.ones(amax.shape, np.float64); arrays, cont = {}, []
        for i, (k0, k1, b) in enumerate(ranges):
            sc = dither_step(amax[:, k0:k1], b)
            scale[:, k0:k1] = sc
            q = quantise(coeffs[:, :, k0:k1], sc[None], np.asarray(dither)[:, :, k0:k1], b, "susc_path_dct")
            if single:
                arrays["susc_path_dct"] = q.astype(np.int8 if b == 8 else np.int16)
                meta["bits"] = int(b); meta["dtype"] = np.dtype(np.int8 if b == 8 else np.int16).name
                break
            t = _cx._store_range(np.swapaxes(q, 1, 2), b)
            arrays[_r_compression.range_name("susc_path_dct", i, b)] = np.ascontiguousarray(np.swapaxes(t, 1, 2))
            cont.append({"modes": [int(k0), int(k1)], "bits": int(b)})
        if not single:
            meta["bits"] = None; meta["dtype"] = "bands"; meta["container"] = cont
        arrays["susc_path_scale"] = np.asarray(scale, np.float32)
        return arrays, meta
    if not isinstance(bits, (int, np.integer)):
        K = coeffs.shape[2]
        ranges = _r_compression._band_ranges(bits, K)
        amax = np.abs(coeffs).max(axis=0)                            # (n_ch, K)
        scale = np.ones(amax.shape, np.float64); arrays, cont = {}, []
        for i, (k0, k1, b) in enumerate(ranges):
            lim = 2 ** (b - 1) - 1
            sc = _cx.field_step(amax[:, k0:k1], b)
            scale[:, k0:k1] = sc
            q = np.clip(np.rint(coeffs[:, :, k0:k1] / sc[None]), -lim, lim)           # (n_w, n_ch, m)
            t = _cx._store_range(np.swapaxes(q, 1, 2), b)                              # (n_w, m | bytes, n_ch)
            arrays[_r_compression.range_name("susc_path_dct", i, b)] = np.ascontiguousarray(np.swapaxes(t, 1, 2))
            cont.append({"modes": [int(k0), int(k1)], "bits": int(b)})
        meta["bits"] = None; meta["dtype"] = "bands"; meta["container"] = cont
        arrays["susc_path_scale"] = np.asarray(scale, np.float32)
        return arrays, meta
    itype = np.int8 if bits == 8 else np.int16
    lim = 2 ** (bits - 1) - 1
    if _cx.resolve_device(device) == "numpy":
        scale = _cx.field_step(np.abs(coeffs).max(axis=0), bits)     # (n_ch, K), per channel AND band
        q = np.clip(np.rint(coeffs / scale), -lim, lim).astype(itype)
    else:
        import jax.numpy as jnp
        c = jnp.asarray(coeffs, jnp.float32)
        scale = _cx.field_step(jnp.max(jnp.abs(c), axis=0), bits)
        q = np.asarray(jnp.clip(jnp.round(c / jnp.asarray(scale, jnp.float32)[None]), -lim, lim)).astype(itype)
    meta["bits"] = int(bits); meta["dtype"] = np.dtype(itype).name
    return {"susc_path_dct": q, "susc_path_scale": np.asarray(scale, np.float32)}, meta


# ------------------------------------------------------------------- a surface pool's path basis, dithered
#: The dither a surface pool's path basis is stored with (:func:`quantise_surface_path`).
SURFACE_DITHER = "subtractive_uniform_splitmix64"
_SM_GAMMA = np.uint64(0x9E3779B97F4A7C15)


def _splitmix64(x):
    """SplitMix64's finaliser of ``x`` (uint64 array), elementwise: a counter-based stream any reader recomputes."""
    with np.errstate(over="ignore"):
        z = x + _SM_GAMMA
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def surface_path_dither(seed, first_walker, n_w, n_ch, K):
    """The dither ``u`` ``(n_w, n_ch, K)`` float64, uniform on ``[-1/2, 1/2)``, of walkers ``first_walker ..
    first_walker + n_w - 1``: per stored value at the index ``i = ((walker * n_ch + channel) * K + mode)`` (the
    walker's index in its seed), ``u = (splitmix64(splitmix64(seed) ^ i) >> 11) 2^-53 - 1/2``. A function of the seed
    and the index alone, so any walker range (a shard, a slice) is re-derived without the others."""
    w = np.arange(int(first_walker), int(first_walker) + int(n_w), dtype=np.uint64)[:, None, None]
    c = np.arange(int(n_ch), dtype=np.uint64)[None, :, None]
    k = np.arange(int(K), dtype=np.uint64)[None, None, :]
    with np.errstate(over="ignore"):
        i = (w * np.uint64(n_ch) + c) * np.uint64(K) + k
    key = _splitmix64(np.asarray([int(seed) & 0xFFFFFFFFFFFFFFFF], np.uint64))[0]
    return (_splitmix64(i ^ key) >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 - 0.5


def quantise_surface_path(coeffs, names, *, T, bits, dither_seed, first_walker=0):
    """The integer container of a surface pool's path basis, DITHERED, in the field channel's layout: ``coeffs``
    ``(n_w, K, n_ch)`` the modes the walk accumulated (``CoefficientWalk.field_coeffs`` of one window), ``names`` the
    basis' channels. Returns ``(arrays, meta)`` with ``susc_path_dct`` ``(n_w, n_ch, K)`` int8 / int16 (``bits`` 8 /
    16) and ``susc_path_scale`` ``(n_ch, K)`` float32, the step per channel and mode, and the descriptor.

    Unlike :func:`_quantise_susc_path` (round to nearest), every value is quantised with SUBTRACTIVE dither: ``q =
    rint(c / step + u)``, decoded ``(q - u) step``, with ``u`` the counter-based stream of
    :func:`surface_path_dither` at ``dither_seed`` (recorded in ``meta["dither"]`` with the walker index of the first
    row). Its error is uniform on ``[-step/2, step/2]``, independent of the value (Schuchman's condition holds for a
    uniform dither of one step): mean 0 and variance ``step^2 / 12`` per value whatever the walkers' spread, so a
    pool whose walkers sit within a step of one another (a narrowed lamella) carries no coherent offset. A reader that
    does not subtract the dither still decodes with mean 0, at variance at most ``step^2 / 4``. The step is
    ``max |c| / (lim - 1/2)`` per channel and mode (``lim = 2^(bits - 1) - 1``), so ``|c / step + u| < lim`` and no
    value clips; a mode that is zero in every walker has the smallest float32 step."""
    bits = int(bits)
    if bits not in (8, 16):
        raise ValueError(f"the surface path basis is stored at a native depth, 8 or 16 bits; got {bits}")
    c = np.transpose(np.asarray(coeffs, np.float64), (0, 2, 1))                            # (n_w, n_ch, K)
    n_w, n_ch, K = c.shape
    if len(names) != n_ch:
        raise ValueError(f"{len(names)} channel names for {n_ch} channels")
    lim = 2 ** (bits - 1) - 1
    step = np.abs(c).max(axis=0) / (lim - 0.5)
    step[step == 0] = _ZERO_STEP
    step = step.astype(np.float32).astype(np.float64)                                     # the stored step is the one used
    u = surface_path_dither(dither_seed, first_walker, n_w, n_ch, K)
    q = np.rint(c / step[None] + u).astype(np.int8 if bits == 8 else np.int16)
    meta = dict(channel="susc_field_basis", basis="surface_pool", K=int(K), T=float(T), n_ch=int(n_ch),
                channels=list(names), bits=bits, dtype=np.dtype(q.dtype).name, sampling="accumulated_in_walk",
                dither=dict(kind=SURFACE_DITHER, seed=int(dither_seed), first_walker=int(first_walker),
                            index="((walker * n_ch + channel) * K + mode)",
                            stream="(splitmix64(splitmix64(seed) ^ index) >> 11) * 2^-53 - 1/2",
                            error="uniform on [-step/2, step/2] per value, independent of it: mean 0, variance "
                                  "step^2 / 12 (step = susc_path_scale[channel, mode]); decoded without the dither "
                                  "subtracted: mean 0, variance <= step^2 / 4"))
    return {"susc_path_dct": q, "susc_path_scale": np.asarray(step, np.float32)}, meta


def dequantise_surface_path(arrays, meta, *, subtract_dither=True):
    """The modes ``(n_w, n_ch, K)`` float64 of a surface pool's dithered path container (:func:`quantise_surface_path`):
    ``(q - u) step`` with the recorded dither re-derived (``q step`` with ``subtract_dither=False``)."""
    q = np.asarray(arrays["susc_path_dct"], np.float64)
    step = np.asarray(arrays["susc_path_scale"], np.float64)
    d = meta.get("dither") or {}
    if d.get("kind") != SURFACE_DITHER:
        raise ValueError(f"the container states no {SURFACE_DITHER} dither (dither {d!r})")
    if subtract_dither:
        q = q - surface_path_dither(d["seed"], d["first_walker"], *q.shape)
    return q * step[None]


def _depth(K, declared):
    """The refocusing depth a path channel of ``K`` bands serves: the declared train when there is one, never more than
    the ``K / 2`` pulses the band can gate; ``K / 2`` itself when none is declared."""
    return int(min(int(K) // 2, int(declared))) if declared else int(K) // 2


def susc_path_encode_series(series, names, *, K=32, container=None, dtype=np.float16, layout="wct", device="auto",
                            chunk=20_000, T=None, max_refocus_pulses=None):
    """The field channel's tensors and descriptor from a field series of block means (``container`` None: the float
    form at ``dtype``; else :func:`path_codec`'s), in the canonical channel order with
    ``names`` (the twelve of :data:`~dmipy_sim.fields.hollow_cylinder.CHANNEL_NAMES`, or the six isotropic ones):
    ``(n_w, n_ch, n_t)`` (``layout="wct"``, what a decoded path channel gives) or ``(n_w, n_t, n_ch)``
    (``layout="wtc"``, the interval means a walk sampled), encoded in walker chunks of ``chunk`` on ``device``
    without a copy of the whole series. ``T`` is the
    window the series spans (s): the modes are the DCT-II of the ``n_t`` means times ``sqrt(T / n_t)``, the
    block-mean quadrature of the window's orthonormal cosine modes (:func:`derive_field_band` reads the DCT itself).
    The pilot's route: a production pack stores the modes the walk accumulated (:func:`susc_path_encode_modes`)."""
    if layout not in ("wct", "wtc"):
        raise ValueError("layout is 'wct' (n_w, n_ch, n_t) or 'wtc' (n_w, n_t, n_ch)")
    series = np.asarray(series)
    n_w = series.shape[0]; n_ch = series.shape[1] if layout == "wct" else series.shape[2]
    n_t = series.shape[2] if layout == "wct" else series.shape[1]
    names = list(names)
    if len(names) != n_ch:
        raise ValueError(f"{len(names)} channel names for {n_ch} channels")
    _refuse_trace_component(names)
    K = int(min(K, n_t))
    take = lambda sl: (np.transpose(series[sl], (0, 2, 1)) if layout == "wct" else series[sl])   # (rows, n_t, n_ch)
    coeffs = np.empty((n_w, n_ch, K), np.float64)
    for i in range(0, n_w, chunk):
        ch = take(slice(i, i + chunk))                           # the series' own dtype, read in place -- no copy
        coeffs[i:i + chunk] = _cx.dct_bands_series(ch, K, device=device)   # one cached device jit for every chunk
    if T is not None:
        coeffs *= np.sqrt(float(T) / n_t)
    meta = dict(channel="susc_field_basis", K=K, n_ch=n_ch, channels=names,
                max_refocus_pulses=_depth(K, max_refocus_pulses), **({} if T is None else dict(T=float(T))))
    if container is None:
        meta["bits"] = None; meta["dtype"] = np.dtype(dtype).name
        return {"susc_path_dct": np.asarray(coeffs, dtype)}, meta
    return _quantise_susc_path(coeffs, meta, container, device=device)


def held_voxels(cert):
    """The rows of a voxel certificate ``(n_v, n_pools, 3)`` (walkers, floor, err per pool) a shard certifies: walkers
    in the voxel and a floor measured for at least one pool. A row with walkers but no floor is a stray, a walker
    seeded on a block's face and binned into the neighbour's voxel."""
    c = np.asarray(cert, np.float64)
    return (c[:, :, 0].sum(1) > 0) & np.isfinite(c[:, :, 1]).any(1)


def grid_periodic_of(grid_meta):
    """Per axis whether a field grid is one period of its field, from a pack's ``susceptibility_grid`` meta
    (``periodic``) or a master (``susc_grid_periodic``): the ``periodic=`` that
    :func:`~dmipy_sim.fields.susceptibility_field.sample_grid` reads it with. A grid that declares none is clamped."""
    per = grid_meta.get("periodic", grid_meta.get("susc_grid_periodic"))
    return (False, False, False) if per is None else tuple(bool(p) for p in per)


# --------------------------------------------------------------- susceptibility replay (consume)
# --------------------------------------------------------------- pack generation
#: per-channel numbers a codec MEASURES on the walk it encoded (not parameters): two shards of one fill differ in them
_MEASURED_CHANNEL_KEYS = ("trace_residual", "band")
#: the field channel's read, which each pool of a bundle makes at its own interval: a record of the walk, not a codec
#: parameter (:func:`charge_field_read` states the bundle's)
_FIELD_READ_CHANNEL_KEYS = ("read", "read_interval")
#: the field channel's host coding that each shard measures or numbers on its own walkers (the dither's runs, the link
#: check's deviations); the shards agree in the rest (:func:`_host_coding`), and a merge states the union
_HOST_MEASURED_KEYS = ("dither", "linked_check", "linked_refused")


def _host_coding(meta):
    """What the shards (or windows) of one pack must agree on in their host coding: whether the positions and the
    field are dithered, which field channels are stored and which are linked or refused (the pairs, not the measured
    deviations)."""
    comp = meta.get("compression") or {}
    pm = (comp.get("channels") or {}).get("susc_field_basis") or {}
    return dict(positions_dithered=comp.get("dither") is not None, field_dithered=pm.get("dither") is not None,
                channels=pm.get("channels"), linked=pm.get("linked"),
                linked_refused=None if pm.get("linked_refused") is None else [(r["channel"], r["source"]) for r in pm["linked_refused"]])


def _same_host_coding(metas, *, where):
    """Refuse, by name, pieces of one pack that differ in their host coding (:func:`_host_coding`): a pair linked in one
    shard and stored in another (the float check refused it there), or a dithered piece beside a plain one."""
    a = _host_coding(metas[0])
    for m in metas[1:]:
        b = _host_coding(m)
        if a != b:
            diff = sorted(k for k in a if a[k] != b[k])
            raise ValueError(f"{where} differ in their host coding ({', '.join(diff)}: {[a[k] for k in diff]} vs {[b[k] for k in diff]}): "
                             "a pack's pieces link the same field channels (susc_field_basis.linked) and dither the same "
                             "channels. Rebuild the pieces with one layout, or without linking (link_field=False)")


def _codec_signature(comp):
    """The codec parameters of a pack's ``compression`` meta, without what is measured per pack (the precision tiers,
    a channel's trace residual, the host dither's runs, the link check's deviations): what two shards of one fill must
    agree on."""
    sig = {k: v for k, v in comp.items() if k != "precision_tiers"}
    if isinstance(sig.get("dither"), dict):
        sig["dither"] = {k: v for k, v in sig["dither"].items() if k != "runs"}
    if "channels" in sig:
        sig["channels"] = {c: ({k: v for k, v in m.items() if k not in _MEASURED_CHANNEL_KEYS + _FIELD_READ_CHANNEL_KEYS + _HOST_MEASURED_KEYS} if isinstance(m, dict) else m)
                           for c, m in sig["channels"].items()}
        pm = sig["channels"].get("susc_field_basis")
        if isinstance(pm, dict) and isinstance(comp["channels"]["susc_field_basis"].get("dither"), dict):
            pm["dither"] = {k: v for k, v in comp["channels"]["susc_field_basis"]["dither"].items() if k != "runs"}
        from .weighted_field import CHANNEL
        if CHANNEL in sig["channels"]:
            windows = sig["channels"][CHANNEL]["windows"]
            sig["channels"][CHANNEL] = dict(windows=[
                ({**win, "groups": [{k: v for k, v in group.items() if k not in ("map_check", "escapes")}
                                    for group in win["groups"]]} if "groups" in win else
                 {k: v for k, v in win.items() if k not in ("weights", "map_check", "escapes")})
                for win in windows])
    return sig


#: how near a voxel's face, in float32 spacings of the coordinate, a stored start may belong to the voxel on either side
FACE_SPACINGS = 4


def on_voxel_face(positions, grid):
    """Which ``positions`` ``(N, 3)`` lie on a face between two voxels of ``grid``, to :data:`FACE_SPACINGS` float32 spacings:
    a start drawn in one voxel and stored in float32 can be binned into its neighbour."""
    P = np.asarray(positions, np.float64).reshape(-1, 3)
    lo, step = np.asarray(grid.corner_m, np.float64), np.asarray(grid.step_m, np.float64)
    face = lo + np.rint((P - lo) / step) * step
    reach = FACE_SPACINGS * np.spacing(np.maximum(np.abs(P), np.abs(face)).astype(np.float32)).astype(np.float64)
    return np.any((np.abs(P - face) <= reach) & (np.asarray(grid.shape) > 1), axis=1)


#: the chance, over a whole merge, that sound shards are refused for disagreeing censuses (:func:`refuse_disagreeing_censuses`)
CENSUS_FALSE_REFUSAL = 1e-3


def census_limit(n_comparisons, false_refusal=CENSUS_FALSE_REFUSAL):
    """The difference, in standard errors, that two censuses of one (voxel, pool) may show: the two-sided normal quantile at
    ``false_refusal / (2 n_comparisons)`` (Bonferroni over every comparison the merge makes), so that a merge of sound
    shards is refused by chance with probability at most ``false_refusal`` however many voxels, pools and shards it holds.
    It follows from the comparison count alone, never from the data."""
    from scipy.special import ndtri
    return float(-ndtri(0.5 * float(false_refusal) / max(int(n_comparisons), 1)))


def refuse_disagreeing_censuses(cell, shard, fraction, count, where=None):
    """Refuse shards whose censuses of one (voxel, pool) do not agree (``merge_censuses_disagree``).

    The census of one shard in a (voxel, pool) cell is its fraction ``f`` (the sum of its walkers' weights) from ``count``
    walkers; shards that each sampled the whole voxel give independent estimates of one number, so they agree within their
    counting error. A shard that holds only a PART ``x`` of the voxel's pool weighs its walkers alike, its fraction is
    ``x f``, and the mean of the censuses is wrong without a word.

    **The counting error.** A walk reads a fraction as the share of ``N`` points drawn in the voxel that fall in the pool,
    and keeps at most those points as walkers, so ``N >= count / f``; the packs state ``f`` and ``count``, not ``N``, and
    ``count / f`` is what is used (exact where every point drawn is kept, else the error is taken larger than it is).
    Under one common fraction a shard's walkers are then, of all the walkers of its cell, a binomial draw with the share
    ``N_i / sum(N)``: its exact tail is the chance of the difference, also where a small shard meets a large one (an error
    read from a shard's own low count would be too small there). Each shard is compared with the others of its cell
    together (two shards: one comparison); the least chance, as standard errors of a normal, is held to
    :func:`census_limit` for the number of comparisons of the whole call.

    **What it catches.** Shards of ``n`` walkers each where one holds a part ``x``: about ``(1 - x) sqrt(n / (2 x))``
    standard errors, so half the pool is seen from about a hundred walkers on a few thousand voxels, nine tenths only from
    some thousands (``n`` of 5,000 at 4,000 comparisons), and a part held by too few walkers to be seen is not. ``cell``,
    ``shard``, ``fraction`` and ``count`` are per (shard, cell); ``where(cell)`` names a cell in the message."""
    from scipy.special import betainc, ndtri
    cell = np.asarray(cell); shard = np.asarray(shard)
    f = np.asarray(fraction, np.float64); n = np.asarray(count, np.float64)
    if cell.size == 0:
        return
    ids, inv = np.unique(cell, return_inverse=True); inv = inv.reshape(-1)
    k = np.bincount(inv, minlength=len(ids))
    total = lambda x: np.bincount(inv, weights=x, minlength=len(ids))[inv]
    mean = total(f) / k[inv]
    live = (k[inv] >= 2) & (mean > 0)
    if not live.any():
        return
    drawn = np.divide(n, np.where(f > 0, f, mean), out=np.zeros_like(f), where=live)   # the points a shard drew, at least
    hits, all_hits, all_drawn = np.where(f > 0, n, 0.0), total(np.where(f > 0, n, 0.0)), total(drawn)
    share = np.divide(drawn, all_drawn, out=np.zeros_like(f), where=live)
    rest = all_hits - hits                                                    # the binomial's two tails, as incomplete betas
    at_most = np.where(rest > 0, betainc(np.maximum(rest, 1.0), hits + 1, 1 - share), 1.0)
    at_least = np.where(hits > 0, betainc(np.maximum(hits, 1.0), rest + 1, share), 1.0)
    chance = np.where(live, 2 * np.minimum(at_most, at_least), 1.0)
    z = -ndtri(0.5 * np.minimum(chance, 1.0))
    others = np.maximum(all_drawn - drawn, np.finfo(float).tiny)
    m_rest = np.where(live, rest / others, 0.0)
    pooled = np.divide(all_hits, all_drawn, out=np.zeros_like(f), where=live)
    apart = np.divide(np.abs(f - m_rest), np.sqrt(pooled / np.where(live, drawn, 1.0) + pooled / others), out=np.zeros_like(f), where=live)
    comparisons = int(np.where(k == 2, 1, k)[k >= 2].sum())
    limit = census_limit(comparisons)
    worst = int(np.lexsort((apart, z))[-1])                                   # equal chances (both 0): the one furthest off
    if z[worst] <= limit:
        return
    c = inv[worst]; held = (inv == c) & (np.arange(len(f)) != worst)
    f_rest = float(m_rest[worst]); n_rest = int(n[held].sum())
    name = where(ids[c]) if where is not None else f"{ids[c]}"
    raise ValueError(
        f"merge_censuses_disagree: {name}: shard {int(shard[worst])} holds a fraction {f[worst]:.6g} from {int(n[worst])} walkers, "
        f"the other shard(s) {sorted(int(s) for s in shard[held])} {f_rest:.6g} from {n_rest} walkers: they differ by "
        f"{float(apart[worst]):.2f} standard errors of the counting error (a chance of {float(chance[worst]):.1g}), beyond the {limit:.2f} for the {comparisons} comparisons of "
        f"this merge (a chance of {CENSUS_FALSE_REFUSAL:g} in all). Censuses of one pool of one voxel are independent estimates of "
        "one number; a shard that holds only a part of the voxel's pool disagrees with the rest. The pieces of ONE plan are "
        "merged with weights='planned'")


def union_weights(w, shard, voxel, pool, on_face=None):
    """The walker weights of merged shards, renormalised to the union. A walk weights every walker of a (voxel,
    pool) alike, by its census of the voxel's fraction of that pool over its own count there, so one shard's
    walkers of a (voxel, pool) sum to its fraction. The union's walkers of that (voxel, pool) are weighted alike
    too, whichever shard they came from, by the mean of the shards' fractions (each census an independent
    estimate) over the union's count -- a 16 % first pass merged with its 84 % top-up as-is would weigh both
    passes equally, and the union's floor would be 36 % worse than its count deserves. ``shard``, ``voxel`` and
    ``pool`` are per walker; a walker outside the grid (``voxel`` -1) keeps its weight. A shard whose walkers of a
    (voxel, pool) do not weigh alike was weighted for another reason than its census, which this mean would erase: it is
    refused by name (``merge_weights_not_a_census``). Shards whose censuses of a (voxel, pool) differ by more than their counting error allows
    (one holds only a part of the voxel) are refused by name too (``merge_censuses_disagree``,
    :func:`refuse_disagreeing_censuses`), a voxel only one shard samples compared with nothing.

    A walker ``on_face`` (:func:`on_voxel_face`) may have been drawn in the neighbouring voxel, so it is no evidence that
    its shard sampled this one. It is counted where it weighs what the shard's other walkers of that (voxel, pool) weigh.
    Otherwise it is left out of the fractions and the counts, and scaled as those others are; where there are none it keeps
    its weight."""
    w = np.asarray(w, np.float64).copy(); shard = np.asarray(shard); voxel = np.asarray(voxel); pool = np.asarray(pool)
    held = voxel >= 0
    _, cell = np.unique(np.stack([voxel[held], pool[held]], 1), axis=0, return_inverse=True); cell = cell.reshape(-1)
    _, own = np.unique(np.stack([shard[held], cell], 1), axis=0, return_inverse=True); own = own.reshape(-1)

    def census(counted):                                                    # each shard's fraction of its (voxel, pool), and its count
        fraction, n = np.bincount(own, weights=w[held] * counted), np.bincount(own, weights=counted)
        return fraction, n, np.divide(fraction, n, out=np.zeros_like(n), where=n > 0)

    face = np.zeros(int(held.sum()), bool) if on_face is None else np.asarray(on_face, bool)[held]
    weight_own = census(~face)[2]
    alike = np.abs(w[held] - weight_own[own]) <= 1e-6 * weight_own[own]
    if np.any(~face & ~alike):
        raise ValueError("merge_weights_not_a_census: a shard's walkers of one (voxel, pool) do not weigh alike, so their weights are "
                         "no census of it. Shards that are the pieces of one plan are merged with weights='planned'")
    counted = alike & (weight_own[own] > 0) | ~face
    fraction_own, n_own, weight_own = census(counted)
    sampled = n_own > 0
    n_union = np.bincount(cell, weights=counted)
    cell_of_own = np.zeros(len(n_own), np.int64); cell_of_own[own] = cell
    shard_of_own = np.zeros(len(n_own), np.int64); shard_of_own[own] = shard[held]
    voxel_pool = np.unique(np.stack([voxel[held], pool[held]], 1), axis=0)
    refuse_disagreeing_censuses(cell_of_own[sampled], shard_of_own[sampled], fraction_own[sampled], n_own[sampled],
                                where=lambda c: f"voxel {int(voxel_pool[c, 0])}, pool {int(voxel_pool[c, 1])}")
    shards_in_cell = np.bincount(cell_of_own, weights=sampled, minlength=len(n_union))
    fraction = np.divide(np.bincount(cell_of_own, weights=fraction_own, minlength=len(n_union)), shards_in_cell,
                         out=np.zeros(len(n_union)), where=shards_in_cell > 0)
    joined = np.divide(fraction, n_union, out=np.zeros(len(n_union)), where=n_union > 0)
    factor = np.divide(joined[cell_of_own], weight_own, out=np.ones(len(n_own)), where=sampled & (weight_own > 0))
    w[held] = np.where(counted, joined[cell], w[held] * factor[own])
    return w


def _planned_weights(w, shard, voxel, pool, on_face=None):
    """The walker weights of the pieces of one plan, kept as they are (the signature of :func:`union_weights`)."""
    return w


def _merge_host_field(pm, pms, n):
    """The merged field descriptor ``pm`` (changed in place) of shards with descriptors ``pms`` and walker counts ``n``:
    the dither's runs every shard's (:func:`host_dither.join_records`), the link check's deviation the largest
    shard's, each refused pair at its largest deviation."""
    from .host_dither import combine_link_checks, join_records
    if any(p.get("dither") is not None for p in pms):
        pm["dither"] = join_records([p.get("dither") for p in pms], n)
    if pm.get("linked_check") is not None:
        checks = [p["linked_check"] for p in pms]
        pm["linked_check"] = combine_link_checks(checks)
        if "pairs" in pm["linked_check"]:
            pm["linked_check"]["shards"] = [shard for c in checks for shard in c.get("shards", [c])]
    if pm.get("linked_refused") is not None:
        out = []
        for i, r in enumerate(pm["linked_refused"]):
            devs = [p["linked_refused"][i].get("max_abs_dev_over_step") for p in pms]
            out.append(dict(r, max_abs_dev_over_step=None if any(d is None for d in devs) else float(max(devs))))
        pm["linked_refused"] = out


def _walk_identity(wp):
    """The walk parameters that shards of one walk share: everything but the walker count, the seeds and first
    walkers, and the field read interval (each pool reads the field at its own, :func:`charge_field_read`), the
    window table's walks compared without theirs."""
    out = {k: v for k, v in wp.items() if k not in ("n_walkers", "seed", "first_walker", "qv", "field_read_interval")}      # qv: each shard's own measure
    if isinstance(out.get("block"), dict):                  # the block's definition, not what each shard measured on it
        out["block"] = {k: out["block"].get(k) for k in ("h", "m", "n_blocks", "rule")}
    seg = out.get("windows")
    if isinstance(seg, dict):
        out["windows"] = dict(seg, walks=[{k: v for k, v in w.items() if k != "seed"} for w in seg.get("walks", [])])
    return out


def _envelope_identity(env):
    """A pack's ``replay_envelope`` without its field read (a pool's own, :func:`charge_field_read`): what shards of
    one walk share."""
    return {k: v for k, v in env.items() if k != "field_read"} if isinstance(env, dict) else env


def _finite_or_none(x):
    """``x`` as a float, or ``None`` where it is not finite (a read series that does not vary bounds no ``B0 chi``)."""
    return float(x) if np.isfinite(float(x)) else None


def _merged_qv(qvs, n):
    """``{"qv": ...}``: the walkers' mean quadratic variation of shards of one walk (RPK.md 9.5.5), each entry the
    walker-weighted mean of the shards' (``n`` their walker counts); ``{}`` when a shard carries none."""
    if not qvs or any(not isinstance(q, dict) for q in qvs):
        return {}
    w = np.asarray(n, np.float64) / float(np.sum(n))
    out = {}
    for k in qvs[0]:
        vals = [q.get(k) for q in qvs]
        if any(v is None for v in vals):
            continue
        a = (w.reshape((-1,) + (1,) * np.asarray(vals[0]).ndim) * np.asarray(vals, np.float64)).sum(0)
        out[k] = [float(x) for x in a] if np.ndim(a) else float(a)
    return dict(qv=out)


def field_read_record(meta):
    """What a pack states about its field read, or ``None`` without a field channel: the interval
    (``walk_params.field_read_interval``), the term (``fidelity.terms.field_read``), the read series' quadratic
    variation (``walk_params.qv.field_increments``, the walkers' mean) and the walker count it is the mean over, the
    envelope's entry and the path channel's own record of the read."""
    wp = meta.get("walk_params") or {}
    interval = wp.get("field_read_interval")
    if interval is None:
        return None
    ch = ((meta.get("compression") or {}).get("channels") or {}).get("susc_field_basis") or {}
    return dict(interval=float(interval), term=((meta.get("fidelity") or {}).get("terms") or {}).get("field_read"),
                qv_increments=(wp.get("qv") or {}).get("field_increments"), n_walkers=int(wp["n_walkers"]),
                envelope=(meta.get("replay_envelope") or {}).get("field_read"), read=ch.get("read"),
                channel_interval=ch.get("read_interval"))


def charge_field_read(meta, records):
    """``meta`` (the metadata of a pack made of several shards, or of a layout of several blocks) states the field read
    of ``records`` (:func:`field_read_record` per shard) as the producer states a bundle's
    (:func:`~dmipy_sim.spec.walk._join_pool_walks`): every shard reads the field at its own interval (a pool's read
    snaps to a whole number of its own rounds per block), and the pack records the COARSEST -- in
    ``walk_params.field_read_interval``, the envelope's ``field_read`` and the path channel's ``read`` -- with the
    term charged at it on the merged read series: ``walk_params.qv.field_increments`` the walker-weighted mean of the
    shards', ``fidelity.terms.field_read`` half of ``v_read`` at the coarsest interval
    (:func:`~dmipy_sim.engine.accumulate.field_read_term` at the envelope's ``B0`` and ``chi``, the largest trapezoid
    constant per channel any shard charged), the envelope's ``read_limit_B0_chi_T`` at it, and ``err_max`` covers the terms.
    The shards' own intervals are the ``provenance`` record's. ``meta`` is changed in place; its nested dicts are
    replaced, never edited."""
    if all(r is None for r in records):
        return meta
    if any(r is None for r in records):
        raise ValueError("some of the shards read the field and others do not; the shards of one walk carry one set of channels")
    if any(r["qv_increments"] is None for r in records):
        raise ValueError("a shard carries no walk_params.qv.field_increments (RPK.md 9.5.5), which the merged field read's "
                         "term is charged on; re-walk it with a conformant producer")
    coarse = records[int(np.argmax([r["interval"] for r in records]))]
    n = np.asarray([max(r["n_walkers"], 1) for r in records], np.float64)
    qv = (n[:, None] * np.asarray([r["qv_increments"] for r in records], np.float64)).sum(0) / n.sum()
    consts = [((r.get("read") or {}).get("constants")) for r in records]
    consts = None if all(c is None for c in consts) else np.max([c for c in consts if c is not None], axis=0)
    env = coarse["envelope"] or {}
    at = env.get("term_at") or {}
    term = field_read_term(coarse["interval"], qv, at.get("B0"), at.get("chi"), consts)
    wp = dict(meta["walk_params"], field_read_interval=coarse["interval"])
    wp["qv"] = dict(wp.get("qv") or {}, field_increments=[float(x) for x in qv])
    meta["walk_params"] = wp
    if coarse["envelope"] is not None:
        if at.get("floor") is None:
            raise ValueError("the coarsest shard's replay_envelope.field_read.term_at states no floor, the term its field "
                             "read is held to and its read limit is charged at; re-walk it with a conformant producer")
        meta["replay_envelope"] = dict(meta["replay_envelope"], field_read=dict(
            coarse["envelope"], read_limit_B0_chi_T=_finite_or_none(field_read_limit_B0_chi(coarse["interval"], qv, float(at["floor"]), consts))))
    comp = dict(meta["compression"]); chans = dict(comp["channels"]); pm = dict(chans["susc_field_basis"])
    for key, val in (("read", coarse["read"]), ("read_interval", coarse["channel_interval"])):
        if val is not None:
            pm[key] = val
    chans["susc_field_basis"] = pm; comp["channels"] = chans; meta["compression"] = comp
    fid = dict(meta["fidelity"]); fid["terms"] = dict(fid["terms"], field_read=float(term))
    meta["fidelity"] = _cover_terms(fid)
    return meta


def _spec_identity(spec):
    """What makes two embedded specs the same substrate: the spec without its ``provenance`` (who wrote it, when,
    with which software, from which local path) and without its ``limits`` block (the supported limits are not part
    of the walk's identity -- two specs that differ only in a limit are the same tissue, walked by the same walkers
    at the same seeds; what a limit changes, the envelope a pack states, is compared separately), plus the sha256
    of every file it cites (the tracks ARE the substrate). Two shards of one fill embed one spec written by two
    workers."""
    if not isinstance(spec, dict):
        return spec
    out = {k: v for k, v in spec.items() if k not in ("provenance", "limits")}
    files = (spec.get("provenance") or {}).get("files") or []
    out["cited_sha256"] = sorted(str(f.get("sha256")) for f in files if isinstance(f, dict))
    return out


def _agree(a, b, rtol=1e-9, atol=1e-12):
    """Whether two JSON-like values agree: floats to rounding, the rest exactly, recursively."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return bool(np.isclose(a, b, rtol=rtol, atol=atol))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_agree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_agree(x, y) for x, y in zip(a, b))
    return a == b


def walk_backend(meta):
    """The measured walk's backend from its own record, or None when unstated."""
    walk = (meta.get("provenance") or {}).get("walk") or {}
    stepping = walk.get("stepping") or {}
    terms = (meta.get("fidelity") or {}).get("terms") or {}
    return walk.get("backend") or stepping.get("backend") or (terms.get("field_roundoff") or {}).get("backend")


def refuse_mixed_walk_backend(first_backend, backend, *, first, shard):
    """Refuse two shards with different walk backends, naming the records compared."""
    if first_backend != backend:
        raise ValueError(f"merge_mixed_walk_backend: shard {first!r} walked on {first_backend!r}, "
                         f"shard {shard!r} walked on {backend!r} (None means unstated)")


def merge_packs(packs, *, id, out_path=None, overlap="refuse", envelope=None, device="auto", weights="independent"):
    """One pack from the shards of one walk: the packs of voxel blocks of the same substrate, walked with the
    same backend, parameters and codec (a distributed fill: each device seeds and walks its block and packs it with
    ``voxel_grid=``). Every walker-indexed array is concatenated shard after shard. The per-voxel certificate:
    with ``overlap="refuse"`` the shards hold disjoint voxels and the certificate is the union of their rows
    (two shards holding the same voxel are refused); with ``overlap="recertify"`` shards may share voxels -- the
    rounds a small machine walks one block in, or a top-up pass of the same block -- the walker weights are
    renormalised to the union (``weights="independent"``: each shard sampled the whole and its walkers of a (voxel, pool)
    sum to that pool's fraction, :func:`union_weights`) or kept as they are (``weights="planned"``: the shards are the
    pieces of one plan, and each walker already has its weight in the whole), and the per-voxel floor
    of the union is read afresh from the merged coefficients (:func:`voxel_floor_coded`, over ``envelope``'s
    battery, default the envelope every pack is built against), the codec-error column ``nan`` as in an
    inherited certificate. The fidelity summary: the error is the largest over the shards (a bias bound); the floor is
    the union's own, read exactly (``fidelity.floor_combined = "exact_union"``) in every mode -- voxel blocks, walker
    ranges of one seed, passes of a block, independent seeds -- with the merged pack's final weights (the union's, after
    :func:`union_weights` in a recertifying merge): :func:`compression.floor_sums` of each shard's walkers
    (:func:`_union_floor`, a walker range at a time), added and read by :func:`compression.floor_from_sums`, the same
    estimator :func:`build_replay_pack` states. ``floor_max``, ``per_family`` (floor exact, error the largest shard's),
    ``noise_floor`` and ``floor_quantisation`` (the codec's ``eps`` at the union's ``n_eff``) mean what they mean in a built
    pack; the contact tier's walk-free ``floor_surface`` is read from the union's stored reading (:func:`_union_surface_floor`);
    the floors a build reads off a raw subset (a measured ``floor_surface``, ``floor_susc_path``, ``floor_susc_bloch``) are
    not functions of the shards' coefficients and keep the largest shard's. ``floor_max`` is the maximum of these with the
    union's coefficient floor. The contact container's quantisation is the union's OWN: each shard's per-(voxel, pool)
    block sums (``surface_quantisation_sums``) scaled by the merge's factor for the block's walkers and added
    (:func:`certify_contact_assembly`, exact since a merge weights a block's walkers alike; a block weighted unalike is
    refused, ``contact_sums_inexact``), ``err_surface_quantisation`` / ``err_surface`` restated on it and held to
    ``budget x min(F_measured, F_planned)`` (``contact_budget``); ``err_max`` stays the largest shard's, which already
    holds each shard's own quantisation term and so bounds the union's (conservative: the shards' noise in that term is
    not averaged down). The floor is read on the battery the shards state (``fidelity.battery``); a shard that states none is
    refused by name, unless the caller states the settings (``envelope``). The stated floors are rounded as a built pack's are (:func:`_round_certificate`). The
    ``within_2x_floor`` and the target statements are restated from the merged values; the precision tiers are recomputed and
    declared unshuffled (the walkers are ordered by shard). Provenance lists the shards and the field read interval
    of each. The shards of a pool bundle read the field at the intervals of their own rounds, so the interval is not
    an identity key: the merged pack states the coarsest and the term charged at it (:func:`charge_field_read`).
    Domain-wide shards with matching starting pool sets are measured on one cell, including across windows.
    Shards with differing cell-wide pool sets or with no comparable starting pool census declare only
    the pooled ``scope="whole_cell"`` row. Shards that carry no per-voxel certificate (a walker's shards) keep their walkers' ``voxel_ijk`` ``(n, 3)``, by
    which a recertifying merge renormalises their weights to the union. ``packs`` are :class:`ReplayPack` objects
    or paths. The merged walk is never decoded whole: the floors are read a walker range at a time from the shards'
    own tensors. With ``out_path`` the merged tensors are streamed from the shards' to the file
    (:func:`write_rpk`) and the producer returns the mapped tensors with the merged header. Without
    ``out_path``, the tensors are concatenated in memory."""
    with Run("merge_packs", params=dict(id=id, n_packs=len(packs), overlap=overlap, weights=weights, out_path=out_path)) as run:
        from dmipy_replay.phantom.grid import Grid
        from dmipy_replay.replay.container import read_safetensors
        from .weighted_field import (CHANNEL, check_identity, descriptor, identity, is_weighted_tensor,
                                     join_counter_runs, merge_weighted_tensors, weighted_tensors)
        if overlap not in ("refuse", "recertify"):
            raise ValueError("overlap is 'refuse' (disjoint voxel blocks) or 'recertify' (shards may share voxels; the floors are re-read)")
        if weights not in ("independent", "planned"):
            raise ValueError("weights is 'independent' (each shard sampled the whole) or 'planned' (the shards are the pieces of one plan)")
        join_weights = union_weights if weights == "independent" else _planned_weights
        pks = [pk if isinstance(pk, ReplayPack) else read_rpk(pk) for pk in packs]
        first_backend = walk_backend(pks[0].meta) if pks else None
        for i, pk in enumerate(pks[1:], 1):
            refuse_mixed_walk_backend(first_backend, walk_backend(pk.meta),
                                      first=f"0 ({pks[0].meta.get('id')})", shard=f"{i} ({pk.meta.get('id')})")
        for i, pk in enumerate(pks):
            pk.susceptibility_field                                      # every shard holds the equivalence
            validate_field_roundoff(pk.meta, merge_shard=f"{i} ({pk.meta.get('id')!r})")
        if not pks:
            raise ValueError("merge_packs takes at least one shard")
        weighted = identity(pks[0].meta)
        for i, pk in enumerate(pks[1:], 1):
            check_identity(weighted, identity(pk.meta), where=f"shard {i}")
        def same(key, get):
            """The shards' value of ``key``, which must agree; floats agree to rounding (two shards of one spec
            computed the substrate frame on different machines and differ by an ulp), everything else exactly."""
            vals = [get(pk) for pk in pks]
            for v in vals[1:]:
                if not _agree(v, vals[0]):
                    raise ValueError(f"the shards differ in {key}: {vals[0]!r} vs {v!r}")
            return vals[0]
        _same_host_coding([pk.meta for pk in pks], where="the shards")
        comp = same("compression", lambda pk: _codec_signature(pk.meta["compression"]))
        wp = same("walk_params", lambda pk: _walk_identity(pk.meta["walk_params"]))
        same("substrate", lambda pk: _spec_identity(pk.meta.get("substrate")))
        same("replay_envelope", lambda pk: _envelope_identity(pk.meta.get("replay_envelope")))
        domain = pks[0].meta["substrate"]["domain"]
        summaries = [spatial_voxel_summary(pk.meta) for pk in pks]
        cell_wide = all(pv is None or is_cell_grid(pv["grid"], domain) for pv in summaries)
        pv0 = None if cell_wide else same("per-voxel grid", lambda pk: (spatial_voxel_summary(pk.meta) or {}).get("grid"))

        def walker_keys(pk):
            """Stored arrays other than the shared voxel rows and certificate table."""
            keys = {k for k in pk.arrays if not is_weighted_tensor(k)}
            if "voxel_certificate" in keys or spatial_voxel_summary(pk.meta) is not None:
                keys.difference_update(("voxel_ijk", "voxel_certificate"))
            return sorted(keys)

        names = same("array names", walker_keys)
        n = [int(pk.meta["walk_params"]["n_walkers"]) for pk in pks]
        reads = [field_read_record(pk.meta) for pk in pks]
        arrays = {}
        weighted_parts = [weighted_tensors(pk.arrays, pk.meta, m) for pk, m in zip(pks, n)]
        weighted_channel = deepcopy(descriptor(pks[0].meta))
        if weighted_channel is not None:
            arrays.update(merge_weighted_tensors(weighted_parts, weighted_channel, n))
        scale_keys = [k for k in pks[0].arrays if k.endswith("_band_scale") or k.split("/")[-1] == "susc_path_scale"]   # every window's
        # a scale table with a block axis: the band scales carry one from the start ((n_blocks, ...)); the path channel's
        # (n_ch, K) gains one here
        table = lambda pk, k: (np.asarray(pk.arrays[k])[None] if (k.split("/")[-1] == "susc_path_scale" and np.asarray(pk.arrays[k]).ndim == 2) else np.asarray(pk.arrays[k]))
        if scale_keys:                                                   # per-pack scale tables: stack the shards' and give
            blocks, off = [], 0                                          # every walker its block
            for pk, m in zip(pks, n):
                nb = int(table(pk, scale_keys[0]).shape[0])
                blk = np.asarray(pk.arrays["band_block"], np.int64) if "band_block" in pk.arrays else np.zeros(m, np.int64)
                blocks.append(blk + off); off += nb
            arrays["band_block"] = np.concatenate(blocks).astype(np.uint16 if off < 65536 else np.int32)
            for k in scale_keys:
                arrays[k] = np.concatenate([table(pk, k) for pk in pks])
        for k in names:
            if k == "band_block" or k in scale_keys:
                continue
            if k.startswith("susc_grid_"):                                    # the substrate's field grid: one table, every shard's
                for pk in pks[1:]:
                    if not np.array_equal(np.asarray(pk.arrays[k]), np.asarray(pks[0].arrays[k])):
                        raise ValueError(f"the shards differ in the field grid {k!r}")
                arrays[k] = np.asarray(pks[0].arrays[k])
                continue
            parts = [pk.arrays[k] for pk in pks]                              # the shards' pieces, concatenated as written
            base = k.split("/")[-1]
            if base.endswith(("_events_t", "_events_label")):                 # an events stream (RPK.md 9.5.7): the shards'
                arrays[k] = parts                                             # records follow each other in walker order
                continue
            if base.endswith("_events_offsets"):                              # the offsets re-based onto the merged stream
                offs, base_off = [parts[0]], int(parts[0][-1])
                for a in parts[1:]:
                    offs.append(np.asarray(a, np.int64)[1:] + base_off); base_off += int(a[-1])
                arrays[k] = np.concatenate(offs).astype(np.int64)
                continue
            if not all(np.ndim(a) >= 1 and np.shape(a)[0] == m and np.shape(a)[1:] == np.shape(parts[0])[1:] for a, m in zip(parts, n)):
                raise ValueError(f"array {k!r} is not walker-leading in every shard; it cannot be concatenated")
            arrays[k] = parts
        fid = dict(pks[0].meta.get("fidelity") or {})
        if pv0 is None:
            fid.pop("per_voxel", None)                                  # the whole-cell declaration uses the union's figures
        if not (pv0 is not None and overlap == "refuse"):                  # disjoint voxel blocks may share a seed's walker indices
            _refuse_shared_walkers(pks)
        fids = [pk.meta.get("fidelity") or {} for pk in pks]
        fid["floor_combined"] = FLOOR_COMBINED_EXACT
        if pv0 is not None:
            ijk = np.concatenate([np.asarray(pk.arrays["voxel_ijk"], np.int64) for pk in pks])
            # the certificate's pool axis is the union of the shards' pools (a round of a pass may hold none of a
            # sparse pool): a pool a shard lacks has no walkers there, its floor and error unread
            pools_of = [[int(p_) for p_ in pk.meta["fidelity"]["per_voxel"]["pools"]] for pk in pks]
            pools = sorted(set().union(*pools_of))

            def aligned(pk, own):
                c_ = np.asarray(pk.arrays["voxel_certificate"], np.float64)
                out = np.full((c_.shape[0], len(pools), 3), np.nan); out[:, :, 0] = 0.0
                for j_, p_ in enumerate(own):
                    out[:, pools.index(p_)] = c_[:, j_]
                return out
            cert = np.concatenate([aligned(pk, own) for pk, own in zip(pks, pools_of)])
            held = held_voxels(cert)
            key = np.ravel_multi_index(tuple(ijk[held].T), tuple(Grid.from_meta(pv0).shape))
            uk, cnt = np.unique(key, return_counts=True)
            if (cnt > 1).any() and overlap == "refuse":
                dup = np.unravel_index(uk[cnt > 1][0], tuple(Grid.from_meta(pv0).shape))
                raise ValueError(f"two shards hold walkers in the same voxel (e.g. {tuple(int(x) for x in dup)}); a voxel belongs to one "
                                 "shard, unless the merge recertifies (overlap='recertify')")
            if overlap == "recertify":                                        # the union's floors from the merged coefficients
                grid = Grid.from_meta(pv0)
                comp = _merged_start_pool(pks)                                    # the pool at the walk's start
                _w = None
                if "spin_weights" in arrays:                                  # the union's weights, not the shards'
                    _starts = np.concatenate([_r_compression.position_starts(pk.arrays) for pk in pks])
                    _vox, _in = grid.bin(_starts)
                    _key = np.where(_in, np.ravel_multi_index(tuple(np.clip(_vox, 0, np.asarray(grid.shape) - 1).T), tuple(grid.shape)), -1)
                    _pid = np.asarray(comp)[:, 0].astype(np.int64) if comp is not None else np.zeros(len(_key), np.int64)
                    _w = join_weights(np.concatenate(arrays["spin_weights"]).astype(np.float64), np.repeat(np.arange(len(pks)), n), _key, _pid,
                                      on_face=on_voxel_face(_starts, grid))
                    arrays["spin_weights"] = _w.astype(np.float32)
                _ijk, _pools_r, _n, _floor, _err = voxel_floor_coded([pk.arrays for pk in pks], float(pks[0].dt), int(pks[0].n_t),
                                                                     grid, comp, envelope or stated_envelope(pks[0]), w=_w, device=device,
                                                                     dithers=[position_dither_of(pk) for pk in pks])
                if [int(p_) for p_ in _pools_r] != [int(p_) for p_ in pools]:
                    raise ValueError(f"the merged walkers' pools {list(_pools_r)} differ from the shards' certificate pools {pools}")
                ijk, cert = _ijk, np.stack([_n.astype(np.float64), _floor, _err], axis=-1)
                rows = np.arange(len(_ijk))
            else:
                # one row per voxel: the shard that holds it, else the first shard's empty row
                order = {}
                for r_, (i_, c_) in enumerate(zip(map(tuple, ijk), cert)):
                    if i_ not in order or c_[:, 0].sum() > 0:
                        order[i_] = r_
                rows = np.array(sorted(order.values()))
            arrays["voxel_ijk"] = ijk[rows].astype(np.int32); c = cert[rows]
            arrays["voxel_certificate"] = c.astype(np.float32)
            fid["per_voxel"] = per_voxel_summary(pv0, pools, c, shards=len(pks), recertified=bool(overlap == "recertify"))
        elif overlap == "recertify" and "spin_weights" in arrays and any(pv is not None for pv in summaries):
            comp_start = _merged_start_pool(pks)
            keys = np.zeros(sum(n), np.int64)
            pools_start = keys if comp_start is None else comp_start[:, 0]
            arrays["spin_weights"] = join_weights(np.concatenate(arrays["spin_weights"]).astype(np.float64),
                                                   np.repeat(np.arange(len(pks)), n), keys, pools_start).astype(np.float32)
        elif overlap == "recertify" and "spin_weights" in arrays and "voxel_ijk" in arrays:
            # shards without a certificate (a writer that measures no floor) carry their walkers' own voxels: the union's
            # weights need no grid, a voxel is a row of ``voxel_ijk``
            comp = _merged_start_pool(pks)
            _, _key = np.unique(np.concatenate(arrays["voxel_ijk"]).astype(np.int64), axis=0, return_inverse=True)
            _pid = np.asarray(comp)[:, 0].astype(np.int64) if comp is not None else np.zeros(len(_key), np.int64)
            arrays["spin_weights"] = join_weights(np.concatenate(arrays["spin_weights"]).astype(np.float64), np.repeat(np.arange(len(pks)), n),
                                                   _key.reshape(-1), _pid).astype(np.float32)
        # the union's floor, read exactly from the shards' coefficients with the merged pack's final weights
        w_final = (np.concatenate(arrays["spin_weights"]) if isinstance(arrays["spin_weights"], list) else np.asarray(arrays["spin_weights"])
                   ).astype(np.float64) if "spin_weights" in arrays else np.ones(int(sum(n)))
        env_ = stated_envelope(pks[0]) if envelope is None else envelope
        n_win = int(pks[0].meta["walk_params"]["windows"]["n"])          # every replay pack states its window table
        ids_ = [pk.meta.get("id") for pk in pks]
        views = [[_window_view(pk, i, n_win) for pk in pks] for i in range(n_win)] if n_win > 1 else [pks]
        window_fids = [[pk.meta["fidelity"]["windows"][i] for pk in pks] for i in range(n_win)] if n_win > 1 else [fids]
        # each shard's walkers' contact blocks, from its window 0 (the walk's starts and start pools): every window's
        contact_index = ([_contact_block_index(pk, f_["surface_quantisation_sums"]) for pk, f_ in zip(pks, window_fids[0])]
                         if all(f_.get("surface_quantisation_sums") is not None for f_ in window_fids[0]) else None)
        unions = [_union_window_fidelity(f_i, v_i, w_final, n, env_, device, ids=ids_, stated=envelope is not None,
                                         renormalised=overlap == "recertify" and weights == "independent" and "spin_weights" in arrays,
                                         contact_index=contact_index)
                  for f_i, v_i in zip(window_fids, views)]
        cell_rows = []
        if cell_wide and "voxel_ijk" not in names:
            labels = [_start_pool(pk.arrays, pk.meta) for pk in pks]
            pool_sets = [tuple(np.unique(c)) if c is not None else (tuple(pv["pools"]) if pv is not None else None)
                         for c, pv in zip(labels, summaries)]
            if pool_sets[0] is not None and all(p == pool_sets[0] for p in pool_sets):
                comp_start = None if all(c is None for c in labels) else np.concatenate(labels)
                grid = cell_grid(domain)
                for f_i, v_i, union in zip(window_fids, views, unions):
                    settings = _floor_envelope(f_i, env_, ids_, stated=envelope is not None)
                    rows = measure_voxel_rows(v_i, grid, comp_start, settings, weights=w_final, device=device, cell_wide=True)
                    cell_rows.append(rows)
                    store_voxel_rows({}, union, grid, rows, cell_wide=True, shards=len(pks), recertified=True)
        fid.update(_round_certificate(combine_window_fidelity(unions)) if n_win > 1 else unions[0])
        if n_win > 1:
            field_roundoff = combine_roundoff([(f.get("terms") or {}).get("field_roundoff") for f in fids], windows=False,
                                              renormalised=overlap == "recertify" and weights == "independent" and "spin_weights" in arrays)
            if field_roundoff is not None:
                fid["terms"]["field_roundoff"] = field_roundoff
        if cell_rows:
            rows = _combine_window_certificates(cell_rows)
            store_voxel_rows(arrays, fid, grid, rows, cell_wide=True, shards=len(pks), recertified=True)
            for union in fid.get("windows", ()):
                union["per_voxel"]["grid"] = grid.to_meta()
        if "planned_floor" in fid:
            fid["meets_planned_floor"] = bool(fid["floor_max"] <= float(fid["planned_floor"]))
            if "target_floor" in fid:
                fid["meets_numerical_cap"] = bool(fid["err_max"] <= float(fid["target_floor"]))
            if "meets_numerical_cap" in fid:
                fid["meets_target"] = bool(fid["meets_numerical_cap"] and fid["meets_planned_floor"])
        n_all = int(sum(n))
        comp_meta = dict(pks[0].meta["compression"])
        if "channels" in comp_meta:                                      # the measured numbers: the worst over the shards
            chans = {c: (dict(m) if isinstance(m, dict) else m) for c, m in comp_meta["channels"].items()}
            for c, m in chans.items():
                if isinstance(m, dict):
                    for k in _MEASURED_CHANNEL_KEYS:
                        vals = [((pk.meta["compression"].get("channels") or {}).get(c) or {}).get(k) for pk in pks]
                        if all(v is not None for v in vals):
                            m[k] = float(max(vals)) if not isinstance(vals[0], dict) else vals[0]
            if weighted_channel is not None:
                if "ordinary_counter_runs" in weighted_channel:
                    weighted_channel["ordinary_counter_runs"] = join_counter_runs(descriptor(pk.meta) for pk in pks)
                chans[CHANNEL] = weighted_channel
            if isinstance(chans.get("susc_field_basis"), dict):
                _merge_host_field(chans["susc_field_basis"], [pk.meta["compression"]["channels"]["susc_field_basis"] for pk in pks], n)
            comp_meta["channels"] = chans
        if comp_meta.get("dither") is not None:
            from .host_dither import join_records
            comp_meta["dither"] = join_records([pk.meta["compression"].get("dither") for pk in pks], n)
        if comp_meta.get("walker_preserving"):
            comp_meta["precision_tiers"] = _precision_tiers(arrays, n_all, fid.get("floor_max"), False)
        meta = dict(pks[0].meta)
        seeds = [pk.meta["walk_params"]["seed"] for pk in pks]
        firsts = [pk.meta["walk_params"]["first_walker"] for pk in pks]      # a merged shard states its shards' lists
        seg0 = pks[0].meta["walk_params"].get("windows") or {}
        meta.update(id=id, compression=comp_meta, fidelity=fid,
                    walk_params=dict(pks[0].meta["walk_params"], n_walkers=n_all, seed=seeds, first_walker=firsts,
                                     windows=dict(seg0, walks=[dict(w, seed=seeds) for w in seg0.get("walks", [])]),
                                     **_merged_qv([pk.meta["walk_params"].get("qv") for pk in pks], n)),
                    provenance=dict(pks[0].meta.get("provenance") or {}, shards=[
                        dict(id=pk.meta.get("id"), n_walkers=int(m), **({} if r is None else dict(field_read_interval=r["interval"])))
                        for pk, m, r in zip(pks, n, reads)]))
        if (fid.get("terms") or {}).get("field_roundoff") is None:
            block = dict(meta["walk_params"]["block"])
            block.pop("field_roundoff_version", None)
            meta["walk_params"]["block"] = block
        _cx.restate_one_maximum(meta)
        from .host_dither import state_requires
        state_requires(meta, [pk.meta.get("requires") for pk in pks[1:]])  # every shard's features, shard 0's first
        from .weighted_field import state_escape_requirement
        state_escape_requirement(meta, arrays)
        charge_field_read(meta, reads)                                   # each shard read the field at its own interval; the pack states the coarsest
        declare_whole_cell_fidelity(meta)
        ReplayPack(arrays, meta).susceptibility_field                    # the merged pack holds the equivalence
        validate_field_roundoff(meta)
        if out_path is None:
            return ReplayPack({k: np.concatenate(v) if isinstance(v, list) else v for k, v in arrays.items()}, meta)
        write_rpk(out_path, arrays, meta)
        run.artifact(out_path)
        mapped, _ = read_safetensors(out_path)
        return ReplayPack(mapped, meta, source=str(out_path))


WINDOW_T = 0.1          #: the storage rule's window (s): a pack stores its walk in windows of this duration (RPK.md 4.3)


_SHARED_KEYS = ("spin_weights", "comp_static", "band_block", "voxel_ijk", "voxel_certificate")


def _is_shared_key(k):
    """Whether a tensor is the walk's rather than a window's: per-walker constants and substrate tables."""
    from .weighted_field import is_weighted_shared
    return k in _SHARED_KEYS or is_weighted_shared(k) or k.startswith("susc_grid_")


def _same_keys(records, keys, where):
    """Refuse, by name, records of which some carry one of ``keys`` and others do not: the windows (or shards) of one walk
    carry one set of channels and so one set of certificate terms, and a term some of them lack would be summed as 0."""
    for k in keys:
        have = [k in r for r in records]
        if any(have) and not all(have):
            raise ValueError(f"{sum(have)} of {len(records)} windows carry {where}.{k} and the others do not; the windows "
                             f"of one walk carry one set of terms")


def combine_window_fidelity(fids):
    """The whole walk's certificate as the BOUND over its windows' (RPK.md 4.3): every error term the sum over
    the windows (a replay across them sums their contributions, which may add coherently), every floor the largest,
    ``combined = "bound_over_windows"``, and ``certified = "measured"`` (every window certifies itself: walk-free terms,
    or the battery on its raw subset; RPK.md 9.4 rule 4). What a pack of several windows, a prefix of whole windows or
    an appended continuation carries. With per-voxel summaries for every window, their census agrees, the floors
    take the maximum, the error adds and the fraction within twice the floor takes the minimum. The voxel table a
    pack of several windows stores is bounded by the same rule, row by row (:func:`_combine_window_certificates`)."""
    fids = [dict(f) for f in fids]
    out = dict(metric=fids[0].get("metric"), combined="bound_over_windows", windows=fids, certified="measured")
    keys = sorted({k for f in fids for k in f if k.startswith(("err_", "floor_")) and k != "floor_estimator"})
    for k in keys:
        vals = [f.get(k) for f in fids]
        if any(v is None for v in vals):
            continue
        out[k] = float(sum(vals)) if k.startswith("err_") else float(max(vals))
    summaries = [spatial_voxel_summary({"fidelity": f}) for f in fids]
    if all(s is not None for s in summaries):
        out["per_voxel"] = summaries[0] if len(summaries) == 1 else _combine_window_voxels(summaries)
    fams = sorted({fam for f in fids for fam in (f.get("per_family") or {})})
    if fams:
        out["per_family"] = {fam: dict(err_max=float(sum(f["per_family"][fam]["err_max"] for f in fids if fam in (f.get("per_family") or {}))),
                                       floor_max=float(max(f["per_family"][fam]["floor_max"] for f in fids if fam in (f.get("per_family") or {}))))
                             for fam in fams}
    if any("noise_floor" in f for f in fids):
        _same_keys(fids, ("noise_floor",), "fidelity")
        out["noise_floor"] = float(max(f["noise_floor"] for f in fids))
    if all("floor_estimator" in f for f in fids):
        if len({f["floor_estimator"] for f in fids}) != 1:
            raise ValueError("the windows' floors are different estimators: " + ", ".join(sorted({f["floor_estimator"] for f in fids})))
        out["floor_estimator"] = fids[0]["floor_estimator"]
    if all(isinstance(f.get("terms"), dict) for f in fids):                # the bounded terms add like the errors
        t0 = fids[0]["terms"]
        _same_keys([f["terms"]["quadrature"] for f in fids], t0["quadrature"], "fidelity.terms.quadrature")
        out["terms"] = dict(t0, truncation=float(sum(f["terms"]["truncation"] for f in fids)),
                            quadrature={c: float(sum(f["terms"]["quadrature"][c] for f in fids)) for c in t0["quadrature"]})
        field_roundoff = combine_roundoff([f["terms"].get("field_roundoff") for f in fids], windows=True)
        if field_roundoff is None:
            out["terms"].pop("field_roundoff", None)
        else:
            out["terms"]["field_roundoff"] = field_roundoff
        for key in ("rounding", "field_read"):
            if any(key in f["terms"] for f in fids):
                _same_keys([f["terms"] for f in fids], (key,), "fidelity.terms")
                out["terms"][key] = float(sum(f["terms"][key] for f in fids))
    if "err_max" in out and "floor_max" in out:
        out["within_2x_floor"] = bool(out["err_max"] <= 2.0 * out["floor_max"])
    return _cover_terms(out)


def _combine_window_voxels(summaries):
    """The per-voxel bound over multiple windows of a walk with one starting census."""
    out = {}
    for key in ("walkers_min", "n_voxels", "grid", "pools", "thin_voxels"):
        for i, summary in enumerate(summaries):
            if key not in summary:
                raise ValueError(f"window {i} is missing fidelity.per_voxel.{key}")
            if summary[key] != summaries[0][key]:
                raise ValueError(f"window {i} disagrees with window 0 in fidelity.per_voxel.{key}")
        out[key] = summaries[0][key]
    for key, aggregate in (("floor_max", max), ("floor_median", max), ("err_max", sum), ("within_2x_floor_fraction", min)):
        vals = [s[key] for s in summaries]
        out[key] = None if any(v is None for v in vals) else float(aggregate(vals))
    if all("meets_target" in s for s in summaries):
        out["meets_target"] = all(s["meets_target"] for s in summaries)
    out["windows_combined"] = "worst over windows"
    return out


def _combine_window_certificates(rows):
    """The ONE per-voxel certificate table a multi-window pack stores, bounded over its windows by the summary's
    own rule (:func:`_combine_window_voxels`): ``rows`` the windows' ``(ijk, pools, cert)`` with ``cert``
    ``(n_voxels, n_pools, 3)`` (walkers, floor, error), each in window 0's voxel and pool order. The census agrees
    or the combination is refused by name: the voxel rows and pools are window 0's, and the walkers of every row
    one across the windows. Per (voxel, pool): the walkers are window 0's, the floor the largest over the windows
    (``nan`` only where every window's is, the way :func:`per_voxel_summary` reads the column), the error the sum
    over the windows (``nan`` where any window's is: the combined summary takes ``err_max`` as ``None`` when any
    window's is, so an unmeasured error is unknown, never zero). Returns ``(ijk, pools, cert)``."""
    ijk0, pools0, cert0 = rows[0]
    ijk0, cert0 = np.asarray(ijk0), np.asarray(cert0, np.float64)
    for i, (ijk, pools, cert) in enumerate(rows[1:], start=1):
        if not np.array_equal(np.asarray(ijk), ijk0):
            raise ValueError(f"window {i} hands its voxel rows in another order than window 0's voxel_ijk")
        if list(pools) != list(pools0):
            raise ValueError(f"window {i} disagrees with window 0 in the per-voxel pools: {list(pools)} != {list(pools0)}")
        if not np.array_equal(np.asarray(cert, np.float64)[..., 0], cert0[..., 0]):
            raise ValueError(f"window {i} disagrees with window 0 in the per-voxel walker census (voxel_certificate[..., 0])")
    cert = np.stack([np.asarray(r[2], np.float64) for r in rows])
    walkers = cert[0, :, :, 0]
    floor = np.fmax.reduce(cert[:, :, :, 1])                # nan only where every window's floor is
    err = cert[:, :, :, 2].sum(axis=0)                      # nan where any window's error is
    return ijk0, pools0, np.stack([walkers, floor, err], axis=-1)


def _round_sig(x, sig):
    """``x`` rounded to ``sig`` significant decimal digits; 0, nan and inf pass through unchanged."""
    if x == 0 or not np.isfinite(x):
        return x
    return float(f"{x:.{sig - 1}e}")


#: Records of SUMS that an assembly adds and divides (the contact certificate's per-block sums): rounded to
#: :data:`SUM_SIG` significant digits, not the statistics' ``sig``, so the union's mean and its standard error -- a
#: difference of sums -- keep their digits while a float64 reduction's last digit still rounds away.
_SUM_RECORDS = ("surface_quantisation_sums",)
SUM_SIG = 15


def _round_floats(x, sig):
    """``x`` with every float leaf rounded to ``sig`` significant digits, recursing through dicts, lists and
    tuples; bools and ints (and everything else) pass through unchanged. A record named in :data:`_SUM_RECORDS` is
    rounded to :data:`SUM_SIG` digits."""
    if isinstance(x, bool):
        return x
    if isinstance(x, float):
        return _round_sig(x, sig)
    if isinstance(x, dict):
        # Field roundoff rows are upper bounds in physical units. Keep their precision.
        return {k: v if k == "field_roundoff" else _round_floats(v, max(sig, SUM_SIG) if k in _SUM_RECORDS else sig)
                for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_round_floats(v, sig) for v in x)
    return x


def _round_certificate(fid, sig=6):
    """The certificate's statistics (``fidelity.*``: every ``err_*``/``floor_*``, ``per_family``, ``per_voxel``,
    the per-window list) rounded to ``sig`` significant digits before they are written.

    6 digits is far below any floor's MEANING -- a split-half Monte-Carlo floor is itself an estimate, not an
    exact quantity -- and far above the 17th digit a float64 reduction (a sum over many walkers or windows)
    differs in when the same build runs on a different core count, BLAS build or thread schedule (dmipy-sim#541:
    the same ``fidelity.per_family.OGSE3.err_max`` read ``0.0018340476685469705`` on one host and
    ``0.00183404766854697`` on another). Rounded, the two write the same bytes.
    """
    return _round_floats(fid, sig)


def _write_run_sidecar(out_path, run, walk):
    """The run that built the pack, beside it (``<out_path>.run.json``) rather than inside it: the run's id,
    timestamps, wall time, pid, host and its absolute record path (:class:`~dmipy_sim.run.Run`) are not a
    function of what was built, so a pack's bytes stay a function of its content only when they live here.

    Beside the pack, not inside the run's own record directory: a :class:`~dmipy_sim.run.Run` persists a
    directory of its own only once it outlives the sampler interval or is given ``run_dir=`` explicitly, so most
    of a bank's packs -- the small or fast ones, this module's own tests among them -- would have no such
    directory to hold a sidecar. A file written next to the pack it describes exists exactly when the pack does.

    Names the pack's own sha256 (:func:`dmipy_replay.replay.hub.sha256_of`, what a consumer pins --
    :func:`dmipy_sim.replay.publish.manifest_row`), so the sidecar for a pack found by its hash is the one its
    bytes point to. Returns the sidecar's path."""
    from dmipy_replay.replay.hub import sha256_of
    w = getattr(walk, "run", None)
    sha = sha256_of(out_path)
    sidecar = dict(pack_sha256=sha, pack=run.summary,
                   walk=(None if w is None else (w.summary if hasattr(w, "summary") else w)),
                   work=getattr(walk, "work", None))
    path = out_path + ".run.json"
    with open(path, "w") as f:
        json.dump(sidecar, f, indent=1, default=str)
    run.artifact(path, sha256=sha)
    return path


def _precision_tiers(arrays, n_walkers, floor_max, walkers_shuffled):
    """How many leading walkers a consumer must read to reach a given statistical floor.

    Every walker-indexed array is stored walkers-LEADING, so the first ``n`` walkers are one
    contiguous byte range per tensor -- a range GET / ``safetensors.get_slice(name)[0:n]``, no need to
    pull the whole pack. The MC floor scales as 1/sqrt(n), so n(eps) = n_walkers*(floor_max/eps)^2.

    This is only meaningful if walker ORDER is exchangeable. Producers that seed pool-by-pool (e.g.
    intra-axonal then myelin) must shuffle, or a prefix silently returns a one-pool substrate; the
    producer asserts that by setting ``walkers_shuffled`` on the master. Without it the tiers are
    still reported but flagged unusable, rather than quietly offering a biased read. A certificate that states
    no floor (``floor_max`` None) has no tiers.
    """
    from .weighted_field import escape_code_name

    per_walker, fixed, whole = 0, 0, []
    for k, v in arrays.items():
        ps = [np.asarray(x) for x in v] if isinstance(v, list) else [np.asarray(v)]   # a merge's tensor: its shards' pieces
        nbytes = sum(int(x.nbytes) for x in ps)
        if (escape_code_name(k) is None and all(x.ndim >= 1 for x in ps)
                and sum(int(x.shape[0]) for x in ps) == n_walkers):
            per_walker += int(nbytes // max(n_walkers, 1))
        else:
            # Not walker-leading -- e.g. a run-length channel whose runs vary per walker. Row n of such
            # an array is not walker n, so it cannot be prefix-sliced and must be read whole. Counting
            # it as fixed overhead keeps a small tier's quoted size honest instead of understating it.
            fixed += nbytes; whole.append(k)
    tiers = []
    if floor_max is not None and floor_max > 0:
        for eps in (1e-2, 3e-3, 1e-3):
            n = int(min(n_walkers, max(1, np.ceil(n_walkers * (floor_max / eps) ** 2))))
            tiers.append(dict(eps=float(eps), n_walkers=n, bytes=int(n * per_walker + fixed),
                              reachable=bool(n < n_walkers or floor_max <= eps)))
    return dict(bytes_per_walker=per_walker, fixed_bytes=fixed,
                not_prefix_sliceable=sorted(whole), floor_at_full_n=(None if floor_max is None else float(floor_max)),
                walkers_shuffled=bool(walkers_shuffled),
                usable=bool(walkers_shuffled), tiers=tiers,
                note=("prefix reads are unbiased" if walkers_shuffled else
                      "WALKER ORDER NOT DECLARED SHUFFLED -- a prefix may be a biased sub-ensemble"))


def _container(spec):
    """A band container from the builder's knob: ``None`` (the float container), ``"derived"`` (the default,
    :data:`compression.BAND_CONTAINER`: derived per pack against its floor) or an explicit ``((upto, bits), ...)`` or the
    ``[{"bands", "bits"}, ...]`` of :func:`compression.band_curve`."""
    if spec is None:
        return None
    if isinstance(spec, (_cx.BandCurve, _cx.DerivedContainer, ContactLayout)):
        return spec
    if isinstance(spec, str):
        if spec != "derived":
            raise ValueError(f"container must be None, 'derived', or ((upto, bits), ...); got {spec!r}")
        return _cx.BAND_CONTAINER
    return tuple((None if u is None else int(u), int(b)) for u, b in
                 ((r["bands"][1] if "bands" in r else r["modes"][1], r["bits"]) if isinstance(r, dict) else r for r in spec))


def _measured_truncation(fid):
    """A certificate measured against the walk's own block ends has measured what the bands beyond ``K`` drop: its
    ``err_max`` bounds the truncation over the battery, so ``terms.truncation`` is the smaller of it and the free
    bridge's walk-free bound (``truncation_from = "pilot"`` when the measurement is the smaller, RPK.md 9.5.5)."""
    t = fid.get("terms")
    if isinstance(t, dict) and fid.get("err_max") is not None and float(fid["err_max"]) < float(t["truncation"]):
        t["truncation"] = float(fid["err_max"]); t["truncation_from"] = "pilot"
    return fid


def _cover_terms(fid):
    """``err_max`` is at least the sum of ``fidelity.terms`` (RPK.md 9.5.5): each term is a maximum over the battery,
    so their sum can exceed the largest per-measurement total; a pack reports the larger. ``within_2x_floor`` follows."""
    t = fid.get("terms")
    if not isinstance(t, dict) or fid.get("err_max") is None:
        return fid
    total = (float(t["truncation"]) + float(sum(t["quadrature"].values()))      # every certificate's terms
             + float(sum(t[k] for k in ("field_read", "rounding") if k in t)))     # present iff the field / float32 is
    if total > float(fid["err_max"]):
        fid["err_max"] = total
    if fid.get("floor_max") is not None:
        fid["within_2x_floor"] = bool(float(fid["err_max"]) <= 2.0 * float(fid["floor_max"]))
    return fid


def _terms_of(fid):
    """``fidelity.terms`` (RPK.md 9.5.5) of a certificate that carries its bounded terms as ``err_truncation`` /
    ``err_quadrature`` / ``err_quadrature_surface``."""
    q = dict(positions=float(fid["err_quadrature"]))
    if fid.get("err_quadrature_surface") is not None and fid.get("has_contact"):
        q["local_time"] = float(fid["err_quadrature_surface"])
    f = fid.get("field")
    if f is not None:                                                 # iff the field channel is present
        q["field"] = float(f["quadrature"])
    out = dict(truncation=float(fid["err_truncation"]), truncation_from="band_variance", quadrature=q)
    if f is not None:
        out["field_read"] = float(f["field_read"])
    if fid.get("err_rounding") is not None:                           # REQUIRED iff block.precision is float32
        out["rounding"] = float(fid["err_rounding"])
    return out


def _battery_b_max(env, T=None):
    """The largest b (s/m^2) the envelope certifies: its ``G_max``'s bound over the window ``T``
    (:func:`compression.class_b_max`), else its battery's largest (:func:`compression.acquisition_battery`)."""
    if _cx.envelope_G_max(env) is not None:
        return _cx.class_b_max(_cx.envelope_G_max(env), T)
    b = [float(x) for x in (env.get("bvals") or [])] + ([] if env.get("shortd_b") is None else [float(env["shortd_b"])])
    if not b:
        raise ValueError("the envelope states no G_max and its battery no b-value (bvals, shortd_b): it certifies no "
                         "largest b for the rounding term to be charged at")
    return float(max(b))


def _derived_certificate(scales, *, T, h, K, m, D, env, floor, qv_pos=None, qv_contact=None, rho_over_D=None,
                         rounding_rel=None, field=None, h_round=None, band_var=None):
    """The walk-free certificate of a pack built from a coefficient walk, per measurement of the envelope's battery
    (on the window's block ends) and per family: the TRUNCATION, the phase the bands beyond ``K`` would carry for a
    free walk at ``D`` (:func:`compression.band_phase_variances`), half of it as the signal it costs; the QUADRATURE
    of the block table at ``(m, h)``, per channel ``rel(m, h) x QV`` with ``QV`` the channel's measured quadratic
    variation (the walkers' mean): on the positions half of ``gamma^2 sum_{k,c} W_kc^2 rel(m, h, omega_k) T QV_c /
    (pi k)^2`` (``QV_c = 2 D T`` on a free walk, where it is the free band variance's statement), on the contact half
    of ``(rho / D)^2 sum_k rel(m, h, omega_k) 2 QV_B / (pi k)^2`` per jump of a gate at the envelope's largest ``rho /
    D`` (an ungated contact is the exact endpoint) (:func:`compression.quadrature_rel`); the QUANTISATION of the
    stored containers, the random phase ``eps^2 = gamma^2 sum_k W_k^2 step_k^2 / 12`` of the positions' realised steps
    and the field's (``field["quantisation_eps"]``, :func:`field_quantisation`: its own phase, added in variance), split
    by what walkers do to it: its bias ``eps^2 / 2`` (the attenuation ``<e^{i delta}>``, which no walker count removes)
    is the numerical term ``err_quantisation`` (``err_quantisation_field`` the field's alone), and its random part,
    independent per walker, rides with the floor: the standard deviations add, so the quantised pack's standard error
    is at most the walkers' plus ``eps / sqrt(n_eff)`` (``floor_quantisation``, ``floor_total_max`` the sum; measured on a
    DiSCo-like K = 260 strands walk: the attenuation within 30 % of ``eps^2 / 2`` including the 3-bit bands' gain); and the
    standard-error floor ``floor`` of the float walkers (:func:`compression.measure_floor_coded`). The error per
    measurement is the sum of the three. ``rounding_rel`` (a float32 accumulation's measured relative rounding of
    its bands, ``block.k0_residual_relative``) adds the ROUNDING term of RPK.md 9.5.5: a relative error ``r`` on
    every band is a phase error correlated with the phase, ``|<e^{i phi (1 + r)}> - <e^{i phi}>| <= r sqrt(<phi^2>)
    <= r sqrt(2 b_max D)``, with ``b_max`` the battery's largest b and ``D`` the bounds' diffusivity.

    An envelope (:func:`compression.envelope_G_max`) states the gradient side for every waveform within it,
    ``|G_axis| <= G_max`` over the window: by Bessel's inequality on the orthonormal sine
    basis ``sum_k W_k^2 <= G_max^2 T`` per axis, so the quadrature is at most ``gamma^2 G_max^2 T max_k(rel_k T / (pi
    k)^2) sum_c QV_c / 2``, the quantisation's ``eps^2`` at most ``gamma^2 G_max^2 T sum_c max_k step_ck^2 / 12`` and
    the rounding's b the class's (:func:`compression.class_b_max`). The truncation has no class bound short of the
    vacuous (``2 D T^2 / (pi K)^2`` times ``3 G_max^2 T``): ``err_truncation`` is read on the battery's shapes at their
    class amplitude, a reading and not the class's supremum (the class's worst waveform on free water leaves 20 times
    the battery's at K = 256 on Connectome 2.0). The truncation guarantee is per waveform: the replay's band check
    (:meth:`ReplayPack._check_band`) refuses every actual waveform whose truncation, bounded by half the free bridge's
    phase variance beyond ``K``, exceeds the pack's ``fidelity.target_floor`` less the other rows of this certificate
    (:func:`~dmipy_replay.replay.replay.truncation_budget`).

    ``band_var`` (m^2, per band and axis) states the positions' quadrature directly, in place of ``rel(m, h) x QV``: the
    interpolation variance a walk of saves leaves in every band (:mod:`dmipy_sim.foreign`, ``D h^2 / 6``), bounded from the
    diffusivity and the save interval alone, since the quadratic variation of saves does not measure the roughness
    between them."""
    from dmipy_analytic.constants import GAMMA
    T, h, K = float(T), float(h), int(K)
    n_t = int(round(T / h)) + 1
    G, meta = _cx.acquisition_battery(n_t, h, env)
    pb, total = _r_compression.band_phase_variances(G, h, T, K, float(D))
    trunc = 0.5 * np.clip(total - pb.sum(axis=1), 0.0, None)
    W = _r_compression.band_projection(G, h, T, K)[:, 2:, :]                                            # (n_meas, K, 3)
    k = np.arange(1, K + 1)
    rel = _cx.quadrature_rel(m, h, np.pi * k / T)
    if h_round is not None:                           # an adaptive walk: a round's interior path is unresolved (order 0 at the round)
        rel = rel + _cx.quadrature_rel(0, float(h_round), np.pi * k / T)
    qv = np.full(3, 2.0 * float(D) * T) if qv_pos is None else np.asarray(qv_pos, np.float64)
    G_max = _cx.envelope_G_max(env)
    bvar = (rel * T / (np.pi * k) ** 2)[:, None] * qv[None, :]                                         # (K, 3): the band variance the table adds
    if band_var is not None:
        bvar = np.full((K, 3), float(band_var))
    if G_max is None:
        quad = 0.5 * GAMMA ** 2 * np.einsum("mkc,kc->m", W ** 2, bvar)
    else:                       # every waveform of the class: sum_k W_k^2 a_k <= max_k a_k G_max^2 T per axis (Bessel)
        quad = np.full(len(meta), 0.5 * GAMMA ** 2 * G_max ** 2 * T * float(bvar.max(axis=0).sum()))
    quad_surface = 0.0
    if qv_contact is not None and rho_over_D is not None:
        quad_surface = 0.5 * float(rho_over_D) ** 2 * float((rel * 2.0 * float(qv_contact) / (np.pi * k) ** 2).sum())
    if scales is None:
        eps = np.zeros_like(trunc)
    else:
        step2 = np.mean(np.asarray(scales, np.float64) ** 2, axis=0)                           # (3, K) over the walkers
        if G_max is None:
            eps = np.sqrt(GAMMA ** 2 * np.einsum("mkc,ck->m", W ** 2, step2) / 12.0)
        else:                   # every waveform of the class: sum_k W_k^2 step_k^2 <= max_k step_k^2 G_max^2 T per axis
            eps = np.full(len(meta), np.sqrt(GAMMA ** 2 * G_max ** 2 * T * float(step2.max(axis=1).sum()) / 12.0))
    eps_f = 0.0 if field is None else float(field["quantisation_eps"])                         # the field's, a phase of its own
    quant_of = lambda e: e ** 2 / 2.0                                                         # the bias; the random part is the floor's
    eps_all = np.sqrt(eps ** 2 + eps_f ** 2)                                                  # independent phases add in variance
    quant = quant_of(eps_all)
    floor_q = eps_all / np.sqrt(float(floor.get("n_eff") or 1.0 / float(floor["noise_floor"]) ** 2))
    rounding = None if rounding_rel is None else float(rounding_rel) * float(np.sqrt(2.0 * _battery_b_max(env, T) * float(D)))
    field_err = 0.0 if field is None else float(field["quadrature"]) + float(field["field_read"])     # the field's terms (:func:`_field_terms`)
    err = trunc + quad + quant + quad_surface + (0.0 if rounding is None else rounding) + field_err
    fams = sorted({x["fam"] for x in meta})
    per = {}
    for f in fams:
        j = np.array([i for i, x in enumerate(meta) if x["fam"] == f])
        per[f] = dict(err_max=float(err[j].max()), floor_max=float(floor["per_family"][f]))
    return dict(metric="max_abs_complex_signal_error", certified="measured", measured_by="walk_free_terms",
                err_truncation=float(trunc.max()), err_quadrature=float(quad.max()), err_quantisation=float(quant.max()),
                err_quadrature_surface=float(quad_surface),
                **({} if rounding is None else dict(err_rounding=rounding)),
                **({} if field is None else dict(err_quadrature_field=float(field["quadrature"]), err_field_read=float(field["field_read"]),
                                                 err_quantisation_field=float(quant_of(eps_f)))),
                err_max=float(err.max()), floor_max=float(floor["floor_max"]), noise_floor=float(floor["noise_floor"]),
                floor_estimator=str(floor["floor_estimator"]),
                floor_quantisation=float(floor_q.max()), floor_total_max=float(floor["floor_max"]) + float(floor_q.max()),
                within_2x_floor=bool(err.max() <= 2.0 * float(floor["floor_max"])), per_family=per,
                quadrature=dict(m=int(m), h=h, f_band_hz=float(K) / (2.0 * T), h_round=(None if h_round is None else float(h_round)),
                                qv_positions_m2=(None if qv_pos is None else [float(x) for x in qv_pos]),
                                qv_contact_m2=(None if qv_contact is None else float(qv_contact)),
                                surface_rho_over_D=(None if rho_over_D is None else float(rho_over_D)),
                                rel_at_band_edge=float(_cx.quadrature_rel(m, h, np.pi * K / T))),
                bounds_diffusivity=float(D),
                **({} if G_max is None else dict(gradient_bound=dict(
                    kind="envelope", name=env.get("name"), G_max_per_axis=float(G_max), T=T,
                    terms="quadrature, quantisation and rounding over every waveform within G_max per axis (Bessel's "
                          "inequality on the sine basis); truncation and floors over the battery's shapes at their "
                          "class amplitude"))))


def _coefficient_weights(cw, weights):
    """The walkers' proton-density weights of a coefficient walk: ``weights``, else the walk's own, else the spec's
    water fractions by pool; a walker in a pool the spec says holds no water is refused by name."""
    spec = cw.spec
    comp = cw.compartment
    comp0 = None if comp is None else (np.asarray(comp) if np.ndim(comp) == 1 else np.asarray(comp)[:, 0])
    if weights is None and cw.weights is None and comp0 is not None:
        wf = [p.water_fraction for p in sorted(spec.pools, key=lambda p: p.id)]
        pool0 = np.rint(comp0).astype(int)
        dry = [(p, int(np.sum(pool0 == p.id))) for p in spec.pools if p.water_fraction == 0.0 and np.any(pool0 == p.id)]
        if dry:
            raise ValueError("the walk has walkers in a pool the spec says holds no water: "
                             + ", ".join(f"{n:,} in pool {p.id} ({p.name})" for p, n in dry)
                             + "; such walkers would weigh 0 and the pack would silently omit them. Seed the pools the "
                               "spec gives water to, give the pool its water in the spec, or pass weights= explicitly")
        if any(f != 1.0 for f in wf):
            weights = np.asarray(wf, float)[pool0]
    if weights is None and cw.weights is not None:
        weights = cw.weights
    if weights is not None:
        weights = np.asarray(weights, float).reshape(-1)
        if weights.shape[0] != cw.n_walkers:
            raise ValueError(f"weights has {weights.shape[0]} entries for {cw.n_walkers} walkers")
    return weights


def join_windows(packs, *, fidelity, walks, walkers_shuffled):
    """The packs of the consecutive windows of one walk -- each one window of the same block, codec and band, as
    :func:`build_replay_pack` writes one -- as ONE pack's ``(arrays, meta)`` (RPK.md 4.3): window 0's tensors under the
    channel names and window ``i``'s under ``s{i}/``, the tensors the walk shares (``_SHARED_KEYS``, the field grids)
    once, refused when two windows disagree in one; the channel numbers a codec measures the worst over the windows;
    the window table ``{n, T, walks}`` and the block record over the whole walk; ``fidelity`` the whole's certificate
    and the precision tiers read from it. The metadata is window 0's otherwise."""
    from .weighted_field import CHANNEL, check_identity, descriptor, descriptors, identity
    arrays = dict(packs[0].arrays)
    voxel_keys = ("voxel_ijk", "voxel_certificate")
    separate_tables = all("voxel_certificate" in pk.arrays for pk in packs)
    if separate_tables:
        from dmipy_replay.phantom.grid import Grid

        summaries = [pk.meta["fidelity"]["per_voxel"] for pk in packs]
        grid = Grid.from_meta(summaries[0]["grid"])
        rows = _combine_window_certificates([
            (pk.arrays["voxel_ijk"], pv["pools"], pk.arrays["voxel_certificate"])
            for pk, pv in zip(packs, summaries)
        ])
        cell_wide = is_cell_grid(grid.to_meta(), packs[0].meta["substrate"]["domain"])
        store_voxel_rows(arrays, fidelity, grid, rows, cell_wide=cell_wide, windows_combined="worst over windows")
    weighted = identity(packs[0].meta)
    for i, pk in enumerate(packs[1:], start=1):
        check_identity(weighted, identity(pk.meta), where=f"window {i}")
        _same_host_coding([packs[0].meta, pk.meta], where=f"window {i} and window 0")
        if weighted is not None and descriptor(pk.meta).get("ordinary_counter_runs") != descriptor(packs[0].meta).get("ordinary_counter_runs"):
            raise ValueError(f"window {i} disagrees with window 0 in weighted_field.ordinary_counter_runs")
        for k, v in pk.arrays.items():
            if separate_tables and k in voxel_keys:
                continue
            if _is_shared_key(k):
                if not np.array_equal(np.asarray(v), np.asarray(arrays[k])):
                    raise ValueError(f"window {i} disagrees with window 0 in the shared tensor {k!r}")
                continue
            arrays[f"s{i}/{k}"] = v
    meta = json.loads(json.dumps(packs[0].meta))
    n_windows = len(packs)
    T_win = float(packs[0].meta["walk_params"]["windows"]["T"])
    cm = meta["compression"]
    chans = cm.get("channels") or {}
    if weighted is not None:
        chans[CHANNEL]["windows"] = [descriptors(pk.meta)[0] for pk in packs]
    for c, mm in chans.items():                                   # the measured numbers: the worst over the windows
        if isinstance(mm, dict):
            for k in _MEASURED_CHANNEL_KEYS:
                vals = [((pk.meta["compression"].get("channels") or {}).get(c) or {}).get(k) for pk in packs]
                if all(v is not None for v in vals):
                    mm[k] = float(max(vals)) if not isinstance(vals[0], dict) else vals[0]
    n_walkers = int(packs[0].n_walkers)
    if cm.get("walker_preserving"):
        cm["precision_tiers"] = _precision_tiers(arrays, n_walkers, fidelity.get("floor_max"), bool(walkers_shuffled))
    blk = meta["walk_params"]["block"]
    blk["n_blocks"] = int(n_windows) * int(blk["n_blocks"])
    for key in ("k0_residual_m", "k0_residual_relative"):                  # what the windows measured: the worst
        vals = [(pk.meta["walk_params"].get("block") or {}).get(key) for pk in packs]
        if all(v is not None for v in vals):
            blk[key] = float(max(vals))
    meta["walk_params"].update(T_max=float(n_windows * T_win),
                               windows=dict(n=int(n_windows), T=T_win, walks=list(walks)))
    qvs = [pk.meta["walk_params"].get("qv") for pk in packs]
    if all(isinstance(q, dict) for q in qvs):                                 # summed over the walk's increments
        meta["walk_params"]["qv"] = {k: (float(sum(q[k] for q in qvs)) if not isinstance(qvs[0][k], list)
                                         else [float(sum(x)) for x in zip(*[q[k] for q in qvs])]) for k in qvs[0]}
    meta["fidelity"] = fidelity
    from .host_dither import state_requires
    state_requires(meta, [pk.meta.get("requires") for pk in packs[1:]])     # every window's features, window 0's first
    return arrays, meta


# ------------------------------------------------------------------------------------------ the field channel (C3)
def susc_path_encode_modes(coeffs, names, *, T, container, atol_zero=1e-4, trace_residual=None, max_refocus_pulses=None,
                           read_interval=None, device="numpy", dtype=np.float32, link=False, dither=None, misread_time_s=None):
    """The field channel's tensors and descriptor from the modes a walk ACCUMULATED (``coeffs`` ``(n_w, K, n_ch)``, the
    window's orthonormal cosine modes ``c_k = int e_k b dt``, ``k = 0..K-1``, in the canonical channel order with
    ``names``: the twelve of :data:`~dmipy_sim.fields.hollow_cylinder.CHANNEL_NAMES`, or the six isotropic ones).
    ``iso_P_zz`` is never a component (RPK.md 5.3: a reader forms it from the trace); a walk that offers it is refused.
    A component whose modes are zero in every walker to ``atol_zero`` of the largest channel's (the z-components of a
    straight cylinder along z, the ``aniso_G`` block of a source without an anisotropic part) is not stored: it is
    named in ``zero_components`` and a reader returns zeros. The modes are stored in ``container``: ranges of modes at
    their own depths (:func:`path_codec`; a :class:`DerivedFieldContainer` is derived here, against the stored
    channels' own scales and its floor), or one native depth 8 / 16, under ``susc_path_dct`` with ``susc_path_scale``
    (CODEC_REGISTRY ``susc_field_basis``); ``None`` stores the float tensor at ``dtype``; a :class:`FieldCodec` states
    the channels as well (the certifying pack's, which a shard of a fill takes), and a walk that carries a component
    the layout leaves out is refused by name. The descriptor carries ``K``, ``T`` (the window), the channels, the
    read interval, the refocusing depth the band serves and ``trace_residual`` (a diagnostic: the identity's residual
    the field source measured, :attr:`~dmipy_sim.fields.susceptibility_field.FieldGrid.trace_residual`).

    ``link`` links the pairs of :data:`host_dither.LINKED_PAIRS` whose linked channel is stored, each only where the
    float check holds (:func:`host_dither.check_links` on the walkers whose ``misread_time_s`` is zero, or all walkers
    when that input is None, against the step the linked channel
    would have had in the container derived without linking); a linked channel is not stored, the descriptor
    declares it (``linked``, ``linked_check``; a refused pair in ``linked_refused``) and a derived container is
    re-derived on the stored channels' effective weights. Under a :class:`FieldCodec` the pairs are the codec's.
    ``dither`` (``dict(seed=, first_walker=, window=)``: the walk's seed, the walker index of the first row and the
    storage window) stores the modes with subtractive dither (:mod:`~dmipy_sim.replay.host_dither`, the
    ``host_field`` stream), recorded in the descriptor's ``dither``."""
    from . import host_dither as _hd
    coeffs = np.transpose(np.asarray(coeffs, np.float64), (0, 2, 1))                   # (n_w, n_ch, K)
    names = list(names)
    n_w, n_ch, K = coeffs.shape
    if len(names) != n_ch:
        raise ValueError(f"{len(names)} channel names for {n_ch} channels")
    _refuse_trace_component(names)
    codec = container if isinstance(container, FieldCodec) else None
    if codec is not None:
        container = codec.container
        if bool(link) != (codec.linked is not None):
            raise ValueError("the stated field layout " + ("declares linked channels (susc_field_basis.linked) and this "
                             "build does not link: build with link_field=True" if codec.linked is not None else
                             "declares no linked channels and this build links: build with link_field=False"))
    if (link or dither is not None) and container is None:
        raise ValueError("linked field channels and the host dither are codings of an integer field container; the float "
                         "container (field_container=None) has neither")
    amax = np.abs(coeffs).max(axis=(0, 2))
    zero = [n for i, n in enumerate(names) if amax[i] <= atol_zero * float(amax.max())]
    if codec is not None:
        want = list(codec.channels) + [c for c, _ in (codec.linked or [])]
        stored = _hd.canonical_order(want, names)
        missing = [n for n in want if n not in names]
        if missing:
            raise ValueError(f"the stated field layout stores {missing}, which the walk's channels do not carry")
        lost = [n for n in names if n not in stored and n not in zero]
        if lost:
            raise ValueError(f"the stated field layout leaves out {lost}, which these modes carry above {atol_zero} of the "
                             "largest channel; the walk is refused rather than a component dropped")
        keep = [names.index(n) for n in stored]
        zero = [n for n in names if n not in stored]
    else:
        if zero and len(zero) == len(names):
            zero = zero[1:]
        keep = [i for i, n in enumerate(names) if n not in zero]
    meta = dict(channel="susc_field_basis", K=int(K), T=float(T), n_ch=len(keep), channels=[names[i] for i in keep],
                trace_residual=(None if trace_residual is None else float(trace_residual)),
                max_refocus_pulses=_depth(K, max_refocus_pulses), sampling="accumulated_in_walk")
    if zero:
        meta["zero_components"] = zero
    if read_interval is not None:
        meta["read_interval"] = float(read_interval)
    coeffs = np.ascontiguousarray(coeffs[:, keep, :])
    if container is None:
        meta["bits"] = None; meta["dtype"] = np.dtype(dtype).name
        return {"susc_path_dct": np.asarray(coeffs, dtype)}, meta
    linked = None
    if link:
        stored = list(meta["channels"])
        candidates = (list(codec.linked) if codec is not None else [p for p in _hd.LINKED_PAIRS if p[0] in stored])
        kept_by_layout = [] if codec is None else [p for p in codec.linked_refused if p[0] in stored]
        pre = (container.ranges(np.abs(coeffs).max(axis=0), stored, T) if isinstance(container, DerivedFieldContainer)
               else container)                                 # the container the channels would have had unlinked
        bits = path_codec(pre)
        rr = [(0, K, int(bits))] if isinstance(bits, (int, np.integer)) else _r_compression._band_ranges(bits, K)
        steps = {}
        for c, _ in candidates + kept_by_layout:
            a_c = np.abs(coeffs[:, stored.index(c)]).max(axis=0)                     # (K,)
            st = np.empty(K)
            for k0, k1, b in rr:
                st[k0:k1] = (_hd.dither_step(a_c[k0:k1], b) if dither is not None else _cx.field_step(a_c[k0:k1], b))
            steps[c] = st
        linked, refused, check = _hd.check_links(coeffs, stored, candidates, steps, misread_time_s=misread_time_s,
                                                kept_by_layout=kept_by_layout)
        gone = {c for c, _ in linked}
        kept = [i for i, n in enumerate(stored) if n not in gone]
        coeffs = np.ascontiguousarray(coeffs[:, kept, :])
        meta["channels"] = [stored[i] for i in kept]; meta["n_ch"] = len(kept)
        meta["linked"] = _hd.linked_declaration(linked)
        meta["linked_check"] = check
        if refused:
            meta["linked_refused"] = refused
    if isinstance(container, DerivedFieldContainer):
        container = container.ranges(np.abs(coeffs).max(axis=0), meta["channels"], T, linked=linked)
    u = None
    if dither is not None:
        n_s = coeffs.shape[1]
        seed_w = _hd.stream_seed(dither["seed"], _hd.FIELD_LABEL, dither["window"])
        u = _hd.stream(seed_w, np.arange(int(dither["first_walker"]), int(dither["first_walker"]) + n_w), n_s, K)
        meta["dither"] = _hd.record(_hd.FIELD_LABEL, dither["seed"], dither["first_walker"], n_w)
    return _quantise_susc_path(coeffs, meta, container, device=device, dither=u)


def _field_scale(env, spec=None):
    """``(chi_iso, chi_aniso)`` the field certificates are measured at: the envelope's certified susceptibility scale
    ``chi_max`` (:func:`compression.certified_envelope` on ``spec``) split between the two as the spec's magnetic
    pools split their nominal (the largest ``|chi_iso|`` and ``|chi_aniso|``; a tenth of ``chi_iso`` anisotropic where
    the spec states none), so that ``chi_iso + chi_aniso`` is the one certified ``chi``. A spec whose magnetic pools
    state no value is measured at ``chi_iso = chi_max`` with a tenth of it anisotropic, a margin above it."""
    env = _cx.certified_envelope(env, spec)
    chi = float(env["chi_max"])
    chi_i, chi_a = 0.0, 0.0
    if spec is not None:
        for p in getattr(spec, "field_source_pools", []):
            s = p.susceptibility
            if s.chi_iso is not None:                                # an unstated chi is a replay knob: it sets no split
                chi_i = max(chi_i, abs(float(s.chi_iso)))
            if s.chi_aniso is not None:
                chi_a = max(chi_a, abs(float(s.chi_aniso)))
    if chi_i <= 0.0 and chi_a <= 0.0:
        return chi, 0.1 * chi
    chi_a = chi_a if chi_a > 0.0 else 0.1 * chi_i
    scale = chi / (chi_i + chi_a)
    return chi_i * scale, chi_a * scale


def read_interval_means(reads):
    """A raw subset's field reads at the walk's read instants ``(n_w, n_reads + 1, n_ch)`` as the series a field
    oracle integrates: sample 0 the start's read, sample ``i`` the mean of the chord over read interval ``i``, ``(b_{i-1}
    + b_i) / 2`` -- the trapezoid the walk accumulated, interval by interval."""
    b = np.asarray(reads, np.float64)
    return np.concatenate([b[:, :1], 0.5 * (b[:, :-1] + b[:, 1:])], axis=1)


def read_block_means(reads, edges, reads_per_block, h):
    """A raw subset's reads at the walk's read instants as each block's mean of the chord through them, ``(n_w,
    n_blocks + 1, n_ch)`` (sample 0 the start's read): exact, since every block ends on a read."""
    b = np.asarray(reads, np.float64); E = np.asarray(edges, np.float64)
    trap = 0.5 * (b[:, :-1] + b[:, 1:]) * np.diff(E)[None, :, None]
    n_w, n_r, n_ch = trap.shape
    blocks = trap.reshape(n_w, n_r // int(reads_per_block), int(reads_per_block), n_ch).sum(2) / float(h)
    return np.concatenate([b[:, :1], blocks], axis=1)


def _certificate_field_samples(arrays, pm, n_t, n_w, edges=None):
    """Canonical (walker, sample, channel) field readings and their names, at the origin and over each interval."""
    modes, names = susc_path_coeffs(arrays, pm)
    _require_certificate_field_channels(names, modes.shape[1])
    T, K = float(pm["T"]), modes.shape[-1]
    edges = np.arange(n_t) * (T / (n_t - 1)) if edges is None else np.asarray(edges, np.float64)
    scale = _r_compression.cosine_mode_scale(K - 1, T)
    omega = (np.pi * np.arange(1, K) / T)[:, None]
    samples = np.empty((K, n_t))
    samples[0] = scale[0]
    samples[:, 0] = scale
    integrals = np.diff(np.sin(omega * edges), axis=1)
    samples[1:, 1:] = scale[1:, None] * integrals / omega / np.diff(edges)
    return np.swapaxes(ordered_matmul(modes[:n_w], samples), 1, 2), names


def _require_certificate_field_channels(names, n_channels):
    """Require the reader's six or twelve canonical names in the order of the field tensor's channel axis."""
    if len(names) != n_channels or tuple(names) not in (_ISO_PATH_CHANNELS, _PATH_CHANNELS):
        raise ValueError(f"susc_field_basis.channels: expected the canonical field channel order "
                         f"{_ISO_PATH_CHANNELS!r} or {_PATH_CHANNELS!r} for {n_channels} channels, got {tuple(names)!r}")


def _certificate_field(channels, direction, B0, chi_iso, chi_aniso, *, names):
    """Field in tesla on the certificate intervals, from canonical susceptibility channels along the last axis."""
    _require_certificate_field_channels(names, channels.shape[-1])
    field = np.zeros(channels.shape[:-1])
    if chi_iso:
        field += float(chi_iso) * ordered_matmul(channels[..., :6], iso_weights(direction))
    if chi_aniso:
        if channels.shape[-1] < 12:
            raise ValueError("the certificate's field channels carry no anisotropic basis")
        field += float(chi_aniso) * ordered_matmul(channels[..., 6:12], q_of_H(direction))
    return field * float(B0)


def _susc_path_fidelity(series_raw, arrays, pm, gm, env, *, raw_names, K_band, h=None, edges=None, w=None, chi=None):
    """Certify the field channel AT ITS DECLARED CAPABILITY on a raw subset's reads: the stored (truncated, quantised)
    modes decoded on the walk's read intervals (``edges`` the read instants, ``series_raw`` the chord's mean over each
    interval, :func:`read_interval_means`; or ``h`` a uniform interval) against the walk's own reads, each interval
    weighted by its own length, over the envelope's field strengths and directions, on the query domain the envelope
    promises: a gradient echo and a spin echo at every echo time the position band ``K_band`` resolves
    (:func:`_echo_times` on the read intervals), each against twice its standard error on the subset, and the CPMG
    train at ``max_refocus_pulses`` and a stimulated echo, against the split-half floor of the reference. ``err`` is
    the largest error over the domain, ``floor`` the largest floor, and ``worst`` the acquisition of the largest
    error over its own floor."""
    series_raw = np.asarray(series_raw, np.float64)                                    # (n_w, n_t, n_ch), sample 0 the start's
    n_w, n_t = series_raw.shape[0], series_raw.shape[1]
    w = np.ones(n_w) if w is None else np.asarray(w, np.float64)
    b_dec, decoded_names = _certificate_field_samples(arrays, pm, n_t, n_w, edges)
    chi_i, ca = chi if chi is not None else _field_scale(env)
    if not gm.get("has_aniso"):
        ca = 0.0
    n_p = _battery_pulses(pm)
    if edges is None:
        t_frac, dt = None, np.full(n_t, float(h))
    else:
        E = np.asarray(edges, np.float64)
        t_frac, dt = E / E[-1], np.concatenate([[0.0], np.diff(E)])     # each interval its own length; the start holds none
    gates = [_cpmg_gate(n_t, n_p, t_frac), _ste_gate(n_t, t_frac)]
    gre, se_t = _echo_times(n_t - 1, K_band)                             # the echoes on the intervals after the start
    perm = np.random.RandomState(0).permutation(n_w); A, B = perm[:n_w // 2], perm[n_w // 2:]
    err = floor = 0.0
    worst = None
    B0 = _cx.envelope_B0_max(env)
    for th in (env.get("theta_deg") or [0, 90]):
        t = np.deg2rad(float(th)); d = [np.sin(t), 0.0, np.cos(t)]
        f_raw = _certificate_field(series_raw, d, B0, chi_i, ca, names=raw_names)
        f_dec = _certificate_field(b_dec, d, B0, chi_i, ca if b_dec.shape[-1] >= 12 else 0.0, names=decoded_names)
        e, f = _gate_battery(f_raw, f_dec, gates, w, A, B, dt)
        ee, se = _echo_errors(f_raw[:, 1:], f_dec[:, 1:], dt[1:], gre, se_t, w)
        fl_e = 2.0 * se
        ratio = ee / np.maximum(fl_e, 1e-300)
        i = int(np.argmax(ratio))
        if worst is None or ratio[i] > worst["ratio"]:
            kind, te = _echo_name(i, gre, se_t, 1.0)
            worst = dict(acquisition=kind, TE=float(np.cumsum(dt[1:])[int(te) - 1]), err=float(ee[i]), floor=float(fl_e[i]),
                         ratio=float(ratio[i]), B0=float(B0), theta_deg=float(th))
        err, floor = max(err, e, float(ee.max())), max(floor, f, float(fl_e.max()))
    return dict(err=float(err), floor=float(floor), worst=worst, n_pulses_certified=n_p, n_walkers=int(n_w))


def _battery_pulses(pm):
    """The refocusing pulses of the battery's CPMG train for a path channel: the depth its envelope certifies
    (``max_refocus_pulses``), and one -- the spin echo every battery carries -- where it states none or none at all."""
    depth = pm.get("max_refocus_pulses")
    return 1 if depth is None else max(1, int(depth))


def _susc_path_bloch_fidelity(series_raw, arrays, pm, gm, env, *, raw_names, h, w=None, chi=None, n_sub=8000):
    """Certify the field channel ON THE VECTOR-BLOCH PATH -- the primary consumer -- on a raw subset: the scalar gate in
    :func:`_susc_path_fidelity` integrates the right quantity but does not exercise the Bloch operator, where the RF
    rotations do NOT commute with the field's z-precession and relaxation interleaves between pulses. This drives
    ``replay_bloch`` (no gradient: the positions do not enter) on the walk's read intervals (``h``, ``series_raw`` as
    :func:`_susc_path_fidelity` takes it) with the STORED channel decoded there against the walk's own reads, at spin
    echo and at the CPMG train the pack advertises, against the split-half floor OF THAT SUBSAMPLE."""
    from dmipy_analytic.constants import GAMMA
    from .trajectories import replay_bloch
    series_raw = np.asarray(series_raw, np.float64)
    k = int(min(n_sub, series_raw.shape[0]))
    series_raw = series_raw[:k]
    n_t = series_raw.shape[1]
    pos = np.broadcast_to(np.zeros((1, 1, 3)), (k, n_t, 3))  # no gradient: the positions are never read
    dt = float(h); TE = (n_t - 1) * dt
    w = np.ones(k) if w is None else np.asarray(w, np.float64)[:k]
    b_dec, decoded_names = _certificate_field_samples(arrays, pm, n_t, k)
    chi_i, ca = chi if chi is not None else _field_scale(env)
    if not gm.get("has_aniso"):
        ca = 0.0
    n_p = _battery_pulses(pm)

    def rf_train(npul):
        ev = [RFEvent(0.0, 90.0, 'Mz→Mxy')]
        for j in range(npul):
            ev.append(RFEvent((j + 0.5) * TE / npul, 180.0, 'refocus', axis_deg=90.0))
        return ev

    G0 = np.zeros((1, n_t, 3))                       # b=0 isolates the susceptibility physics

    def sig(field, rf, idx=None):
        f = field if idx is None else field[idx]
        p = pos if idx is None else pos[idx]
        ww = w if idx is None else w[idx]
        out = replay_bloch(p, dt, G0, dt, rf, T2=None, T1=None, extra_phase_per_step=GAMMA * dt * f, weights=ww)
        a = np.asarray(out[0] if isinstance(out, tuple) else out)
        return float(complex_abs(a.ravel()[-1]))

    perm = np.random.RandomState(0).permutation(k); A, B = perm[:k // 2], perm[k // 2:]
    err = floor = 0.0
    B0 = _cx.envelope_B0_max(env)           # one field strength, the certified largest: the tier scales linearly in B0
    for th in (env.get("theta_deg") or [90]):
        t = np.deg2rad(float(th)); d = [np.sin(t), 0.0, np.cos(t)]
        f_raw = _certificate_field(series_raw, d, B0, chi_i, ca, names=raw_names)
        f_dec = _certificate_field(b_dec, d, B0, chi_i, ca if b_dec.shape[-1] >= 12 else 0.0, names=decoded_names)
        for npul in (1, n_p):
            rf = rf_train(npul)
            sr = sig(f_raw, rf)
            err = max(err, abs(sig(f_dec, rf) - sr))
            floor = max(floor, abs(sig(f_raw, rf, A) - sig(f_raw, rf, B)))
    return dict(err=float(err), floor=float(floor), n_pulses=n_p, n_walkers=k)


def _split_halves(n):
    """The two halves of ``n`` walkers the contact tier's split-half floor compares: a fixed permutation (seed 0)
    cut at ``n // 2``."""
    perm = np.random.RandomState(0).permutation(n)
    return perm[:n // 2], perm[n // 2:]


def _split_half_spread(s, w, A, B):
    """``|<s>_A - <s>_B|``: the spread of the ``w``-weighted mean of the per-walker reading ``s`` between the halves ``A``
    and ``B``."""
    wmean = lambda idx: float(np.sum(w[idx] * s[idx]) / np.sum(w[idx]))
    return abs(wmean(A) - wmean(B))


def _surface_reading(arrays, meta, rho2_over_D, gate=None, dt_gate=None):
    """The gated surface log-weight of every walker, :func:`~dmipy_sim.replay.compression.surface_logweight_bridge`'s
    formula (the reader's, ``(rho2 / D) ((e - a) <chi>_T + sum_k beta_k W_k)``) with the band sum taken in a fixed order
    (:func:`~dmipy_sim.math.portable.ordered_matmul`) in place of a BLAS product, whose bits move with the CPU's kernel.
    The certificate's per-walker sums and the contact layout read it, so their bits are every machine's; it is the
    reader's reading to the last few bits."""
    a = np.asarray(arrays["blt_start"], np.float64); e = np.asarray(arrays["blt_endpoint"], np.float64)
    if gate is None:
        return float(rho2_over_D) * (e - a)
    T = float(meta["T"])
    chi = np.asarray(gate, np.float64).reshape(-1)
    if chi.size < 2:
        raise ValueError(f"a gate needs at least two samples (the last is the readout, held over nothing); got {chi.size}")
    Gc, lo, hi, _ = _r_compression._window_pieces(chi[None, :-1, None], dt_gate, T, 0.0)
    g = Gc[0, :, 0]
    C = _r_compression.bridge_bands(arrays, meta); K = C.shape[1]
    om = np.pi * np.arange(1, K + 1) / T
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    Wc = np.sqrt(2.0 / T) * (g[:, None] * 2.0 * np.cos(np.outer(mid, om)) * np.sin(np.outer(half, om))).sum(axis=0)
    return float(rho2_over_D) * ((e - a) * float((g * (hi - lo)).sum()) / T + ordered_matmul(C, Wc))


def _surface_terms_walk_free(endpoint, bands, arrays, meta, env, *, T, h, D, w=None, quadrature=0.0, gates=None, blocks=None):
    """The contact tier's WALK-FREE certificate (RPK.md 9.4 rule 4, 9.5.5): the surface-weighted signal ``<exp((rho2 /
    D) int chi dB)>`` at every ``rho2`` of the envelope's ``rho2_list`` under the transverse on-time gates ``gates``
    (``(n_s,)`` arrays on the block grid; default :func:`_surface_gates`, the battery's), read from the STORED bridge
    (:func:`~dmipy_sim.replay.compression.surface_logweight_bridge` on the pack's own arrays) against the same reading
    of the walk's float ``bands``, every band the walk accumulated: the container's quantisation of the surface rows
    (the stored bands against the walk's float bands of the stored count) and the truncation of the bands the pack
    does not store (those against all of ``bands``; zero when it stores them all), plus the local time's quadrature
    term ``quadrature`` (``err_quadrature_surface`` of :func:`_derived_certificate`); the floor the coded split-half
    spread of the stored reading. ``(err, floor, quantisation, truncation, quadrature, rho2_list)``, the largest over
    the rows; no raw path is read. ``sums`` is the contact record (:func:`contact_quantisation_sums`) per (voxel, pool)
    block of ``blocks`` = ``(keys, index, grid_meta)`` (:func:`contact_blocks`; one block when ``None``), ``signal_se``
    its ``F_measured`` (:func:`contact_signal_se`) and ``reading_se`` the same of the float reading."""
    n = int(np.asarray(endpoint).shape[0])
    w = np.ones(n) if w is None else np.asarray(w, np.float64)
    rhos = _cx.envelope_rho2_list(env)
    n_s = int(round(float(T) / float(h))) + 1
    bands = np.asarray(bands, np.float64)
    K_s = _r_compression.c2_bands_K(arrays, meta)
    if K_s > bands.shape[1]:
        raise ValueError(f"the pack stores {K_s} contact bands; the walk's float bands given are {bands.shape[1]}")
    float_of = lambda b: _cx.encode_boundary_bands(np.zeros(n, np.float32), np.asarray(endpoint, np.float32), b,
                                                   T=float(T), dtype=np.float64, container=None)
    exact, meta_x = float_of(bands[:, :K_s])
    full = float_of(bands) if K_s < bands.shape[1] else None
    A, B = _split_halves(n)
    wmean = lambda x, idx: float(np.sum(w[idx] * x[idx]) / np.sum(w[idx]))
    trunc = floor = 0.0
    residuals, readings, stored, rows = [], [], [], []
    gate_list = [None] + (_surface_gates(n_s) if gates is None else list(gates))
    for rho in rhos:
        r = rho / float(D)
        for g_i, gate in enumerate(gate_list):
            s_dec = portable_exp(np.asarray(_surface_reading(arrays, meta, r, gate, h), np.float64))
            s_x = portable_exp(np.asarray(_surface_reading(exact, meta_x, r, gate, h), np.float64))
            residuals.append(s_dec - s_x)                     # the container's change of each walker's surface reading
            readings.append(s_x)                              # the walk's float reading
            stored.append(s_dec)                              # the pack's stored reading, what its floor is of
            rows.append(dict(rho2=float(rho), gate=g_i))
            if full is not None:
                s_f = portable_exp(np.asarray(_surface_reading(full[0], full[1], r, gate, h), np.float64))
                trunc = max(trunc, abs(wmean(s_x, slice(None)) - wmean(s_f, slice(None))))
            floor = max(floor, _split_half_spread(s_dec, w, A, B))
    stack = lambda xs: np.stack(xs, axis=1) if xs else np.zeros((n, 0))
    keys, index, grid_meta = (None, None, None) if blocks is None else blocks
    sums = contact_quantisation_sums(stack(residuals), stack(stored), w, rows, keys=keys, index=index, grid=grid_meta)
    quant = contact_quantisation_error([sums])
    return dict(err=float(quant + trunc + float(quadrature)), floor=float(floor), quantisation=float(quant),
                truncation=float(trunc), quadrature=float(quadrature), n_walkers=n, rho2_list=rhos, sums=sums,
                signal_se=contact_signal_se(sums),
                reading_se=contact_signal_se(contact_quantisation_sums(stack(residuals), stack(readings), w, rows)))


#: The per-walker sums a contact record keeps per (voxel, pool) block and battery row, of the change ``x`` of the surface
#: reading (``change``) and of the stored reading ``s`` itself (``signal``): ``sum w v``, ``sum w^2 v``, ``sum w^2 v^2``.
_CONTACT_SUM_KEYS = ("weighted_sum", "weighted_sq_sum", "weighted_sq_sq_sum")


def contact_blocks(starts, pools, grid, *, cell_wide, n):
    """The (voxel, pool) blocks a contact record keeps its sums in: ``(keys, index)``, ``keys`` ``(n_blocks, 4)`` the
    sorted distinct ``(i, j, k, pool)`` of the walkers and ``index`` ``(n_walkers,)`` each walker's row of ``keys``.
    The voxel is the walker's start (``starts``, m, the walk's first endpoints) binned on ``grid`` -- ``(0, 0, 0)`` for
    every walker of a cell-wide grid, ``(-1, -1, -1)`` for a start outside it -- and the pool its pool at the walk's
    start (``pools``; 0 for every walker when ``None``). These are the cells a merge renormalises its walkers' weights
    in (:func:`union_weights`), so a block's walkers are scaled alike and its sums scale exactly. ``n`` is the walker
    count (``starts`` may be ``None`` cell-wide)."""
    pools = None if pools is None else np.asarray(pools)
    n = int(n)
    if cell_wide:
        ijk = np.zeros((n, 3), np.int64)
    else:
        ijk, inside = grid.bin(np.asarray(starts, np.float64))
        ijk = np.where(np.asarray(inside)[:, None], np.asarray(ijk, np.int64), -1)
    pid = np.zeros(n, np.int64) if pools is None else (pools if pools.ndim == 1 else pools[:, 0]).astype(np.int64)
    keys, index = np.unique(np.column_stack([ijk, pid]), axis=0, return_inverse=True)
    return keys.astype(np.int64), np.asarray(index).reshape(-1)


def contact_quantisation_sums(residual, signal, w, rows, *, keys=None, index=None, grid=None):
    """The sums a shard records for its contact certificate, per (voxel, pool) BLOCK (:func:`contact_blocks`: ``keys``
    and each walker's ``index``; one block of every walker when not given) and battery row (one ``rho2`` (m/s) and gate
    of :func:`_surface_terms_walk_free` each, ``rows``), over the block's walkers with their weights ``w``: ``weight`` =
    ``sum w``, ``weight_sq`` = ``sum w^2``, and of each walker's change ``x`` of the surface reading (``residual``: the
    stored bridge's ``exp`` against the walk's float bands', ``exact * expm1(shift)``) and of its stored reading ``s``
    (``signal``, of ``v = s - 1``: the standard error does not move with the offset and its sums cancel less) the sums
    ``sum w v``, ``sum w^2 v`` and ``sum w^2 v^2`` (``change`` and ``signal``). Sums add, and a
    block's walkers are weighted alike by any merge (:func:`union_weights`), so the union's sums are the blocks' scaled
    by the merge's factor and added (:func:`merge_contact_sums`): the union's mean change and its signal's plug-in
    standard error are exact (:func:`contact_quantisation_stats`, :func:`contact_signal_se`). ``residual`` and
    ``signal`` are ``(n_walkers, n_rows)``, dimensionless; ``grid`` the meta of the grid the blocks are binned on
    (``None`` cell-wide)."""
    x = np.asarray(residual, np.float64)
    d = np.asarray(signal, np.float64) - 1.0                # the reading's deficit: the se is shift-free, and its sums cancel less
    w = np.asarray(w, np.float64)
    n = x.shape[0]
    if keys is None:
        keys, index = np.zeros((1, 4), np.int64), np.zeros(n, np.int64)
    B = len(keys)
    add = lambda v: _block_sum(v, index, B)
    lists = lambda a: np.asarray(a, np.float64).tolist()
    return dict(rows=[dict(r) for r in rows], blocks=dict(keys=np.asarray(keys, np.int64).tolist(), grid=grid),
                weight=lists(add(w)), weight_sq=lists(add(w * w)),
                change={k: lists(add(v)) for k, v in zip(_CONTACT_SUM_KEYS, (w[:, None] * x, (w * w)[:, None] * x, (w * w)[:, None] * x * x))},
                signal={k: lists(add(v)) for k, v in zip(_CONTACT_SUM_KEYS, (w[:, None] * d, (w * w)[:, None] * d, (w * w)[:, None] * d * d))})


def _block_sum(v, index, B):
    """``v`` (per walker, first axis) summed into the ``B`` blocks of ``index``, in float64 one walker at a time in walker
    order (``np.add.at`` is an unbuffered sequential loop): the order is fixed and no SIMD width changes it. The terms are
    the contact readings of :func:`portable_exp`, whose bits are the CPU's own nowhere, so the record is the same bytes on
    every machine."""
    v = np.asarray(v, np.float64)
    out = np.zeros((B,) + v.shape[1:])
    np.add.at(out, index, v)
    return out


def _sum_arrays(sums, factors=None):
    """The record's arrays: ``weight`` / ``weight_sq`` ``(B,)`` and each of ``change`` / ``signal``'s sums ``(B, R)``, block
    ``b``'s weights scaled by ``factors[b]`` (its ``sum w`` terms by the factor, its ``sum w^2`` terms by its square)."""
    B = len(sums["weight"])
    f = np.ones(B) if factors is None else np.asarray(factors, np.float64).reshape(B)
    R = len(sums["rows"])
    arr = lambda v: np.asarray(v, np.float64).reshape(B, R)
    out = dict(weight=np.asarray(sums["weight"], np.float64) * f, weight_sq=np.asarray(sums["weight_sq"], np.float64) * f * f)
    for part in ("change", "signal"):
        out[part] = {k: arr(sums[part][k]) * (f if k == "weighted_sum" else f * f)[:, None] for k in _CONTACT_SUM_KEYS}
    return out


def merge_contact_sums(records, factors=None):
    """The union of contact records (:func:`contact_quantisation_sums`, one per shard, on the same battery rows and the
    same block grid): record ``i``'s block ``b`` scaled by ``factors[i][b]`` (the merge's weight of the block's walkers
    over the record's own; 1 by default), and the blocks of one ``(i, j, k, pool)`` added. The result is again a record
    per block, so a merged pack merges again."""
    rows, grid = records[0]["rows"], records[0]["blocks"]["grid"]
    for r in records[1:]:
        if r["rows"] != rows:
            raise ValueError(f"the shards' contact sums are on different battery rows: {rows!r} vs {r['rows']!r}")
        if json.dumps(r["blocks"]["grid"], sort_keys=True) != json.dumps(grid, sort_keys=True):
            raise ValueError("the shards' contact sums are binned on different voxel grids")
    parts = [_sum_arrays(r, None if factors is None else factors[i]) for i, r in enumerate(records)]
    keys_all = np.concatenate([np.asarray(r["blocks"]["keys"], np.int64).reshape(-1, 4) for r in records])
    keys, index = np.unique(keys_all, axis=0, return_inverse=True)
    index = np.asarray(index).reshape(-1)
    B = len(keys)
    cat = lambda get: _block_sum(np.concatenate([get(p) for p in parts]), index, B)
    lists = lambda a: np.asarray(a, np.float64).tolist()
    return dict(rows=[dict(r) for r in rows], blocks=dict(keys=keys.tolist(), grid=grid),
                weight=lists(cat(lambda p: p["weight"])), weight_sq=lists(cat(lambda p: p["weight_sq"])),
                **{part: {k: lists(cat(lambda p, part=part, k=k: p[part][k])) for k in _CONTACT_SUM_KEYS} for part in ("change", "signal")})


def _row_stats(sums, part):
    """``(mean, se)`` per battery row of ``part`` (``"change"`` or ``"signal"``) of a contact record, over all its
    blocks: the weighted mean and its plug-in standard error ``sqrt(sum w^2 (v - mean)^2) / sum w``."""
    a = _sum_arrays(sums)
    W = float(ordered_sum(a["weight"]))
    if not W > 0.0:
        raise ValueError("contact sums of zero weight carry no mean")
    t = {k: ordered_sum(v) for k, v in a[part].items()}
    m = t["weighted_sum"] / W
    var = t["weighted_sq_sq_sum"] - 2.0 * m * t["weighted_sq_sum"] + m * m * float(ordered_sum(a["weight_sq"]))
    return m, np.sqrt(np.maximum(var, 0.0)) / W


def contact_quantisation_stats(sums):
    """``(mean, se)`` per row of :func:`contact_quantisation_sums`: the weighted mean change of the surface reading and its
    standard error, ``sqrt(sum w^2 (x - mean)^2) / sum w``, over every block of the record."""
    return _row_stats(sums, "change")


def contact_signal_se(sums):
    """``F_measured`` of a contact record: the largest over the battery's rows of the plug-in standard error of the
    weighted mean of the stored surface reading, ``sqrt(sum w^2 (s - s_bar)^2) / sum w`` -- exact from the summed sums,
    so a merge's is its union's own, and stable where one split-half draw of the floor is not."""
    _, se = _row_stats(sums, "signal")
    return float(np.max(se)) if se.size else 0.0


def contact_quantisation_error(records, factors=None):
    """The contact container's certified quantisation of a union of records: the largest over the battery's rows of
    ``|the union's mean change of the surface reading|`` (:func:`merge_contact_sums`, :func:`contact_quantisation_stats`)."""
    m, _ = contact_quantisation_stats(merge_contact_sums(records, factors) if len(records) > 1 or factors is not None else records[0])
    return float(np.max(np.abs(m))) if m.size else 0.0


def _floor_envelope(fids, env, ids, *, stated):
    """The settings the floor of shards with fidelity records ``fids`` (their pack ``ids``) is read under. ``stated``
    are the caller's own (``merge_packs(envelope=...)``), which are ``env`` as given. Otherwise ``env`` with the
    battery the shards state (``fidelity.battery``, which all of them state alike): a shard that states none is refused
    by name, since its floor was measured on a battery the pack does not name."""
    if stated:
        return env
    for i, (f, id_) in enumerate(zip(fids, ids)):
        if f.get("battery") is None:
            raise ValueError(f"shard {i} ({id_!r}) does not state the battery its floor was measured on (fidelity.battery); the floor of a union is "
                             "read on one stated battery. Rebuild the shard with the current build_replay_pack, or pass the battery in merge_packs(envelope=...)")
    if any(f["battery"] != fids[0]["battery"] for f in fids[1:]):
        raise ValueError("the shards state different batteries (fidelity.battery): the floor of their union is read on one")
    return dict(env, **fids[0]["battery"])


def _window_view(pk, i, n_windows):
    """Window ``i`` of the windowed pack ``pk`` as the one-window pack it was built as, for the readers of a shard's
    coefficients (:func:`_union_floor`, :func:`_union_surface_floor`): its tensors (window 0's under the channel names, window
    ``i``'s under ``s{i}/``, the walk's shared tensors once), its block grid and its metadata."""
    base = {k: v for k, v in pk.arrays.items() if not re.match(r"s\d+/", k)}
    own = {k.split("/", 1)[1]: v for k, v in pk.arrays.items() if k.startswith(f"s{i}/")}
    return types.SimpleNamespace(arrays=dict(base, **own), meta=pk.meta, substrate=pk.substrate, dt=pk.dt, n_t=(int(pk.n_t) - 1) // int(n_windows) + 1,
                                 window=int(i))


def _union_window_fidelity(fids, pks, w, n, env, device, *, ids, stated, contact_index=None, renormalised=False):
    """The certificate of the union of shards ``pks`` (one window of each, or whole packs; in walker order; ``fids`` their
    fidelity records, ``n`` their walker counts) as one pack, under the weights ``w``: the errors the largest over
    the shards (bias bounds); the floor the union's own (:func:`_union_floor`), with the contact tier's walk-free
    ``floor_surface`` re-read from the union's stored reading (:func:`_union_surface_floor`) and the floors a build measures
    on a raw subset (a measured ``floor_surface``, ``floor_susc_path``, ``floor_susc_bloch``) the largest shard's;
    ``floor_max`` the maximum of them, ``per_family`` (floor exact, error the largest shard's), ``noise_floor`` and
    ``floor_quantisation`` (the codec's ``eps`` at the union's ``n_eff``), the floors rounded as a built pack's are
    (:func:`_round_certificate`). ``ids`` are the shards' pack ids and ``stated`` whether the caller stated the settings
    (:func:`_floor_envelope`). ``contact_index`` is each shard's walkers' row of its contact record's blocks
    (:func:`_contact_block_index`), by which the contact certificate is merged exactly (:func:`_contact_block_factors`)."""
    fid = {k: v for k, v in fids[0].items() if k != "per_voxel"}     # the union's voxel census is certified separately
    if isinstance(fid.get("terms"), dict):
        fid["terms"] = dict(fid["terms"])
        field_roundoff = combine_roundoff([(f.get("terms") or {}).get("field_roundoff") for f in fids], windows=False,
                                          renormalised=renormalised)
        if field_roundoff is None:
            fid["terms"].pop("field_roundoff", None)
        else:
            fid["terms"]["field_roundoff"] = field_roundoff
    for key in ("err_max", "err_surface", "floor_surface", "floor_susc_path", "floor_susc_bloch"):
        vals = [f.get(key) for f in fids]
        if all(v is not None for v in vals):
            fid[key] = float(max(vals))
    fenv = _floor_envelope(fids, env, ids, stated=stated)
    term = _merged_field_term(fids, pks, fenv)
    fx = _union_floor(pks, w, fenv, device=device)
    if all(f.get("surface_certified") == "walk_free" for f in fids) and all(f.get("surface_rho2_list") for f in fids):
        fid["floor_surface"] = _union_surface_floor(pks, w, fids[0]["surface_rho2_list"], fids[0]["bounds_diffusivity"])
    if all(f.get("surface_quantisation_sums") is not None for f in fids):
        # each shard's block sums at the merge's weights: a merge weights a (voxel, pool) block's walkers alike, so the
        # block's factor scales its sums exactly and the union's certificate is the merged pack's own
        if contact_index is None:
            raise ValueError("the merge of contact sums needs each shard's walkers' blocks (contact_index)")
        own = [np.asarray(pk.arrays["spin_weights"], np.float64) if "spin_weights" in pk.arrays else np.ones(m)
               for pk, m in zip(pks, n)]
        factors = _contact_block_factors([f["surface_quantisation_sums"] for f in fids], contact_index, w, n, own, ids=ids)
        certify_contact_assembly(fid, fids, factors=factors, where=f"the merge of {len(fids)} shards")
        fid["surface_quantisation_weights"] = "exact"
    fid["floor_max"] = float(max([fx["floor_max"]] + [fid[k] for k in ("floor_surface", "floor_susc_path", "floor_susc_bloch") if fid.get(k) is not None]))
    fid["noise_floor"] = fx["noise_floor"]
    if all(f.get("per_family") for f in fids):
        fid["per_family"] = {fam: dict(err_max=float(max(f["per_family"][fam]["err_max"] for f in fids)), floor_max=fx["per_family"][fam])
                             for fam in fx["per_family"]}
    else:
        fid.pop("per_family", None)
    if term is not None:           # the field container term is the worst block's own (a bias of the merged table, never the first shard's)
        _restate_field_container(fid, fids, term, w, n)
    if all(f.get("floor_quantisation") is not None for f in fids):         # eps / sqrt(n_eff): the codec's eps (the worst shard's) at the union's n_eff
        eps = max(float(f["floor_quantisation"]) * np.sqrt(float(w_.sum() ** 2 / (w_ ** 2).sum())) for f, w_ in zip(fids, np.split(w, np.cumsum(n)[:-1])))
        if term is not None:                                                # the field's phase in each shard's eps is replaced by the worst block's
            eps = max(np.sqrt(max(float(f["floor_quantisation"]) ** 2 * float(w_.sum() ** 2 / (w_ ** 2).sum()) - 2.0 * float(f["err_quantisation_field"]), 0.0)
                              + 2.0 * term[1]) for f, w_ in zip(fids, np.split(w, np.cumsum(n)[:-1])))
        fid["floor_quantisation"] = float(eps / np.sqrt(fx["n_eff"]))
        fid["floor_total_max"] = float(fid["floor_max"]) + fid["floor_quantisation"]
    fid.update(_round_certificate({k: fid[k] for k in ("floor_max", "noise_floor", "floor_surface", "floor_quantisation", "floor_total_max", "per_family")
                                   if k in fid}))
    if "err_max" in fid:
        fid["within_2x_floor"] = bool(fid["err_max"] <= 2.0 * fid["floor_max"])
    return fid


def _restate_field_container(fid, fids, term, w, n):
    """Write the field container term ``term = (eps, bias)`` of a merged pack into ``fid`` and move every certificate row
    that carries it: a shard's row is its field-free part (``row - err_quantisation_field``, the field's term being a
    constant added to every measurement) plus the union's term, the largest over the shards."""
    qf = float(term[1])
    for key in ("err_max", "err_quantisation", "err_susc_path"):
        if all(f.get(key) is not None for f in fids):
            fid[key] = float(max(float(f[key]) - float(f["err_quantisation_field"]) for f in fids) + qf)
    if all(f.get("per_family") for f in fids):
        fid["per_family"] = {fam: dict(fid["per_family"][fam] if fid.get("per_family") else {},
                                       err_max=float(max(float(f["per_family"][fam]["err_max"]) - float(f["err_quantisation_field"]) for f in fids) + qf))
                             for fam in fids[0]["per_family"]}
    fid["err_quantisation_field"] = qf


def _contact_block_index(pk, sums):
    """Each walker's row of the blocks of the contact record ``sums`` of pack ``pk`` (a shard, or a merged pack), binned
    as the record's writer binned them (:func:`contact_blocks`: the walk's starts and start pools -- the pack's window
    0 -- on the record's grid, cell-wide when it states none). Refused by name when a walker falls in a block the record
    does not hold."""
    if "blocks" not in sums:
        raise ValueError(f"pack {pk.meta.get('id')!r}: its surface_quantisation_sums predate the per-block sums; rebuild it with "
                         "the current build_replay_pack")
    grid_meta = sums["blocks"]["grid"]
    n = int(pk.meta["walk_params"]["n_walkers"])
    if grid_meta is None:
        keys, index = contact_blocks(None, _start_pool(pk.arrays, pk.meta), None, cell_wide=True, n=n)
    else:
        from dmipy_replay.phantom.grid import Grid
        keys, index = contact_blocks(_r_compression.position_starts(pk.arrays), _start_pool(pk.arrays, pk.meta),
                                     Grid.from_meta(grid_meta), cell_wide=False, n=n)
    rec = {tuple(int(v) for v in k): i for i, k in enumerate(sums["blocks"]["keys"])}
    missing = [tuple(int(v) for v in k) for k in keys if tuple(int(v) for v in k) not in rec]
    if missing:
        raise ValueError(f"contact_sums_inexact: pack {pk.meta.get('id')!r} has walkers in the block (i, j, k, pool) = "
                         f"{missing[0]} that its contact record (fidelity.surface_quantisation_sums) does not hold")
    return np.array([rec[tuple(int(v) for v in k)] for k in keys], np.int64)[index]


def _contact_block_factors(records, index, w, n, own, *, ids):
    """Per shard the factor of each block of its contact record: the merge's weight of the block's walkers over the
    record's (``sum w_merged / sum w_own``; 0 for a block of zero weight). Exact only when the merge scales the block's
    walkers alike (``w_merged = factor x w_own`` per walker, to the float32 storage of the weights), which every merge
    does since a block is a (voxel, pool) cell of :func:`union_weights`; a block it does not scale alike is refused by
    name (``contact_sums_inexact``), never approximated."""
    parts = np.split(np.asarray(w, np.float64), np.cumsum(n)[:-1])
    out = []
    for rec, idx, p_, o_, id_ in zip(records, index, parts, own, ids):
        B = len(rec["weight"])
        W = np.asarray(rec["weight"], np.float64)
        Wm = _block_sum(p_, idx, B)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(W > 0.0, Wm / W, 0.0)
        if not np.allclose(p_, o_ * f[idx], rtol=1e-5, atol=0.0):
            b = int(np.argmax(np.abs(p_ - o_ * f[idx])))
            raise ValueError(f"contact_sums_inexact: the merge weights the walkers of shard {id_!r}'s block "
                             f"{rec['blocks']['keys'][int(idx[b])]} unalike ({p_[b]:.6g} against {o_[b] * f[idx[b]]:.6g}); its "
                             "contact sums cannot be scaled to the merge exactly")
        out.append(f)
    return out


def _union_surface_floor(pks, w, rhos, D):
    """The coded split-half floor of the contact tier (``floor_surface`` of :func:`_surface_terms_walk_free`) of the
    walkers of shards ``pks`` (in walker order) as one population with the weights ``w``: each shard's stored reading
    at every ``rho2 / D`` and gate, joined, then the spread between the halves of the union."""
    n_s = int(pks[0].n_t); h = float(pks[0].dt)
    n = sum(int(pk.meta["walk_params"]["n_walkers"]) for pk in pks)
    A, B = _split_halves(n)
    w = np.asarray(w, np.float64)
    floor = 0.0
    for rho in rhos:
        r = float(rho) / float(D)
        for gate in [None] + _surface_gates(n_s):
            s_ = np.concatenate([portable_exp(np.asarray(_surface_reading(
                pk.arrays, pk.meta["compression"]["channels"]["boundary_local_time"], r, gate, h), np.float64)) for pk in pks])
            floor = max(floor, _split_half_spread(s_, w, A, B))
    return float(floor)


def _encode_contact(endpoint, bands, container, *, T, h, D, env, w, floor, dtype, trace=None):
    """Encode the contact bridge (endpoint in m, window and block interval in s). A :class:`ContactLayout` (the walk's,
    fixed by :func:`plan_contact_container`) is encoded as it is, never re-selected; an explicit container likewise. A
    derived layout (a standalone pack) meets its signal budget against the contact tier's OWN floor -- the float and
    the coded surface split-half floors, and ``floor`` (the numerical cap ``sigma_star``) when one is given; never the
    position channel's floor, which a contact reading does not share (it is exactly 0 under a b = 0 envelope). The
    surface battery reads the retained bands at each relaxivity in ``env`` (m/s), with optional walker weights ``w``.
    Every number the derived decision compares is computed in CPU-independent arithmetic (:mod:`dmipy_sim.math.portable`),
    so the layout it chooses is the same on every machine. ``trace``, a list when given, receives one record per layout
    tried (``ranges``, ``error``, ``limit``: the comparison as made) and changes nothing else."""
    endpoint = np.asarray(endpoint, np.float32)
    start = np.zeros_like(endpoint)
    if isinstance(container, ContactLayout):
        if container.K != np.shape(bands)[1]:
            raise ValueError(f"the walk's contact layout covers {container.K} bands and this pack stores {np.shape(bands)[1]}: "
                             "plan the layout (plan_contact_container) at the band the shards store")
        return _cx.encode_boundary_bands(start, endpoint, bands, T=T, dtype=dtype, container=_container(container.ranges))
    if not isinstance(container, _cx.DerivedContainer):
        return _cx.encode_boundary_bands(start, endpoint, bands, T=T, dtype=dtype, container=container)

    rhos = np.asarray(_cx.envelope_rho2_list(env), np.float64) / D
    bands = np.asarray(bands, np.float64)
    n, K = bands.shape
    if not np.any(rhos) or K == 0:
        return _cx.encode_boundary_bands(start, endpoint, bands, T=T, dtype=dtype, container=((None, _cx.MIN_BITS),))

    # Integrate the held gate against dB: the gate's jumps read the bands, its mean on-time the linear part.
    gates, projection = _contact_projection(T, h, K)
    dt = np.diff(np.minimum(h * np.arange(gates.shape[1] + 1), T))
    # every product of the layout decision in a fixed order (dmipy_sim.math.portable): its bits, and so the bits it
    # chooses, are the same on every CPU and BLAS
    endpoints = endpoint[:, None] * (ordered_matmul(gates, dt) / T)
    contact = endpoints + ordered_matmul(bands, projection.T)
    # the contact readings in CPU-independent bits (dmipy_sim.math.portable), so the chosen layout is too
    exact = portable_exp(contact[:, :, None] * rhos)
    ungated = portable_exp(endpoint.astype(np.float64)[:, None] * rhos)

    w = np.ones(n) if w is None else np.asarray(w, np.float64)
    A, B = _split_halves(n)
    if np.sum(w[A]) == 0 or np.sum(w[B]) == 0:
        raise ValueError("the derived contact container needs nonzero weight in both halves of the surface floor")

    def spread(signal):
        return float(np.max(np.abs(np.average(signal[A], axis=0, weights=w[A]) -
                                   np.average(signal[B], axis=0, weights=w[B]))))

    endpoint_floor = spread(ungated)
    own_floor = max(endpoint_floor, spread(exact))
    target_floor = own_floor if floor is None else min(float(floor), own_floor)
    sensitivity = np.abs(bands).max(axis=0) * np.abs(projection).max(axis=0) * rhos.max()
    for ranges in _cx.contact_band_containers(sensitivity):
        arrays, meta = _cx.encode_boundary_bands(start, endpoint, bands, T=T, dtype=dtype, container=ranges)
        decoded = _r_compression.bridge_bands(arrays, meta)
        shift = ordered_matmul(decoded - bands, projection.T)[:, :, None] * rhos
        # Rounding contributes at first order to the mean of exp(log-weight). The signed residuals
        # can reinforce or cancel, so test each layout's actual mean change before spending more bits.
        change = portable_expm1(shift)
        error = float(np.max(np.abs(np.average(exact * change, axis=0, weights=w))))
        coded_floor = max(endpoint_floor, spread(exact * (1.0 + change)))
        limit = container.budget * min(target_floor, coded_floor)
        if trace is not None:
            trace.append(dict(ranges=[dict(r) for r in ranges], error=error, limit=float(limit)))
        if error <= limit:
            return arrays, meta
    raise ValueError(f"the derived contact container cannot meet its surface quantisation budget at 16 bits "
                     f"(error {error:g}, budget {limit:g})")


class ContactLayout:
    """The contact channel's container fixed for a WALK (:func:`plan_contact_container`): the band ranges and their
    depths (``ranges``, ``[{"bands": [k0, k1], "bits": b}, ...]`` over the ``K`` stored contact bands), the PLANNED pack
    ``floor_surface`` (``floor``, dimensionless) it was chosen against and the ``budget`` the quantisation is held to,
    as a fraction of the floor: ``F_planned``, the plug-in standard error of the pack's weighted mean surface reading. Passed as ``build_replay_pack(blt_container=)`` to every shard of the walk, which encodes
    with it and never re-selects, so the shards share one container and merge; ``"derived"`` is the standalone pack's
    own selection. ``record`` is the pilot's measurement, kept for the plan's provenance."""

    def __init__(self, ranges, *, floor, K, budget=_cx.BUDGET, record=None):
        self.ranges = [dict(bands=[int(r["bands"][0]), int(r["bands"][1])], bits=int(r["bits"])) for r in ranges]
        if not self.ranges or self.ranges[0]["bands"][0] != 0 or self.ranges[-1]["bands"][1] != int(K) or any(
                a["bands"][1] != b["bands"][0] for a, b in zip(self.ranges, self.ranges[1:])):
            raise ValueError(f"a contact layout's ranges cover the bands 0..{int(K)} without a gap: {self.ranges!r}")
        floor = float(floor)
        if not (np.isfinite(floor) and floor > 0.0):
            raise ValueError(f"a contact layout is held to a positive planned floor_surface; got {floor!r}")
        self.floor, self.K, self.budget = floor, int(K), float(budget)
        self.record = dict(record or {})

    def to_meta(self):
        """The record a shard's certificate carries (``fidelity.contact_layout``)."""
        return dict(rule="walk", ranges=[dict(r) for r in self.ranges], K=self.K, budget=self.budget,
                    planned_floor_surface=self.floor, **({"pilot": dict(self.record)} if self.record else {}))

    @classmethod
    def from_meta(cls, meta):
        """The layout a shard's ``fidelity.contact_layout`` states (``rule = "walk"``)."""
        if meta.get("rule") != "walk":
            raise ValueError(f"fidelity.contact_layout of rule {meta.get('rule')!r} is a standalone pack's own; a walk's layout has rule 'walk'")
        return cls(meta["ranges"], floor=meta["planned_floor_surface"], K=meta["K"], budget=meta["budget"], record=meta.get("pilot"))

    def __eq__(self, other):
        return isinstance(other, ContactLayout) and self.to_meta() == other.to_meta()

    def __repr__(self):
        return f"ContactLayout(ranges={self.ranges}, floor={self.floor:g}, budget={self.budget:g})"


#: The pilot's margin on the mean change of a contact layout, in its standard errors (:func:`plan_contact_container`).
PILOT_SE_MARGIN = 3.0
#: A shard's margin on its mean change before it is refused as a gross misfit, in its own standard errors.
SHARD_SE_MARGIN = 4.0


def _contact_projection(T, h, K):
    """``(gates, projection)``: the surface gates (:func:`_surface_gates`) held on the ``T / h`` block grid and the
    projection ``(n_gates, K)`` of the contact's sine bands onto each gate's integral of ``dB``. The sine bridge is
    pinned at the ends, so only a gate's jumps read its bands."""
    gates = np.asarray(_surface_gates(int(round(T / h)) + 1))[:, :-1]
    jumps = np.diff(gates, axis=1)
    edges = np.flatnonzero(np.any(jumps, axis=0))
    omega = np.pi * np.arange(1, K + 1) / T
    return gates, -np.sqrt(2.0 / T) * ordered_matmul(jumps[:, edges], np.sin(np.outer((edges + 1) * h, omega)))


def plan_contact_container(pilot, *, floor=None, n_walkers=None, envelope=None, battery=None, weights=None,
                           K=None, blt_temporal_K=None, diffusivity=None, budget=_cx.BUDGET):
    """The contact container of a WALK, chosen ONCE on a pilot walk of it (a :class:`~dmipy_sim.coefficient_walk.CoefficientWalk`
    that kept its contact) and passed to every shard as ``build_replay_pack(blt_container=)``: the coarsest layout of
    :func:`compression.contact_band_containers` whose mean change of the surface reading, over the WHOLE battery (every
    ``rho2`` of the envelope's list and every gate of :func:`_surface_terms_walk_free`) and every storage window of the
    pilot, satisfies ``|mean| + PILOT_SE_MARGIN se <= budget x F_planned``. ``F_planned`` is the planned pack's surface
    floor in the form the assembly measures it (:func:`contact_signal_se`): the plug-in standard error of the weighted
    mean surface reading, the largest over the battery's rows -- ``floor`` as given, or the pilot's float reading's,
    scaled to ``n_walkers`` walkers by ``sqrt(n_pilot / n_walkers)``. Exactly one of ``floor`` and ``n_walkers``.
    ``envelope`` / ``battery`` / ``weights`` / ``K`` / ``blt_temporal_K`` / ``diffusivity`` are the build's (the pilot's
    envelope and diffusivity by default). Returns a :class:`ContactLayout`; a pilot no layout up to 16 bits satisfies
    is refused by name. A shard encodes with the layout and refuses only a gross misfit
    (:func:`_refuse_gross_contact_misfit`); the assembly certifies the union against ``budget x min(F_measured,
    F_planned)`` (:func:`certify_contact_assembly`)."""
    if (floor is None) == (n_walkers is None):
        raise ValueError("plan_contact_container takes the planned pack floor_surface (floor=) or the planned walker "
                         "count it is scaled to (n_walkers=), exactly one")
    if pilot.boundary_bands is None:
        raise ValueError("the pilot walk kept no contact (boundary_bands): walk it with the contact tier")
    envelope = pilot.envelope if envelope is None else envelope
    if envelope is None:
        raise ValueError("state the envelope the walk's packs are certified for (envelope=); the pilot carries none")
    env = _cx.certified_envelope(_cx.certificate_settings(envelope, battery), pilot.spec)
    D = float(pilot.diffusivity if diffusivity is None else diffusivity)
    weights = _coefficient_weights(pilot, weights)
    w = np.ones(pilot.n_walkers) if weights is None else np.asarray(weights, np.float64)
    windows = [pilot.window(i) for i in range(int(pilot.n_windows))] if int(pilot.n_windows) > 1 else [pilot]
    T, h = float(windows[0].T), float(windows[0].h)
    if K is None:
        K = min(mode_count(T, envelope.band_hz), pilot.K)
    Kb = int(K if blt_temporal_K is None else blt_temporal_K)
    if Kb > pilot.K:
        raise ValueError(f"the pilot accumulated {pilot.K} contact bands; the layout asks for {Kb}")
    rhos = np.asarray(_cx.envelope_rho2_list(env), np.float64) / D
    data = [(np.asarray(cw.boundary_endpoint)[:, 0], np.asarray(cw.boundary_bands, np.float64)[:, 0, :Kb]) for cw in windows]
    n = pilot.n_walkers
    if floor is None:
        # the planned pack's F at n_walkers: the plug-in standard error of the pilot's float surface reading (the largest
        # over the rows and windows), which falls as 1 / sqrt(n)
        float_reading = [_surface_terms_walk_free(e, b, *_cx.encode_boundary_bands(np.zeros(n, np.float32), np.asarray(e, np.float32), b, T=T,
                                                                                   dtype=np.float64, container=None), env, T=T, h=h, D=D, w=w)
                         for e, b in data]
        F = float(max(r["reading_se"] for r in float_reading) * np.sqrt(n / float(n_walkers)))
    else:
        F = float(floor)
    if not np.any(rhos) or Kb == 0:                    # no relaxivity reads the contact: any depth serves
        return ContactLayout(_cx._group_bits(np.full(Kb, _cx.MIN_BITS)), floor=F, K=Kb, budget=budget,
                             record=dict(pilot_walkers=int(n), criterion=0.0, rule="no_relaxivity"))
    _, projection = _contact_projection(T, h, Kb)
    sensitivity = np.max([np.abs(b).max(axis=0) for _, b in data], axis=0) * np.abs(projection).max(axis=0) * rhos.max()
    limit = float(budget) * F
    for ranges in _cx.contact_band_containers(sensitivity):
        worst = None
        for i, (e, b) in enumerate(data):
            arrays, meta = _cx.encode_boundary_bands(np.zeros(n, np.float32), np.asarray(e, np.float32), b, T=T, dtype=np.float32,
                                                     container=_container(ranges))
            sums = _surface_terms_walk_free(e, b, arrays, meta, env, T=T, h=h, D=D, w=w)["sums"]
            m, se = contact_quantisation_stats(sums)
            crit = np.abs(m) + PILOT_SE_MARGIN * se
            j = int(np.argmax(crit))
            if worst is None or crit[j] > worst["criterion"]:
                worst = dict(criterion=float(crit[j]), mean=float(m[j]), se=float(se[j]), row=dict(sums["rows"][j]), window=i)
        if worst["criterion"] <= limit:
            return ContactLayout(ranges, floor=F, K=Kb, budget=budget,
                                 record=dict(pilot_walkers=int(n), planned_walkers=(None if n_walkers is None else int(n_walkers)), **worst))
    raise ValueError(f"contact_quantisation_over_budget: no contact layout up to 16 bits holds the pilot's mean change of the "
                     f"surface reading within budget x planned floor_surface = {budget:g} x {F:.4g} = {limit:.4g} "
                     f"(at 16 bits |mean| + {PILOT_SE_MARGIN:g} se = {worst['criterion']:.4g} on row {worst['row']}, window "
                     f"{worst['window']}): plan for a larger floor or walk a larger pilot")


def _refuse_gross_contact_misfit(sums, layout, id):
    """A shard encoded with the walk's ``layout`` refuses only a GROSS misfit: a battery row whose mean change of the
    surface reading exceeds ``budget x planned floor + SHARD_SE_MARGIN se_shard``, the shard's own standard error. A
    shard's mean alone may be over the budget by noise; the union is certified at assembly
    (:func:`certify_contact_assembly`)."""
    m, se = contact_quantisation_stats(sums)
    limit = layout.budget * layout.floor + SHARD_SE_MARGIN * se
    excess = np.abs(m) - limit
    if excess.size and np.max(excess) > 0.0:
        j = int(np.argmax(excess))
        raise ValueError(f"contact_quantisation_gross_misfit: shard {id!r} changes the surface reading by {m[j]:.4g} on row "
                         f"{sums['rows'][j]} under the walk's contact layout {layout.ranges}, beyond budget x planned "
                         f"floor_surface + {SHARD_SE_MARGIN:g} se = {layout.budget:g} x {layout.floor:.4g} + {SHARD_SE_MARGIN:g} x "
                         f"{se[j]:.4g} = {limit[j]:.4g}: the layout does not fit this walk; plan it again on a pilot of it")


def _window_records(fid):
    """The certificate records of a pack's storage windows: ``fidelity.windows`` when it has several, else itself."""
    return list(fid["windows"]) if fid.get("windows") else [fid]


def certify_contact_assembly(fid, fids, *, factors=None, where="the assembly"):
    """Certify the contact container's quantisation of a union of shards (a merge, a consolidation) from the per-block
    records the shards state (``surface_quantisation_sums``, :func:`contact_quantisation_sums`; shard ``i``'s block ``b``
    scaled by ``factors[i][b]``, the merge's weight of the block's walkers over the shard's own -- exact, since a merge
    weights a block's walkers alike). Writes into ``fid`` (the union's certificate, one window's) the union's record
    (:func:`merge_contact_sums`), ``err_surface_quantisation`` = the largest over the battery's rows of the union's
    ``|mean change of the surface reading|``, ``err_surface`` restated on it (the shards' largest truncation and
    quadrature beside it), and ``contact_budget = {budget, F_measured, F_planned, bound, limit}``: ``F_measured`` the
    plug-in standard error of the union's weighted mean surface reading (:func:`contact_signal_se`, the largest over the
    rows, exact from the summed sums), ``F_planned`` the floor the walk's layout was planned for (``None`` for a derived
    layout), ``bound`` which of the two is the smaller and ``limit = budget x min(F_measured, F_planned)``. When the
    shards state the walk's layout (or each its derived budget), a union whose quantisation exceeds ``limit`` is refused
    by name (``contact_quantisation_over_budget``): re-walk the walk at the next layout. Shards that record no sums (an
    earlier writer's) are left as the caller had them."""
    sums = [f.get("surface_quantisation_sums") for f in fids]
    if not fids or any(s is None for s in sums):
        return fid
    if any("signal" not in s_ for s_ in sums):
        raise ValueError(f"{where}: a shard's surface_quantisation_sums predate the per-block signal sums; rebuild it with the "
                         "current build_replay_pack")
    summed = merge_contact_sums(sums, factors)
    q = contact_quantisation_error([summed])
    fid["surface_quantisation_sums"] = summed
    fid["err_surface_quantisation"] = q
    if all(f.get(k) is not None for f in fids for k in ("err_surface_truncation", "err_surface_quadrature")):
        fid["err_surface"] = float(q + max(float(f["err_surface_truncation"]) for f in fids)
                                   + max(float(f["err_surface_quadrature"]) for f in fids))
    layouts = [f.get("contact_layout") for f in fids]
    if any(lay is None for lay in layouts):
        return fid
    if len({json.dumps(lay.get("ranges"), sort_keys=True) for lay in layouts if lay["rule"] == "walk"}) > 1 or \
            len({lay["rule"] for lay in layouts}) > 1:
        raise ValueError(f"{where}: the shards state different contact layouts (fidelity.contact_layout); the shards of one "
                         "walk share the layout plan_contact_container chose for it")
    budgets = {float(lay["budget"]) for lay in layouts}
    if len(budgets) > 1:
        raise ValueError(f"{where}: the shards hold the contact quantisation to different budgets {sorted(budgets)}")
    budget = budgets.pop()
    fid["contact_layout"] = dict(layouts[0])
    F_measured = contact_signal_se(summed)
    planned = {float(lay["planned_floor_surface"]) for lay in layouts if lay["rule"] == "walk"}
    if len(planned) > 1:
        raise ValueError(f"{where}: the shards state different planned floors {sorted(planned)} for one layout")
    F_planned = planned.pop() if planned else None
    bound = "planned" if F_planned is not None and F_planned < F_measured else "measured"
    limit = float(budget * (F_planned if bound == "planned" else F_measured))
    fid["contact_budget"] = dict(budget=float(budget), F_measured=float(F_measured), F_planned=F_planned, bound=bound, limit=limit)
    if q > limit:
        m, _ = contact_quantisation_stats(summed)
        j = int(np.argmax(np.abs(m)))
        raise ValueError(f"contact_quantisation_over_budget: {where} changes the surface reading by {m[j]:.4g} on row "
                         f"{summed['rows'][j]}, over budget x min(F_measured, F_planned) = {budget:g} x {limit / budget:.4g} = "
                         f"{limit:.4g} (F_measured {F_measured:.4g}, F_planned "
                         f"{'none' if F_planned is None else format(F_planned, '.4g')}) under the contact layout "
                         f"{layouts[0].get('ranges')}: re-walk the walk at the next layout (plan_contact_container with a "
                         f"larger pilot or a smaller planned floor)")
    return fid


def refuse_uncertified_contact(pack, envelope, where):
    """Refuse by name (``contact_budget_uncertified``) a re-encoding of ``pack``'s contact channel (``where``: a
    continuation's appended windows, a rewindowed pack) under an ``envelope`` (an :class:`Envelope` or certificate
    settings with ``rho2_list``) whose relaxivity is positive: such a re-encoding carries neither the walk's contact
    layout nor the per-block sums an assembly certifies its quantisation from (:func:`certify_contact_assembly`), so no
    budget can be stated for it. A pack without a contact channel, or an envelope without relaxivity, passes."""
    if ((pack.meta.get("compression") or {}).get("channels") or {}).get("boundary_local_time") is None:
        return
    if isinstance(envelope, dict):
        rhos = [float(r) for r in (envelope.get("rho2_list") or ())]   # lab: fallback-ok an envelope that states no list reads no relaxivity
    else:
        rhos = [] if envelope.rho2_max is None else [float(envelope.rho2_max)]
    if any(r > 0.0 for r in rhos):
        raise ValueError(f"contact_budget_uncertified: {where} re-encodes the contact channel of pack {pack.meta.get('id')!r} "
                         f"under an envelope with rho2 up to {max(rhos):g} m/s, without the walk's contact layout or the "
                         "per-block sums its quantisation is certified from; build the walk's packs with "
                         "build_replay_pack(blt_container=plan_contact_container(...)), or re-encode under an envelope with no "
                         "relaxivity")


def _surface_fidelity(raw_boundary, arrays, meta, env, *, h, D, w=None, trace=None):
    """The contact tier's measured certificate (RPK.md 9.4 rule 4) on the raw subset: the surface-weighted signal
    ``<exp((rho2 / D) int chi dB)>`` at every ``rho2`` of the envelope's ``rho2_list`` under the battery's transverse
    on-time gates (:func:`_surface_gates`: the whole window, and a stimulated echo's two transverse quarters; the
    ungated total is the bridge's exact endpoint), from the stored bridge
    (:func:`~dmipy_sim.replay.compression.surface_logweight_bridge`) against the raw block contacts, and the
    split-half floor of the raw reading: ``(err, floor)`` the largest over the rows. Every reading is in
    CPU-independent arithmetic (:mod:`dmipy_sim.math.portable`). ``trace``, a list when given, receives each row's
    ``rho2``, gate index, ``err``, ``floor`` and the raw subset's per-walker log-weight ``raw_reading`` (a mean over the
    walkers absorbs a last bit of one of them) and changes nothing else."""
    raw = np.asarray(raw_boundary, np.float64)                                   # (n_raw, n_blocks + 1): block j's contact at sample j
    n_raw, n_s = raw.shape
    w = np.ones(n_raw) if w is None else np.asarray(w, np.float64)
    rhos = _cx.envelope_rho2_list(env)
    perm = np.random.RandomState(0).permutation(n_raw); A, B = perm[:n_raw // 2], perm[n_raw // 2:]
    wmean = lambda x, idx: float(np.sum(w[idx] * x[idx]) / np.sum(w[idx]))
    err = floor = 0.0
    for rho in rhos:
        r = rho / float(D)
        for g_i, gate in enumerate([None] + _surface_gates(n_s)):
            lw_dec = np.asarray(_surface_reading(arrays, meta, r, gate, h), np.float64)[:n_raw]
            # the gated raw contact summed in a fixed order (a BLAS gemv's bits move with the CPU's kernel)
            lw_raw = r * (raw[:, 1:].sum(1) if gate is None else ordered_matmul(raw[:, 1:], np.asarray(gate, np.float64)[:-1]))
            s_dec, s_raw = portable_exp(lw_dec), portable_exp(lw_raw)
            e_row = abs(wmean(s_dec, slice(None)) - wmean(s_raw, slice(None)))
            f_row = abs(wmean(s_raw, A) - wmean(s_raw, B))
            if trace is not None:
                trace.append(dict(rho2=float(rho), gate=g_i, err=float(e_row), floor=float(f_row), raw_reading=lw_raw))
            err, floor = max(err, e_row), max(floor, f_row)
    return dict(err=float(err), floor=float(floor), n_walkers=int(n_raw), rho2_list=rhos)


def _field_terms(T, h, m, K_c3, qv_field, env, read):
    """The field channel's bounded terms (RPK.md 9.5.5): ``quadrature.field``, half of ``(gamma B0 chi)^2 sum_k g_k^2
    rel(m, omega_k h) QV_f / T`` over the battery's gates (:func:`_battery_gates`, their cosine projections on the
    window) at the envelope's one certified ``B0 chi`` (its largest ``B0`` and its ``chi_max``,
    :func:`compression.envelope_B0_chi_max`), and ``field_read``, half of ``v_read = (gamma
    B0 chi)^2 dt_f^2 (sum_c sqrt(kappa_c QV_c))^2`` (:func:`~dmipy_sim.engine.accumulate.field_read_term`) from ``read`` =
    ``{dt_f, qv_increments, constants, B0, chi}``: the walk's read interval, its read series' quadratic variation per
    channel (the walkers' mean), the trapezoid's constants and the envelope's ``B0`` and the rule's ``chi``
    (:func:`~dmipy_sim.engine.accumulate.field_rule_scale`)."""
    from dmipy_analytic.constants import GAMMA
    n_t = int(round(float(T) / float(h))) + 1
    gates = np.stack(_battery_gates(n_t, max(1, int(K_c3) // 2)))                       # (n_g, n_t) on the block grid
    g = _r_compression.cosine_projection(gates[:, :, None], float(h), float(T), int(K_c3))[:, :, 0]     # (n_g, K_c3)
    k = np.arange(int(K_c3))
    rel = _cx.quadrature_rel(m, h, np.pi * k / float(T))
    B0, chi = _cx.envelope_B0_max(env), _cx.envelope_chi_max(env)
    qv = float(np.sum(qv_field))                                                           # over the components: a bound
    v = (GAMMA * B0 * float(chi)) ** 2 * (g ** 2 * rel[None, :]).sum(axis=1) * qv / float(T)
    term = field_read_term(read["dt_f"], read["qv_increments"], read["B0"], read["chi"], read.get("constants"))
    return dict(quadrature=float(0.5 * v.max()), field_read=float(term), B0=B0, chi=float(chi),
                read=dict(B0=float(read["B0"]), chi=float(read["chi"]), interval_s=float(read["dt_f"]),
                          read_limit_B0_chi_T=_finite_or_none(field_read_limit_B0_chi(read["dt_f"], read["qv_increments"], float(read["floor"]),
                                                                             read.get("constants")))))


# ------------------------------------------------------------------------------------------ the pack from the walk
def build_replay_pack(walk, *, id, license, citation, weights=None, envelope=None, battery=None, K=None, temporal_bandwidth_hz=None,
                      sigma_star=None, planned_floor=None, provenance=None, blt_temporal_K=None, blt_dtype=np.float32,
                      susc_path_K=None, field_container="derived", voxel_grid=None, position_container="derived", blt_container="derived",
                      diffusivity=None, substrate_frame=None, out_path=None, verbose=False, fidelity=None, device="auto",
                      window_T=None, pack_license=None, pack_license_url=None, codec=None, chunk_walkers=None,
                      expected_field_weights=None, sealed_lumen_field=None, weighted_field_plan=None, host_dither=False,
                      link_field=False, field_misread_times_s=None, position_dither=None):
    """Assemble a self-certifying replay pack from a :class:`~dmipy_sim.coefficient_walk.CoefficientWalk`: the bands
    stored as the walk accumulated them, at its ``K`` or a stated smaller band, window by window (RPK.md 4.3), in
    the builder's containers; the contact (C2) in the same form; the occupancy (C1) as the static label or the
    events of a walk whose walkers change pool (RPK.md 9.5.7), the MT bound column likewise; the field (C3) as the
    modes the walk read along the path (``susc_path_K`` a smaller band of the walk's ``K_c3``). There is no other input: a pack is never built from samples.

    A native weighted field requires ``weighted_field_plan``, derived from a pilot with
    :func:`~dmipy_sim.replay.weighted_field.plan_weighted_field` and shared by every shard and window.
    Pass the host container used by that plan as ``field_container``.
    ``expected_field_weights`` can verify the caller's re-derived matrix against the walk's digest.

    ``host_dither=True`` stores the position bands and the field modes with SUBTRACTIVE dither at the same
    containers and bits (:mod:`~dmipy_sim.replay.host_dither`: the ``host_pos`` and ``host_field`` streams of the
    walk's seed, recorded in ``compression.dither`` and ``compression.channels.susc_field_basis.dither``).
    Set ``position_dither=False`` with ``host_dither=True`` to dither only the field. An omitted position flag
    follows ``host_dither`` for callers of the original combined switch.
    ``link_field=True`` links the field's ``aniso_G_{xx,yy,xy}`` to ``iso_P_{xx,yy,xy}`` at ``-1/6`` where the float
    check holds (``susc_field_basis.linked``; :func:`susc_path_encode_modes`). Both are off by default, and the pack
    is then the one this builder wrote before they existed, byte for byte. For a structurally empty magnetic
    sheath, the link check uses the walk's integrated ``iso_local`` before channel selection. If those modes were
    already zeroed, pass ``field_misread_times_s`` (seconds, one value per walker and storage window) from
    :func:`host_dither.misread_times` on the original walk.
    ``sealed_lumen_field`` checks supplied analytic neighbour fields against that matrix. It takes
    positions (m), owning source indices and compact field values, and requires the expected matrix.

    ``license`` is the SOURCE substrate's licence, which a pack never relicenses (RPK.md 10); ``pack_license`` is
    the terms the pack file itself is distributed under, as an SPDX expression, with ``pack_license_url`` where
    its full text lives; absent, the pack is distributed under ``license``.

    **The pack is certified for an envelope** (an :class:`~dmipy_replay.replay.envelope.Envelope`): ``envelope``, else
    the one the walk was walked for (``CoefficientWalk.envelope``, which :func:`~dmipy_sim.walk` sets); a walk that
    carries none with none given is refused by name. The band is the envelope's (#643): ``K = ceil(2 band_hz T)`` per
    window (:meth:`~dmipy_replay.replay.envelope.Envelope.mode_count`), never more than the walk's own ``K``; ``K`` or
    ``temporal_bandwidth_hz`` state fewer bands, and the pack's header then states the band it stores. Nothing is
    searched on the walk: the certificate measures whether the band holds, it does not choose it. The header states the
    envelope (``replay_envelope.acquisition``: ``bound = "envelope"``, ``name``, ``band_hz``, ``G_max``, ``B0_list``, one entry;
    ``replay_envelope.tissue``: ``rho2_over_D_max``, ``chi_max``). A contact channel under an envelope with no
    ``rho2_max`` is stored but serves no surface relaxivity. The flag ``surface_relaxivity`` is true exactly when
    ``rho2_over_D_max`` is positive. Stored contact arrays are declared separately as
    ``compression.channels.boundary_local_time.declared = "present"``. A field channel under an envelope with no
    ``chi_max`` or ``B0_list`` is refused by name.

    ``position_container``, ``blt_container`` and ``field_container`` are the band containers of the position,
    contact and field channels: ``"derived"`` (the default) is :data:`compression.BAND_CONTAINER` for the first two and
    :class:`DerivedFieldContainer` for the field, each derived per pack against the pack's floor. ``None`` selects the
    float container; an explicit ``((upto, bits), ...)`` or :func:`compression.band_curve` list is taken as given.

    The contact channel has two modes, told apart by ``blt_container``. A SHARD of a walk takes the walk's
    :class:`ContactLayout` (:func:`plan_contact_container`, chosen once on a pilot and passed to every shard): it is
    encoded as it is and never re-selected, the certificate records ``fidelity.contact_layout`` (``rule = "walk"``) and
    per battery row the sums of the walkers' change of the surface reading (``fidelity.surface_quantisation_sums``), and
    the shard refuses only a gross misfit (``contact_quantisation_gross_misfit``); the merge or the consolidation of the
    shards certifies the union and refuses one over ``budget x min(F_measured, F_planned)``
    (``contact_quantisation_over_budget``, :func:`certify_contact_assembly`): ``F_measured`` the plug-in standard error
    of the union's weighted mean surface reading, exact from the summed signal sums, and ``F_planned`` the floor the
    layout was planned for; ``fidelity.contact_budget`` records both and which bound. The sums are kept per
    (voxel, pool) block of the walk's starts (:func:`contact_blocks`), so a merge that renormalises the weights per
    block scales them exactly; ``err_max`` of a merged pack stays the largest shard's. A STANDALONE pack takes ``"derived"``: the
    coarsest layout whose mean change of the gated surface reading meets ``budget`` x the contact tier's own split-half
    floor (and ``sigma_star`` when given), recorded as ``fidelity.contact_layout = {"rule": "derived", "budget": ...}``.

    ``battery`` is where the certificate's floors and truncation are read (:func:`compression.default_battery` when
    None): waveform shapes and b values, and ``theta_deg``, the field directions. The contact tier is read at
    :data:`compression.RHO2_READ_FRACTIONS` of the envelope's ``rho2_max``; a pack with a contact channel states its
    ``rho2_max`` as ``replay_envelope.tissue.rho2_over_D_max`` (over the walk's ``D``), and a replay beyond it is refused.

    ``sigma_star`` is the numerical cap the codec is derived at and ``planned_floor`` the Monte-Carlo floor the walker
    count was planned for; given together, the certificate states each against its own quantity (``target_floor`` =
    ``sigma_star`` against ``err_max``, ``planned_floor`` against ``floor_max``, ``meets_numerical_cap``,
    ``meets_planned_floor``) and ``meets_target`` is true when both hold. ``floor_max`` is a standard error
    (the battery maximum, over measurements, of the standard error of the weighted mean signal;
    ``floor_estimator`` names it), the same quantity as ``planned_floor``.

    ``fidelity`` is what the pack certifies (RPK.md 9.4 rule 4): ``"derived"`` (the default), the walk-free
    certificate (:func:`_derived_certificate`: the truncation from the free band variances, the block quadrature
    ``rel(m, h) x QV`` per channel, the field read's term, the container's quantisation, the float32 rounding, the
    coded split-half floors; the field channel's pilot error beside them), or ``"measured"``, which also replays the
    battery on the walk's raw subset against its own coefficients -- the positions, and the field channel on the
    scalar gates and on the vector-Bloch path (:func:`_susc_path_bloch_fidelity`) -- and is refused by name on a walk
    that kept none. The raw subset is joined by straight lines between block ends, which add an error of their own at
    strong weighting: a ``"measured"`` truncation usually overstates; ``"derived"`` does not have it. ``voxel_grid``
    (a :class:`~dmipy_replay.phantom.Grid`, substrate-attached) adds the per-voxel
    certificate a partition needs (:func:`voxel_floor_coded`). Each window is certified on the walk's starting
    voxels and pools, and the pack stores ONE voxel table bounded over all the windows
    (:func:`_combine_window_certificates`): per (voxel, pool) the walkers of the one census, the largest floor over
    the windows and the summed error, with ``fidelity.per_voxel`` the summary of that stored table. If
    ``voxel_grid`` is omitted, the same measurement uses one substrate-attached voxel spanning the domain.
    It stores the real starting pool labels and a ``voxel_certificate`` tensor, without ``scope``. An occupied
    row with fewer than two walkers is counted in ``thin_voxels`` and has no measured floor. The coded measurement
    leaves the per-pool codec-error column unknown. The cell summary uses the pack-wide floor when it exceeds the measured maximum, which is then stated in
    ``floor_max_measured``. The separate ``scope="whole_cell"`` declaration is for pack operations without a
    comparable per-pool table. Its label 0 represents all pools pooled.
    ``codec`` is how the band ranges of the integer containers
    are stored: ``None`` (the default), the fixed-width container, or ``"bitshuffle-zlib"``, every range as zigzag integers
    bit-transposed in blocks and deflated per chunk of ``chunk_walkers`` walkers (a power of two, REQUIRED with a codec and
    refused without one; 4096 is the registry's recommendation), the codec and the chunk size recorded in each range's
    ``container`` entry (:func:`dmipy_replay.replay.codec.encode_ranges`). The decoded integers, the scales and the certificate are
    the fixed-width container's. ``device`` runs the coded floors on the JAX device
    (``"auto"``: when it is a GPU). Returns a :class:`~dmipy_replay.replay.replay.ReplayPack`; writes it to
    ``out_path`` if given.
    """
    from dmipy_replay.replay import codec as _codec
    if codec is None and chunk_walkers is not None:
        raise ValueError("chunk_walkers belongs to a codec: state codec= as well, or leave chunk_walkers out")
    if codec is not None:
        if codec not in _codec.CODECS:
            raise ValueError(f"codec must be None or one of {_codec.CODECS}, got {codec!r}")
        if chunk_walkers is None:
            raise ValueError(f"codec={codec!r} needs chunk_walkers= (a power of two; 4096 is recommended)")
        if int(chunk_walkers) < 1 or int(chunk_walkers) & (int(chunk_walkers) - 1):
            raise ValueError(f"chunk_walkers must be a power of two, got {chunk_walkers}")
    from ..engine.position_integrals import IntegralWalk, pack_integrals
    if isinstance(walk, IntegralWalk):
        for name, value in (("weights", weights), ("envelope", envelope), ("battery", battery), ("K", K),
                            ("temporal_bandwidth_hz", temporal_bandwidth_hz), ("diffusivity", diffusivity),
                            ("substrate_frame", substrate_frame), ("fidelity", fidelity), ("window_T", window_T),
                            ("sigma_star", sigma_star), ("planned_floor", planned_floor)):
            if value is not None:
                raise ValueError(f"position_integrals: {name} is unavailable when assembling idealised rows")
        if weighted_field_plan is not None or susc_path_K is not None or link_field:
            raise ValueError("field_instants: magnetic fields with idealised reads are unavailable")
        if blt_temporal_K is not None:
            raise ValueError("local_time_instants: surface relaxation with idealised reads is unavailable")
        return pack_integrals(walk, id=id, license=license, citation=citation, out_path=out_path,
                              provenance=provenance, pack_license=pack_license, pack_license_url=pack_license_url,
                              codec=codec, chunk_walkers=chunk_walkers)
    from ..coefficient_walk import CoefficientWalk
    surface = isinstance(walk, CoefficientWalk) and (walk.work or {}).get("pool_rule") == "surface"
    if surface and (walk.field_coeffs is not None or walk.n_windows != 1):
        raise ValueError("surface_pack_format: ordinary replay packs do not declare a surface path basis, and a surface "
                         "pool's positions are one storage window (walk it with surface_basis_order=0)")
    if (sigma_star is None) != (planned_floor is None):
        raise ValueError("sigma_star (the numerical cap the codec is built for) and planned_floor (the Monte-Carlo floor "
                         "the walker count was planned for) are two inputs, stated together or not at all")
    _work = getattr(walk, "work", None)
    if _work and _work.get("exhausted_steps"):
        raise ValueError(
            f"{_work['exhausted_steps']} walker-steps of this walk exhausted its bounce budget of {_work['bounce_budget']}: "
            f"part of their paths went untested, so the walk is not the record of the physics it claims. Walk it again "
            f"with a larger bounce_budget= (certify_bounce_budget sizes one from a pilot) and build the pack from that.")
    if not isinstance(walk, CoefficientWalk):
        raise TypeError(f"build_replay_pack takes the CoefficientWalk a producer returns (_walk_geometry, walk, "
                        f"simulate_trajectories_adaptive, simulate_mt_trajectories); got {type(walk).__name__}. A pack is "
                        "the bands a walk accumulated; it is never built from samples on a grid")
    cw = walk
    has_weighted = bool(cw.weighted_groups) or cw.weighted_field_coeffs is not None
    if has_weighted != (weighted_field_plan is not None):
        raise ValueError("weighted_field_plan is required exactly when the walk carries native weighted channels")
    envelope = cw.envelope if envelope is None else envelope
    if envelope is None:
        raise ValueError("state the envelope this pack is certified for: build_replay_pack(..., envelope=...) with "
                         "dmipy_replay.envelope_of(scanner, ...) or dmipy_replay.Envelope(...). The walk carries none (a walk "
                         "from walk(spec, ..., envelope=...) carries its envelope, the engine primitive's does not); a "
                         "replay refuses a pack that states none. A pack built for one acquisition states that "
                         "acquisition's own (compression.acquisition_envelope).")
    if cw.spec is not None:
        # the pack's stated envelope equals the spec's limits: an envelope given here that differs in the part the
        # limits state is refused by name, as walk() refuses it
        from ..spec.walk import _envelope_with_spec_limits
        envelope = _envelope_with_spec_limits(cw.spec, envelope)
    _cx.certificate_settings(envelope, battery)                 # an Envelope, and a battery of battery keys only
    if fidelity is None:
        fidelity = "derived"
    if fidelity not in ("derived", "measured"):
        raise ValueError(f"a coefficient walk certifies itself walk-free (fidelity='derived') or on the raw subset it kept "
                         f"(fidelity='measured'); got fidelity={fidelity!r}")
    if fidelity == "measured" and cw.raw_positions is None:
        raise ValueError("fidelity='measured' replays the battery on raw positions, and this coefficient walk kept none: "
                         "walk it with _walk_geometry(raw_subset=n), or build with fidelity='derived'")
    if cw.spec is None:
        raise ValueError("a pack embeds the substrate spec its walk was driven by, and this walk carries none")
    from dmipy_replay.phantom.grid import Grid

    whole_grid = cell_grid(cw.spec.to_dict()["domain"])
    voxel_grid = whole_grid if voxel_grid is None else voxel_grid
    if not isinstance(voxel_grid, Grid) or voxel_grid.attach != "substrate":
        raise TypeError("voxel_grid must be a dmipy_replay.phantom.Grid attached to the substrate")
    cell_wide = voxel_grid == whole_grid
    T_win = float(cw.T_window)
    if window_T is not None and abs(T_win - float(window_T)) > 1e-9 * T_win and T_win > float(window_T):
        raise ValueError(f"this walk was accumulated in windows of {T_win * 1e3:.4g} ms and a pack stores windows of "
                         f"window_T = {float(window_T) * 1e3:.4g} ms (RPK.md 4.3): walk it with that window_T, or pass "
                         f"window_T >= {T_win:.6g}")
    weights = _coefficient_weights(cw, weights)
    kw = dict(license=license, citation=citation, weights=weights, envelope=envelope, battery=battery,
              sigma_star=sigma_star, planned_floor=planned_floor, provenance=provenance, blt_dtype=blt_dtype, position_container=position_container,
              blt_container=blt_container, diffusivity=diffusivity, substrate_frame=substrate_frame, verbose=verbose,
              fidelity=fidelity, device=device, pack_license=pack_license, pack_license_url=pack_license_url,
              field_dither=bool(host_dither),
              position_dither=bool(host_dither if position_dither is None else position_dither), link_field=bool(link_field))
    n = int(cw.n_windows)
    roundoff_labels = None
    if cw.has_field and cw.field_roundoff is not None:
        # The term's voxels are the certificate's: a whole-cell pack has ONE voxel (label 0, every walker including
        # starts outside an open face); a gridded pack's are its grid's C-order voxels of the walkers' starts.
        if cell_wide:
            roundoff_labels = np.zeros(cw.n_walkers, np.int64)
        else:
            ijk, inside = voxel_grid.bin(cw.position_coeffs[:, 0, 0, :])
            if not inside.all():
                raise ValueError("field_roundoff: a start is outside voxel_grid")
            roundoff_labels = np.ravel_multi_index(ijk.T, voxel_grid.shape)
            if cw.start_voxel is not None and not np.array_equal(np.asarray(cw.start_voxel), roundoff_labels):
                raise ValueError("field_roundoff: the walk's start_voxel labels are not the C-order voxels of voxel_grid; "
                                 "pack the walk on the grid it was seeded on")
    kw["roundoff_labels"] = roundoff_labels
    misread_times = None
    if link_field and cw.field_coeffs is not None:
        from .host_dither import combine_link_checks, misread_times as measure_misreads
        misread_times = measure_misreads(cw)
        if field_misread_times_s is not None:
            supplied = np.asarray(field_misread_times_s, np.float64)
            if (misread_times is None or supplied.shape != (cw.n_walkers, n)
                    or not np.all(np.isfinite(supplied)) or np.any(supplied < misread_times)):
                raise ValueError("field_misread_times_s needs a structurally empty magnetic sheath and finite times "
                                 "for each walker and window, at least the times in the walk's field modes")
            misread_times = supplied
    elif field_misread_times_s is not None:
        raise ValueError("field_misread_times_s requires a field walk built with link_field=True")
    with Run("build_replay_pack", params=dict(id=id, K=K, fidelity=fidelity, device=device, out_path=out_path,
                                              n_windows=n)) as run:
        if n == 1:
            pack, _ = _build_coefficient_window(cw, id=id, K=K, temporal_bandwidth_hz=temporal_bandwidth_hz,
                                               blt_temporal_K=blt_temporal_K, susc_path_K=susc_path_K,
                                               field_container=field_container, voxel_grid=voxel_grid, cell_wide=cell_wide, run=run,
                                               misread_time_s=None if misread_times is None else misread_times[:, 0], **kw)
        else:
            packs = []
            voxel_reference = None
            voxel_rows = []
            for i in range(n):
                run.phase(f"window {i + 1} of {n}")
                pk, rows = _build_coefficient_window(cw.window(i), id=id, K=K, temporal_bandwidth_hz=temporal_bandwidth_hz,
                                                    blt_temporal_K=blt_temporal_K, susc_path_K=susc_path_K,
                                                    field_container=field_container, voxel_grid=voxel_grid, cell_wide=cell_wide,
                                                    voxel_reference=voxel_reference, run=run,
                                                    misread_time_s=None if misread_times is None else misread_times[:, i],
                                                    **kw)
                voxel_rows.append(rows)
                if i == 0:                                    # window 0's band, containers and channel bands are every window's
                    starts = None if cell_wide else _r_compression.position_starts(pk.arrays)
                    voxel_reference = starts, cw.compartment
                    cm0 = pk.meta["compression"]
                    K, temporal_bandwidth_hz = int(pk.K), None
                    if cm0.get("container"):
                        kw["position_container"] = cm0["container"]
                    ch0 = cm0.get("channels") or {}
                    if ch0.get("boundary_local_time") is not None:
                        blt_temporal_K = int(ch0["boundary_local_time"]["K"])
                        if ch0["boundary_local_time"].get("container") and not isinstance(kw["blt_container"], ContactLayout):
                            kw["blt_container"] = ch0["boundary_local_time"]["container"]
                    if ch0.get("susc_field_basis") is not None:
                        susc_path_K = int(ch0["susc_field_basis"]["K"])
                        field_container = FieldCodec.of(ch0["susc_field_basis"])
                packs.append(pk)
            fid = combine_window_fidelity([pk.meta["fidelity"] for pk in packs])
            if roundoff_labels is not None:
                fid["terms"]["field_roundoff"] = walk_roundoff_term(cw.field_roundoff, roundoff_labels, spin_weights_f32(weights),
                                                                         columns=cw.field_roundoff_columns,
                                                                         active=cw.field_roundoff_active,
                                                                         absent=cw.field_roundoff_absent,
                                                                         model=cw.field_roundoff_model)
            voxel_table = _combine_window_certificates(voxel_rows)
            pv = per_voxel_summary(voxel_grid.to_meta(), voxel_table[1], voxel_table[2],
                                   windows_combined="worst over windows")
            if cell_wide:
                bound_cell_floor(pv, fid["floor_max"])
            if all("meets_target" in w["per_voxel"] for w in fid["windows"]):
                pv["meets_target"] = pv["floor_max"] <= float(planned_floor)
            fid["per_voxel"] = pv                              # the summary of the one table the pack stores
            fid = _round_certificate(fid)
            if cell_wide:
                for record in (fid, *fid["windows"]):
                    record["per_voxel"]["grid"] = voxel_grid.to_meta()
            if sigma_star is not None:
                fid.update(_target_statements(fid, sigma_star, planned_floor))
            seed = seed_value(cw.seed)
            arrays, meta = join_windows(packs, fidelity=fid, walks=[dict(first=0, last=n - 1, seed=seed)],
                                        walkers_shuffled=True)
            arrays["voxel_ijk"] = voxel_table[0].astype(np.int32)
            arrays["voxel_certificate"] = voxel_table[2].astype(np.float32)
            if link_field and cw.field_coeffs is not None:
                pm = meta["compression"]["channels"]["susc_field_basis"]
                checks = [pk.meta["compression"]["channels"]["susc_field_basis"]["linked_check"] for pk in packs]
                check = combine_link_checks(checks)
                check["windows"] = checks
                if misread_times is not None:
                    count = int(np.count_nonzero(np.any(misread_times > 0.0, axis=1)))
                    for pair in check["pairs"]:
                        pair["misread_walkers"] = count
                pm["linked_check"] = check
            pack = ReplayPack(arrays, meta, source=out_path)
        if has_weighted:
            from .weighted_field import CHANNEL, encode_walk_groups, state_escape_requirement

            arrays, meta = dict(pack.arrays), dict(pack.meta)
            channels = dict(meta["compression"]["channels"])
            tensors, channels[CHANNEL] = encode_walk_groups(
                cw, channels["susc_field_basis"], weighted_field_plan, expected_weights=expected_field_weights,
                sealed_lumens=sealed_lumen_field)
            arrays.update(tensors)
            meta["compression"] = dict(meta["compression"], channels=channels)
            state_escape_requirement(meta, tensors)
            pack = ReplayPack(arrays, meta, source=out_path)
        elif expected_field_weights is not None or sealed_lumen_field is not None:
            raise ValueError("weighted field evidence requires a walk with native weighted channels")
        dropped = (_work or {}).get("dropped_pool_change")
        if dropped is not None:                       # the walkers the walk excluded, stated in the certificate
            pack.meta["fidelity"]["dropped_pool_change"] = dropped
        exterior = _coefficient_exterior_step(cw)
        if exterior is not None:
            pack.meta["fidelity"].update(exterior)
        stored = {k: v for k, v in pack.arrays.items() if v is not None}
        stored_meta = pack.meta
        validate_field_roundoff(stored_meta)
        if codec is not None:
            run.phase(f"codec {codec}")
            stored, stored_meta = _codec.encode_ranges(stored, pack.meta, codec=codec, chunk_walkers=int(chunk_walkers))
            pack = ReplayPack(stored, stored_meta, source=out_path)
        if out_path is not None:
            run.phase("write")
            write_rpk(out_path, stored, stored_meta)
            run.artifact(out_path)
            _write_run_sidecar(out_path, run, cw)
        if verbose:
            log.info(f"[pack] {id} K={pack.K} windows={n} err={pack.meta['fidelity']['err_max']:.4g} "
                     f"floor={pack.meta['fidelity']['floor_max']:.4g}")
        return pack


def _coefficient_exterior_step(cw):
    """Report the walk's exterior pool where a packed geometry defines a clearance."""
    labels, events = cw.compartment, cw.comp_events
    if not ((labels is not None and np.any(labels == 0)) or (events is not None and np.any(events.label == 0))):
        return None
    geometry = cw.geometry
    walls = cw.spec.walls
    if geometry is None and len(walls) == 1:
        surface = walls[0].surface
        if surface.instances and surface.kind in ("cylinder", "sphere"):
            from ..spec.build import geometry_from_spec

            geometry = geometry_from_spec(cw.spec)
    sealed = not any(w.permeability.in_to_out or w.permeability.out_to_in for w in walls)
    fixed_step = cw.dt_sim if cw.stepping is None else None
    return packed_exterior_step(geometry, cw.diffusivity, fixed_step, has_exterior=True, sealed_fixed=sealed)


def _target_statements(fid, sigma_star, planned_floor):
    """The certificate's statement of its two budgets, each against its own quantity: ``target_floor`` the numerical
    cap ``sigma_star`` the codec is derived at, met when ``err_max`` sits at or below it; ``planned_floor`` the Monte-Carlo
    floor the walker count was planned for, met when ``floor_max`` sits at or below it; ``meets_target`` both."""
    cap, planned = float(sigma_star), float(planned_floor)
    err_ok, floor_ok = bool(fid["err_max"] <= cap), bool(fid["floor_max"] <= planned)
    return dict(target_floor=cap, planned_floor=planned, meets_numerical_cap=err_ok, meets_planned_floor=floor_ok,
                meets_target=err_ok and floor_ok)


def _build_coefficient_window(cw, *, id, license, citation, weights, envelope, battery, K, temporal_bandwidth_hz,
                              sigma_star, planned_floor, provenance, blt_temporal_K, blt_dtype, susc_path_K, field_container, voxel_grid, cell_wide,
                              position_container, blt_container, diffusivity, substrate_frame, verbose, fidelity, device,
                              pack_license, pack_license_url, run, position_dither, field_dither, voxel_reference=None, link_field=False,
                              misread_time_s=None, roundoff_labels=None):
    """One window of :func:`build_replay_pack` as a pack of its own (``cw`` a one-window walk; its block record names
    the window's start on the walk's clock when it is a later window). With ``voxel_reference``, use its positions
    and pool labels at the walk's start for the window's summary and hand its certificate rows back for the joined
    pack's bounded table (:func:`_combine_window_certificates`) instead of storing them as this window's arrays.
    Returns ``(pack, rows)`` with ``rows`` the window's ``(ijk, pools, cert)`` on ``voxel_grid``."""
    T, h = float(cw.T), float(cw.h)
    t0 = _window_t0(cw.block)
    n_t = int(cw.n_blocks) + 1                                 # the battery's grid: the window's block ends
    spec = cw.spec
    sub = spec.to_dict()
    has_field = cw.field_coeffs is not None
    susceptibility_field_of(sub, name=id, stores_field=has_field)
    if substrate_frame is None:
        substrate_frame = frame_of_spec(spec)
    if substrate_frame is not None:
        if (sub.get("frame") or {}).get("source") == "structural":
            check_frame_against_geometry(sub, substrate_frame)
        else:
            bundles = (sub.get("realisation") or {}).get("bundles")
            Cw = np.asarray(cw.position_coeffs)[:, 0]
            ends = np.stack([Cw[:, 0, :], Cw[:, 0, :] + Cw[:, 1, :]], axis=1)       # the walk's two exact endpoints
            check_frame_against_walk(ends, substrate_frame, w=weights,
                                     bundle_axes=(None if not bundles else [b["axis"] for b in bundles]))
    D = diffusivity if diffusivity is not None else cw.diffusivity
    if D is None or not float(D) > 0.0:
        raise ValueError("the walk-free certificate bounds the truncation at the walk's diffusivity, which this walk does not record")
    D = float(D)
    if K is None:                                             # the envelope's band (#643), or a stated one, at most the walk's
        K = min(mode_count(T, envelope.band_hz if temporal_bandwidth_hz is None else temporal_bandwidth_hz), cw.K)
    K = int(K)
    if K > cw.K:
        raise ValueError(f"the walk accumulated {cw.K} bands per window; a pack of {K} needs a walk with K >= {K}")
    if cw.field_coeffs is not None and (envelope.chi_max is None or envelope.B0_max is None):
        raise ValueError("the walk stores a field channel and the envelope states no "
                         + ("chi_max" if envelope.chi_max is None else "B0_list")
                         + ": state the susceptibility scale and the one maximum field strength the field tier is certified at "
                           "(Envelope(chi_max=..., B0_list=(B0_max,)), envelope_of(..., chi_max=..., B0_list=(B0_max,)))")
    env = _cx.certified_envelope(_cx.certificate_settings(envelope, battery), spec)
    C = np.asarray(cw.position_coeffs, np.float64)[:, 0, :K + 2, :]
    run.phase("floor")
    floor = _cx.measure_floor_coded(C, h, n_t, env, w=weights, device=device)
    floor_t = float(sigma_star) if sigma_star is not None else float(floor["floor_max"])
    pc = _container(position_container)
    if isinstance(pc, _cx.DerivedContainer):
        pc = pc.bound(floor=floor_t, dt=h, env=env)
    pos_meta = dict(method=_r_compression.POSITION_METHOD, K=K, T=T)
    window = int((cw.block.get("window") or {}).get("index", 0))          # lab: fallback-ok a one-window walk is window 0
    if position_dither or field_dither:
        from . import host_dither as _hd
    if position_dither:
        if pc is None:
            raise ValueError("host_dither stores the position bands with subtractive dither at their integer container; "
                             "position_container=None is the float container, which has no quantisation to dither")
        position_seed = _hd.stream_seed(cw.seed, _hd.POSITION_LABEL, window)
    if pc is None:
        pos_arrays = _cx.pack_position_arrays(C, np.float32)
    else:
        pc = _cx.resolve_container(pc, C[:, 2:, :], n_t)
        u_pos = None
        if position_dither:
            u_pos = np.transpose(_hd.stream(position_seed,
                                            np.arange(int(cw.first_walker), int(cw.first_walker) + C.shape[0]), C.shape[2], K),
                                 (0, 2, 1))                                     # (n_w, K, n_axes)
            pos_meta["dither"] = _hd.record(_hd.POSITION_LABEL, cw.seed, int(cw.first_walker), C.shape[0])
        pos_arrays = _cx.pack_position_arrays(C, np.float32, container=pc, dither=u_pos)
        pos_meta["container"] = [{"bands": [k0, k1], "bits": b} for k0, k1, b in _r_compression._band_ranges(pc, K)]
    pos_dither = None if pos_meta.get("dither") is None else (pos_meta["dither"], window)
    if pos_dither is None:
        Cq = _r_compression.read_position_coeffs(pos_arrays, dtype=np.float64)
    else:
        Cq = _hd.read_positions(pos_arrays, pos_meta["dither"], window=window)
    run.phase("certificate")
    scales = None if pc is None else _r_compression.band_scales(pos_arrays, "pos_band_scale", Cq.shape[0])
    qv_b = None if cw.qv_boundary is None else float(np.mean(cw.qv_boundary))
    chi_scale = _field_scale(env, spec)
    field_terms = None
    if has_field:
        fr = cw.block.get("field_read") or {}
        K_f = int(cw.K_c3 if susc_path_K is None else susc_path_K)
        if K_f < 1 or K_f > int(cw.K_c3):
            raise ValueError(f"the walk accumulated {cw.K_c3} field modes per window; susc_path_K={K_f} asks for more (or none)")
        if cw.qv_field_increments is None:
            raise ValueError("this walk carries no read series' quadratic variation (CoefficientWalk.qv_field_increments), which "
                             "the field read's term is measured on (RPK.md 9.5.5); walk it again")
        B0_r, chi_r = field_rule_scale(spec, env)
        band = dict(cw.block.get("field_band") or {})
        fc = _field_container(field_container)
        if isinstance(fc, DerivedFieldContainer):                  # derived against the pack's floor, like the positions'
            fc = fc.bound(floor=floor_t, B0=B0_r, chi_iso=chi_scale[0], chi_aniso=chi_scale[1])
        run.phase("field channel")
        names = list(cw.field_basis.channel_names)
        dither_of = dict(seed=cw.seed, first_walker=int(cw.first_walker), window=window) if field_dither else None
        _a, _pm = susc_path_encode_modes(np.asarray(cw.field_coeffs, np.float64)[:, 0, :K_f, :], names, T=T, container=fc,
                                         trace_residual=getattr(cw.field_basis, "trace_residual", None),
                                         max_refocus_pulses=env.get("max_refocus_pulses"), read_interval=cw.field_read_interval,
                                         device=device, link=link_field, dither=dither_of, misread_time_s=misread_time_s)
        _pm["band"] = dict(band) if band else dict(rule="given", K=K_f)
        _pm["read"] = {k: v for k, v in (cw.block.get("field_read") or {}).items()}
        if fr.get("floor") is None:
            raise ValueError("this walk's block.field_read states no floor, the term its field read is held to "
                             "(accumulate.field_read_of_pilot records it); walk it again")
        field_terms = _field_terms(T, h, cw.m, K_f, np.asarray(cw.qv_field, np.float64)[:, 0].mean(axis=0), env,
                                   dict(dt_f=float(cw.field_read_interval), B0=B0_r, chi=chi_r, floor=float(fr["floor"]),
                                        qv_increments=np.asarray(cw.qv_field_increments, np.float64)[:, 0].mean(axis=0),
                                        constants=fr.get("constants")))
        field_terms["quantisation_eps"] = field_quantisation(_a, _pm, env, T=T, h=h, B0=B0_r, chi_iso=chi_scale[0], chi_aniso=chi_scale[1]).eps
    source = cw.block.get("source")                            # a walk of another engine's saves (dmipy_sim.foreign)
    fid = _derived_certificate(scales, T=T, h=h, K=K, m=cw.m, D=D, env=env, floor=floor,
                               band_var=(None if source is None else float(source["interpolation_variance_bound_value_m2"])),
                               qv_pos=(None if cw.qv_positions is None
                                       else np.asarray(cw.qv_positions, np.float64)[:, 0].mean(axis=0)),
                               qv_contact=qv_b, rho_over_D=(None if qv_b is None else _cx.envelope_rho2_max(env) / D),
                               rounding_rel=(float(cw.block.get("k0_residual_relative") or 0.0)
                                             if cw.block.get("precision", "float32") == "float32" else None),
                               field=field_terms, h_round=cw.block.get("round_s"))
    if fidelity == "measured":
        raw = np.asarray(cw.raw_positions, np.float64)
        n_raw = raw.shape[0]
        G, gmeta = _cx.acquisition_battery(n_t, h, env)
        phi_raw = _cx._phases_by_chunk(raw, h, G)
        phi_dec = _cx.coded_phases(Cq[:n_raw], h, G, n_t, device=device)
        wr = None if weights is None else np.asarray(weights, np.float64)[:n_raw]
        err = complex_abs(_cx._mean_signal(phi_dec, w=wr) - _cx._mean_signal(phi_raw, w=wr))
        per = {f: dict(err_max=float(err[[i for i, x in enumerate(gmeta) if x["fam"] == f]].max()),
                       floor_max=fid["per_family"][f]["floor_max"]) for f in fid["per_family"]}
        fid.update(certified="measured", measured_by="raw_subset", measured_on=int(n_raw), err_derived=fid["err_max"], err_max=float(err.max()),
                   per_family=per, within_2x_floor=bool(err.max() <= 2.0 * fid["floor_max"]))
    arrays = dict(pos_arrays)
    chan_meta = {}
    channels = {"gradient": True, "susceptibility": False, "T1T2": False, "rho2": False, "mt": cw.bound_start is not None}
    if has_field:
        from ..fields.susceptibility_field import FieldGrid, FieldGridRecord
        from ..fields.strand_field import StrandFieldBasis, StrandFieldRecord
        from ..fields.hollow_cylinder import HollowCylinderField
        field = cw.field_basis
        arrays.update(_a); chan_meta["susc_field_basis"] = _pm
        if isinstance(field, (FieldGrid, FieldGridRecord)):
            fm = field.meta
            chan_meta["susceptibility_grid"] = dict(
                origin=fm["origin"], voxel_size=fm["voxel_size"], shape=fm["shape"], has_aniso=bool(fm["has_aniso"]),
                periodic=fm["periodic"], arrays_in_pack=False, replay_route="path", raster=fm.get("raster"))
        elif isinstance(field, HollowCylinderField):
            chan_meta["susceptibility_grid"] = dict(has_aniso=True, arrays_in_pack=False, replay_route="path", source=field.meta)
        elif isinstance(field, (StrandFieldBasis, StrandFieldRecord)):
            chan_meta["susceptibility_grid"] = dict(has_aniso=("aniso_G_xx" in names), arrays_in_pack=False,
                                                    replay_route="path", source=field.meta)
        else:
            raise TypeError(f"a walk's field_basis is a FieldGrid, a HollowCylinderField or a StrandFieldBasis (or their records), got {type(field).__name__}")
        channels["susceptibility"] = True
        # the pilot's measurement of the band at its rung: what the band alone drops from the pilot's reads, with the
        # field container's quantisation read back from the stored steps
        if band.get("err_truncation") is not None and int(band.get("K", K_f)) == K_f:
            fid.update(err_susc_path=float(band["err_truncation"]) + float(fid["err_quantisation_field"]), floor_susc_path=float(band["floor"]),
                       susc_path_worst=band.get("worst"),
                       susc_path_pulses_certified=int(_pm["max_refocus_pulses"]), susc_path_measured_on="pilot",
                       susc_path_walkers=(None if band.get("pilot_walkers") is None else int(band["pilot_walkers"])))
        if fidelity == "measured" and cw.raw_field is not None:
            run.phase("certificate path")
            series, edges = read_interval_means(cw.raw_field), cw.field_read_instants   # the walk's own reads, interval by interval
            wr = None if weights is None else np.asarray(weights, np.float64)[:series.shape[0]]
            f_arrays, f_pm = arrays, _pm
            if _pm.get("dither") is not None or _pm.get("linked"):              # the reference decode, in the float form
                from .host_dither import float_field_view
                f_arrays, f_pm = float_field_view(_a, _pm, window=window)
            _pf = _susc_path_fidelity(series, f_arrays, f_pm, chan_meta["susceptibility_grid"], env,
                                      raw_names=names, K_band=K, edges=edges, w=wr, chi=chi_scale)
            # the Bloch route on the block grid: the chord's exact block means (a block ends on a read)
            _bf = _susc_path_bloch_fidelity(read_block_means(cw.raw_field, edges, cw.reads_per_block, h), f_arrays, f_pm,
                                            chan_meta["susceptibility_grid"], env, raw_names=names, h=h, w=wr, chi=chi_scale)
            fid.update(err_susc_path=_pf["err"], floor_susc_path=_pf["floor"], susc_path_worst=_pf["worst"],
                       susc_path_pulses_certified=_pf["n_pulses_certified"],
                       susc_path_measured_on="raw_subset", susc_path_walkers=int(_pf["n_walkers"]),
                       err_susc_bloch=_bf["err"], floor_susc_bloch=_bf["floor"], susc_bloch_walkers=_bf["n_walkers"])
        for ek, fk in (("err_susc_path", "floor_susc_path"), ("err_susc_bloch", "floor_susc_bloch")):
            if fid.get(ek) is not None:
                fid["err_max"] = max(float(fid["err_max"]), float(fid[ek]))
                fid["floor_max"] = max(float(fid["floor_max"]), float(fid[fk]))
        fid["within_2x_floor"] = bool(fid["err_max"] <= 2.0 * fid["floor_max"])
    if (cw.work or {}).get("pool_rule") == "surface":       # positions on a wall's instances: where each walker lives, and its weight
        arrays["surface_instance"] = np.asarray(cw.stepping["instance"], np.int32)
        chan_meta["susc_field_basis"] = dict(declared="absent")
        if weights is not None:
            arrays["spin_weights"] = np.asarray(weights, np.float32)
    comp = cw.compartment
    if comp is not None:
        cols = {"comp": (np.asarray(comp), cw.comp_events)}
        if cw.bound_start is not None:
            cols["bound"] = (np.asarray(cw.bound_start), cw.bound_events)
        a_, cm_ = _cx.encode_events_occupancy(cols, t0=t0)
        arrays.update(a_); chan_meta["compartment"] = cm_
        if weights is not None:
            arrays["spin_weights"] = np.asarray(weights, np.float32)
        channels["T1T2"] = True
    elif cw.bound_start is not None:
        raise ValueError("an MT (C4) pack carries its bound pool as a C1 occupancy column, so it needs the compartment channel too.")
    if cw.boundary_bands is not None:
        Kb = K if blt_temporal_K is None else int(blt_temporal_K)
        if Kb > cw.K:
            raise ValueError(f"the walk accumulated {cw.K} contact bands; blt_temporal_K={Kb} asks for more")
        bc = _container(blt_container)
        a_, cm_ = _encode_contact(np.asarray(cw.boundary_endpoint)[:, 0], np.asarray(cw.boundary_bands)[:, 0, :Kb],
                                  bc, T=T, h=h, D=D, env=env, w=weights, floor=sigma_star, dtype=blt_dtype)
        arrays.update(a_); chan_meta["boundary_local_time"] = dict(cm_, declared="present"); channels["rho2"] = True
        # the contact tier's own certificate (``err_surface`` / ``floor_surface``, what a family's contact tier reads):
        # walk-free from the stored bridge against every band the walk accumulated -- the container's quantisation of
        # the surface rows and the truncation of the bands beyond the stored Kb beside the local time's quadrature
        # term, and the coded split-half floor of the surface rows; a measured certificate replaces it with the raw
        # subset's reading
        run.phase("certificate contact")
        # the record's (voxel, pool) blocks: the walk's starts and start pools (window 0's for every window), binned as a
        # merge bins them (:func:`_contact_block_index`); the weights as the pack stores them, so a merge's sums are exact
        if voxel_reference is None:
            b_starts, b_pools = _r_compression.position_starts(pos_arrays), comp
        else:
            b_starts, b_pools = voxel_reference
        b_pools = b_pools if "compartment" in chan_meta else None
        keys, index = contact_blocks(b_starts, b_pools, voxel_grid, cell_wide=cell_wide, n=cw.n_walkers)
        w_stored = None if weights is None else np.asarray(np.asarray(weights, np.float32), np.float64)
        _sf = _surface_terms_walk_free(np.asarray(cw.boundary_endpoint)[:, 0], np.asarray(cw.boundary_bands)[:, 0], arrays, cm_,
                                       env, T=T, h=h, D=D, w=w_stored, quadrature=float(fid["err_quadrature_surface"]),
                                       blocks=(keys, index, None if cell_wide else voxel_grid.to_meta()))
        fid.update(err_surface=_sf["err"], floor_surface=_sf["floor"], surface_certified="walk_free", surface_rho2_list=_sf["rho2_list"],
                   err_surface_quantisation=_sf["quantisation"], err_surface_truncation=_sf["truncation"],
                   err_surface_quadrature=_sf["quadrature"], surface_quantisation_sums=_sf["sums"])
        if isinstance(bc, ContactLayout):                 # a shard of a walk: the walk's layout, held at assembly
            fid["contact_layout"] = bc.to_meta()
            _refuse_gross_contact_misfit(_sf["sums"], bc, id)
        elif isinstance(bc, _cx.DerivedContainer) and any(float(r) > 0.0 for r in _sf["rho2_list"]):
            # a standalone pack: its own layout, met against its own floor (no relaxivity reads it: no budget to state)
            fid["contact_layout"] = dict(rule="derived", budget=float(bc.budget))
        if fidelity == "measured" and cw.raw_boundary is not None:
            wr = None if weights is None else np.asarray(weights, np.float64)[:cw.raw_boundary.shape[0]]
            _sf = _surface_fidelity(cw.raw_boundary, arrays, cm_, env, h=h, D=D, w=wr)
            fid.update(err_surface=_sf["err"], floor_surface=_sf["floor"], surface_certified="measured",
                       surface_measured_on=int(_sf["n_walkers"]), surface_rho2_list=_sf["rho2_list"])
        fid["err_max"] = max(float(fid["err_max"]), float(_sf["err"])); fid["floor_max"] = max(float(fid["floor_max"]), float(_sf["floor"]))
        fid["within_2x_floor"] = bool(fid["err_max"] <= 2.0 * float(fid["floor_max"]))
    _w = None if weights is None else np.asarray(weights, np.float64)
    starts, pools_at_start = (None, comp) if voxel_reference is None else voxel_reference
    ijk, pools, counts, floors, errors = voxel_floor_coded(pos_arrays, h, n_t, voxel_grid, pools_at_start, env,
                                                         w=_w, device=device, start_positions=starts,
                                                         dithers=None if pos_dither is None else [pos_dither],
                                                         cell_wide=cell_wide)
    cert = np.stack([counts, floors, errors], axis=-1)
    if voxel_reference is None:
        arrays["voxel_ijk"] = ijk.astype(np.int32)
        arrays["voxel_certificate"] = cert.astype(np.float32)
    fid = dict(fid, per_voxel=per_voxel_summary(voxel_grid.to_meta(), pools, cert))
    pv = fid["per_voxel"]
    if cell_wide:
        bound_cell_floor(pv, fid["floor_max"])
    if sigma_star is not None and pv["floor_max"] is not None:
        pv["meets_target"] = pv["floor_max"] <= float(planned_floor)
    voxel_rows = ijk, pools, cert
    if sigma_star is not None:
        fid.update(_target_statements(fid, sigma_star, planned_floor))
    comp_meta = dict(method=_r_compression.POSITION_METHOD, K=K, walker_preserving=True, container=pos_meta.get("container"),
                     temporal_bandwidth_hz=float(K) / (2.0 * T))
    if pos_meta.get("dither") is not None:
        comp_meta["dither"] = pos_meta["dither"]
    fid["battery"] = {k: np.asarray(env[k]).tolist() for k in _cx.default_battery()}      # the battery the floor was read on
    fid = _round_certificate(fid)                                       # the tiers read the floor the pack states
    if cell_wide:
        fid["per_voxel"]["grid"] = voxel_grid.to_meta()
    comp_meta["precision_tiers"] = _precision_tiers(arrays, cw.n_walkers, fid.get("floor_max"), True)
    if chan_meta:
        comp_meta["channels"] = chan_meta
    seed = seed_value(cw.seed)
    block = {k: v for k, v in dict(cw.block).items() if k not in ("source", "window", "quadratic_variation", "field_read", "field_band", "calibration_scope", "calibration_pools", "events", "t_start")}
    qv = dict(positions=[float(x) for x in np.asarray(cw.qv_positions, np.float64)[:, 0].mean(axis=0)])
    if cw.boundary_bands is not None:
        qv["local_time"] = float(np.mean(cw.qv_boundary))
    wp_field = {}
    if channels["susceptibility"]:
        qv["field"] = [float(x) for x in np.asarray(cw.qv_field, np.float64)[:, 0].mean(axis=0)]
        qv["field_increments"] = [float(x) for x in np.asarray(cw.qv_field_increments, np.float64)[:, 0].mean(axis=0)]
        wp_field["field_read_interval"] = float(cw.field_read_interval)
    if source is not None:                       # what the band is limited by: another engine's save grid
        fid["source"] = dict(kind=source["kind"], engine=source["engine"], version=source["version"], sample_interval=source["sample_interval"],
                             K_max=source["K_max"], limited_by="save grid",
                             interpolation_variance_bound_m2=source["interpolation_variance_bound_value_m2"],
                             err_interpolation=float(fid["err_quadrature"]))
    fid["terms"] = _terms_of(dict(fid, has_contact=cw.boundary_bands is not None, field=field_terms))
    if roundoff_labels is not None:
        fid["terms"]["field_roundoff"] = field_roundoff_term(cw.field_roundoff[:, 0], roundoff_labels, spin_weights_f32(weights),
                                                         columns=cw.field_roundoff_columns, active=cw.field_roundoff_active,
                                                         absent=cw.field_roundoff_absent, model=cw.field_roundoff_model)
    _cover_terms(_measured_truncation(fid) if fid.get("measured_by") == "raw_subset" else fid)
    env_acq = _envelope_summary(envelope, env, T, float(K) / (2.0 * T))
    if channels["susceptibility"]:
        fr = cw.block.get("field_read") or {}
        env_acq["field_modes"] = int(chan_meta["susc_field_basis"]["K"])
        env_acq["max_refocusing_pulses"] = int(chan_meta["susc_field_basis"]["max_refocus_pulses"])
    tissue = _envelope_tissue(env, D, contact=channels["rho2"], field=channels["susceptibility"])
    replay_env = dict(gradient=True, bulk_relaxation=channels["T1T2"], surface_relaxivity=tissue["rho2_over_D_max"] > 0,
                      field=channels["susceptibility"], magnetization_transfer=channels["mt"], diffusivity_fixed=True,
                      acquisition=env_acq, tissue=tissue)
    if channels["susceptibility"]:
        fr = cw.block.get("field_read") or {}
        # RPK.md 9.4 rule 5: a read at the step narrows the pack's reach, stated in the envelope, never hidden in fidelity
        rd = field_terms["read"]
        replay_env["field_read"] = dict(interval_s=float(cw.field_read_interval), at_step=bool(fr.get("at_step", False)),
                                        read_limit_B0_chi_T=rd["read_limit_B0_chi_T"],
                                        term_at=dict(B0=rd["B0"], chi=rd["chi"], floor=fr.get("floor")))
    meta = dict(
        rpk_schema_version=RPK_SCHEMA_VERSION, id=id, compression=comp_meta,
        walk_params=dict(n_walkers=cw.n_walkers, T_max=T, diffusivity=D, seed=seed, first_walker=int(cw.first_walker),
                         windows=dict(n=1, T=T, walks=[dict(first=0, last=0, seed=seed)]),
                         block=block, qv=qv, **wp_field, **({} if source is None else dict(producer=source)),
                         substrate_frame=(None if substrate_frame is None else np.asarray(substrate_frame, float).tolist())),
        replay_envelope=replay_env,
        fidelity=fid, provenance=dict(provenance or {}, code=_code(), walk=dict(
            kind="coefficient", stepping=cw.stepping and {k: v for k, v in cw.stepping.items() if not isinstance(v, np.ndarray)},
            # the permeability per object and over time the walk read (physics.membrane_kappa), the rule its walkers'
            # pools followed (spec.walk: PERMEABLE_POOL_RULE, IMPERMEABLE_POOL_RULE, DROP_POOL_CHANGE_RULE) and whether
            # they started at spatial equilibrium (physics.start_record), when it states them
            **{k: cw.work[k] for k in ("backend", "platform", "permeability", "pool_rule", "local_time_rule", "start")
               if cw.work is not None and cw.work.get(k) is not None})),
        license=license, citation=citation, substrate=sub)
    if pack_license:
        meta["pack_license"] = str(pack_license)
        if pack_license_url:
            meta["pack_license_url"] = str(pack_license_url)
    susceptibility_field_of(sub, name=id, stores_field=bool(channels["susceptibility"]))
    from .host_dither import state_requires
    state_requires(meta)                          # a dithered or linked window names what a reader must implement
    validate_field_roundoff(meta)
    return ReplayPack(arrays, meta, source=None), voxel_rows


def build_to_floor(make_model, *, id, envelope=None, sigma_star=1e-3, pilot_n=8000, safety=1.4, max_n=400000, verbose=True, **bp):
    """Adaptive floor-targeting generation policy (the bank default).

    Size the walker count so the standard-error Monte-Carlo floor <= ``sigma_star``, then build the pack for the envelope
    the walk carries or ``envelope`` states, at its band or the one ``bp`` states (``K=`` or ``temporal_bandwidth_hz=``;
    #643: the band is never searched), over the battery ``battery`` (``bp``), and record
    whether its codec error meets ``sigma_star`` too (``fidelity.meets_target``) -- converging to a defined
    precision instead of a wasteful ultra-high N. ``make_model(n_walkers)`` MUST return a fresh
    :class:`~dmipy_sim.coefficient_walk.CoefficientWalk` on the SAME fixed geometry (only the walker count changes);
    the floor is read from its coefficients (:func:`compression.measure_floor_coded`, no path). Records
    ``sigma_star`` + the achieved floor in the pack.
    """
    def floor_of(cw):
        env = _cx.certificate_settings(cw.envelope if envelope is None else envelope, bp.get("battery"))
        C = np.asarray(cw.position_coeffs, np.float64)[:, 0]
        return float(_cx.measure_floor_coded(C, float(cw.h), int(cw.n_blocks) // int(cw.n_windows) + 1, env, w=cw.weights)["floor_max"])
    model = make_model(pilot_n)
    f0 = floor_of(model)
    n_star = int(min(max_n, max(pilot_n, round(pilot_n * (f0 / sigma_star) ** 2 * safety))))
    if verbose:
        log.info(f"[floor-target] pilot N={pilot_n}: floor={f0:.4g}; sigma*={sigma_star:.4g} -> N*~{n_star}")
    if n_star == pilot_n:                            # the pilot meets the floor: it is the walk
        f = f0
    else:
        model = None                                 # the pilot is released before the sized walk is made, not after
        model = make_model(n_star); f = floor_of(model)
    while f > sigma_star and n_star < max_n:         # undershoot -> re-estimate from the last measurement and walk again,
        n_star = int(min(max_n, max(n_star + 1, round(n_star * (f / sigma_star) ** 2 * safety))))   # until met or capped
        if verbose:
            log.info(f"[floor-target] floor={f:.4g} > sigma*; topping up to N*={n_star}")
        model = None                                 # one walk in memory at a time: a rebinding would hold both
        model = make_model(n_star); f = floor_of(model)
    if verbose:
        log.info(f"[floor-target] N={n_star}: achieved floor={f:.4g} "
              f"({'<=' if f <= sigma_star else '>'} sigma*)")
    return build_replay_pack(model, id=id, envelope=envelope, sigma_star=sigma_star, planned_floor=sigma_star, verbose=verbose, **bp)


# ------------------------------------------------------------------------------------ a window of a pack, re-projected
def _cos_int(a, w, L):
    """``int_0^L cos(a + w tau) dtau``, elementwise, ``L cos(a)`` where ``w = 0``."""
    a = np.asarray(a, np.float64); w = np.asarray(w, np.float64)
    small = np.abs(w) < 1e-12
    ws = np.where(small, 1.0, w)
    return np.where(small, L * np.cos(a), (np.sin(a + ws * L) - np.sin(a)) / ws)


def bridge_window_matrix(T, K, t0, T_new, K_new):
    """``(K_new + 2, K + 2)``: the linear map taking a bridge's stored vector ``[x0, d, beta_1..K]`` on ``[0, T]`` to the
    stored vector of the SAME function restricted to the window ``[t0, t0 + T_new]`` and re-projected on that
    window's basis -- the window's exact start ``I(t0)`` and displacement ``I(t0 + T_new) - I(t0)``, and the bands
    ``beta'_j = int_0^T' u'(tau) s'_j(tau) dtau`` of its bridge residual, each ``int`` in closed form. The chord
    contributes nothing to ``u'`` (its restriction is again a chord), so the map on the bands is from the parent's
    bands alone; what the series holds beyond ``K_new`` on the window is the re-projection's truncation, which the
    certificate measures (RPK.md 9.5.4: the band-limited prefix is the function cut and re-projected)."""
    T, T_new, t0 = float(T), float(T_new), float(t0)
    K, K_new = int(K), int(K_new)
    k = np.arange(1, K + 1); om = np.pi * k / T
    j = np.arange(1, K_new + 1); omp = np.pi * j / T_new
    s_t0 = np.sqrt(2.0 / T) * np.sin(om * t0)
    s_t1 = np.sqrt(2.0 / T) * np.sin(om * (t0 + T_new))
    M = np.zeros((K_new + 2, K + 2))
    M[0, 0] = 1.0; M[0, 1] = t0 / T; M[0, 2:] = s_t0
    M[1, 1] = T_new / T; M[1, 2:] = s_t1 - s_t0
    if K and K_new:
        # I1[j, k] = int_0^T' sin(om_k (t0 + tau)) sin(om'_j tau) dtau
        #          = 1/2 [ int cos(om_k t0 + (om_k - om'_j) tau) - int cos(om_k t0 + (om_k + om'_j) tau) ]
        a = (om * t0)[None, :]
        I1 = 0.5 * (_cos_int(a, om[None, :] - omp[:, None], T_new) - _cos_int(a, om[None, :] + omp[:, None], T_new))
        sign = (-1.0) ** j
        I2 = (1.0 - sign) / omp                                           # int_0^T' sin(om'_j tau) dtau
        I3 = -T_new * sign / omp                                          # int_0^T' tau sin(om'_j tau) dtau
        delta = s_t1 - s_t0
        A = np.sqrt(2.0 / T) * np.sqrt(2.0 / T_new) * I1 - np.sqrt(2.0 / T_new) * (np.sin(om * t0) * np.sqrt(2.0 / T))[None, :] * I2[:, None] \
            - np.sqrt(2.0 / T_new) * (delta[None, :] / T_new) * I3[:, None]
        M[2:, 2:] = A
    return M


def mode_window_matrix(T, K, t0, T_new, K_new):
    """``(K_new, K)``: the linear map taking a field's cosine modes ``c_k`` on ``[0, T]`` to the modes of the same
    function on the window ``[t0, t0 + T_new]``, ``c'_j = int_0^T' e_k(t0 + tau) e'_j(tau) dtau`` in closed form."""
    T, T_new, t0 = float(T), float(T_new), float(t0)
    k = np.arange(int(K)); om = np.pi * k / T
    j = np.arange(int(K_new)); omp = np.pi * j / T_new
    nk = np.full(int(K), np.sqrt(2.0 / T)); nk[0] = 1.0 / np.sqrt(T)
    nj = np.full(int(K_new), np.sqrt(2.0 / T_new)); nj[0] = 1.0 / np.sqrt(T_new)
    a = (om * t0)[None, :]
    B = 0.5 * (_cos_int(a, om[None, :] - omp[:, None], T_new) + _cos_int(a, om[None, :] + omp[:, None], T_new))
    return nj[:, None] * nk[None, :] * B


def window_of_pack(pack, t0, T_new, *, K=None, blt_K=None, path_K=None, id=None, envelope=None, position_container=None,
                   blt_container=None, blt_dtype=np.float32, field_container=None, device="auto", provenance=None):
    """The window ``[t0, t0 + T_new]`` of a one-window ``pack`` as a pack of its own, every band-stored channel the
    stored function cut and re-projected on the window's basis (:func:`bridge_window_matrix`,
    :func:`mode_window_matrix`; RPK.md 9.5.4), the events sliced to the window, exactly -- what ``prefix`` (``t0 =
    0``) and ``rewindow`` build. ``K`` / ``blt_K`` / ``path_K`` are the window's bands (the parent's bands per second
    by default, at least 2); ``position_container``, ``blt_container`` and ``field_container`` the window's
    containers (None: the parent's own ranges; ``"derived"``: derived for the window's floor). Its certificate: the walk-free terms at the parent's block, plus the RE-PROJECTION's
    truncation measured on the battery -- the parent's exact replay of the window (its bands with the waveform at
    ``t0``) against the child's, per channel -- recorded as ``err_reprojection`` and in ``err_max``. ``envelope`` is
    what it is certified under, the parent's (:meth:`~dmipy_replay.replay.replay.ReplayPack.stated_envelope`) by
    default. The child declares stored contact separately and serves surface relaxivity exactly when its
    ``rho2_over_D_max`` is positive. Its voxel floors are measured on the parent's starting census if available.
    Without that census or a measured table it declares the pooled ``scope="whole_cell"`` row."""
    from .host_dither import refuse_host_coding
    refuse_host_coding(pack.meta, "window_of_pack (a prefix or a re-windowing)")
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.replay.compression import (
        read_position_coeffs,
        cosine_projection,
        band_projection,
        surface_logweight_bridge,
    )
    from .weighted_field import CHANNEL, reproject
    if pack.n_windows != 1:
        raise ValueError("window_of_pack reads a one-window pack (pack.window(i) for a window of a table)")
    T, h = float(pack.T_window), float(pack.dt)
    t0, T_new = float(t0), float(T_new)
    if t0 < -1e-12 or t0 + T_new > T * (1.0 + 1e-9) or T_new <= 0:
        raise ValueError(f"the window [{t0:.6g}, {t0 + T_new:.6g}] s is not within the pack's walk of {T:.6g} s")
    n_new = max(int(round(T_new / h)), 2)
    T_new = float(T_new)
    env = _cx.certified_envelope(stated_envelope(pack) if envelope is None else envelope, pack.substrate)
    ch = dict(pack.meta.get("compression", {}).get("channels", {}) or {})
    wp = pack.meta["walk_params"]
    K_new = int(K) if K is not None else max(2, int(np.ceil(pack.K * T_new / T)))
    K_new = min(K_new, int(pack.K))
    # positions
    C = read_position_coeffs(pack.arrays, dtype=np.float64)                               # (n_w, K+2, 3)
    M = bridge_window_matrix(T, pack.K, t0, T_new, K_new)
    Cn = np.einsum("jk,wkc->wjc", M, C)
    n_t_new = n_new + 1; h_new = T_new / n_new
    G, gmeta = _cx.acquisition_battery(n_t_new, h_new, env)
    # the battery's last sample is the readout, held over nothing: dropped on the parent's side too, where the longer
    # window would otherwise integrate it
    # the battery is on the WINDOW's clock; on the parent's clock it starts at t0, which band_projection's t0 (the
    # window's start on the waveform's clock) expresses as -t0
    W_par = band_projection(G[:, :-1], h_new, T, pack.K, t0=-t0)                          # the parent's exact reading of the window
    W_chi = band_projection(G[:, :-1], h_new, T_new, K_new)
    phi_par = GAMMA * np.einsum("wkc,mkc->wm", C, W_par)
    phi_chi = GAMMA * np.einsum("wkc,mkc->wm", Cn, W_chi)
    w = np.asarray(pack.spin_weights, np.float64)
    err_pos = float(complex_abs(_cx._mean_signal(phi_chi, w=w) - _cx._mean_signal(phi_par, w=w)).max())
    floor = _cx.measure_floor_coded(Cn, h_new, n_t_new, env, w=w, device=device)
    floor_t = float(floor["floor_max"])
    pc = _container(position_container if position_container is not None else _container_of_meta(pack.meta["compression"].get("container")))
    if isinstance(pc, _cx.DerivedContainer):
        pc = pc.bound(floor=floor_t, dt=h_new, env=env)
    pos_meta = dict(method=_r_compression.POSITION_METHOD, K=K_new, T=T_new)
    if pc is None:
        pos_arrays = _cx.pack_position_arrays(Cn, np.float32)
    else:
        pc = _cx.resolve_container(pc, Cn[:, 2:, :], n_t_new)
        pos_arrays = _cx.pack_position_arrays(Cn, np.float32, container=pc)
        pos_meta["container"] = [{"bands": [k0, k1], "bits": b} for k0, k1, b in _r_compression._band_ranges(pc, K_new)]
    scales = None if pc is None else _r_compression.band_scales(pos_arrays, "pos_band_scale", Cn.shape[0])
    D = float(wp["diffusivity"])
    blk = wp["block"]
    qv = wp.get("qv") or {}
    qv_pos = None if qv.get("positions") is None else np.asarray(qv["positions"], np.float64) * (T_new / T)
    qv_b = None if qv.get("local_time") is None else float(qv["local_time"]) * (T_new / T)
    rho = _cx.envelope_rho2_max(env) / D
    arrays = dict(pos_arrays)
    chan_meta = {}
    channels = dict(gradient=True, susceptibility=False, T1T2=False, rho2=False, mt=False)
    err_rep = dict(positions=err_pos)
    # the contact bridge
    if "boundary_local_time" in ch and pack.has_surface:
        bm = dict(ch["boundary_local_time"]); bm.setdefault("K", _r_compression.c2_bands_K(pack.arrays, bm))
        a = np.asarray(pack.arrays["blt_start"], np.float64); e = np.asarray(pack.arrays["blt_endpoint"], np.float64)
        Bb = _r_compression.bridge_bands(pack.arrays, bm)
        Kb_new = int(blt_K) if blt_K is not None else max(2, int(np.ceil(int(bm["K"]) * T_new / T)))
        Kb_new = min(Kb_new, int(bm["K"]))
        Mb = bridge_window_matrix(T, int(bm["K"]), t0, T_new, Kb_new)
        vec = np.concatenate([a[:, None], (e - a)[:, None], Bb], axis=1)                   # (n_w, K+2)
        vn = vec @ Mb.T
        a_new, e_new = vn[:, 0], vn[:, 0] + vn[:, 1]
        bc = _container(blt_container if blt_container is not None else _container_of_meta(bm.get("container")))
        a_, cm_ = _encode_contact(e_new - a_new, vn[:, 2:], bc, T=T_new, h=h_new, D=D, env=env, w=w,
                                  floor=None, dtype=blt_dtype)
        arrays.update(a_); chan_meta["boundary_local_time"] = dict(cm_, declared="present"); channels["rho2"] = True
        # the re-projection's error on the contact: the gated contact of the battery's gates, parent at t0 vs child
        gates = np.stack(_battery_gates(n_t_new, 1))
        lw_par = np.stack([surface_logweight_bridge(pack.arrays, bm, rho, gt, h_new, t0=-t0) for gt in gates])
        lw_chi = np.stack([surface_logweight_bridge(a_, cm_, rho, gt, h_new) for gt in gates])
        e_rep = max(float(np.abs(np.exp(lw_chi) - np.exp(lw_par)).mean(axis=1).max()), 0.0)
        err_rep["local_time"] = e_rep
    # the field modes
    field_terms = None
    pm = ch.get("susc_field_basis")
    if pm is not None:
        Cf, names = susc_path_coeffs(pack.arrays, pm)                                     # (n_w, n_ch_full, K_f)
        if CHANNEL in ch:
            Kf_new = int(pm["K"])
            if path_K is not None and int(path_K) != Kf_new:
                raise ValueError("weighted_field_plan: changing the field band requires a new plan")
        else:
            Kf_new = int(path_K) if path_K is not None else max(2, int(np.ceil(int(pm["K"]) * T_new / T)))
        Kf_new = min(Kf_new, int(pm["K"]))
        Mf = mode_window_matrix(T, int(pm["K"]), t0, T_new, Kf_new)
        Cfn = np.einsum("jk,wck->wcj", Mf, Cf)
        chi_i, ca = _field_scale(env, pack.substrate)
        B0_r, chi_r = field_rule_scale(pack.substrate, env)
        fc = _field_container(field_container if field_container is not None else FieldCodec.of(pm))
        if isinstance(fc, DerivedFieldContainer):
            fc = fc.bound(floor=floor_t, B0=B0_r, chi_iso=chi_i, chi_aniso=ca)
        a_, pm_new = susc_path_encode_modes(np.transpose(Cfn, (0, 2, 1)), names, T=T_new, container=fc, trace_residual=pm.get("trace_residual"),
                                            max_refocus_pulses=env.get("max_refocus_pulses") or pm.get("max_refocus_pulses"),
                                            read_interval=pm.get("read_interval"), device=device)
        pm_new["band"] = dict(rule="reprojected", parent_K=int(pm["K"]), K=Kf_new)
        pm_new["read"] = pm.get("read")
        arrays.update(a_); chan_meta["susc_field_basis"] = pm_new
        if CHANNEL in ch:
            weighted, chan_meta[CHANNEL] = reproject(pack, pm_new, Mf, window=int(round(t0 / T_new)))
            arrays.update(weighted)
        chan_meta["susceptibility_grid"] = dict(ch.get("susceptibility_grid") or {})
        channels["susceptibility"] = True
        gm = chan_meta["susceptibility_grid"]
        gates = np.stack(_battery_gates(n_t_new, max(1, Kf_new // 2)))
        g_par = cosine_projection(gates[:, :-1, None], h_new, T, int(pm["K"]), t0=-t0)[:, :, 0]
        g_chi = cosine_projection(gates[:, :-1, None], h_new, T_new, Kf_new)[:, :, 0]
        Cq_new, _ = susc_path_coeffs(a_, pm_new)
        e_rep = 0.0
        B0 = _cx.envelope_B0_max(env)
        for th in (env.get("theta_deg") or [0, 90]):
            tt = np.deg2rad(float(th)); d = [np.sin(tt), 0.0, np.cos(tt)]
            f_par = susc_path_field(np.einsum("gk,wck->wcg", g_par, Cf), d, B0=B0, chi_iso=chi_i, chi_aniso=(ca if gm.get("has_aniso") else 0.0), has_aniso=bool(gm.get("has_aniso")))
            f_chi = susc_path_field(np.einsum("gk,wck->wcg", g_chi, Cq_new), d, B0=B0, chi_iso=chi_i, chi_aniso=(ca if gm.get("has_aniso") else 0.0), has_aniso=bool(gm.get("has_aniso")))
            S_par = (w[:, None] * np.exp(1j * GAMMA * f_par)).sum(0) / w.sum()
            S_chi = (w[:, None] * np.exp(1j * GAMMA * f_chi)).sum(0) / w.sum()
            e_rep = max(e_rep, float(complex_abs(S_chi - S_par).max()))
        err_rep["field"] = e_rep
        qv_f = None if qv.get("field") is None else np.asarray(qv["field"], np.float64) * (T_new / T)
        if qv.get("field_increments") is None:
            raise ValueError("this pack carries no walk_params.qv.field_increments (RPK.md 9.5.5), which the field read's term "
                             "of a window is charged on; re-walk it with a conformant producer")
        read = pm.get("read") or {}
        at = ((pack.meta.get("replay_envelope") or {}).get("field_read") or {}).get("term_at") or {}
        if at.get("floor") is None:
            raise ValueError("this pack's replay_envelope.field_read.term_at states no floor, the term its field read is "
                             "held to and a window's field read is charged at; re-walk it with a conformant producer")
        field_terms = _field_terms(T_new, h_new, int(blk["m"]), Kf_new, qv_f if qv_f is not None else np.zeros(1), env,
                                   dict(dt_f=float(wp["field_read_interval"]), B0=B0_r, chi=chi_r, floor=float(at["floor"]),
                                        qv_increments=np.asarray(qv["field_increments"], np.float64) * (T_new / T),
                                        constants=read.get("constants")))
        field_terms["quantisation_eps"] = field_quantisation(a_, pm_new, env, T=T_new, h=h_new, B0=B0_r, chi_iso=chi_i, chi_aniso=ca).eps
    # the occupancy: events sliced to the window
    if "compartment" in ch:
        from dmipy_replay.replay.events import events_within
        cols = {}
        for col in ch["compartment"]["columns"]:
            start, ev = _r_compression.occupancy_events(pack.arrays, col)
            if ev is None:
                cols[col["name"]] = (start, None)
            else:
                ev_w, lab0 = events_within(ev, start, t0, t0 + T_new)
                cols[col["name"]] = (lab0, ev_w)
        a_, cm_ = _cx.encode_events_occupancy(cols, t0=t0)
        arrays.update(a_); chan_meta["compartment"] = cm_; channels["T1T2"] = True
        channels["mt"] = any(c["name"] == "bound" for c in cm_["columns"])
        if "spin_weights" in pack.arrays:
            arrays["spin_weights"] = np.asarray(pack.arrays["spin_weights"], np.float32)
    fid = _derived_certificate(scales, T=T_new, h=h_new, K=K_new, m=int(blk["m"]), D=D, env=env, floor=floor,
                               qv_pos=qv_pos, qv_contact=qv_b, rho_over_D=(None if qv_b is None else rho),
                               rounding_rel=(float(blk.get("k0_residual_relative") or 0.0) if blk.get("precision", "float32") == "float32" else None),
                               field=field_terms, h_round=blk.get("round_s"))
    fid["err_reprojection"] = float(max(err_rep.values()))
    fid["reprojection"] = {k: float(v) for k, v in err_rep.items()}
    fid["err_max"] = float(fid["err_max"] + fid["err_reprojection"])
    fid["within_2x_floor"] = bool(fid["err_max"] <= 2.0 * fid["floor_max"])
    fid["terms"] = _terms_of(dict(fid, has_contact=channels["rho2"], field=field_terms))
    field_roundoff = (pack.meta["fidelity"].get("terms") or {}).get("field_roundoff")
    if pm is not None and field_roundoff is not None:
        fid["terms"]["field_roundoff"] = field_roundoff
    fid["terms"]["reprojection"] = fid["err_reprojection"]
    _cover_terms(fid)
    comp_meta = dict(method=_r_compression.POSITION_METHOD, K=K_new, walker_preserving=True, container=pos_meta.get("container"),
                     temporal_bandwidth_hz=float(K_new) / (2.0 * T_new))
    fid = _round_certificate(fid)                                       # the tiers read the floor the pack states
    comp_meta["precision_tiers"] = _precision_tiers(arrays, pack.n_walkers, fid.get("floor_max"),
                                                    bool(pack.meta["compression"].get("precision_tiers", {}).get("walkers_shuffled", True)))
    comp_meta["channels"] = chan_meta
    env_out = dict(pack.meta.get("replay_envelope") or {})
    tissue = _envelope_tissue(env, D, contact=channels["rho2"], field=channels["susceptibility"])
    env_out.update(bulk_relaxation=channels["T1T2"], surface_relaxivity=tissue["rho2_over_D_max"] > 0,
                   field=channels["susceptibility"], tissue=tissue,
                   magnetization_transfer=channels["mt"], acquisition=dict(env_out.get("acquisition")
                                                                      or _envelope_summary(_cx.read_envelope(pack), env, T_new, float(K_new) / (2.0 * T_new))))
    if pm is not None:
        env_out["acquisition"]["field_modes"] = int(chan_meta["susc_field_basis"]["K"])
        env_out["acquisition"]["max_refocusing_pulses"] = int(chan_meta["susc_field_basis"]["max_refocus_pulses"])
    wp_new = dict(wp, T_max=T_new, windows=dict(n=1, T=T_new, walks=[dict(first=0, last=0, seed=wp.get("seed"))]),
                  block=dict(blk, n_blocks=n_new), qv={k: v for k, v in dict(positions=(None if qv_pos is None else [float(x) for x in qv_pos]),
                                                                              local_time=qv_b, field=(None if pm is None or qv.get("field") is None else [float(x) for x in np.asarray(qv["field"]) * (T_new / T)]),
                                                                              field_increments=(None if pm is None or qv.get("field_increments") is None else [float(x) for x in np.asarray(qv["field_increments"]) * (T_new / T)])).items() if v is not None})
    meta = dict(rpk_schema_version=RPK_SCHEMA_VERSION, id=(id or pack.meta.get("id")), compression=comp_meta, walk_params=wp_new,
                replay_envelope=env_out, fidelity=fid,
                provenance=dict(provenance or copy_provenance(pack.meta.get("provenance")), code=_code(),
                                window=dict(parent_id=pack.meta.get("id"), parent_digest=pack.digest, t0=t0, T=T_new, parent_T=T,
                                            parent_K=int(pack.K), K=K_new,
                                            note="the parent's stored functions cut to the window and re-projected on its basis "
                                                 "(bridge_window_matrix, mode_window_matrix); the re-projection's truncation is "
                                                 "measured on the battery against the parent's exact reading of the window "
                                                 "(fidelity.err_reprojection)")),
                license=pack.meta.get("license"), citation=pack.meta.get("citation"), substrate=pack.meta.get("substrate"))
    for key in ("pack_license", "pack_license_url"):
        if pack.meta.get(key):
            meta[key] = pack.meta[key]
    meta["fidelity"]["battery"] = {k: np.asarray(env[k]).tolist() for k in _cx.default_battery()}
    _cx.restate_one_maximum(meta)
    from .weighted_field import state_escape_requirement
    state_escape_requirement(meta, arrays)
    comp_start = _start_pool(pack.arrays, pack.meta)
    parent_summary = spatial_voxel_summary(pack.meta)
    if comp_start is not None or parent_summary is not None:
        from dmipy_replay.phantom.grid import Grid

        domain = meta["substrate"]["domain"]
        cell_wide = parent_summary is None or is_cell_grid(parent_summary["grid"], domain)
        grid = cell_grid(domain) if cell_wide else Grid.from_meta(parent_summary["grid"])
        view = ReplayPack(arrays, meta, source=None)
        rows = measure_voxel_rows([view], grid, comp_start, env, weights=w, device=device,
                                  start_positions=C[:, 0, :], cell_wide=cell_wide)
        store_voxel_rows(arrays, meta["fidelity"], grid, rows, cell_wide=cell_wide, shards=1, recertified=True)
    else:
        declare_whole_cell_fidelity(meta)
    return ReplayPack(arrays, meta, source=None)


def copy_provenance(prov):
    import copy
    return copy.deepcopy(prov or {})


def _container_of_meta(ranges):
    """The builder's container knob from a stored ranges list (``[{"bands": [k0, k1], "bits": b}, ...]``): the float
    container for None."""
    if not ranges:
        return None
    return tuple((None if i == len(ranges) - 1 else int(r["bands"][1]), int(r["bits"])) for i, r in enumerate(ranges))
