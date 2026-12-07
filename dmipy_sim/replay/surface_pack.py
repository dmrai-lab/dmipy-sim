"""The pack of a surface pool's walk (:func:`dmipy_sim.engine.surface_pool.walk_surface_pool`): its tensors, its
certificate, and the CPU reference reading of it.

Everything is as for any pack: the lab positions' bridge bands (``pos_x`` .. ``pos_z``, the float32 container), and
the pool's path basis ``{cos n phi, sin n phi, n = 1 .. N_b}`` in the field channel's layout (``susc_path_dct``
``(n_w, 2 N_b, K_c3)``, ``susc_path_scale``), stored DITHERED (:func:`~dmipy_sim.replay.bank.quantise_surface_path`),
and the instance each walker walks on (``surface_instance`` ``(n_w,)`` int32; all 0 for a pool on one instance). The
certificate is the walk-free one of every coefficient pack (:func:`~dmipy_sim.replay.bank._derived_certificate`),
computed on the surface pool's OWN walk -- the truncation at the pool's ``D``, the quadrature on its measured
quadratic variation, the float32 rounding, its own Monte-Carlo floor -- with the basis' terms in place of the
susceptibility field's: the basis carries no ``B0 chi``; a reader supplies the field's Fourier coefficients on the
walker's circle, ``w(phi) = A + sum_{n <= N_b} (a_n cos n phi + b_n sin n phi)`` (rad/s), and the pack is certified up
to a stated ``rate_max`` (rad/s; one bound, or one per order ``n = 1 .. N_b``) bounding ``sqrt(a_n^2 + b_n^2)``. The
constant ``A`` is exact (``A int gate dt``, the same for every walker); the field's orders beyond ``N_b`` are not in
the pack, and a reading that supplies one is refused (``surface_basis_order``): their rest is the reader's bound.

The substrate spec's dataclasses do not carry a surface pool yet, so this pack is held in memory as ``(arrays, meta)``
and read by :func:`surface_signal`, the reference reading (the band projection of the gradient, the cosine projection
of the gate on the basis' modes); it is not written as an ``.rpk`` file in this revision.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dmipy_analytic.constants import GAMMA
from ..coefficient_walk import CoefficientWalk


class SurfaceBasisError(ValueError):
    """A reading of a surface pack the pack does not certify; ``code`` names the rule (``surface_basis_order``: a
    coefficient beyond the pack's ``N_b``; ``surface_basis_rate``: an order's amplitude ``sqrt(a_n^2 + b_n^2)`` above
    the certified ``rate_max``; ``surface_basis_coefficients``: coefficient arrays of another shape)."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


def _rates(rate_max, order):
    """``rate_max`` as one bound per order ``(order,)`` (rad/s)."""
    r = np.asarray(rate_max, np.float64).reshape(-1)
    if r.size == 1:
        r = np.full(int(order), float(r[0]))
    if r.size != int(order) or not (np.isfinite(r).all() and (r >= 0).all()):
        raise ValueError(f"rate_max is one bound or one per order 1..{order} (rad/s, >= 0); got {rate_max!r}")
    return r


def _basis_terms(walk, env, rate_max, step):
    """The basis' terms in the certificate's ``field`` form, at ``rate_max`` ``(N_b,)`` bounding each order's
    amplitude ``|c_n| = sqrt(a_n^2 + b_n^2)``. The phase of order ``n`` is ``|c_n| int gate cos n (phi - phi_n) dt``
    and ``(a cos x + b sin x)^2 <= a^2 + b^2``, so one order's series has at most ``|c_n|^2 (Q_cos n + Q_sin n)`` of
    quadratic variation, and the orders add as their roots (Minkowski over the walkers' mean): the combined measure is
    ``(sum_n rate_n sqrt(Q_cos n + Q_sin n))^2``, the bound over every orientation of every order. ``quadrature``:
    half of ``sum_k g_k^2 rel(m, omega_k h)`` times that measure on the trapezoid's QV, over ``T``, at the worst
    battery gate; ``field_read``: :func:`~dmipy_sim.engine.accumulate.field_read_term` on the read series' QV with the
    same fold (each channel's QV scaled by ``(rate_n / rate_max)^2``, at ``gamma B0 chi = max rate``);
    ``quantisation_eps``: the dithered container's phase, ``sqrt(sum_k g_k^2 sum_n rate_n^2 max(step_cos n,k,
    step_sin n,k)^2 / 12)`` at the worst gate. The constant ``A`` enters none: the reader forms it exactly."""
    from . import compression as _cx
    from .bank import _battery_gates
    from dmipy_replay.replay import compression as _r
    from ..engine.accumulate import field_read_term
    T, h, m = float(walk.T_window), float(walk.h), int(walk.m)
    Kc = int(walk.K_c3)
    n_t = int(round(T / h)) + 1
    gates = np.stack(_battery_gates(n_t, max(1, Kc // 2)))
    g = _r.cosine_projection(gates[:, :, None], h, T, Kc)[:, :, 0]                          # (n_g, Kc)
    k = np.arange(Kc)
    rel = _cx.quadrature_rel(m, h, np.pi * k / T)
    rate = np.asarray(rate_max, np.float64)                                                 # (N_b,)
    w2 = np.repeat(rate, 2)                                                                 # per channel (cos, sin)
    qf = np.asarray(walk.qv_field, np.float64).sum(axis=1).mean(axis=0)                     # (n_ch,)
    measure = float((rate * np.sqrt(qf[0::2] + qf[1::2])).sum()) ** 2
    quad = 0.5 * float(((g ** 2 * rel[None, :]).sum(axis=1) * measure / T).max())
    qd = np.asarray(walk.qv_field_increments, np.float64).sum(axis=1).mean(axis=0)           # (n_ch,)
    top = float(rate.max()) if rate.size else 0.0
    read = 0.0 if top == 0 else field_read_term(float(walk.field_read_interval), qd * (w2 / top) ** 2, top / GAMMA, 1.0)
    s2 = (rate[:, None] ** 2 * np.maximum(step[0::2], step[1::2]) ** 2).sum(axis=0)         # (Kc,)
    eps = float(np.sqrt(((g ** 2) * s2[None, :]).sum(axis=1).max() / 12.0))
    return dict(quadrature=float(quad), field_read=float(read), quantisation_eps=eps)


@dataclass(frozen=True)
class _SurfaceEncoding:
    """The encoded inputs shared by surface measurement and pack construction."""

    walk: CoefficientWalk
    rates: np.ndarray
    env: dict
    positions: np.ndarray
    path: dict
    path_meta: dict


def _encode_surface(walk, *, envelope, rate_max, basis_bits, dither_seed, battery):
    from . import compression as _cx
    from .bank import quantise_surface_path

    if walk.work is None or walk.work.get("pool_rule") != "surface":
        raise ValueError("surface_pack packs the walk of a surface pool (walk_surface_pool)")
    if int(walk.n_windows) != 1:
        raise ValueError(f"surface_pack packs one storage window; the walk has {walk.n_windows}")
    order = int(walk.field_basis["order"])
    rates = _rates(rate_max, order)
    env = _cx.certificate_settings(envelope, battery)
    C = np.asarray(walk.position_coeffs, np.float32)[:, 0]                                    # (n_w, K + 2, 3)
    names = list(walk.field_basis["channels"])
    pa, pmeta = quantise_surface_path(np.asarray(walk.field_coeffs)[:, 0], names, T=walk.T_window, bits=basis_bits,
                                      dither_seed=dither_seed, first_walker=walk.first_walker)
    pmeta.update(order=order, coefficients="w(phi) = A + sum_{n=1}^{order} (a_n cos n phi + b_n sin n phi); A exact "
                                           "(A int gate dt), not a channel")
    return _SurfaceEncoding(walk, rates, env, C, pa, pmeta)


def surface_certificate(walk, *, envelope, rate_max, basis_bits, dither_seed, battery=None) -> dict:
    """Measure the fidelity of a one-window surface-pool walk at the given encoding settings.

    ``envelope`` supplies the gradient band (Hz) and amplitude (T/m), and ``battery`` can override its
    acquisition battery. ``rate_max`` is one amplitude bound for all orders or one per order (rad/s).
    The result includes ``err_max``, its absolute complex signal error terms, and the Monte-Carlo floor,
    using the basis quantised at ``basis_bits`` (8 or 16) with ``dither_seed``. :func:`surface_pack` enforces
    the error share when building a pack. This function measures without applying a share.
    """
    from . import compression as _cx
    from .bank import _derived_certificate

    encoded = walk if isinstance(walk, _SurfaceEncoding) else _encode_surface(
        walk, envelope=envelope, rate_max=rate_max, basis_bits=basis_bits, dither_seed=dither_seed, battery=battery)
    walk = encoded.walk
    env = encoded.env
    T, h = float(walk.T_window), float(walk.h)
    floor = _cx.measure_floor_coded(encoded.positions.astype(np.float64), h, int(walk.block["n_blocks"]) + 1,
                                    env, device="numpy")
    field = _basis_terms(walk, env, encoded.rates, np.asarray(encoded.path["susc_path_scale"], np.float64))
    fid = _derived_certificate(None, T=T, h=h, K=int(walk.K), m=int(walk.m), D=float(walk.diffusivity), env=env,
                               floor=floor, qv_pos=np.asarray(walk.qv_positions, np.float64).sum(axis=1).mean(axis=0),
                               rounding_rel=float(walk.block["k0_residual_relative"]), field=field)
    fid["surface_basis"] = dict(order=encoded.path_meta["order"], rate_max=[float(x) for x in encoded.rates], terms=field,
                                read="A + sum_n (a_n cos n phi + b_n sin n phi), n <= order, "
                                     "sqrt(a_n^2 + b_n^2) <= rate_max[n - 1]; A exact")
    return fid


def surface_pack(walk, *, envelope, rate_max, err_share, dither_seed, basis_bits=8, battery=None):
    """Build ``(arrays, meta)`` for a one-window surface-pool walk.

    The pack stores float32 positions, the basis dithered at ``basis_bits`` with ``dither_seed``, and each
    walker's instance. :func:`surface_certificate` measures fidelity for the gradient ``envelope``,
    optional acquisition ``battery``, and per-order amplitude bounds ``rate_max`` (rad/s).
    ``meta["fidelity"]`` also records ``err_share``, a finite, nonnegative share of absolute complex
    signal error. Raises ``ValueError`` with ``surface_certificate_exceeds_share`` when the measured
    ``err_max`` exceeds the share.
    """
    from . import compression as _cx

    err_share = float(err_share)
    if not np.isfinite(err_share) or err_share < 0:
        raise ValueError(f"err_share must be finite and nonnegative; got {err_share!r}")
    encoded = _encode_surface(walk, envelope=envelope, rate_max=rate_max, basis_bits=basis_bits,
                              dither_seed=dither_seed, battery=battery)
    fid = surface_certificate(encoded, envelope=envelope, rate_max=rate_max, basis_bits=basis_bits,
                              dither_seed=dither_seed, battery=battery)
    err_max = fid["err_max"]
    if err_max > err_share:
        largest_term = max((key for key in fid if key.startswith("err_") and key != "err_max"), key=fid.__getitem__)
        raise ValueError(f"surface_certificate_exceeds_share: err_max={err_max!r} exceeds err_share={err_share!r}; "
                         f"largest term {largest_term}={fid[largest_term]!r}")
    surface_basis = fid.pop("surface_basis")
    fid.update(err_share=err_share, surface_basis=surface_basis)
    arrays = _cx.pack_position_arrays(encoded.positions, np.float32)
    arrays.update(encoded.path)
    arrays["surface_instance"] = np.asarray(walk.stepping["instance"], np.int32)
    T, h = float(walk.T_window), float(walk.h)
    env = encoded.env
    meta = dict(walk_params=dict(T=T, K=int(walk.K), block=dict(h=h, m=int(walk.m), n_blocks=int(walk.block["n_blocks"])),
                                 diffusivity=float(walk.diffusivity)),
                compression=dict(positions="float32", channels=dict(susc_field_basis=encoded.path_meta)),
                provenance=dict(walk=dict(walk.work)), fidelity=fid,
                acquisition=dict(bound="envelope", name=env.get("name"), band_hz=env["band_hz"], G_max=env["G_max"]))
    return arrays, meta


def field_coefficients(order, A=0.0, terms=()):
    """``(A, a, b)``: the coefficients ``a``, ``b`` ``(order,)`` of ``w(phi) = A + sum_j B_j cos n_j (phi - phi_j)``
    with ``terms`` an iterable of ``(n_j, B_j, phi_j)`` (rad/s, rad; several terms of one order add, as a sheath's own
    n = 2 term and its neighbours' do): ``a_n = sum B_j cos n phi_j``, ``b_n = sum B_j sin n phi_j`` over the terms of
    order ``n``. An order beyond ``order`` is refused (``surface_basis_order``)."""
    a, b = np.zeros(int(order)), np.zeros(int(order))
    for n, Bn, ph in terms:
        if not 1 <= int(n) <= int(order):
            raise SurfaceBasisError("surface_basis_order", f"the field's order {n} is not in the basis 1..{order}")
        a[int(n) - 1] += Bn * np.cos(int(n) * ph)
        b[int(n) - 1] += Bn * np.sin(int(n) * ph)
    return float(A), a, b


def surface_signal(arrays, meta, G, gate, dt_wf, *, A, a, b, subtract_dither=True):
    """The complex signal and its standard error of a surface pack ``(arrays, meta)`` under the gradient ``G``
    ``(n_wf, 3)`` (T/m, the EFFECTIVE gradient: gated by the refocusing) and the field gate ``gate`` ``(n_wf,)`` (the
    effective gate, +1 / -1 / 0), both sample-and-hold on ``dt_wf`` from the window's start, with the field ``w(phi) =
    A + sum_n (a_n cos n phi + b_n sin n phi)`` on the walkers' circles (``A`` rad/s, one or ``(n_instances,)``; ``a``,
    ``b`` ``(N,)`` rad/s, ``N <= N_b``, or ``(n_instances, N)``; a per-instance value read at each walker's
    ``surface_instance``): per walker ``exp(i
    (gamma sum C W + A int gate dt + sum_k g_k sum_n (a_n cc_nk + b_n cs_nk)))``, the mean over walkers and its
    standard error. A coefficient beyond the pack's ``N_b`` is refused by name (``surface_basis_order``): the pack does
    not carry it, and its rest is the reader's to bound; so is an order above its certified amplitude
    (``surface_basis_rate``)."""
    from dmipy_replay.replay import compression as _r
    from .bank import dequantise_surface_path
    wp = meta["walk_params"]
    T, K = float(wp["T"]), int(wp["K"])
    pm = meta["compression"]["channels"]["susc_field_basis"]
    order = int(pm["order"])
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or a.ndim not in (1, 2):
        raise SurfaceBasisError("surface_basis_coefficients", f"a {a.shape} and b {b.shape} are one (N,) pair or one "
                                                              "(n_instances, N) pair")
    if a.shape[-1] > order:
        if np.any(a[..., order:] != 0) or np.any(b[..., order:] != 0):
            raise SurfaceBasisError("surface_basis_order", f"the field has orders up to {a.shape[-1]}; the pack's "
                                                           f"basis holds 1..{order}")
        a, b = a[..., :order], b[..., :order]
    N = a.shape[-1]
    rate = np.asarray(meta["fidelity"]["surface_basis"]["rate_max"], np.float64)[:N]
    amp = np.hypot(a, b)
    if np.any(amp > rate * (1 + 1e-12)):
        n = int(np.argmax((amp > rate * (1 + 1e-12)).reshape(-1, N).any(axis=0))) + 1
        raise SurfaceBasisError("surface_basis_rate", f"the field's order {n} has amplitude "
                                                      f"{float(amp[..., n - 1].max()):.4g} rad/s; the pack is "
                                                      f"certified to {rate[n - 1]:.4g} (fidelity.surface_basis.rate_max)")
    C = np.stack([np.asarray(arrays[x], np.float64) for x in ("pos_x", "pos_y", "pos_z")], axis=2)   # (n_w, K + 2, 3)
    W = _r.band_projection(np.asarray(G, np.float64)[None], float(dt_wf), T, K)[0]                 # (K + 2, 3)
    phi = GAMMA * np.einsum("wkc,kc->w", C, W)
    gate = np.asarray(gate, np.float64)
    A = np.asarray(A, np.float64)
    if A.ndim == 1:                                      # one constant per instance: each walker its own
        A = A[np.asarray(arrays["surface_instance"])]
    elif A.ndim != 0:
        raise SurfaceBasisError("surface_basis_coefficients", f"A is one constant or one per instance; got {A.shape}")
    phi = phi + A * float(gate.sum()) * float(dt_wf)
    if N:
        c = dequantise_surface_path(arrays, pm, subtract_dither=subtract_dither)[:, : 2 * N]     # (n_w, 2N, Kc)
        g = _r.cosine_projection(gate[None, :, None], float(dt_wf), T, c.shape[2])[0, :, 0]
        proj = np.einsum("wck,k->wc", c, g)                                                       # (n_w, 2N)
        w = np.stack([a, b], axis=-1).reshape(a.shape[:-1] + (2 * N,))
        if w.ndim == 2:
            w = w[np.asarray(arrays["surface_instance"])]
            phi = phi + np.einsum("wc,wc->w", proj, w)
        else:
            phi = phi + proj @ w
    z = np.exp(1j * phi)
    return z.mean(), np.sqrt(np.var(z.real) / z.size)
