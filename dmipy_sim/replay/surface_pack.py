"""The pack of a surface pool's walk (:func:`dmipy_sim.engine.surface_pool.walk_surface_pool`): its tensors, its
certificate, and the CPU reference reading of it.

Everything is as for any pack: the lab positions' bridge bands (``pos_x`` .. ``pos_z``, the float32 container), and
the pool's path basis ``{1, cos 2 phi, sin 2 phi}`` in the field channel's layout (``susc_path_dct``,
``susc_path_scale``), stored DITHERED (:func:`~dmipy_sim.replay.bank.quantise_surface_path`). The certificate is the
walk-free one of every coefficient pack (:func:`~dmipy_sim.replay.bank._derived_certificate`), computed on the surface
pool's OWN walk -- the truncation at the pool's ``D``, the quadrature on its measured quadratic variation, the float32
rounding, its own Monte-Carlo floor -- with the basis' terms in place of the susceptibility field's: the basis carries
no ``B0 chi``; a reader supplies the coefficients ``A``, ``B`` (rad/s) of ``A + B cos 2 (phi - phi_H)``, and the pack
is certified up to a stated ``rate_max`` (rad/s) bounding ``|A|`` and ``|B|``.

The substrate spec's dataclasses do not carry a surface pool yet, so this pack is held in memory as ``(arrays, meta)``
and read by :func:`surface_signal`, the reference reading (the band projection of the gradient, the cosine projection
of the gate on the basis' modes); it is not written as an ``.rpk`` file in this revision.
"""
from __future__ import annotations

import numpy as np

from dmipy_analytic.constants import GAMMA


def _basis_terms(walk, env, rate_max, step):
    """The basis' terms in the certificate's ``field`` form: ``quadrature`` (half of ``rate_max^2 sum_k g_k^2 rel(m,
    omega_k h) QV_f / T`` over the battery's gates, the walkers' mean ``QV_f`` summed over the channels), ``field_read``
    (:func:`~dmipy_sim.engine.accumulate.field_read_term` at ``gamma B0 chi = rate_max``) and ``quantisation_eps``
    (the dithered container's phase, ``rate_max^2 sum_k g_k^2 (step_1k^2 + max(step_ck, step_sk)^2) / 12`` at the
    worst gate: a coefficient on ``1`` and one on the pair ``cos 2 phi_H``, ``sin 2 phi_H``)."""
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
    qv = float(np.asarray(walk.qv_field, np.float64).sum(axis=-1).mean())
    quad = 0.5 * float(rate_max) ** 2 * float(((g ** 2 * rel[None, :]).sum(axis=1) * qv / T).max())
    qd = np.asarray(walk.qv_field_increments, np.float64).sum(axis=1).mean(axis=0)            # (n_ch,)
    read = field_read_term(float(walk.field_read_interval), qd, float(rate_max) / GAMMA, 1.0)
    s2 = step[0] ** 2 + np.maximum(step[1], step[2]) ** 2                                     # (Kc,)
    eps = float(np.sqrt(float(rate_max) ** 2 * ((g ** 2) * s2[None, :]).sum(axis=1).max() / 12.0))
    return dict(quadrature=float(quad), field_read=float(read), quantisation_eps=eps)


def surface_pack(walk, *, envelope, rate_max, dither_seed, basis_bits=8, battery=None):
    """``(arrays, meta)``: the pack of the one-window surface-pool walk ``walk`` (positions float32, the basis dithered
    at ``basis_bits`` with ``dither_seed``), certified for ``envelope`` (a ``dmipy_replay.Envelope``: its band and
    ``G_max``; its field entries are not read) and basis coefficients up to ``rate_max`` (rad/s). ``meta["fidelity"]``
    is the walk-free certificate (``err_max``, its terms, ``floor_max``)."""
    from . import compression as _cx
    from .bank import quantise_surface_path, _derived_certificate
    if walk.work is None or walk.work.get("pool_rule") != "surface":
        raise ValueError("surface_pack packs the walk of a surface pool (walk_surface_pool)")
    if int(walk.n_windows) != 1:
        raise ValueError(f"surface_pack packs one storage window; the walk has {walk.n_windows}")
    env = _cx.certificate_settings(envelope, battery)
    C = np.asarray(walk.position_coeffs, np.float32)[:, 0]                                    # (n_w, K + 2, 3)
    arrays = _cx.pack_position_arrays(C, np.float32)
    names = list(walk.field_basis["channels"])
    pa, pmeta = quantise_surface_path(np.asarray(walk.field_coeffs)[:, 0], names, T=walk.T_window, bits=basis_bits,
                                      dither_seed=dither_seed, first_walker=walk.first_walker)
    arrays.update(pa)
    T, h = float(walk.T_window), float(walk.h)
    n_t = int(walk.block["n_blocks"]) + 1
    floor = _cx.measure_floor_coded(C.astype(np.float64), h, n_t, env, device="numpy")
    field = _basis_terms(walk, env, rate_max, np.asarray(pa["susc_path_scale"], np.float64))
    fid = _derived_certificate(None, T=T, h=h, K=int(walk.K), m=int(walk.m), D=float(walk.diffusivity), env=env,
                               floor=floor, qv_pos=np.asarray(walk.qv_positions, np.float64).sum(axis=1).mean(axis=0),
                               rounding_rel=float(walk.block.get("k0_residual_relative") or 0.0), field=field)
    fid["surface_basis"] = dict(rate_max=float(rate_max), terms=field, read="A + B cos 2 (phi - phi_H), |A|, |B| <= rate_max")
    meta = dict(walk_params=dict(T=T, K=int(walk.K), block=dict(h=h, m=int(walk.m), n_blocks=int(walk.block["n_blocks"])),
                                 diffusivity=float(walk.diffusivity)),
                compression=dict(positions="float32", channels=dict(susc_field_basis=pmeta)),
                provenance=dict(walk=dict(walk.work)), fidelity=fid,
                acquisition=dict(bound="envelope", name=env.get("name"), band_hz=env["band_hz"], G_max=env["G_max"]))
    return arrays, meta


def surface_signal(arrays, meta, G, gate, dt_wf, *, A, B, phi_H, subtract_dither=True):
    """The complex signal and its standard error of a surface pack ``(arrays, meta)`` under the gradient ``G``
    ``(n_wf, 3)`` (T/m, the EFFECTIVE gradient: gated by the refocusing) and the field gate ``gate`` ``(n_wf,)`` (the
    effective gate, +1 / -1 / 0), both sample-and-hold on ``dt_wf`` from the window's start, with the basis'
    coefficients ``A``, ``B`` (rad/s) and ``phi_H``: per walker ``exp(i (gamma sum C W + sum_k g_k (A c1_k + B cos 2
    phi_H cc_k + B sin 2 phi_H cs_k)))``, the mean over walkers and its standard error."""
    from dmipy_replay.replay import compression as _r
    from .bank import dequantise_surface_path
    wp = meta["walk_params"]
    T, K = float(wp["T"]), int(wp["K"])
    C = np.stack([np.asarray(arrays[a], np.float64) for a in ("pos_x", "pos_y", "pos_z")], axis=2)   # (n_w, K + 2, 3)
    W = _r.band_projection(np.asarray(G, np.float64)[None], float(dt_wf), T, K)[0]                 # (K + 2, 3)
    phi = GAMMA * np.einsum("wkc,kc->w", C, W)
    pm = meta["compression"]["channels"]["susc_field_basis"]
    c = dequantise_surface_path(arrays, pm, subtract_dither=subtract_dither)                     # (n_w, 3, Kc)
    g = _r.cosine_projection(np.asarray(gate, np.float64)[None, :, None], float(dt_wf), T, c.shape[2])[0, :, 0]
    w = np.array([A, B * np.cos(2 * phi_H), B * np.sin(2 * phi_H)])
    phi = phi + np.einsum("wck,c,k->w", c, w, g)
    z = np.exp(1j * phi)
    return z.mean(), np.sqrt(np.var(z.real) / z.size)
