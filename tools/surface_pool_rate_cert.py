"""The surface pool's certificate (``err_max`` and its field terms) at stated per-order rates, by sub-step count.

The rates come from a JSON file given as an argument: ``{"<table>": [rate_1, ..., rate_N], ...}`` (rad/s, one bound
per order ``n = 1 .. N`` on ``sqrt(a_n^2 + b_n^2)``: the neighbours' field, its margin included). The sheath's OWN
order-2 term is added to ``rate_2`` here, from the closed form (:func:`own_n2_max`), unless ``--no-own``.

For every table, radius, diffusivity and sub-step count, one surface walk on a single cylinder surface (T, K as given,
the path basis read every step) is measured with :func:`dmipy_sim.replay.surface_pack.surface_certificate`.
Each JSON line reports ``err_max``, ``field_read``, ``quadrature``, ``quantisation_eps``, and the walk time.
With ``--err-share``, each measurement also reports ``err_share`` and ``within_share`` and the sweep continues.

    python tools/surface_pool_rate_cert.py RATES.json --err-share 1e-3 --sub-steps 8 16 32 64 --radii 0.15e-6 0.5e-6 1.5e-6 \
        --D 0.8e-9 2e-9 > OUT.jsonl
    python tools/surface_pool_rate_cert.py RATES.json --own-only           # the own n = 2 term, no walk

The own n = 2 term: inside a sheath ``a <= r < b`` (dmipy_analytic.fields) the order-2 part of the along-B0 field is
``-gamma B0 sin^2(theta) (chi_I a^2 / (2 r^2) + chi_A (1 + a^2 / r^2) / 12) cos 2 alpha``; its amplitude is largest on
the innermost lamella (``r -> a``), where it is ``gamma B0 sin^2(theta) |chi_I / 2 + chi_A / 6|`` whatever ``g``. The
class edge is stated as ``chi_eff sin^2(theta)`` with ``chi_eff = chi_I + chi_A / 6`` (the combination of the field
outside a sheath, the neighbours' field); the split of ``chi_eff`` into ``chi_I`` and ``chi_A`` is ``--chi-ratio``
(``chi_A / chi_I``, 1 by default: the oracle's ``chi_I = chi_A``). The value is evaluated from
``hollow_cylinder_basis`` (not from the formula above) over lamellae in ``[a, b]`` for ``g`` in ``--g-range``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

GAMMA = 2.6752218744e8


def own_n2_max(chi_eff_sin2, B0, chi_ratio=1.0, g_range=(0.4, 1.0), n_r=64, n_g=13):
    """The largest order-2 amplitude (rad/s) of a sheath's own field on any of its lamellae, B0 across the axis, at
    ``chi_eff sin^2 = chi_eff_sin2`` split as ``chi_A = chi_ratio chi_I``; max over ``g`` in ``g_range`` and over
    ``r`` in ``[a, b)``. Returns ``(B_max, g_at, r_over_a_at)``."""
    from dmipy_analytic.fields import hollow_cylinder_basis
    if np.isinf(chi_ratio):                     # chi_I = 0: the whole chi_eff in chi_A (the bound's corner)
        chi_I, chi_A = 0.0, 6.0 * chi_eff_sin2
    else:
        chi_I = chi_eff_sin2 / (1.0 + chi_ratio / 6.0)
        chi_A = chi_ratio * chi_I
    phi = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    best = (0.0, None, None)
    b = 1e-6
    for g in np.linspace(g_range[0], min(g_range[1], 0.999), n_g):
        a = g * b
        for r in np.linspace(a * (1 + 1e-9), b * (1 - 1e-9), n_r):
            pts = np.stack([r * np.cos(phi), r * np.sin(phi), 0 * phi], -1)
            Bv = hollow_cylinder_basis(pts, np.tile([0, 0, 1.0], (64, 1)), np.full(64, a), np.full(64, b))
            w = GAMMA * B0 * (chi_I * (Bv[:, 0] - Bv[:, 1]) + chi_A * Bv[:, 6])        # H = x: H.M.H = M_xx
            amp = 2 * abs(np.mean(w * np.exp(-2j * phi)))
            if amp > best[0]:
                best = (float(amp), float(g), float(r / a))
    return best


def spec_of(r, D, order, half=5e-6):
    """One surface pool on one cylinder surface of radius ``r`` (centred off the origin), open along the axis."""
    return {"substrate_spec_version": "0.1", "id": "tools/surface-pool-rate-cert",
            "domain": {"box_min": [-half] * 3, "box_max": [half] * 3, "boundary": ["periodic", "periodic", "open"]},
            "pools": [{"id": 0, "name": "extra", "D": None, "water_fraction": 1.0},
                      {"id": 1, "name": "lamella", "on_surface": {"wall": "sheath", "instance": 0}, "D": D,
                       "path_basis": {"order": order}}],
            "walls": [{"name": "sheath", "inside_pool": 0, "outside_pool": None,
                       "surface": {"kind": "cylinder", "axis": [0.0, 0.0, 1.0],
                                   "instances": {"centers": [[0.25e-6, -0.15e-6, 0.0]], "radii": [r]}},
                       "permeability": {"in_to_out": 0.0, "out_to_in": 0.0}}],
            "seeding": {"pools": [1], "rule": "uniform_by_area", "weights": "water_fraction"}}


def certificate_columns(fidelity, err_share):
    """The measured absolute complex signal error and its comparison with an optional share."""
    err_max = float(fidelity["err_max"])
    columns = dict(err_max=err_max)
    if err_share is not None:
        columns.update(err_share=err_share, within_share=err_max <= err_share)
    return columns


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("rates", help="JSON: {table: [rate_1 .. rate_N]} (rad/s)")
    p.add_argument("--err-share", type=float, help="compare against this share of absolute complex signal error")
    p.add_argument("--sub-steps", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--radii", type=float, nargs="+", default=[0.5e-6], help="lamella radii (m)")
    p.add_argument("--D", type=float, nargs="+", default=[2e-9], help="the pool's diffusivity (m^2/s)")
    p.add_argument("--T", type=float, default=0.04)
    p.add_argument("--K", type=int, default=64)
    p.add_argument("--walkers", type=int, default=4000)
    p.add_argument("--seed", type=int, default=1029)
    p.add_argument("--G-max", type=float, default=None, help="the envelope's G_max (T/m); default b 6 ms/um^2 PGSE "
                                                             "(Delta 10.97 ms, delta 6.14 ms), the test module's")
    p.add_argument("--chi-eff-sin2", type=float, default=2.5e-7)
    p.add_argument("--B0", type=float, default=7.0)
    p.add_argument("--chi-ratio", type=float, default=1.0, help="chi_A / chi_I (inf: chi_I = 0)")
    p.add_argument("--g-range", type=float, nargs=2, default=[0.4, 1.0])
    p.add_argument("--no-own", action="store_true", help="do not add the own n = 2 term")
    p.add_argument("--own-only", action="store_true", help="print the own n = 2 term and stop")
    a = p.parse_args(argv)
    own = own_n2_max(a.chi_eff_sin2, a.B0, a.chi_ratio, tuple(a.g_range))
    print(json.dumps(dict(own_n2=dict(B_max=own[0], g=own[1], r_over_a=own[2], chi_eff_sin2=a.chi_eff_sin2, B0=a.B0,
                                      chi_ratio=a.chi_ratio))), flush=True)
    if a.own_only:
        return
    tables = json.load(open(a.rates))
    G_max = a.G_max
    if G_max is None:
        bval, DL, DS = 6e9, 10.97e-3, 6.14e-3
        G_max = float(np.sqrt(bval / (GAMMA ** 2 * DS ** 2 * (DL - DS / 3))))

    from dmipy_replay.replay.envelope import Envelope
    from dmipy_sim.engine.surface_pool import walk_surface_pool
    from dmipy_sim.replay.surface_pack import surface_certificate
    for sub in a.sub_steps:
        for D in a.D:
            for r in a.radii:
                order = len(next(iter(tables.values())))
                t0 = time.time()
                w = walk_surface_pool(spec_of(r, D, order), a.walkers, a.T, K=a.K, sub_steps=sub, seed=a.seed)
                t_walk = time.time() - t0
                env = Envelope(name="rate-cert", band_hz=w.K / (2 * w.T), G_max=G_max, B0_list=(), chi_max=None,
                               rho2_max=None, max_refocusing_pulses=None)
                for name, rates in tables.items():
                    rates = np.asarray(rates, np.float64)
                    if rates.size != order:
                        raise ValueError(f"table {name!r} has {rates.size} orders, the first has {order}")
                    if not a.no_own:
                        rates = rates.copy()
                        rates[1] += own[0]
                    fid = surface_certificate(w, envelope=env, rate_max=rates, dither_seed=7, basis_bits=8)
                    print(json.dumps(dict(table=name, sub_steps=sub, D=D, r=r, walkers=a.walkers, T=a.T, K=a.K,
                                          dt=float(w.h) / sub, **certificate_columns(fid, a.err_share),
                                          **{k: float(v) for k, v in fid["surface_basis"]["terms"].items()},
                                          rate_2=float(rates[1]), walk_s=t_walk)), flush=True)


if __name__ == "__main__":
    sys.exit(main())
