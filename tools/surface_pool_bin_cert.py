"""The surface pool's certificate PER RADIUS BIN at the bin's own per-order rates, and its realised error against an
exact per-lamella reference.

Input (a JSON path): ``{"edges_m": [...], "packs": {"<pack>": [{"lo_um", "hi_um", "n_sheaths", "<rate key>":
[rate_1 .. rate_N]}, ...]}}`` -- per radius bin ``(lo, hi]`` and per pack, a bound (rad/s) on the neighbours' order-n
amplitude ``sqrt(a_n^2 + b_n^2)`` on any lamella in the bin (evaluated at the bin's upper edge, the largest ``r^n``). A
bin with no sheaths is skipped. The sheath's OWN order-2 term is added to ``rate_2`` here, once per stated
``chi_A / chi_I`` split (``--chi-ratios``; ``inf`` is ``chi_I = 0``, the bound), from
:func:`surface_pool_rate_cert.own_n2_max` (its largest value, on the innermost lamella ``r = a``, which can lie in any
bin).

``cert`` mode: for every bin, diffusivity and sub-step count, ONE surface walk at the bin's LOWER edge (the smallest
lamella: the read term grows as ``r`` falls, so with the upper edge's rates this is the bin's worst corner) is measured
with :func:`dmipy_sim.replay.surface_pack.surface_certificate` for every table: per pack x split, all orders (``all``),
and the orders below ``--drop-below`` rad/s set to zero
(``drop``: the pack's basis then ends at the highest kept order, and the reader's bound on the dropped rest is the
``truncation`` term printed beside it). ``position_only`` measures the same walk at zero rates.
With ``--err-share``, each measurement reports ``err_share`` and ``within_share`` and the sweep continues.

The truncation bound: a dropped order of amplitude ``c_n`` adds ``delta_n = c_n int g(t) cos n(phi_t - phi_n) dt``
(``|g| <= 1``) to a walker's phase; ``|E e^{i theta} (e^{i delta} - 1)| <= E|delta| <= sum_n sqrt(E delta_n^2)``, and
for walkers uniform on the circle diffusing at ``D`` (angular rate ``lambda_n = n^2 D / r^2``)
``E delta_n^2 <= c_n^2 int int |C_n(t - s)| = c_n^2 (T / lambda_n - (1 - e^{-lambda_n T}) / lambda_n^2)``, with
``C_n(tau) = e^{-lambda_n |tau|} / 2``; evaluated at the bin's UPPER edge (the largest ``r``, the slowest decorrelation).

``oracle`` mode: one walk per (bin, D, sub-steps) at ``--walkers``, packed with
:func:`dmipy_sim.replay.surface_pack.surface_pack` at the bound's table per pack and the required ``--err-share``, read by
:func:`dmipy_sim.replay.surface_pack.surface_signal` under GRE, SE and an in-plane PGSE at the envelope's ``G_max``, for
``--draws`` field realisations (every order at its full rate, own and neighbour n = 2 in phase, the other phases
random; draw 0 with every phase 0), against the matrix-method solution of the same lamella and field (``--mm``: a
module with ``echo(r, F, pieces, M)`` and module globals ``D``, ``GAMMA``; Fourier coefficients ``F[m]`` of
``w(phi)``, the gradient's phase sign ``exp(-i ...)``, so the pack's read is compared with its conjugate). Each row
carries the pack's Monte-Carlo standard error and the matrix method's truncation (``|E(M) - E(M + 16)|``), and, for
the dropped table, the matrix method's own change from dropping the orders.

    python tools/surface_pool_bin_cert.py RATES.json cert --err-share 1e-3 \
        --sub-steps 8 16 32 64 --D 2e-9 0.8e-9 > OUT.jsonl
    python tools/surface_pool_bin_cert.py RATES.json oracle --err-share 1e-3 \
        --mm MM.py --sub-steps 64 --D 2e-9 --walkers 32000
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from surface_pool_rate_cert import GAMMA, certificate_columns, own_n2_max, spec_of  # noqa: E402


def bins_of(doc, key):
    """``[(lo_m, hi_m, {pack: rates (N,)})]`` over the bins any pack populates (every pack's bins share the edges)."""
    packs = doc["packs"]
    names = list(packs)
    out = []
    for i in range(len(packs[names[0]])):
        lo, hi = packs[names[0]][i]["lo_um"] * 1e-6, packs[names[0]][i]["hi_um"] * 1e-6
        rates = {p: np.asarray(packs[p][i][key], np.float64) for p in names if packs[p][i]["n_sheaths"] > 0}
        if rates:
            out.append((lo, hi, rates))
    return out


def truncation_bound(rates, r, D, T):
    """``sum_n c_n sqrt(T / lambda_n - (1 - exp(-lambda_n T)) / lambda_n^2)`` over the given ``{n: c_n}``."""
    tot = 0.0
    for n, c in rates.items():
        lam = n * n * D / r ** 2
        tot += c * np.sqrt(T / lam - (1 - np.exp(-lam * T)) / lam ** 2)
    return float(tot)


def tables_of(rates, own, drop_below):
    """``{(pack, split, variant): (rates (N,), kept order, dropped {n: c_n})}``; ``own``: ``{split: B}``. The dropped
    orders are zero in ``rates`` (a pack certifies a zero rate as a coefficient the reader may not supply), so one walk
    of the full order serves both variants: every certificate term is per channel, weighted by its rate."""
    out = {}
    for pack, r in rates.items():
        for split, B in own.items():
            full = r.copy()
            full[1] += B
            out[(pack, split, "all")] = (full, full.size, {})
            keep = full >= drop_below
            dropped = {int(n) + 1: float(r[n]) for n in np.nonzero(~keep)[0]}
            out[(pack, split, "drop")] = (np.where(keep, full, 0.0), int(np.nonzero(keep)[0].max()) + 1, dropped)
    return out


def envelope_of(w, G_max):
    from dmipy_replay.replay.envelope import Envelope
    return Envelope(name="bin-cert", band_hz=w.K / (2 * w.T), G_max=G_max, B0_list=(), chi_max=None, rho2_max=None,
                    max_refocusing_pulses=None)


def default_G_max():
    bval, DL, DS = 6e9, 10.97e-3, 6.14e-3                 # b 6 ms/um^2 PGSE, the round-2 envelope
    return float(np.sqrt(bval / (GAMMA ** 2 * DS ** 2 * (DL - DS / 3))))


def walk(r, D, order, a, sub, n):
    from dmipy_sim.engine.surface_pool import walk_surface_pool
    t0 = time.time()
    w = walk_surface_pool(spec_of(r, D), n, a.T, K=a.K, sub_steps=sub, seed=a.seed, order=order)
    return w, time.time() - t0


def cert(a, bins, own, G_max):
    """Print certificate measurements for each setting, including settings above the share."""
    from dmipy_sim.replay.surface_pack import surface_certificate
    for lo, hi, rates in bins:
        tabs = tables_of(rates, own, a.drop_below)
        for D in a.D:
            for sub in a.sub_steps:
                w0, t_walk = walk(lo, D, len(next(iter(rates.values()))), a, sub, a.walkers)
                env = envelope_of(w0, G_max)
                position = surface_certificate(w0, envelope=env, rate_max=0.0, dither_seed=7, basis_bits=a.bits)
                base = dict(lo=lo, hi=hi, r=lo, D=D, sub_steps=sub, dt=float(w0.h) / sub, walkers=a.walkers)
                print(json.dumps(dict(base, table="position_only", **certificate_columns(position, a.err_share),
                                      terms=_jsonable(position.get("terms")))), flush=True)
                for (pack, split, var), (rt, order, dropped) in tabs.items():
                    fid = surface_certificate(w0, envelope=env, rate_max=rt, dither_seed=7, basis_bits=a.bits)
                    trunc = truncation_bound(dropped, hi, D, a.T)
                    print(json.dumps(dict(base, pack=pack, split=split, variant=var, order=order,
                                          dropped=sorted(dropped), **certificate_columns(fid, a.err_share),
                                          surface=float(fid["err_max"]) - float(position["err_max"]),
                                          truncation=trunc, err_with_trunc=float(fid["err_max"]) + trunc,
                                          **{k: float(v) for k, v in fid["surface_basis"]["terms"].items()},
                                          rate_2=float(rt[1]), walk_s=t_walk)), flush=True)


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def sequences(T, G):
    """``{name: [(tau, gx, gy, s)]}``: GRE, SE (refocused at T/2) and an in-plane PGSE (delta 6.14 ms, Delta 10.97 ms
    about the refocusing at T/2), the PHYSICAL gradient with the gate sign ``s`` (the matrix method's pieces)."""
    d, Dl = 6.14e-3, 10.97e-3
    t1 = T / 2 - d - 3.86e-3                           # the first lobe starts 10 ms in for T = 40 ms
    return {"GRE": [(T, 0.0, 0.0, 1)],
            "SE": [(T / 2, 0.0, 0.0, 1), (T / 2, 0.0, 0.0, -1)],
            "PGSE": [(t1, 0.0, 0.0, 1), (d, G, 0.0, 1), (T / 2 - t1 - d, 0.0, 0.0, 1),
                     (t1 + Dl - T / 2, 0.0, 0.0, -1), (d, G, 0.0, -1), (T - (t1 + Dl + d), 0.0, 0.0, -1)]}


def sampled(pieces, dt_wf):
    """The pieces as sample-and-hold arrays on ``dt_wf``: the EFFECTIVE gradient ``(n, 3)`` and the gate ``(n,)``."""
    G, g = [], []
    for tau, gx, gy, s in pieces:
        n = int(round(tau / dt_wf))
        if abs(n * dt_wf - tau) > 1e-9:
            raise ValueError(f"piece {tau} s is not on the {dt_wf} s grid")
        G.append(np.tile([s * gx, s * gy, 0.0], (n, 1)))
        g.append(np.full(n, float(s)))
    return np.concatenate(G), np.concatenate(g)


def field_draw(rt_nb, own, order, rng, zero):
    """``(a, b)`` (order,) and the matrix method's ``F``: every neighbour order at its full rate ``rt_nb[n - 1]`` at a
    random phase, the own n = 2 term ``own`` in phase with the neighbours' n = 2 (draw ``zero``: every phase 0)."""
    ph = np.zeros(order) if zero else rng.uniform(0, 2 * np.pi, order)
    amp = np.asarray(rt_nb[:order], np.float64).copy()
    amp[1] += own
    # w = sum_n amp_n cos n (phi - ph_n) = a_n cos n phi + b_n sin n phi
    n = np.arange(1, order + 1)
    a_, b_ = amp * np.cos(n * ph), amp * np.sin(n * ph)
    F = {}
    for k in range(order):
        if amp[k]:
            F[k + 1] = (a_[k] - 1j * b_[k]) / 2
            F[-(k + 1)] = (a_[k] + 1j * b_[k]) / 2
    return a_, b_, F


def oracle(a, bins, own, G_max):
    from dmipy_sim.replay.surface_pack import surface_pack, surface_signal
    spec_mm = importlib.util.spec_from_file_location("mm_reference", a.mm)
    mm = importlib.util.module_from_spec(spec_mm)
    sys.path.insert(0, os.path.dirname(os.path.abspath(a.mm)))     # the module's own siblings (its imports)
    try:
        spec_mm.loader.exec_module(mm)
    finally:
        sys.path.pop(0)
    mm.GAMMA = GAMMA
    seqs = sequences(a.T, G_max)
    split = "inf" if "inf" in own else next(iter(own))
    for lo, hi, rates in bins:
        tabs = tables_of(rates, {split: own[split]}, a.drop_below)
        for D in a.D:
            mm.D = D
            for sub in a.sub_steps:
                w, t_walk = walk(lo, D, len(next(iter(rates.values()))), a, sub, a.walkers)
                env = envelope_of(w, G_max)
                for pack, nb in rates.items():
                    rt, order, _ = tabs[(pack, split, "all")]
                    rt_d, order_d, dropped = tabs[(pack, split, "drop")]
                    arrays, meta = surface_pack(w, envelope=env, rate_max=rt, err_share=a.err_share, dither_seed=7,
                                                basis_bits=a.bits)
                    err_max = float(meta["fidelity"]["err_max"])
                    rng = np.random.default_rng(a.seed + 17)
                    for k in range(a.draws):
                        an, bn, F = field_draw(nb, own[split], order, rng, zero=(k == 0))
                        keep = np.asarray(rt_d) > 0
                        F_d = {m: c for m, c in F.items() if keep[abs(m) - 1]}
                        for name, pcs in seqs.items():
                            G, gate = sampled(pcs, a.dt_wf)
                            S, se = surface_signal(arrays, meta, G, gate, a.dt_wf, A=0.0, a=an, b=bn)
                            ref = np.conj(mm.echo(lo, F, pcs, a.M))
                            ref_hi = np.conj(mm.echo(lo, F, pcs, a.M + 16))
                            ref_d = np.conj(mm.echo(lo, F_d, pcs, a.M))
                            print(json.dumps(dict(lo=lo, hi=hi, r=lo, D=D, sub_steps=sub, walkers=a.walkers, pack=pack,
                                                  split=split, draw=k, seq=name, S_pack_re=float(S.real), S_pack_im=float(S.imag),
                                                  S_mm_re=float(ref.real), S_mm_im=float(ref.imag), err=float(abs(S - ref)),
                                                  se=float(se), err_max=err_max,
                                                  mm_trunc=float(abs(ref - ref_hi)),
                                                  mm_drop=float(abs(ref - ref_d)), dropped=sorted(dropped),
                                                  walk_s=t_walk)), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("rates", help="JSON: per radius bin and pack, the per-order rates (rad/s)")
    p.add_argument("mode", choices=["cert", "oracle"])
    p.add_argument("--err-share", type=float, help="share of absolute complex signal error (required in oracle mode)")
    p.add_argument("--rate-key", default="rate_pack_g")
    p.add_argument("--sub-steps", type=int, nargs="+", default=[8, 16, 32, 64])
    p.add_argument("--D", type=float, nargs="+", default=[2e-9, 0.8e-9])
    p.add_argument("--T", type=float, default=0.04)
    p.add_argument("--K", type=int, default=64)
    p.add_argument("--walkers", type=int, default=4000)
    p.add_argument("--seed", type=int, default=1029)
    p.add_argument("--bits", type=int, default=8, help="the basis container's depth")
    p.add_argument("--chi-eff-sin2", type=float, default=2.5e-7)
    p.add_argument("--B0", type=float, default=7.0)
    p.add_argument("--chi-ratios", type=float, nargs="+", default=[float("inf"), 1.0],
                   help="chi_A / chi_I splits for the own n = 2 term (inf: chi_I = 0)")
    p.add_argument("--g", type=float, nargs=2, default=[0.4, 1.0], help="g range of the own term's max")
    p.add_argument("--drop-below", type=float, default=1.0, help="rad/s: neighbour orders below it are dropped")
    p.add_argument("--bins", type=int, nargs="*", default=None, help="indices into the populated bins")
    p.add_argument("--G-max", type=float, default=None)
    p.add_argument("--mm", help="the matrix-method module (oracle mode)")
    p.add_argument("--M", type=int, default=40, help="the matrix method's angular truncation")
    p.add_argument("--draws", type=int, default=3)
    p.add_argument("--dt-wf", type=float, default=1e-5)
    a = p.parse_args(argv)
    if a.mode == "oracle" and a.err_share is None:
        p.error("--err-share is required in oracle mode")

    own = {}
    for cr in a.chi_ratios:
        B, g, roa = own_n2_max(a.chi_eff_sin2, a.B0, cr, tuple(a.g))
        own["inf" if np.isinf(cr) else f"{cr:g}"] = B
    print(json.dumps(dict(own_n2=own, chi_eff_sin2=a.chi_eff_sin2, B0=a.B0, rate_key=a.rate_key)), flush=True)
    bins = bins_of(json.load(open(a.rates)), a.rate_key)
    if a.bins is not None:
        bins = [bins[i] for i in a.bins]
    G_max = default_G_max() if a.G_max is None else a.G_max
    (cert if a.mode == "cert" else oracle)(a, bins, own, G_max)


if __name__ == "__main__":
    sys.exit(main())
