"""Scale test of a surface pool on many instances (CPU): one walk of ~40,000 lamellae, its memory and time per step.

The cell is dmipy-sim's own packer, ``Substrate.canonical().request(n_fibres=N, seed=0)`` (the calibrated white
matter: gamma outer diameters, g-ratio 0.7, packing fraction 0.55, periodic in-plane), with ``N`` chosen so that the
lamellae fill ~40,000 instances. A lamella is a cylinder surface in a sheath at 7.5 nm spacing: radii ``a + 3.75 nm +
7.5 nm k`` below the sheath's outer radius ``b``. The cell is split into 2 x 2 voxels; the pool lives on every lamella
of all four (``on_surface.instance = "all"``), seeded uniformly by area over their union.

    python tools/surface_pool_scale.py build OUT.json                 # the cell and its lamellae (no walk)
    python tools/surface_pool_scale.py walk OUT.json --instances many --order 16 --walkers 40960
    python tools/surface_pool_scale.py walk OUT.json --instances one  --order 16 --walkers 8192
    python tools/surface_pool_scale.py walk OUT.json --instances many --order 1  --walkers 8192

Each ``walk`` is one process (its peak RSS is its own) and prints one JSON line: the walk's wall time, the time per
walker-step over the batches after the first (the first carries the compile), the seeding (the instance lookup) time,
the peak RSS, and the bytes per walker (the device accumulators through a batch, the walk's outputs) and per instance
(the instance table, the walker's instance index).
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import time

import numpy as np

SPACING = 7.5e-9
TARGET = 40_000


def lamellae(inner, outer, spacing=SPACING):
    """``(radii, axon)``: every lamella radius ``a + spacing/2 + spacing k < b`` of every sheath, and its axon."""
    radii, axon = [], []
    for i, (a, b) in enumerate(zip(inner, outer)):
        k = np.arange(int(math.floor((b - a) / spacing)))
        r = a + spacing * (k + 0.5)
        r = r[r < b]
        radii.append(r)
        axon.append(np.full(r.size, i))
    return np.concatenate(radii), np.concatenate(axon)


def build(target=TARGET, seed=0):
    from dmipy_sim.substrate.substrate import Substrate
    sub = Substrate.canonical()
    probe = sub.request(n_fibres=300, seed=seed).to_dict()
    per = lamellae(*_sheaths(probe))[0].size / 300.0
    n = int(round(target / per))
    t0 = time.time()
    d = sub.request(n_fibres=n, seed=seed).to_dict()
    t_pack = time.time() - t0
    inner, outer, centers = _sheaths(d, centers=True)
    radii, axon = lamellae(inner, outer)
    L = float(d["realisation"]["cell_side"])
    lo = np.asarray(d["domain"]["box_min"], float)
    vox = np.floor((centers[axon, :2] - lo[:2]) / (L / 2)).clip(0, 1).astype(int)
    per_voxel = np.bincount(vox[:, 0] * 2 + vox[:, 1], minlength=4)
    spec = {"substrate_spec_version": "0.1", "id": "scale/surface-pool-lamellae",
            "domain": {"box_min": d["domain"]["box_min"], "box_max": d["domain"]["box_max"],
                       "boundary": d["domain"]["boundary"]},
            "pools": [{"id": 0, "name": "extra", "D": None, "water_fraction": 1.0},
                      {"id": 1, "name": "lamella", "on_surface": {"wall": "lamellae", "instance": "all"}, "D": 2e-9}],
            "walls": [{"name": "lamellae", "surface": {"kind": "cylinder", "axis": [0.0, 0.0, 1.0],
                                                       "instances": {"centers": centers[axon].tolist(),
                                                                     "radii": radii.tolist()}},
                       "inside_pool": 0, "outside_pool": None, "permeability": {"in_to_out": 0.0, "out_to_in": 0.0}}],
            "seeding": {"pools": [1], "rule": "uniform_by_area", "weights": "water_fraction"}}
    info = dict(packer="Substrate.canonical().request", n_fibres=n, seed=seed, cell_side_um=L * 1e6,
                packing_fraction=d["realisation"]["packing_fraction"], g_ratio=d["realisation"]["g_ratio"],
                n_lamellae=int(radii.size), lamellae_per_voxel=per_voxel.tolist(), voxel_side_um=L * 1e6 / 2,
                lamellae_per_sheath=dict(min=int(np.bincount(axon).min()), mean=float(radii.size / n),
                                         max=int(np.bincount(axon).max())),
                radius_um=dict(min=float(radii.min() * 1e6), max=float(radii.max() * 1e6)), pack_s=t_pack)
    return spec, info


def _sheaths(d, centers=False):
    walls = {w["name"]: w for w in d["walls"]}
    inner = np.asarray(walls["axolemma"]["surface"]["instances"]["radii"], float)
    outer = np.asarray(walls["sheath"]["surface"]["instances"]["radii"], float)
    if not centers:
        return inner, outer
    c = np.asarray(walls["sheath"]["surface"]["instances"]["centers"], float)
    if c.shape[1] == 2:
        c = np.concatenate([c, np.zeros((c.shape[0], 1))], axis=1)
    return inner, outer, c


def walk(spec, *, instances, order, n, T, K, sub_steps, seed=1):
    import jax
    from dmipy_sim.engine import surface_pool as sp_mod
    from dmipy_sim.engine.accumulate import accumulator_bytes, block_length
    from dmipy_sim.spec.surface_pool import surface_instances_of
    spec = json.loads(json.dumps(spec))
    spec["pools"][1]["path_basis"] = {"order": int(order)}
    if instances == "one":                       # the same cell, the pool on one lamella (instance 0)
        spec["pools"][1]["on_surface"]["instance"] = 0
    inst = surface_instances_of(spec)
    t0 = time.time()
    _s0, _z0, _idx, which = sp_mod.surface_starts(inst, n, seed)   # the seeding: the instance draw (cdf searchsorted)
    t_seed = time.time() - t0
    t0 = time.time()
    np.asarray(inst.radii, np.float32)[which], np.asarray(inst.centers, np.float32)[which]   # the instance lookup
    t_lookup = time.time() - t0
    # time each batch from the walk's own log rows; the first batch of each kind carries its compile
    import logging
    stamps = []

    class _Rows(logging.Handler):
        def emit(self, rec):
            if rec.msg.startswith("surface walk batch"):
                stamps.append((int(rec.args[0]), float(rec.args[1])))
    lg = logging.getLogger("dmipy_sim.engine.surface_pool")
    lg.setLevel(logging.INFO)
    lg.addHandler(_Rows())
    t0 = time.time()
    w = sp_mod.walk_surface_pool(spec, n, T, K=K, sub_steps=sub_steps, seed=seed)
    t_walk = time.time() - t0
    h = block_length(T, K)
    steps = int(round(T / h)) * sub_steps
    steady = stamps[1:] if len(stamps) > 1 else stamps
    walkers_steady = sum(b for (b, _s) in steady)
    sec_steady = sum(s for (_b, s) in steady)
    n_ch = 2 * int(order)
    K_c3 = K + 1
    acc = accumulator_bytes(K, 3, False, K_c3=K_c3, n_ch=n_ch, itemsize=4)
    out_bytes = sum(int(np.asarray(a).nbytes) for a in (w.position_coeffs, w.field_coeffs, w.qv_field,
                                                        w.qv_field_increments, w.qv_positions)) / n
    return dict(instances=instances, n_instances=inst.n, order=int(order), n_channels=n_ch, walkers=n,
                steps=steps, T=T, K=K, K_c3=K_c3, sub_steps=sub_steps, wall_s=t_walk,
                first_batch_s=stamps[0][1] if stamps else None,
                s_per_walker_step_steady=sec_steady / (walkers_steady * steps) if walkers_steady else None,
                batches=len(stamps), seeding_s=t_seed, lookup_s=t_lookup,
                peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                bytes_per_walker=dict(device_accumulators=acc, outputs=out_bytes, instance_args_float32=16,
                                      pack_instance_index=4),
                bytes_per_instance=dict(host_table_float32=4 * 4, spec_float64=8 * 4),
                devices=str(jax.devices()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("build", "walk"))
    ap.add_argument("cell")
    ap.add_argument("--instances", choices=("many", "one"), default="many")
    ap.add_argument("--order", type=int, default=16)
    ap.add_argument("--walkers", type=int, default=40960)
    ap.add_argument("--T", type=float, default=0.04)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--sub-steps", type=int, default=8)
    a = ap.parse_args()
    if a.what == "build":
        spec, info = build()
        with open(a.cell, "w") as f:
            json.dump(dict(spec=spec, info=info), f)
        print(json.dumps(info))
        return
    with open(a.cell) as f:
        cell = json.load(f)
    print(json.dumps(walk(cell["spec"], instances=a.instances, order=a.order, n=a.walkers, T=a.T, K=a.K,
                          sub_steps=a.sub_steps)))


if __name__ == "__main__":
    main()
