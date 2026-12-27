"""Price of DiSCo's inside walk on one card: one tile of the strands timed (imports, geometry, compile, steps per second at
three numbers of walkers, two tile sizes, the densest and a middle tile), the walk checked (nobody leaves its strand, nobody
nears the tile's edge), and the whole (21,848,600 molecules, 53.5 ms) projected from the measurements.
usage: python benchmarks/disco_inside_timed.py --strands strands.npz --out DIR [--device-check] [--walkers N] [--ms T] [--tile UM]
Every measurement is one JSON line, printed and appended to DIR/measurements.jsonl at once. Units: lengths um in the file, SI in the walk."""
import argparse, json, os, resource, time, warnings
T_START = time.time()
import numpy as np
warnings.simplefilter("ignore")
D, T_FULL, N_FULL, BLOCK_H, BOX, SIGMAS = 0.6e-9, 53.5e-3, 21_848_600, 0.25e-3, 1000.0, 6.0   # m2/s, s, molecules, s (leak.py's), um


def emit(out, **rec):
    rec["wall_s"] = round(time.time() - T_START, 1)
    line = json.dumps(rec, default=float); print(line, flush=True)
    with open(os.path.join(out, "measurements.jsonl"), "a") as f:
        f.write(line + "\n"); f.flush(); os.fsync(f.fileno())


def memory(jax):
    d = jax.devices()[0]; st = (d.memory_stats() or {}) if hasattr(d, "memory_stats") else {}; gib = lambda k: round(st[k] / 2 ** 30, 2) if k in st else None
    return dict(host_peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2),
                device=str(d), device_peak_gib=gib("peak_bytes_in_use"), device_limit_gib=gib("bytes_limit"))   # None: this device states none (a processor)


def load(path):
    z = np.load(path); P, n, ri = z["P"], z["n"], z["ri"]; sid = np.repeat(np.arange(len(n)), n); i = np.flatnonzero(sid[:-1] == sid[1:])
    return dict(A=P[i], B=P[i + 1], R=ri[sid[i]], sid=sid[i], Rmax=float(ri.max()))


def tile_volumes(seg, s):
    """Inside volume (um3) per tile, by segment midpoint: pi R^2 L summed (overlaps counted twice, caps ignored)."""
    k = int(round(BOX / s)); c = np.clip(np.floor((seg["A"] + seg["B"]) / 2 / s).astype(int), 0, k - 1)
    return np.bincount((c[:, 0] * k + c[:, 1]) * k + c[:, 2], np.pi * seg["R"] ** 2 * np.linalg.norm(seg["B"] - seg["A"], axis=1), k ** 3), k


def cut(seg, lo, hi, margin):
    """Strand pieces (runs of segments of one strand) whose capsule box meets the tile grown by `margin` (um)."""
    A, B, R = seg["A"], seg["B"], seg["R"][:, None]
    m = ((np.minimum(A, B) - R < hi + margin) & (np.maximum(A, B) + R > lo - margin)).all(1); idx = np.flatnonzero(m)
    runs = np.split(idx, np.flatnonzero((np.diff(idx) != 1) | (np.diff(seg["sid"][idx]) != 0)) + 1); mid = (lo + hi) / 2
    return [np.vstack([A[r], B[r[-1]]]) - mid for r in runs], [float(seg["R"][r[0]]) for r in runs]


def holders(geo, x, chunk=300):
    """My own count of tubes holding each point (um, float64: distance to a capsule <= its radius) -- candidates from the geometry's
    grid, the distance and the count are mine. Returns (count, the one tube when count == 1 else -1)."""
    cnt = np.zeros(len(x), int); own = np.full(len(x), -1)
    for i in range(0, len(x), chunk):
        p = x[i:i + chunk]; cand, ok = geo._gather_np((p * 1e-6).astype(np.float32))
        a = geo._A_np[cand].astype(np.float64) * 1e6; ab = geo._AB_np[cand].astype(np.float64) * 1e6; r = geo._rout_np[cand] * 1e6
        t = np.clip(((p[:, None] - a) * ab).sum(-1) / (ab ** 2).sum(-1), 0, 1); e = np.linalg.norm(p[:, None] - a - t[..., None] * ab, axis=-1) / r
        tube = np.where(ok & (e <= 1), geo._seg_tube_np[cand], -1); tube.sort(1)
        cnt[i:i + chunk] = (tube[:, :1] >= 0).sum(1) + ((np.diff(tube, axis=1) != 0) & (tube[:, 1:] >= 0)).sum(1); own[i:i + chunk] = tube[:, -1]
    return cnt, np.where(cnt == 1, own, -1)


def starts(geo, lo, hi, n, g, n_count):
    """n points drawn evenly in the inside of the tile's strands (uniform in the tile, kept where some tube holds them, as leak.py: the geometry's
    own jitted `inside_any`); my own holder count (`holders`) only for the first n_count, the walkers the check reads."""
    xs, have, fill = [], 0, 0.2
    while have < n:
        x = g.random((int(max(5000, 1.3 * (n - have) / fill)), 3)) * (hi - lo) + lo - (lo + hi) / 2; k = np.asarray(geo.inside_any((x * 1e-6).astype(np.float32)))
        xs.append(x[k]); have += k.sum(); fill = max(k.mean(), 1e-3)
    x = np.concatenate(xs)[:n]; cnt, own = holders(geo, x[:n_count])
    return x, cnt, own


def check(x, cnt, own, X, Ac, Bc, Rc, tube_of, half, margin, rmax):
    """From the raw walk X (um, n x t x 3): single-strand starts that end / ever are outside their own tube (my geometry), and how near
    the tile's edge anybody came (reach beyond the tile box vs the margin the pieces were cut with)."""
    one = np.flatnonzero((cnt == 1) & (own >= 0)); ever = np.zeros(len(one)); end = np.zeros(len(one))
    for t in np.unique(own[one]):
        w = np.flatnonzero(own[one] == t); s = np.flatnonzero(tube_of == t); a, b, r = Ac[s], Bc[s], Rc[s]
        for k in range(0, X.shape[1], 8):
            p = X[one[w], k]; ab = b - a; u = np.clip(((p[:, None] - a) * ab).sum(-1) / (ab ** 2).sum(-1), 0, 1)
            e = (np.linalg.norm(p[:, None] - a - u[..., None] * ab, axis=-1) / r).min(1); ever[w] = np.maximum(ever[w], e)
    for t in np.unique(own[one]):
        w = np.flatnonzero(own[one] == t); s = np.flatnonzero(tube_of == t); p = X[one[w], -1]; ab = Bc[s] - Ac[s]
        u = np.clip(((p[:, None] - Ac[s]) * ab).sum(-1) / (ab ** 2).sum(-1), 0, 1); end[w] = (np.linalg.norm(p[:, None] - Ac[s] - u[..., None] * ab, axis=-1) / Rc[s]).min(1)
    reach = float(np.maximum(np.abs(X) - half, 0).max())
    return dict(single_strand_starts=int(len(one)), ended_outside=int((end > 1.001).sum()), ever_outside=int((ever > 1.001).sum()), largest_end_ratio=float(end.max(initial=0)),
                reach_beyond_tile_um=reach, margin_um=margin, edge_clear=bool(reach + rmax < margin), reach_over_margin=reach / margin)


def run_tile(args, seg, s, tid, vol, k, label, jax, walk, cost, Geo):
    ix = np.unravel_index(tid, (k, k, k)); lo = np.array(ix, float) * s; hi = lo + s; sig = np.sqrt(2 * D * T_FULL) * 1e6; margin = SIGMAS * sig + 2 * seg["Rmax"]
    tag = dict(tile_um=s, tile=int(tid), label=label, inside_volume_um3=float(vol[tid])); t = time.time(); cl, rr = cut(seg, lo, hi, margin)
    geo = Geo([c * 1e-6 for c in cl], [r * 1e-6 for r in rr], interior=True); sub = cost(1000, D, geo, T_FULL, BLOCK_H, tiers=()).sub_steps
    Ac, Bc = np.vstack([c[:-1] for c in cl]), np.vstack([c[1:] for c in cl]); Rc = np.concatenate([[r] * (len(c) - 1) for c, r in zip(cl, rr)]); tube_of = np.concatenate([[i] * (len(c) - 1) for i, c in enumerate(cl)])
    geometry_s = time.time() - t; emit(args.out, stage="geometry", seconds=geometry_s, pieces=int(len(Ac)), tubes=len(cl), cell_width_C=int(geo.C), margin_um=margin, margin_rule=f"{SIGMAS:g} sigma of 1-D diffusion over {T_FULL*1e3} ms + 2 R_max", sub_steps=sub, **tag)
    ns = [max(1, round(args.walkers * f)) for f in args.factors]; ns = [n if n <= args.batch else -(-n // args.batch) * args.batch for n in ns]   # whole batches: one compiled shape
    t = time.time(); x, cnt, own = starts(geo, lo, hi, max(ns), np.random.default_rng(900 + int(tid)), args.check_walkers); starts_s = time.time() - t
    emit(args.out, stage="starts", seconds=starts_s, walkers=max(ns), held_by_several_of_first=float((cnt > 1).mean()), **tag); r0 = (x * 1e-6).astype(np.float32); rates = {}; compile_s = {}
    for n in ns:
        b = min(n, args.batch)
        if b not in compile_s:                                     # a program is compiled per batch shape AND block count: one batch at the timed length, twice; compile = first call less the second
            t = time.time(); walk(geo, b, args.ms * 1e-3, r0[:b], b, 0); f1 = time.time() - t; t = time.time(); walk(geo, b, args.ms * 1e-3, r0[:b], b, 0); f2 = time.time() - t; compile_s[b] = max(0.0, f1 - f2)
            emit(args.out, stage="compile", batch=b, ms=args.ms, first_call_s=f1, second_call_s=f2, compile_s=compile_s[b], **tag)
        t = time.time(); w = walk(geo, n, args.ms * 1e-3, r0[:n], b, 0); sec = time.time() - t; ws = w.work["walker_steps"]; rates[n] = ws / sec
        emit(args.out, stage="rate", walkers=n, batch=b, ms=args.ms, seconds=sec, walker_steps=ws, walker_steps_per_s=rates[n], steps_per_s=ws / n / sec, **memory(jax), **tag)
    nc = min(ns[0], len(cnt)); t = time.time(); w = walk(geo, nc, args.check_ms * 1e-3, r0[:nc], min(nc, args.batch), nc)
    emit(args.out, stage="check", walkers=nc, ms=args.check_ms, seconds=time.time() - t, walk_own_count_of_tube_exits=w.work.get("tube_exits"),
         **check(x[:nc], cnt[:nc], own[:nc], np.asarray(w.raw_positions, float) * 1e6, Ac, Bc, Rc, tube_of, s / 2, margin, seg["Rmax"]), **tag)
    if args.device_check and label == "densest" and s == args.tile:
        n = args.walkers; ok = 0
        while n <= 2 ** 22:                                        # double the batch until the device refuses (or 2^22): the largest that fits
            try: t = time.time(); walk(geo, n, BLOCK_H, None, n, 0); ok = n
            except RuntimeError as e: emit(args.out, stage="device_check", failed_at=n, error=repr(e)[:200], **tag); break
            emit(args.out, stage="device_check", batch_fits=n, seconds=time.time() - t, **memory(jax), **tag)
            if time.time() - t > 20: break                         # no point doubling a walk of 20 s (the smoke on a processor stops here; a card never reaches it)
            n *= 2
        emit(args.out, stage="device_check_largest", batch=ok, **tag)
    return dict(vol=float(vol[tid]), rates=rates, geometry_s=geometry_s, compile_s=float(np.mean(list(compile_s.values()))), starts_s_per_walker=starts_s / max(ns), sub=sub)


def project(args, recs, vols, s):
    d, m = recs; sub = max(d["sub"], m["sub"]); steps = round(T_FULL / BLOCK_H) * sub; N = N_FULL * vols / vols.sum(); v = vols > 0
    def rate(r, n): return r["rates"][min(r["rates"], key=lambda q: abs(np.log(q / n)))]
    def per_tile(model):
        out = 0.0
        for n_t, vt in zip(N[v], vols[v]):
            rd, rm = rate(d, n_t), rate(m, n_t); r = rd if model == "densest" else float(np.clip(rm + (rd - rm) * (vt - m["vol"]) / (d["vol"] - m["vol"]), min(rd, rm), max(rd, rm)))
            out += n_t * steps / r + (d["geometry_s"] + d["compile_s"] + m["geometry_s"] + m["compile_s"]) / 2 + (d["starts_s_per_walker"] + m["starts_s_per_walker"]) / 2 * n_t
        return out / 3600
    return dict(tile_um=s, tiles_with_strands=int(v.sum()), walker_steps=float(N_FULL * steps), steps_per_walker=steps, hours_model=per_tile("interp"), hours_upper_all_tiles_densest_rate=per_tile("densest"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--strands", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device-check", action="store_true")
    ap.add_argument("--walkers", type=int, default=20000, help="smallest of the three numbers of walkers (the others by --factors)"); ap.add_argument("--ms", type=float, default=5.0, help="duration of each timed walk")
    ap.add_argument("--tile", type=float, default=125.0, help="smaller tile edge (um); the other is twice it"); ap.add_argument("--batch", type=int, default=20000, help="walkers per batch")
    ap.add_argument("--factors", type=lambda v: [float(q) for q in v.split(",")], default=[1, 5, 25], help="the numbers of walkers, as multiples of --walkers"); ap.add_argument("--check-ms", type=float, default=53.5); ap.add_argument("--check-walkers", type=int, default=2000); args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
    t = time.time(); import jax; from dmipy_sim import PackedCurvedCylinders as Geo; from dmipy_sim.engine.core import _walk_geometry, walk_cost; imp = time.time() - t
    emit(args.out, stage="imports", seconds=imp, devices=[str(d) for d in jax.devices()], platform=jax.default_backend(), **memory(jax))
    walk = lambda geo, n, T, r0, b, raw: _walk_geometry(n, D, geo, T, BLOCK_H, seed=11, require_gpu=False, r0=r0, raw_subset=raw, walker_batch_size=b, tiers=())
    t = time.time(); seg = load(args.strands); emit(args.out, stage="load", seconds=time.time() - t, segments=len(seg["A"]), strands=int(seg["sid"].max()) + 1)
    plan = {}
    for s in (args.tile, 2 * args.tile):
        vol, k = tile_volumes(seg, s); live = np.flatnonzero(vol > 0); order = live[np.argsort(vol[live])]; mid = int(order[len(order) // 2])
        plan[s] = (vol, k, int(order[-1]), mid); emit(args.out, stage="plan", tile_um=s, tiles=int(k ** 3), tiles_with_strands=len(live), densest_volume_um3=float(vol[order[-1]]), middle_volume_um3=float(vol[mid]), mean_molecules=N_FULL / len(live))
    recs = {}
    for s, (vol, k, dense, mid) in plan.items():
        recs[s] = [run_tile(args, seg, s, tid, vol, k, lab, jax, walk, walk_cost, Geo) for tid, lab in ((dense, "densest"), (mid, "middle"))]
    pr = [project(args, recs[s], plan[s][0], s) for s in recs]; best = min(pr, key=lambda p: p["hours_model"])
    out = dict(stage="whole", molecules=N_FULL, ms=T_FULL * 1e3, D_um2_per_ms=D * 1e9, block_ms=BLOCK_H * 1e3, candidates=pr, best_tile_um=best["tile_um"], hours_model=best["hours_model"], hours_upper=best["hours_upper_all_tiles_densest_rate"],
               assumptions=["molecules per tile proportional to the tile's summed strand volume (overlaps counted twice)", "step = the walk's own sub-steps of the larger of the two measured tiles, block 0.25 ms", "rate of a tile: linear in its inside volume between the densest and the middle tile, held at the measured range outside it; rate at the measured walker number nearest in log to the tile's molecules",
                            "compile measured on a walk of the timed length (assumed the same for the 214-block walk: it did not grow with the block count from 2 to 8); set-up per tile (geometry + compile) = mean of the two measured tiles, recompiled for every tile (a new geometry), starts at the measured seconds per walker; the check walk not counted", "tiles run one after the other on this card; no data-loading or I/O cost beyond the measured geometry stage", "_upper: every tile at the densest tile's rate"], **memory(jax))
    emit(args.out, **out); json.dump(out, open(os.path.join(args.out, "whole.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
