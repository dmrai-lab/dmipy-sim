"""A pack's walk continued in time (RPK.md 3, additivity in time; 4.3, windows): every walker resumed from the last
window's exact endpoint in the pool it is in, walked for more whole windows on the pack's own substrate with a fresh
seed, and the new windows appended to the pack under the next ``s{i}/`` keys with their own certificates.

    r_end, pool = end_state(pack)                       # where every walker is at the walk's end, and its pool
    walk = continue_walk(pack, 0.1, seed=17)            # one more window, in the pack's walker order
    longer = append_windows(pack, walk, seed=17)       # the pack of both, certified as the bound over its windows
    longer = extend_pack(pack, 0.1, seed=17)            # the two in one call
"""
from __future__ import annotations
import dataclasses
import json

import numpy as np

from .compression import read_envelope, restate_one_maximum
from .container import write_rpk
from dmipy_replay import ReplayPack


def _refuse_continued_cut(pack, what):
    """Refuse to continue a pack that states it was cut from the middle of a longer walk: its stored event times
    are on that walk's clock and a continuation's would be on this pack's own, so the appended windows would mix
    two clocks. Refused by the reader's own name (``window_clocks_mixed``), which is what the reader raises when
    it is asked to read such a pack's windows. A cut from the start (``t0 = 0``) is one clock and continues."""
    cut = (pack.meta.get("provenance") or {}).get("window") or {}
    if "index" not in cut and "t0" in cut and float(cut["t0"]) != 0.0:
        raise ValueError(f"window_clocks_mixed: this pack was cut from a longer walk at {float(cut['t0']):g} s and "
                         f"cannot be continued ({what}): its stored event times are on that walk's clock and the "
                         f"continuation's would be on this pack's own")


def end_state(pack):
    """``(r_end (n_w, 3), pool (n_w,) or None)``: where every walker is at the walk's end, read from the last window's
    exact endpoints (the bands hold both ends of a window exactly), and the pool it is in there, its last occupancy
    label when the pack carries the compartment channel."""
    from dmipy_replay.replay.compression import read_position_coeffs, occupancy_at, window_event_t0
    seg = pack.window(pack.n_windows - 1)
    C = read_position_coeffs(seg.arrays, dtype=np.float64)
    r_end = np.ascontiguousarray(C[:, 0, :] + C[:, 1, :])
    ch = (pack.meta.get("compression", {}).get("channels") or {})
    pool = None
    if "compartment" in ch:
        col = next(d for d in ch["compartment"]["columns"] if d["name"] == "comp")
        T_end = float(pack.meta["walk_params"]["T_max"])
        T_seg = float(pack.windows["T"])
        n = int(pack.n_windows)
        # the last window's opening on the pack's own clock, as the reader's window list states it; the stored
        # events are on the parent walk's event clock, so the read is placed by the window's stated opening
        t0 = 0.0 if n == 1 else (n - 1) * T_seg
        pool = occupancy_at(seg.arrays, col, [T_end],
                            event_clock_offset=window_event_t0(seg.meta, t0, T_seg) - t0)[:, 0].astype(np.int64)
    return r_end, pool


def _require_recorded_closed_form(recorded, field, geometry_name):
    """Refuses a continuation whose field would differ from the pack's: the pack's ``susceptibility_grid`` record must
    state, as its ``source``, the closed form ``field`` (:class:`~dmipy_sim.fields.hollow_cylinder.HollowCylinderField`)
    that the geometry's spec gives. A recorded raster (a ``shape``, no ``source``) or a source that differs (another
    read, other radii) is refused, stating both; the pack is walked again."""
    source = recorded.get("source")
    want = field.meta
    if source is not None and json.loads(json.dumps(source)) == json.loads(json.dumps(want)):
        return
    stated = (f"a raster of shape {recorded['shape']}" if source is None and "shape" in recorded
              else "no field source" if source is None else f"the field source {source!r}")
    raise ValueError(f"this pack's field is {stated}, and the field of its {geometry_name} is now the closed form {want!r}: "
                     f"a continuation would extend the pack with a different field. Walk the pack again")


def continue_walk(pack, T_add, *, seed, require_gpu=None, adaptive_steps=False, walker_batch_size=50_000):
    """The walk of ``pack`` continued for ``T_add`` seconds on its own substrate: every walker resumed from the last
    window's endpoint in the pool it is in, a fresh ``seed``, the pack's block, band and window and the channels it
    carries, for the pack's own envelope (:func:`~dmipy_sim.replay.compression.read_envelope`, which the continuation carries).
    ``T_add`` is a whole number of the pack's windows. A single-geometry spec walks as one; a multi-surface spec
    walks pool by pool, and the walk is returned in the pack's walker order either way, so that walker ``w`` of the
    continuation is walker ``w`` of the pack.

    A spec that declares a susceptibility source has its field read in the walk at the pack's own band and read
    interval: a gridded source by every walk, a strand source with ``adaptive_steps=True`` regardless of what is
    given (:func:`~dmipy_sim.spec.walk.field_source_kind`), its field pilot and read rule taken at the pack's stated
    envelope (its maximum field strength and ``chi_max``). A myelinated cylinder or cell is continued with its closed
    form, and the pack must record that same closed form as its field source: a pack whose field is a raster, or
    another closed form, is refused (``ValueError``) and is walked again. A pack that states it was cut from the
    middle of a longer walk (``provenance.window.t0`` nonzero) is refused by name (``window_clocks_mixed``): its
    stored event times are on that walk's clock and the continuation's would be on this pack's own."""
    from ..engine.core import _walk_geometry
    from .compression import certificate_settings
    from ..spec.build import geometry_from_spec
    from ..spec.walk import walk, _needs_bundle_walk, field_source_kind, _single_geometry_field
    from ..spec.seeding import DrawnSeeds
    from dmipy_replay.phantom.grid import Grid
    from ..fields.hollow_cylinder import HollowCylinderField
    _refuse_continued_cut(pack, "continue_walk")
    spec = pack.substrate
    if spec is None:
        raise ValueError("the pack embeds no substrate spec, so there is no substrate to continue the walk on")
    seg = pack.windows
    dt, T_seg = float(pack.dt), float(seg["T"])
    n_add = float(T_add) / T_seg
    if abs(n_add - round(n_add)) > 1e-9 or round(n_add) < 1:
        raise ValueError(f"T_add = {float(T_add):.6g} s is not a whole number of this pack's {T_seg:.6g} s windows")
    r_end, pool = end_state(pack)
    n_w = r_end.shape[0]
    tiers = "all" if (pack.has_relaxation or pack.has_surface) else ()
    ch = pack.meta["compression"].get("channels") or {}
    pm = ch.get("susc_field_basis") or {}
    field_kw = dict(K_c3=int(pm["K"]), field_read_interval=pm.get("read_interval")) if pm else {}
    if not _needs_bundle_walk(spec):
        g = geometry_from_spec(spec)
        if g.permeability_table is not None and len(g.permeability_table.breakpoints):
            raise NotImplementedError(
                "this pack's walls state a permeability that varies in time; a continued walk starts its clock at "
                "zero and would read the schedule from its start. Walk the whole duration instead")
        D = pack.diffusivity
        if D is None:
            raise ValueError("the pack records no diffusivity to continue the walk at")
        fb = _single_geometry_field(spec, g, None, None) if field_source_kind(spec) == "grid" else None
        if isinstance(fb, HollowCylinderField):
            _require_recorded_closed_form(ch.get("susceptibility_grid") or {}, fb, type(g).__name__)
        w = _walk_geometry(n_w, float(D), g, T_max=float(T_add), block_h=dt, seed=int(seed), r0=r_end.astype(np.float32),
                                  require_gpu=require_gpu, walker_batch_size=walker_batch_size, tiers=tiers, field_basis=fb,
                                  K=int(pack.K), block_order=int(pack.block["m"]), window_T=T_seg, **(dict(field_kw, envelope=certificate_settings(read_envelope(pack))) if fb is not None else {}))
        return dataclasses.replace(w, geometry=g, spec=(spec if w.spec is None else w.spec), envelope=read_envelope(pack))
    if pool is None:
        raise ValueError("a multi-surface spec is continued pool by pool, and the pack carries no compartment channel to say "
                         "which pool each walker is in")
    names = {p.id: p.name for p in spec.pools}
    weights = np.asarray(pack.spin_weights, np.float64)
    ids = [p.id for p in spec.pools if p.id in spec.seeding.pools and np.any(pool == p.id)]
    order = np.concatenate([np.flatnonzero(pool == pid) for pid in ids])            # the bundle walk's walker order
    box = np.asarray(spec.domain.box_min, float), np.asarray(spec.domain.box_max, float)
    grid = Grid(shape=(1, 1, 1), voxel_size_m=tuple(box[1] - box[0]), origin_m=tuple(box[0]))
    seeds = DrawnSeeds(positions={names[pid]: r_end[pool == pid] for pid in ids},
                       weights={names[pid]: weights[pool == pid] for pid in ids}, grid=grid, seed=int(seed))
    if field_source_kind(spec) == "strands":
        adaptive_steps = True
    w = walk(spec, T_max=float(T_add), block_h=dt, seed=int(seed), seeding=seeds, require_gpu=require_gpu, envelope=read_envelope(pack),
                  walker_batch_size=walker_batch_size, adaptive_steps=adaptive_steps, tiers=tiers,
                  K=int(pack.K), block_order=int(pack.block["m"]), window_T=T_seg, **field_kw)
    inv = np.empty_like(order); inv[order] = np.arange(order.size)                     # back to the pack's order
    return w.take(inv)


def _container_of(ranges):
    """The builder's container spelling ``((upto, bits), ...)`` of a stored ``[{bands: [k0, k1], bits}, ...]``, the
    last range open-ended."""
    out = [(int(r["bands"][1]), int(r["bits"])) for r in ranges]
    return tuple(out[:-1] + [(None, out[-1][1])])


def append_windows(pack, walk, *, seed, out_path=None, envelope=None, device="auto"):
    """``pack`` with ``walk`` appended as its next windows: the walk (a continuation in the pack's walker order,
    :func:`continue_walk`) built as a pack with the pack's own codec, band, containers and window length, its
    windows stored under the next ``s{i}/`` keys, the table's ``walks`` gaining the continuation with its ``seed``,
    and the whole's certificate the bound over every window on the original starting census
    (:func:`~dmipy_sim.replay.bank.combine_window_fidelity`). A pack with a contact channel under an envelope with a
    positive relaxivity is refused by name (``contact_budget_uncertified``): the continuation carries neither the walk's
    contact layout nor the sums its quantisation is certified from. A pack that states it was cut from the middle of
    a longer walk (``provenance.window.t0`` nonzero) is refused by name (``window_clocks_mixed``): its stored event
    times are on that walk's clock and the continuation's would be on this pack's own."""
    from .host_dither import refuse_host_coding
    refuse_host_coding(pack.meta, "append_windows (a continuation)")
    _refuse_continued_cut(pack, "append_windows")
    from .bank import (FieldCodec, build_replay_pack, combine_window_fidelity, recertify_voxel_windows, spatial_voxel_summary,
                       _is_shared_key, _precision_tiers, _MEASURED_CHANNEL_KEYS)
    from ..coefficient_walk import CoefficientWalk
    if not isinstance(walk, CoefficientWalk):
        raise TypeError(f"a continuation is the CoefficientWalk continue_walk returns; got {type(walk).__name__}")
    seg = pack.windows
    cm = pack.meta["compression"]; ch = cm.get("channels") or {}
    if int(walk.n_walkers) != int(pack.n_walkers):
        raise ValueError(f"the continuation walks {walk.n_walkers} walkers, the pack {pack.n_walkers}")
    r_end, _ = end_state(pack)
    start = np.asarray(walk.position_coeffs[:, 0, 0, :], np.float64)
    if not np.allclose(start, r_end, atol=1e-9 * max(1.0, float(np.abs(r_end).max()))):
        raise ValueError("the continuation does not start where the pack's walk ended")
    h = float(walk.h)
    if abs(h - float(pack.dt)) > 1e-9 * float(pack.dt):
        raise ValueError(f"the continuation's block {h:.6g} s is not the pack's {float(pack.dt):.6g} s")
    c2 = ch.get("boundary_local_time") or {}
    pm = ch.get("susc_field_basis") or {}
    kw = dict(K=int(pack.K), window_T=float(seg["T"]), envelope=(read_envelope(pack) if envelope is None else envelope), device=device,
              weights=np.asarray(pack.spin_weights, np.float64), license=pack.license, citation=pack.citation,
              position_container=(None if cm.get("container") is None else _container_of(cm["container"])),
              blt_temporal_K=(int(c2["K"]) if c2 else None), blt_dtype=(np.float32 if c2.get("dtype") in (None, "bands") else np.dtype(c2["dtype"])),
              susc_path_K=(int(pm["K"]) if pm else None), field_container=(FieldCodec.of(pm) if pm else None))
    kw["blt_container"] = _container_of(c2["container"]) if c2.get("dtype") == "bands" else None      # the parent's, float or banded
    from .bank import refuse_uncertified_contact
    refuse_uncertified_contact(pack, kw["envelope"], "append_windows (a continuation)")
    S0 = int(seg["n"])
    walk = walk.shift_time(S0 * float(seg["T"]))                      # its events on the pack's clock (RPK.md 9.5.7)
    new = build_replay_pack(walk, id=f"{pack.id}", **kw)
    voxel_keys = {"voxel_ijk", "voxel_certificate"}
    if set(new.window(0).arrays) - voxel_keys != set(pack.window(0).arrays) - voxel_keys:
        raise ValueError(f"the continuation stores {sorted(new.window(0).arrays)} where the pack stores {sorted(pack.window(0).arrays)}; "
                         "a continuation carries the channels of the pack and no others")
    S1 = int(new.n_windows)
    arrays = dict(pack.arrays)
    for i in range(S1):
        for k, v in new.window(i).arrays.items():
            if k in voxel_keys:
                continue
            if _is_shared_key(k):
                if not np.array_equal(np.asarray(v), np.asarray(arrays[k])):
                    raise ValueError(f"the continuation disagrees with the pack in the shared tensor {k!r}")
                continue
            arrays[f"s{S0 + i}/{k}"] = v
    meta = json.loads(json.dumps(pack.meta))
    fid_old = pack.meta.get("fidelity") or {}
    per = list(fid_old.get("windows") or [dict((k, v) for k, v in fid_old.items() if k != "windows")])
    per_new = list((new.meta.get("fidelity") or {}).get("windows") or [dict((k, v) for k, v in new.meta["fidelity"].items() if k != "windows")])
    # The continuation's standalone certificate uses its own start. The combined walk uses the parent's.
    meta["fidelity"] = combine_window_fidelity([{k: v for k, v in f.items() if k != "per_voxel"}
                                                for f in per + per_new])
    meta["walk_params"]["block"]["n_blocks"] = int(pack.block["n_blocks"]) + int(new.block["n_blocks"])
    meta["walk_params"].update(T_max=(S0 + S1) * float(seg["T"]),
                               windows=dict(seg, n=S0 + S1, walks=list(seg.get("walks") or []) + [dict(first=S0, last=S0 + S1 - 1, seed=int(seed))]))
    chans = meta["compression"].get("channels") or {}
    for c, mm in chans.items():
        if isinstance(mm, dict):
            for k in _MEASURED_CHANNEL_KEYS:
                v = ((new.meta["compression"].get("channels") or {}).get(c) or {}).get(k)
                if v is not None and mm.get(k) is not None:
                    mm[k] = float(max(mm[k], v))
    if meta["compression"].get("walker_preserving"):
        meta["compression"]["precision_tiers"] = _precision_tiers(arrays, int(pack.n_walkers), meta["fidelity"].get("floor_max"),
                                                                  bool(meta["compression"].get("precision_tiers", {}).get("walkers_shuffled", False)))
    prov = meta.setdefault("provenance", {})
    prov["continuations"] = list(prov.get("continuations") or []) + [dict(first=S0, last=S0 + S1 - 1, seed=int(seed))]
    restate_one_maximum(meta)
    out = ReplayPack(arrays, meta, source=out_path)
    recertify_voxel_windows(out, spatial_voxel_summary(pack.meta), device=device)
    if out_path is not None:
        write_rpk(out_path, {k: v for k, v in arrays.items() if v is not None}, meta)
    return out


def extend_pack(pack, T_add, *, seed, out_path=None, require_gpu=None, envelope=None, device="auto"):
    """:func:`continue_walk` then :func:`append_windows`: the pack lengthened by ``T_add`` seconds of new windows."""
    walk = continue_walk(pack, T_add, seed=seed, require_gpu=require_gpu)
    return append_windows(pack, walk, seed=seed, out_path=out_path, envelope=envelope, device=device)
