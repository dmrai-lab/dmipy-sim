"""Between a spec and a geometry: ``spec_of(geometry)`` writes the situation a geometry puts a walker
in; ``geometry_from_spec(spec)`` builds the geometry a spec describes. Analytic families here; meshes
follow (#130 PR 3).

Conventions written out here, once: an isolated object sits in an ``open`` box of ``margin`` radii
around it; pool 0 is present even when it holds no water (an isolated lumen), so ids are dense;
a packed cell is ``periodic`` in the plane and ``open`` along the axis, its objects one wall entry
with per-instance arrays; the walk's diffusivity is the driver's (``PoolSpec.D`` null) unless the geometry
carries per-pool diffusivities.
"""
import hashlib
from dataclasses import replace

import numpy as np

from ..compartments import POOL_IDS

from ..geometry.packing import periodic_min_gap
from .validation import packed_periods, validate
from dmipy_replay.spec.substrate import (
    SubstrateSpec,
    Domain,
    Frame,
    PoolSpec,
    Susceptibility,
    Surface,
    Wall,
    Directional,
    PermeabilityTable,
    Sided,
    Seeding,
    Validity,
    SpecError,
)

MARGIN = 4.0          # open-domain box half-width, in units of the largest radius, beyond the object


def _f(x):
    return None if x is None else float(x)


def file_unit_scale(scale):
    """The metres per unit of a file a spec cites (a surface's ``scale``, the explicit seeding positions' ``scale``): the
    stated scale, and 1 where the spec states none -- a cited file's coordinates are in metres unless ``scale`` says
    otherwise, the reading :meth:`dmipy_replay.spec.substrate.SubstrateSpec.scaled` makes too."""
    return 1.0 if scale is None else float(scale)


def _rho2(g):
    return _f(getattr(g, "surface_relaxivity_t2", None)) or 0.0


def _kappa(g):
    return _f(getattr(g, "permeability", None)) or 0.0


def _kappa_table(g, n_instances, column=None):
    """The :class:`PermeabilityTable` of ``g``'s permeability per object and over time on a wall of ``n_instances``
    instances (the geometry's table, one value per instance in each row), or ``None`` where the wall's
    ``permeability`` says it all: one permeability of every object at every time, or one constant value on a wall of
    one instance. ``column`` takes one object's column of the geometry's table (a slab's membrane, each its own wall)."""
    t = g.permeability_table
    if t is None:
        return None
    vals = np.asarray(t.values, float)
    if column is not None:
        vals = vals[:, [column if vals.shape[1] > 1 else 0]]
    if vals.shape[0] == 1 and int(n_instances) == 1:
        return None
    rows = np.broadcast_to(vals, (vals.shape[0], int(n_instances))).tolist()
    return PermeabilityTable(np.asarray(t.breakpoints, float).tolist(), rows, [list(r) for r in rows])


def _directional_of(table, kappa):
    """The wall's ``permeability``: the largest value of its table, or ``kappa`` without one."""
    if table is None:
        return Directional(float(kappa), float(kappa))
    k = float(max(max(r) for r in table.in_to_out))
    return Directional(k, k)


def _box(half, axis_open=None):
    lo, hi = [-half] * 3, [half] * 3
    return lo, hi


def _tiers(walls, pools, kappa=0.0):
    t = ["gradient"]
    if len([p for p in pools if p.water_fraction is not None and p.water_fraction > 0]) > 1 or any(p.T2 for p in pools):
        t.append("relaxation")
    if walls:
        t.append("surface")
    if any(p.susceptibility for p in pools):
        t.append("field")
    if kappa > 0 or any(w.permeability.in_to_out > 0 or w.permeability.out_to_in > 0 for w in walls):
        t.append("exchange")
    return t


def _seeded(pools):
    """The pools a walk seeds: those that hold water."""
    ids = [p.id for p in pools if p.water_fraction is not None and p.water_fraction > 0]
    return ids or [p.id for p in pools if p.water_fraction is not None]


def _pools_from_compartments(g, names, D_by_name, wf_by_name=None):
    """Pools 0..n for the named compartments, reading T2/T1/water fraction from ``g.compartments``."""
    comps = getattr(g, "compartments", None)
    out = []
    for i, n in enumerate(names):
        c = comps[n] if (comps is not None and n in comps) else None
        wf = (wf_by_name or {}).get(n)
        if wf is None:
            wf = c.water_fraction if (c is not None and c.water_fraction is not None) else 1.0
        out.append(PoolSpec(i, n, D_by_name.get(n), water_fraction=wf,
                            T2=(c.T2 if c is not None else None), T1=(c.T1 if c is not None else None),
                            susceptibility=(Susceptibility(None, None, "radial") if n == "myelin" else None)))
    return out


def packed_spec(geometry, kind, sides, centers, radii, *, id, provenance, min_gap=None):
    """The shared substrate record for a generated or stated periodic pack.

    Centres, radii, side lengths, and the optional already-checked minimum gap use metres.
    The extent along a cylinder's open axis is nominal.
    """
    cyl = kind == "cylinder"
    periods = np.asarray(sides, float)
    half = (np.append(periods, periods[0]) if cyl else periods) / 2.0
    boundary = ["periodic", "periodic", "open"] if cyl else ["periodic"] * 3
    dom = Domain((-half).tolist(), half.tolist(), boundary)
    pools = [PoolSpec(0, "extra", None, water_fraction=1.0), PoolSpec(1, "intra", None, water_fraction=1.0)]
    seeded = {None: [0, 1], "extra": [0], "intra": [1]}[geometry.pool]
    centers = np.asarray(centers, float)
    radii = np.asarray(radii, float)
    if min_gap is None:
        min_gap = periodic_min_gap(centers, radii, periods)
    stored = np.column_stack([centers, np.zeros(len(centers))]) if cyl else centers
    surf = Surface(kind, **({"axis": [0.0, 0.0, 1.0]} if cyl else {}),
                   instances={"centers": stored.tolist(), "radii": radii.tolist()})
    table = _kappa_table(geometry, len(centers))
    wall = Wall("objects", surf, 1, 0, _directional_of(table, _kappa(geometry)),
                Sided(_rho2(geometry), _rho2(geometry)), permeability_table=table)
    seeded_name = {None: "both pools", "extra": "the extra-cellular pool", "intra": "the lumens"}[geometry.pool]
    return SubstrateSpec(id, dom, pools, [wall], Seeding(seeded),
                         Validity(float(np.min(radii)), _tiers([wall], pools), min_gap=float(min_gap)),
                         description=f"periodic cell of {len(centers)} {kind}s; {seeded_name} seeded",
                         provenance=provenance)


def spec_of(geometry, *, id=None, provenance=None, surface_dir=None, split_lumens=False):
    """The spec of an analytic geometry, its ``frame`` the geometry's own axis in the frame it is walked in
    (RPK.md 4.2): ``z`` for the cylinder kinds, which are walked in their own frame (their ``orientation`` is the
    pose :func:`~dmipy_sim.simulate` applies to the acquisition, not a property of the substrate, and is recorded
    in the provenance), the chord of a curved one; an object with no axis keeps the default ``z``. A frame
    :func:`_axis_of` derived is marked ``frame.source = "structural"`` (dmipy-sim#538): the bank checks it
    against the geometry it came from, not a walk's own principal displacement axis, which in a curved tube
    depends on the walk duration and need not agree with the structural axis at all.
    For a packed myelinated cell, ``split_lumens=True`` gives each cylinder kind present its own lumen pool."""
    spec = _spec_without_frame(geometry, id=id, provenance=provenance, surface_dir=surface_dir,
                               split_lumens=split_lumens)
    axis = _axis_of(geometry)
    if axis is None:
        return spec
    import dataclasses
    return dataclasses.replace(spec, frame=Frame(np.asarray(axis, float).tolist(), source="structural"))


def _axis_of(g):
    """The structural axis an analytic geometry declares in the frame it is walked in, or ``None``: the end-to-end
    chord of a curved cylinder's centerline (the mean chord over a packed set). The cylinder kinds are walked along
    ``z`` of their own frame, the default."""
    cl = getattr(g, "centerline", None)
    if cl is not None:
        c = np.asarray(cl, float)
        if c.ndim == 2 and c.shape[0] >= 2 and np.linalg.norm(c[-1] - c[0]) > 0:
            a = c[-1] - c[0]; return a / np.linalg.norm(a)
    cls = getattr(g, "centerlines", None)
    if cls is not None:
        ch = [np.asarray(c, float)[-1] - np.asarray(c, float)[0] for c in cls if len(c) >= 2]
        if ch:
            ch = np.asarray(ch); ch = ch / np.linalg.norm(ch, axis=1, keepdims=True)
            ch = ch * np.sign(ch @ ch[0])[:, None]
            a = ch.mean(0)
            if np.linalg.norm(a) > 0.5:                     # one bundle; a crossing declares no single axis
                return a / np.linalg.norm(a)
    return None


def _spec_without_frame(geometry, *, id=None, provenance=None, surface_dir=None, split_lumens=False):
    """The :class:`SubstrateSpec` of a geometry. A mesh built in memory needs ``surface_dir`` to write its
    surface file into (a spec references surfaces as files); one loaded with ``Mesh.from_ply`` references
    the file it came from."""
    from ..geometry import (FreeDiffusion, Box1D, Sphere, Cylinder, Ellipsoid, PackedCylinders, PackedSpheres,
                            MyelinatedCylinder, PackedMyelinatedCylinders, CurvedCylinder, CurvedMyelinatedCylinder,
                            PackedCurvedCylinders, SphereUnion, LabelVolume)
    from ..geometry.analytic import PermeableSlab1D, PermeableShell
    g = geometry
    name = type(g).__name__
    sid = id or f"analytic/{name.lower()}"
    prov = dict(provenance or {"source": "analytic", "constructor": name})
    if getattr(g, "_orient_R", None) is not None and hasattr(g, "orientation"):
        # the substrate is described in its own frame; the constructor's pose is simulate's, not the spec's
        prov.setdefault("transformations", []).append(
            f"walked in the substrate frame (axis +z); the constructor's orientation "
            f"{np.asarray(g.orientation, float).round(6).tolist()} is the pose simulate applies to the acquisition, "
            f"a replay knob for a pack")
    if isinstance(g, SphereUnion):
        return _spec_of_sphere_union(g, sid, prov)
    if isinstance(g, LabelVolume):
        return _spec_of_label_volume(g, id, prov, surface_dir)
    extra0 = PoolSpec(0, "extra", None, water_fraction=0.0)
    if isinstance(g, FreeDiffusion):
        half = 1e-4
        return SubstrateSpec(sid, Domain(*_box(half), ["open"] * 3), [PoolSpec(0, "extra", None, water_fraction=1.0)], [],
                             Seeding([0]), Validity(half, ["gradient"]), description="unbounded free diffusion",
                             provenance=prov)
    if isinstance(g, PermeableSlab1D):
        L = g.length
        pools = [PoolSpec(0, "extra", None, water_fraction=1.0), PoolSpec(1, "intra", None, water_fraction=1.0)]
        M = len(g.membranes)
        walls = []
        for k, x in enumerate(g.membranes):
            # pool 1 is the layer left of an even membrane and right of an odd one: inside, the half-space the
            # normal points away from
            table = _kappa_table(g, 1, column=k)
            t = g.permeability_table
            own = (_kappa(g) if t is None else
                   float(np.asarray(t.values)[0, k if t.values.shape[1] > 1 else 0]))   # constant: this membrane's
            walls.append(Wall("membrane" if M == 1 else f"membrane_{k}",
                              Surface("plane", point=[float(x), 0.0, 0.0], normal=[1.0 if k % 2 == 0 else -1.0, 0.0, 0.0]),
                              1, 0, _directional_of(table, own), Sided(_rho2(g), _rho2(g)), permeability_table=table))
        dom = Domain([0.0, -MARGIN * L, -MARGIN * L], [L, MARGIN * L, MARGIN * L], ["reflect", "open", "open"], _rho2(g))
        if M == 1 and g.membranes[0] == L / 2:
            what = "closed 1-D two-compartment slab; A = x < L/2 is pool 1"
        else:
            what = (f"closed 1-D slab of {M + 1} layers between membranes at {list(g.membranes)}; the layers alternate "
                    f"pools 1 and 0 from x = 0, pool 1 seeded")
        return SubstrateSpec(sid, dom, pools, walls, Seeding([1]), Validity(float(np.min(g._widths)), _tiers(walls, pools)),
                             description=what, provenance=prov)
    if isinstance(g, Box1D):
        L = g.length
        pools = [extra0, PoolSpec(1, "intra", None, water_fraction=1.0)]
        dom = Domain([0.0, -MARGIN * L, -MARGIN * L], [L, MARGIN * L, MARGIN * L], ["reflect", "open", "open"], _rho2(g))
        return SubstrateSpec(sid, dom, pools, [], Seeding([1]),
                             Validity(L, ["gradient"] + (["surface"] if _rho2(g) > 0 else [])),
                             description="reflecting slab 0 <= x <= L, y and z free", provenance=prov)
    if isinstance(g, PermeableShell):
        ri, ro = g.r_inner, g.r_outer
        pools = [PoolSpec(0, "extra", None, water_fraction=1.0), PoolSpec(1, "intra", None, water_fraction=1.0)]
        kind = "sphere" if g.kind == "sphere" else "cylinder"
        ax = {} if kind == "sphere" else {"axis": np.asarray(g._o, float).tolist()}
        table = _kappa_table(g, 1)
        inner = Wall("membrane", Surface(kind, center=[0.0] * 3, radius=ri, **ax), 1, 0,
                     _directional_of(table, _kappa(g)), Sided(_rho2(g), _rho2(g)), permeability_table=table)
        outer = Wall("outer", Surface(kind, center=[0.0] * 3, radius=ro, **ax), 0, None, Directional(),
                     Sided(_rho2(g), 0.0))
        dom = Domain(*_box(MARGIN * ro), ["open"] * 3)
        return SubstrateSpec(sid, dom, pools, [inner, outer], Seeding([1]), Validity(ri, _tiers([inner, outer], pools)),
                             description=f"closed radial two-compartment {kind} shell", provenance=prov)
    if isinstance(g, (Sphere, Cylinder, Ellipsoid)):
        kappa = _kappa(g)
        pools = [PoolSpec(0, "extra", None, water_fraction=0.0), PoolSpec(1, "intra", None, water_fraction=1.0)]
        if isinstance(g, Sphere):
            surf, R = Surface("sphere", center=[0.0] * 3, radius=g.radius), g.radius
        elif isinstance(g, Cylinder):
            surf, R = Surface("cylinder", center=[0.0] * 3, axis=[0.0, 0.0, 1.0], radius=g.radius), g.radius
        else:
            surf, R = Surface("ellipsoid", center=[0.0] * 3, semiaxes=np.asarray(g.semiaxes, float).tolist()), float(np.min(g.semiaxes))
        table = _kappa_table(g, 1)
        wall = Wall("membrane", surf, 1, (0 if kappa > 0 else None), _directional_of(table, kappa), Sided(_rho2(g), _rho2(g)),
                    permeability_table=table)
        Rmax = float(np.max(g.semiaxes)) if isinstance(g, Ellipsoid) else R
        return SubstrateSpec(sid, Domain(*_box(MARGIN * Rmax), ["open"] * 3), pools, [wall], Seeding([1]),
                             Validity(R, _tiers([wall], pools)),
                             description=f"isolated {type(g).__name__.lower()}; the outside is void unless permeable", provenance=prov)
    if isinstance(g, (PackedCylinders, PackedSpheres)):
        kind = "cylinder" if isinstance(g, PackedCylinders) else "sphere"
        centers = g.centers
        gap: float | None = g.min_gap
        if kind == "cylinder" and not g.rectangular_periodic_cell:
            # Square cylinder specs historically record the centres read by the wall kernel.
            centers = centers.astype(np.float32).astype(float)
            gap = None
        return packed_spec(g, kind, g.cell_sides, centers, g.radii, id=sid, provenance=prov, min_gap=gap)
    if isinstance(g, MyelinatedCylinder):
        ax = [0.0, 0.0, 1.0]
        pools = _pools_from_compartments(g, ["extra", "intra", "myelin"],
                                         {"extra": g.D_extra, "intra": g.D_intra, "myelin": g.D_myelin},
                                         {"extra": g.water_fractions[2], "intra": g.water_fractions[0], "myelin": g.water_fractions[1]})
        ki, ko = _f(g.kappa_inner) or 0.0, _f(g.kappa_outer) or 0.0
        inner = Wall("axolemma", Surface("cylinder", center=[0.0] * 3, axis=ax, radius=g.inner_radius), 1, 2, Directional(ki, ki))
        outer = Wall("sheath", Surface("cylinder", center=[0.0] * 3, axis=ax, radius=g.outer_radius), 2, 0, Directional(ko, ko))
        return SubstrateSpec(sid, Domain(*_box(MARGIN * g.outer_radius), ["open"] * 3), pools, [inner, outer],
                             Seeding(_seeded(pools)), Validity(min(g.inner_radius, g.outer_radius - g.inner_radius),
                                                          _tiers([inner, outer], pools),
                                                          thinnest_shell=g.outer_radius - g.inner_radius),
                             description="isolated myelinated cylinder: lumen, sheath, extra", provenance=prov)
    if isinstance(g, PackedMyelinatedCylinders):
        # the myelinated cylinders are two walls (axolemma: lumen | sheath, sheath: sheath | extra) over their own
        # instances; the plain cylinders (g-ratio 1) one wall (membrane: lumen | extra) over theirs
        N = g.N_actual
        ax = [0.0, 0.0, 1.0]
        sh = np.asarray(g.sheathed, bool); pl = ~sh
        inner = np.asarray(g._inner_radii_np[:N], float); outer = np.asarray(g._outer_radii_np[:N], float)
        centers = np.column_stack([np.asarray(g._centers_np[:N], float), np.zeros(N)])
        def scalar(arr, what, sel=None):
            a = np.asarray(arr)[:N]
            a = a if sel is None else a[sel]
            if not np.allclose(a, a[0]):
                raise SpecError(f"{what} varies per axon; spec 0.1 wall properties are per wall, not per instance")
            return float(a[0])
        def per_axon(arr, sel):
            """``(permeability, table)`` of a per-axon permeability over the cylinders ``sel``: one number when every
            one of them has it, else the largest and a table of one row with a value per cylinder."""
            a = np.asarray(arr, float)[:N][sel]
            if np.all(a == a[0]):
                return Directional(float(a[0]), float(a[0])), None
            row = a.tolist()
            return Directional(float(a.max()), float(a.max())), PermeabilityTable([], [row], [list(row)])
        def instances(sel, radii):
            return {"centers": centers[sel].tolist(), "radii": radii[sel].tolist()}
        pools = _pools_from_compartments(g, ["extra", "intra", "myelin"],
                                         {"extra": scalar(g.device_host("_D_extra_jax"), "D_extra"), "intra": scalar(g.device_host("_D_intra_jax"), "D_intra"),
                                          "myelin": scalar(g.device_host("_D_myelin_jax"), "D_myelin")})
        seeded_names = set(g.seeded_pools)
        lumen_names = [name for name, present in (("intra_sealed", sh.any()), ("intra_exchanging", pl.any()))
                       if present]
        if split_lumens:
            # The substrate format requires dense IDs, with extra and myelin retaining their existing IDs.
            for name, pid in zip(lumen_names, (1, len(pools))):
                lumen = replace(pools[1], id=pid, name=name)
                if pid == 1:
                    pools[1] = lumen
                else:
                    pools.append(lumen)
            if "intra" in seeded_names:
                seeded_names.update(lumen_names)
        elif seeded_names.intersection(lumen_names):
            if not set(lumen_names).issubset(seeded_names):
                raise SpecError("selective lumen seeding requires spec_of(..., split_lumens=True)")
            seeded_names.add("intra")
        if not sh.any():                            # no sheath: the (empty) myelin pool is no field source
            import dataclasses
            pools = [dataclasses.replace(p, susceptibility=None) if p.name == "myelin" else p for p in pools]
        L = float(g._L_float)
        pool_ids = {p.name: p.id for p in pools}
        walls = []
        if sh.any():
            (ki, ti), (ko, to) = per_axon(g.device_host("_kappa_inner_jax"), sh), per_axon(g.device_host("_kappa_outer_jax"), sh)
            ri, ro = scalar(g.device_host("_rho_inner_jax"), "rho_inner", sh), scalar(g.device_host("_rho_outer_jax"), "rho_outer", sh)
            walls += [Wall("axolemma", Surface("cylinder", axis=ax, instances=instances(sh, inner)),
                           pool_ids["intra_sealed" if split_lumens else "intra"], 2, ki, Sided(ri, ri),
                           permeability_table=ti),
                      Wall("sheath", Surface("cylinder", axis=ax, instances=instances(sh, outer)),
                           2, 0, ko, Sided(ro, ro), permeability_table=to)]
        if pl.any():
            kp, tp = per_axon(g.device_host("_kappa_outer_jax"), pl)
            rp = scalar(g.device_host("_rho_outer_jax"), "rho_outer", pl)
            walls.append(Wall("membrane", Surface("cylinder", axis=ax, instances=instances(pl, outer)),
                              pool_ids["intra_exchanging" if split_lumens else "intra"], 0, kp, Sided(rp, rp),
                              permeability_table=tp))
        thick = (outer - inner)[sh]
        seeded = [p.id for p in pools if p.name in seeded_names]
        dom = Domain([-L / 2, -L / 2, -L / 2], [L / 2, L / 2, L / 2], ["periodic", "periodic", "open"])
        what = (f"periodic cell of {N} myelinated cylinders" if not pl.any() else
                f"periodic cell of {int(sh.sum())} myelinated and {int(pl.sum())} plain cylinders")
        return SubstrateSpec(sid, dom, pools, walls, Seeding(seeded),
                             Validity(float(min([inner.min()] + ([thick.min()] if sh.any() else []))), _tiers(walls, pools),
                                      min_gap=float(periodic_min_gap(centers[:, :2], outer, L)),
                                      thinnest_shell=(float(thick.min()) if sh.any() else None)),
                             realisation={"n_objects": int(N), "packing_fraction": float(np.pi * np.sum(outer ** 2) / L ** 2),
                                          "cell_side": L, "g_ratio": float(np.mean(inner / outer))},
                             description=what, provenance=prov)
    if isinstance(g, CurvedMyelinatedCylinder):
        cl = np.asarray(g.centerline, float)
        pools = [PoolSpec(0, "extra", None), PoolSpec(1, "intra", None), PoolSpec(2, "myelin", None, susceptibility=Susceptibility(None, None, "radial"))]
        inner = Wall("axolemma", Surface("swept_polyline", centerline=cl.tolist(), radius=g.r_in), 1, 2,
                    Directional(), Sided(_rho2(g), _rho2(g)))
        outer = Wall("sheath", Surface("swept_polyline", centerline=cl.tolist(), radius=g.r_out), 2, 0,
                    Directional(), Sided(_rho2(g), _rho2(g)))
        lo = (cl.min(0) - MARGIN * g.r_out).tolist(); hi = (cl.max(0) + MARGIN * g.r_out).tolist()
        seeded = POOL_IDS[g.pool]
        return SubstrateSpec(sid, Domain(lo, hi, ["open"] * 3), pools, [inner, outer], Seeding([seeded]),
                             Validity(min(g.r_in, g.r_out - g.r_in), _tiers([inner, outer], pools),
                                      thinnest_shell=g.r_out - g.r_in),
                             description="myelinated curved axon: concentric shells swept along a polyline", provenance=prov)
    if isinstance(g, CurvedCylinder):
        cl = np.asarray(g.centerline, float)
        pools = [extra0, PoolSpec(1, "intra", None, water_fraction=1.0)]
        wall = Wall("cylinder", Surface("swept_polyline", centerline=cl.tolist(), radius=g.radius), 1, None,
                   Directional(), Sided(_rho2(g), _rho2(g)))
        lo = (cl.min(0) - MARGIN * g.radius).tolist(); hi = (cl.max(0) + MARGIN * g.radius).tolist()
        return SubstrateSpec(sid, Domain(lo, hi, ["open"] * 3), pools, [wall], Seeding([1]),
                             Validity(g.radius, _tiers([wall], pools)), description="curved cylinder; the lumen", provenance=prov)
    if isinstance(g, PackedCurvedCylinders):
        cls_ = [np.asarray(c, float).tolist() for c in g.centerlines]
        radii = np.asarray(g.radii, float).tolist()
        pools = [PoolSpec(0, "extra", None, water_fraction=(0.0 if g.interior else 1.0)),
                 PoolSpec(1, "intra", None, water_fraction=(1.0 if g.interior else 0.0))]
        wall = Wall("cylinders", Surface("swept_polyline", instances={"centerlines": cls_, "radii": radii}), 1, 0,
                   Directional(), Sided(_rho2(g), _rho2(g)))
        if g.box is not None:
            lo, hi = g.box[0].tolist(), g.box[1].tolist(); bc = ["reflect" if g.box_reflect else "open"] * 3
        else:
            allp = np.concatenate([np.asarray(c, float) for c in g.centerlines])
            rmax = max(radii)
            lo = (allp.min(0) - MARGIN * rmax).tolist(); hi = (allp.max(0) + MARGIN * rmax).tolist(); bc = ["open"] * 3
        return SubstrateSpec(sid, Domain(lo, hi, bc), pools, [wall], Seeding([1 if g.interior else 0]),
                             Validity(min(radii), _tiers([wall], pools)),
                             description=f"extra-cellular walk around {len(radii)} curved tubes", provenance=prov)
    from ..geometry.mesh import Mesh
    if isinstance(g, Mesh):
        return _spec_of_mesh(g, sid, prov, surface_dir)
    raise SpecError(f"spec_of does not know {name}")


def _sha256(path):
    from dmipy_replay.replay.hub import sha256_of
    return sha256_of(path)


def surface_cache_dir():
    """Where a Mesh built from arrays writes its surface so that it has a spec spelling: ``$DMIPY_SIM_SURFACE_DIR``,
    else ``~/.cache/dmipy-sim/surfaces``. Files are named by the content hash, so the same mesh is written once."""
    import os
    return os.environ.get("DMIPY_SIM_SURFACE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "dmipy-sim", "surfaces")


def _spec_of_mesh(g, sid, prov, surface_dir):
    from ..geometry.mesh import write_ply
    import hashlib, os
    src = getattr(g, "source", None)
    if src is None:                                   # built from arrays: a spec references surfaces as FILES
        V = np.ascontiguousarray(np.asarray(g.vertices, np.float64)); F = np.ascontiguousarray(np.asarray(g.faces, np.int64))
        digest = hashlib.sha256(V.tobytes() + F.tobytes()).hexdigest()[:24]
        d = surface_dir if surface_dir is not None else surface_cache_dir()
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"mesh-{digest}.ply")
        if not os.path.exists(path):
            write_ply(path, V, F)
        # cited by its content-hash basename when it lives in the surface cache (default or given): a spec is
        # portable and resolve_surface_file finds it there again, never by this machine's absolute path (which
        # under the default cache carries the user's home directory)
        cite = os.path.basename(path) if d == surface_cache_dir() else path
        src = {"file": path, "cite": cite, "scale": 1.0}
        g.source = dict(src, recenter=False)          # from now on the mesh knows its file
    cite_file = src.get("cite", src["file"])
    if g.n_faces_reoriented:
        prov.setdefault("transformations", []).append(
            f"{g.n_faces_reoriented} face(s) reoriented so the surface's normals agree and face outward "
            f"(enclosed volume {g.winding['volume']:.4g} -> {g.winding['volume_after']:.4g} m^3)")
    surf = Surface("mesh", file=cite_file, format=str(src["file"]).rsplit(".", 1)[-1].lower(), scale=float(src["scale"]),
                   sha256=_sha256(src["file"]))
    comps = g.compartments
    # A `Mesh` walks ONE side of its surface (`pool=`), so in THIS walk the other side holds no water. Writing
    # 1.0 for both made `spec_of(geometry_from_spec(spec))` disagree with a producer that declares the
    # unwalked pool dry, which is every isolated-object producer (dmrai-lab/dmipy-sim#481 review item 7).
    def pool(i, n):
        c = comps[n] if n in comps else None
        return PoolSpec(i, n, (c.D if c is not None else None), water_fraction=(1.0 if n == g.pool else 0.0),
                        T2=(c.T2 if c is not None else None), T1=(c.T1 if c is not None else None))
    pools = [pool(0, "extra"), pool(1, "intra")]
    rho2_nom = float(g.surface_relaxivity_t2 or 0.0)
    rho2_in = rho2_nom * float(g._rho_mult_intra); rho2_out = rho2_nom * float(g._rho_mult_extra)
    k_nom = float(g.permeability or 0.0)
    k_out = k_nom * float(g._kappa_mult_out); k_in = k_nom * float(g._kappa_mult_in)
    wall = Wall("surface", surf, 1, 0, Directional(k_out, k_in), Sided(rho2_in, rho2_out))
    bc = ["periodic" if p else ("reflect" if g.box_reflect else "open") for p in g.periodic]
    dom = Domain(np.asarray(g.vmin, float).tolist(), np.asarray(g.vmax, float).tolist(), bc)
    seeded = 1 if g.pool == "intra" else 0
    # A surface cannot know that its walkers came from a cited list, so the seeding is a CONSTRUCTOR argument
    # (`Mesh(..., seeding=)`) that `geometry_from_spec` fills from the spec and this reads back as a field.
    # Without it `explicit` silently became `uniform_by_volume` and a re-walk seeded the whole 250 um tube.
    seeding = g.seeding or Seeding([seeded])
    return SubstrateSpec(sid, dom, pools, [wall], seeding,
                         Validity(float(g.radius), _tiers([wall], pools), mesh_edge_feature_ratio=float(g.edge_median / g.radius)),
                         description="one closed (or periodic) triangle surface: inside is intra, outside extra",
                         provenance=dict(prov, files=[{"path": cite_file, "sha256": surf.sha256}], scale=surf.scale))


def _spec_of_sphere_union(g, sid, prov):
    pools = [PoolSpec(0, "extra", None, water_fraction=(1.0 if g.pool == "extra" else 0.0)),
             PoolSpec(1, "intra", None, water_fraction=(1.0 if g.pool == "intra" else 0.0))]
    wall = Wall("union", Surface("sphere_union", instances={"centers": g.centers.tolist(), "radii": g.radii.tolist()}),
                1, 0, Directional(), Sided(_rho2(g) if g.pool == "intra" else 0.0, _rho2(g) if g.pool == "extra" else 0.0))
    if g.box is not None:
        dom = Domain(g.box[0].tolist(), g.box[1].tolist(), ["reflect" if g.box_reflect else "open"] * 3)
    else:
        rmax = float(g.radii.max())
        lo = (g.centers.min(0) - MARGIN * rmax).tolist(); hi = (g.centers.max(0) + MARGIN * rmax).tolist()
        dom = Domain(lo, hi, ["open"] * 3)
    return SubstrateSpec(sid, dom, pools, [wall], Seeding([1 if g.pool == "intra" else 0]),
                         Validity(float(g.radius), _tiers([wall], pools)),
                         description=f"union of {len(g.radii)} spheres; the {g.pool} pool", provenance=prov)


def _spec_of_label_volume(g, id, prov, surface_dir=None):
    """The spec of a :class:`~dmipy_sim.geometry.label_volume.LabelVolume`: its image cited as a file,
    one pool per label and one wall per pair of pools that share a face.

    A segmented image is not embeddable, so the surface carries the path, the container, the sha256,
    the voxel size, the origin, the label map and the crop, exactly as a strand spec cites its track
    file. ``g.source`` is the citation the geometry was built from, so a geometry that came from a spec
    is written back citing the SAME image at the SAME path and digest and the same crop; only a
    geometry built from an array in memory has an image written for it.

    Four things a grid cannot hold are taken from the spec the geometry was built from
    (``_spec_source``), so ``spec_of(geometry_from_spec(spec))`` is that spec: the pools' bulk ``D`` /
    ``T2`` / ``T1``, the frame, ``realisation`` and ``provenance``. They are properties of the fluid,
    the pose and the source, not of the voxels; a geometry built from an array has none of them and
    gets the walking pool's water fraction and nothing else, which is all its own walk demonstrates.
    """
    import os
    import dataclasses
    src = _label_volume_source(g, surface_dir)
    cite_file = src.get("cite", src["file"])
    was = getattr(g, "_spec_source", None)
    sid = id or (was.id if was is not None
                 else f"label_volume/{os.path.splitext(os.path.basename(src['file']))[0]}")
    names = list(g.pools.values())
    said = {p.name: p for p in (was.pools if was is not None else [])}
    pools = [PoolSpec(i, n, (said[n].D if n in said else None), water_fraction=(1.0 if i == g.pool_index else 0.0),
                      T2=(said[n].T2 if n in said else None), T1=(said[n].T1 if n in said else None))
             for i, n in enumerate(names)]
    surf_kw = dict(file=cite_file, format=src["format"], sha256=src.get("sha256"),
                   voxel_size=np.asarray(g.voxel_size, float).tolist(),
                   origin=np.asarray(g.origin, float).tolist(),
                   labels={str(v): n for v, n in g.pools.items()},
                   crop=(list(int(x) for x in src["crop"]) if src.get("crop") is not None else None))
    rho2, kappa = _rho2(g), _kappa(g)
    table = _kappa_table(g, 1)
    walls = [Wall(f"{names[j]}|{names[i]}", Surface("label_volume", **surf_kw), j, i,
                  _directional_of(table, kappa), Sided(rho2, rho2), permeability_table=table)
             for (i, j) in sorted(g.interfaces())]
    bc = ["periodic" if p else "reflect" for p in g.periodic]
    dom = Domain(np.asarray(g.box_min, float).tolist(), np.asarray(g.box_max, float).tolist(), bc)
    spec = SubstrateSpec(sid, dom, pools, walls, Seeding([g.pool_index]),
                         Validity(float(g.voxel_size.min()), _tiers(walls, pools, kappa)),
                         description=(was.description if was is not None else
                                      f"a segmented {'x'.join(str(int(d)) for d in g.dims)} label volume; "
                                      f"the {g.pool} pool walks between its voxel faces"),
                         provenance=(was.provenance if was is not None
                                     else dict(prov, files=[{"path": cite_file, "sha256": surf_kw["sha256"]}])))
    if was is None:
        return spec
    return dataclasses.replace(spec, frame=was.frame, realisation=was.realisation, request=was.request,
                               nominal_field_T=was.nominal_field_T,
                               validity=dataclasses.replace(spec.validity, tiers=list(was.validity.tiers)))


def _label_volume_source(g, surface_dir):
    """The file a :class:`~dmipy_sim.geometry.label_volume.LabelVolume` is cited by: the one it was read
    from, else the grid written into :func:`surface_cache_dir` under its content hash -- the same rule a
    ``Mesh`` built from arrays follows, since a spec references surfaces as files."""
    src = getattr(g, "source", None)
    if src is not None:
        return src
    import os
    from ..io.label_volume import write_nrrd
    digest = hashlib.sha256(np.ascontiguousarray(g.labels).tobytes()
                            + np.asarray(g.voxel_size, np.float64).tobytes()).hexdigest()[:24]
    d = surface_dir if surface_dir is not None else surface_cache_dir()
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"labels-{digest}.nrrd")
    if not os.path.exists(path):
        write_nrrd(path, g.labels, g.voxel_size, g.origin)
    # cited by its content-hash basename when it lives in the surface cache, never by this machine's
    # absolute path (the same rule _spec_of_mesh follows)
    cite = os.path.basename(path) if d == surface_cache_dir() else path
    g.source = {"file": path, "cite": cite, "format": "nrrd", "sha256": _sha256(path), "crop": None}
    return g.source


def label_volume_arrays(surface):
    """``(labels, voxel_size, origin, pools)`` of a ``label_volume`` surface: the image read back from
    the file it cites (its sha256 checked when the spec states one), cropped as the spec says, and the
    label -> pool-name map in pool-id order."""
    s = surface
    path = resolve_surface_file(s.file)
    if s.sha256 and _sha256(path) != s.sha256:
        raise SpecError(f"{path} does not match the sha256 the spec cites")
    from ..io.label_volume import read_label_volume, crop_labels
    vol = read_label_volume(path, format=s.format, voxel_size=s.voxel_size)
    if s.crop is not None:
        vol = crop_labels(vol, s.crop)
    origin = np.asarray(s.origin, float) if s.origin is not None else vol.origin
    pools = {int(k): v for k, v in s.labels.items()}
    return vol.labels, vol.voxel_size, origin, pools


def sphere_union_arrays(surface):
    """``(centers, radii)`` in metres of a ``sphere_union`` surface: inline instances, or the rows of a
    CATERPillar table selected by ``cell_type`` with the ``column`` radius."""
    s = surface
    if s.file:
        from ..io.caterpillar import read_caterpillar
        t = read_caterpillar(s.file, scale=file_unit_scale(s.scale), cell_types=(s.cell_type,) if s.cell_type else ("axon", "glial_cell"))
        r = t["r_in"] if s.column == "inner_radius" else t["r_out"]
        return t["centers"], r
    return np.asarray(s.instances["centers"], float), np.asarray(s.instances["radii"], float)


def mesh_surface_file(surface):
    """The PLY/STL a ``mesh`` surface cites, found by :func:`resolve_surface_file` and checked against the
    ``sha256`` the spec states -- the same rule a ``label_volume`` or a ``swept_polyline`` surface goes
    through, so a dataset's mesh may be cited by the relative path it is distributed at."""
    path = resolve_surface_file(surface.file)
    if surface.sha256 and _sha256(path) != surface.sha256:
        raise SpecError(f"{path} does not match the sha256 the spec cites")
    return path


def resolve_surface_file(path):
    """The file a surface cites, found: as given (absolute, or relative to the working directory), else under
    :func:`surface_cache_dir` at that same (relative) path -- a dataset's strand or mesh files are cited by
    the relative path they are distributed at, and a consumer works from the dataset's directory or copies
    them into the cache preserving it. A spec written on another machine may still cite an ABSOLUTE path (an
    explicit ``surface_dir=`` outside the cache, or a spec predating this rule): that path is gone here, but
    the cache names a surface it wrote by its content hash alone, so the file is looked up there a second time
    by its BASENAME -- the one case a bare ``os.path.join`` cannot reach, since joining the cache directory
    onto an absolute path discards the cache directory entirely."""
    import os
    if os.path.exists(path):
        return path
    alt = os.path.join(surface_cache_dir(), path)
    if os.path.exists(alt):
        return alt
    base = os.path.basename(path)
    if base != path:
        alt = os.path.join(surface_cache_dir(), base)
        if os.path.exists(alt):
            return alt
    raise SpecError(f"the surface file {path!r} is neither at that path nor under {surface_cache_dir()}")


def polyline_arrays(surface):
    """``(centerlines, radii)`` in metres of a ``swept_polyline`` surface: per-instance arrays, the single polyline,
    or a track ``file`` (``format: tck``, ``scale`` its coordinate unit, the radii inline as ``instances.radii``;
    ``format: strands``, an EPFL strand list with its own radii) whose ``sha256`` must match when given."""
    s = surface
    if s.file:
        path = resolve_surface_file(s.file)
        if s.sha256 and _sha256(path) != s.sha256:
            raise SpecError(f"{path} does not match the sha256 the spec cites")
        fmt = (s.format or "").lower()
        if fmt == "tck":
            from ..io.strands import read_tck
            if not s.instances or "radii" not in s.instances:
                raise SpecError("a swept_polyline from a track file carries its radii as instances.radii")
            cls_ = read_tck(path, coordinate_unit_m=file_unit_scale(s.scale))
            radii = np.asarray(s.instances["radii"], float)
            if len(cls_) != len(radii):
                raise SpecError(f"{path} holds {len(cls_)} tracks but the spec lists {len(radii)} radii")
            return cls_, radii
        if fmt == "strands":
            from ..io.strands import read_strands
            t = read_strands(path, scale=file_unit_scale(s.scale))
            return [np.asarray(c, float) for c in t["centerlines"]], np.asarray(t["radii"], float)
        raise SpecError(f"a swept_polyline file is a 'tck' track file or a 'strands' list, not {s.format!r}")
    if s.instances:
        return [np.asarray(c, float) for c in s.instances["centerlines"]], np.asarray(s.instances["radii"], float)
    return [np.asarray(s.centerline, float)], np.asarray([s.radius], float)


def refuse_spec_spelling(substrate, door):
    """Refuse, by name, the spellings a substrate door does not take: a spec dict (``SubstrateSpec.from_dict(d)`` builds
    the spec) and a ``str`` / path (``load_spec(path)`` reads it). A door takes a :class:`SubstrateSpec` or a Geometry."""
    import os
    if isinstance(substrate, dict):
        raise TypeError(f"{door} takes a SubstrateSpec or a Geometry, not a spec dict; build the spec with "
                        f"SubstrateSpec.from_dict(d)")
    if isinstance(substrate, (str, os.PathLike)):
        raise TypeError(f"{door} takes a SubstrateSpec or a Geometry, not a {type(substrate).__name__} (a spec file's path); "
                        f"read the spec with load_spec(path)")


def refuse_other_starts(spec, geometry):
    """Refuse a spec whose ``seeding.pools`` are not the pools ``geometry`` starts its walkers in, for a geometry that knows
    one way of starting only (:attr:`~dmipy_sim.geometry.base.Geometry.only_start_pools`): the walk would be that of other
    water than the substrate states. A spec of one pool leaves nothing to confuse."""
    only = geometry.only_start_pools
    if only is None or len(spec.pools) == 1 or set(only) == set(spec.seeding.pools):
        return
    names = {p.id: p.name for p in spec.pools}
    called = lambda ids: ", ".join(f"{i} ({names.get(i, 'not in the substrate')})" for i in sorted(ids))
    raise SpecError(f"seeding_pools_unavailable: spec {spec.id!r} starts its water in pool {called(spec.seeding.pools)}, and "
                    f"{type(geometry).__name__} starts it in pool {called(only)}, whatever is asked. Seed that, or state the "
                    f"object as instances in a periodic box, whose water starts in any pool")


def walked_diffusivity(spec, geometry):
    """The one diffusivity (m^2/s) the pools of ``spec`` state for a walk of ``geometry``; ``None`` where they state none, and
    for a geometry that steps each pool at its own (the myelinated cylinders, a mesh with a D per side).

    The pools that count are those a walker can be in: the seeded ones and every pool a permeable wall joins to them, a pool
    that does not move (``D = 0``) left out. Every other geometry steps all its walkers at one length, so two of these pools
    that state different values are refused by name: the walk would give one water the other's diffusivity."""
    if geometry._is_myelinated or geometry._is_packed_myelinated or geometry._D_comp_jax is not None:
        return None
    reached = set(spec.seeding.pools)
    joined = [{w.inside_pool, w.outside_pool} for w in spec.walls if w.permeability.in_to_out or w.permeability.out_to_in]
    while any(j & reached and not j <= reached for j in joined):
        reached.update(*(j for j in joined if j & reached))
    stated = {p.name: float(p.D) for p in spec.pools if p.id in reached and p.D}
    if not stated:
        return None
    low, high = min(stated.values()), max(stated.values())
    if high - low > 1e-6 * high:                          # a file's single-precision value is the value a person wrote
        raise SpecError(f"spec {spec.id!r} states different diffusivities for waters its walkers reach ("
                        + ", ".join(f"{name} {D:.6g}" for name, D in stated.items()) + f" m^2/s), and {type(geometry).__name__} "
                        "walks every water at one: walk each closed pool by itself (seeding.pools), or state one D")
    return high


def as_geometry(substrate):
    """The geometry a driver walks: a ``Geometry`` (returned as is, its spec the one it is reduced to at the door) or a
    :class:`SubstrateSpec` (built). ``None`` passes through. A spec dict, a ``str`` / path and an object that merely
    carries a ``.spec`` are refused by name."""
    from ..geometry.base import Geometry
    if substrate is None:
        return None
    refuse_spec_spelling(substrate, "as_geometry")
    if isinstance(substrate, SubstrateSpec):
        geometry = geometry_from_spec(substrate)
        walked_diffusivity(substrate, geometry)           # two diffusivities a walk at one length cannot serve are refused
        return geometry
    if not isinstance(substrate, Geometry):
        raise TypeError(f"{type(substrate).__name__} is neither a SubstrateSpec nor a Geometry; a driver takes one of those "
                        f"(an object that carries a .spec is not a substrate)")
    # the door: a driver walks what a spec can describe. The geometry's spec is computed once and kept on it.
    if getattr(substrate, "_spec_source", None) is None:
        try:
            spec = substrate.spec
            validate(spec)
        except (AttributeError, SpecError, TypeError, ValueError) as e:
            raise SpecError(f"{type(substrate).__name__} has no spec spelling ({e}); a driver walks only a substrate a "
                            f"SubstrateSpec can describe -- give a spec, or a geometry spec_of knows") from e
        try:
            substrate._spec_source = spec
        except Exception:                              # a slotted or frozen object: recomputed next time
            pass
    return substrate


def geometry_from_spec(spec):
    """The geometry a :class:`SubstrateSpec` describes (inverse of :func:`spec_of`); it keeps the spec it was built
    from as its ``.spec``, nominal values and provenance included. A Geometry is returned as :func:`as_geometry` returns
    it; a spec dict and a path are refused by name."""
    refuse_spec_spelling(spec, "geometry_from_spec")
    if not isinstance(spec, SubstrateSpec):
        return as_geometry(spec)
    from .surface_pool import SURFACE_SEEDING_RULE
    if spec.seeding.rule == SURFACE_SEEDING_RULE:
        raise SpecError("surface_pool_geometry: use walk(spec, ...) for a pool confined to a wall")
    g = _geometry_from_spec(spec)
    g._spec_source = spec
    return g


def _slab_from_planes(walls, dom, ksym, rho2):
    """The :class:`~dmipy_sim.geometry.analytic.PermeableSlab1D` of plane walls: membranes across ``x`` at the walls'
    points, inside ``[box_min, box_max]``. One plane is the two-compartment slab (its normal along ``+-x``); several
    alternate the pools from ``x = box_min``, so the ``k``-th membrane from the left has pool 1 on its left for even
    ``k`` (normal ``+x``) and on its right for odd ``k`` (normal ``-x``); each membrane's permeability is its wall's."""
    from ..geometry.analytic import PermeableSlab1D
    if dom.boundary[0] != "reflect":
        raise SpecError(f"the domain is {dom.boundary[0]!r} along x; PermeableSlab1D reflects at the ends of its box, so it "
                        "builds planes in a box that is 'reflect' along x only")
    x0 = float(dom.box_min[0])
    L = float(dom.box_max[0]) - x0
    tol = 1e-6 * max(L, 1e-30)
    for w in walls:
        s = w.surface
        if s.point is None or s.normal is None or not np.allclose(np.abs(s.normal), [1.0, 0.0, 0.0], atol=1e-9) \
                or abs(float(s.point[1])) > tol or abs(float(s.point[2])) > tol:
            raise SpecError(f"wall {w.name!r}: surface.point={s.point} / normal={s.normal} is not a plane across x "
                            f"(point [x, 0, 0], normal +-[1, 0, 0]), the membrane PermeableSlab1D builds")
        if (w.inside_pool, w.outside_pool) != (1, 0):
            raise SpecError(f"wall {w.name!r} separates pools {w.inside_pool} (inside) and {w.outside_pool}; a "
                            f"PermeableSlab1D membrane has pool 1 inside and pool 0 outside")
    order = sorted(range(len(walls)), key=lambda i: float(walls[i].surface.point[0]))
    walls = [walls[i] for i in order]
    xs = [float(w.surface.point[0]) - x0 for w in walls]
    if len(walls) > 1:
        for k, w in enumerate(walls):
            want = 1.0 if k % 2 == 0 else -1.0
            if float(w.surface.normal[0]) != want:
                raise SpecError(f"wall {w.name!r} is membrane {k} from x = {x0} with normal {w.surface.normal}; "
                                f"PermeableSlab1D's layers alternate pools 1 and 0 from the left, so membrane {k}'s "
                                f"normal is [{want}, 0, 0]")
    if len({rho2(w) for w in walls}) > 1:
        raise SpecError("PermeableSlab1D takes one surface relaxivity for every membrane; the walls give "
                        f"{[rho2(w) for w in walls]}")
    kappas = [ksym(w, "PermeableSlab1D") for w in walls]
    from ..geometry import PermeabilitySchedule
    if len(walls) == 1:
        kappa = kappas[0]
    elif any(isinstance(k, PermeabilitySchedule) for k in kappas):
        if not all(isinstance(k, PermeabilitySchedule) for k in kappas) or \
                len({k.breakpoints for k in kappas}) > 1:
            raise SpecError("PermeableSlab1D's membranes share one schedule's breakpoints: every wall's permeability "
                            "table gives the same breakpoints")
        kappa = PermeabilitySchedule(list(kappas[0].breakpoints),
                                     [[float(k.values[j]) for k in kappas] for j in range(len(kappas[0].values))])
    elif len({float(k) for k in kappas}) == 1:
        kappa = float(kappas[0])                           # one permeability of every membrane
    else:
        kappa = [float(k) for k in kappas]
    return PermeableSlab1D(L, kappa, surface_relaxivity_t2=rho2(walls[0]),
                           membranes=(None if len(walls) == 1 and abs(xs[0] - L / 2.0) <= tol else xs))


def _geometry_from_spec(spec):
    from ..geometry import (FreeDiffusion, Box1D, Sphere, Cylinder, Ellipsoid, PackedCylinders, PackedSpheres,
                            MyelinatedCylinder, PackedMyelinatedCylinders, CurvedCylinder, CurvedMyelinatedCylinder,
                            PackedCurvedCylinders, SphereUnion, LabelVolume)
    from ..geometry.analytic import PermeableSlab1D, PermeableShell
    from ..compartments import Compartments, Pool as CPool
    validate(spec)
    walls = list(spec.walls)
    dom = spec.domain
    rho2_dom = dom.surface_relaxivity or None

    def rho2(w):
        r = w.surface_relaxivity.inside or w.surface_relaxivity.outside
        return r or None

    def table_value(w, family, *, in_time=True):
        """``w``'s permeability table as the value ``family``'s constructor takes: a
        :class:`~dmipy_sim.geometry.PermeabilitySchedule` (one number per interval for a surface without instances,
        else one per instance), or, for a family whose permeability per object is constant in time (``in_time``
        False), the one row of values per instance; refused when the two directions differ, and when ``family``
        walks no permeability over time and the table has breakpoints."""
        from ..geometry import PermeabilitySchedule
        t = w.permeability_table
        if t.in_to_out != t.out_to_in:
            raise SpecError(f"wall {w.name!r} has an asymmetric permeability table but {family} takes one kappa for "
                            f"both directions")
        if not in_time:
            if t.breakpoints:
                raise SpecError(f"wall {w.name!r} has a permeability that varies in time (breakpoints {t.breakpoints}) "
                                f"but {family} walks a permeability per object constant in time")
            return list(t.in_to_out[0])
        rows = [r[0] if len(r) == 1 else list(r) for r in t.in_to_out]
        return PermeabilitySchedule(list(t.breakpoints), rows)

    def kappa(w, family):
        """``w``'s crossing permeability as the ONE kappa ``family``'s constructor takes (``None`` when
        impermeable), or its permeability table as a schedule; refuses when ``out_to_in`` differs from
        ``in_to_out``, since only a Mesh wall walks both crossing directions."""
        k_out, k_in = w.permeability.in_to_out, w.permeability.out_to_in
        if k_out != k_in:
            raise SpecError(f"wall {w.name!r} has asymmetric permeability (in_to_out={k_out}, out_to_in={k_in}) "
                            f"but {family} takes one kappa for both directions; geometry_from_spec would have "
                            f"walked both directions at kappa={k_out}")
        if w.permeability_table is not None:
            return table_value(w, family)
        return k_out if k_out > 0 else None

    def ksym(w, family, *, in_time=True):
        """``w.permeability.in_to_out`` as a plain float (0.0 = impermeable), for a constructor that takes a
        required float rather than ``None``, or its permeability table (:func:`table_value`); the same asymmetry
        refusal as :func:`kappa`."""
        k_out, k_in = w.permeability.in_to_out, w.permeability.out_to_in
        if k_out != k_in:
            raise SpecError(f"wall {w.name!r} has asymmetric permeability (in_to_out={k_out}, out_to_in={k_in}) "
                            f"but {family} takes one kappa for both directions; geometry_from_spec would have "
                            f"walked both directions at kappa={k_out}")
        if w.permeability_table is not None:
            return table_value(w, family, in_time=in_time)
        return k_out

    def refuse_pose(s, family, *, length=False, rotation=False):
        """Refuse the ``Surface`` fields naming a placement or extent that ``family``'s constructor does not
        read: a non-origin ``center`` (no isolated analytic object takes an offset -- it is always centred on
        the origin), a finite ``length`` (only PermeableSlab1D, or a packed cell's domain, gives a cylinder
        kind an extent) and a ``rotation`` (only the ellipsoid's own ``semiaxes`` carry a frame)."""
        if s.center is not None and any(abs(float(x)) > 0 for x in s.center):
            raise SpecError(f"surface.center={s.center} is set but {family} has no offset; geometry_from_spec "
                            f"would have walked it centred at the origin, not {s.center}")
        if length and s.length is not None:
            raise SpecError(f"surface.length={s.length} is set but {family} walks an infinite cylinder along "
                            f"its axis; geometry_from_spec has no finite-cylinder constructor")
        if rotation and s.rotation is not None:
            raise SpecError(f"surface.rotation={s.rotation} is set but {family} does not rotate its surface; "
                            f"only its axis is read")

    def packed_cell(axolemma, sheath, membrane):
        """The :class:`PackedMyelinatedCylinders` cell of a myelinated pair of walls (``axolemma``: lumen | sheath,
        ``sheath``: sheath | extra; ``None`` when the cell has no myelinated cylinder) and a plain wall (``membrane``:
        lumen | extra; ``None`` when it has no plain cylinder), each over its own cylinder instances: the myelinated
        cylinders first, the plain ones (g-ratio 1) after them. The pools' roles are read off the walls; the third
        pool of a cell without a myelinated cylinder is its (empty) sheath pool."""
        if sheath is not None:
            intra_id, myelin_id, extra_id = axolemma.inside_pool, axolemma.outside_pool, sheath.outside_pool
        else:
            intra_id, extra_id = membrane.inside_pool, membrane.outside_pool
            (myelin_id,) = [p.id for p in spec.pools if p.id not in (intra_id, extra_id)]
        if membrane is not None and membrane.outside_pool != extra_id:
            raise SpecError(f"wall {membrane.name!r} separates pools {membrane.inside_pool} | {membrane.outside_pool}; a plain "
                            f"cylinder's wall separates the lumens ({intra_id}) from the extra pool ({extra_id})")
        by_id = {p.id: p for p in spec.pools}
        lumen_roles = [(w, name) for w, name in ((axolemma, "intra_sealed"), (membrane, "intra_exchanging"))
                       if w is not None]
        lumen_ids = {w.inside_pool for w, _ in lumen_roles}
        split_names = {p.name for p in spec.pools}.intersection(("intra_sealed", "intra_exchanging"))
        split_lumens = len(lumen_ids) > 1 or bool(split_names)
        role_of = {intra_id: "intra", myelin_id: "myelin", extra_id: "extra"}
        if split_lumens:
            for w, expected in lumen_roles:
                actual = by_id[w.inside_pool].name
                if actual != expected:
                    raise SpecError(f"wall {w.name!r}: inside pool {actual!r} must be {expected!r} in a split lumen cell")
                role_of[w.inside_pool] = expected
            if (extra_id != 0 or len({extra_id, myelin_id} | lumen_ids) != len(lumen_ids) + 2
                    or split_names != {name for _, name in lumen_roles} or len(role_of) != len(spec.pools)):
                raise SpecError(f"split lumen pools {sorted(split_names)!r} must each serve their corresponding wall")
            for attr in ("D", "water_fraction"):
                if len({getattr(by_id[i], attr) for i in lumen_ids}) > 1:
                    raise SpecError(f"pools 'intra_sealed' and 'intra_exchanging' must have equal {attr}")
        comps = Compartments(**{role: CPool(D=by_id[i].D, water_fraction=by_id[i].water_fraction)
                                for role, i in (("extra", extra_id), ("intra", intra_id), ("myelin", myelin_id))})
        # the pools the spec seeds, read literally, by role (the class keeps the pools that hold water as None)
        seed_pools = tuple(role_of[i] for i in spec.seeding.pools)
        surfaces = [w.surface for w in (axolemma, sheath, membrane) if w is not None]
        sides = packed_periods(dom, "cylinder")
        if sides[0] != sides[1]:
            raise SpecError("PackedMyelinatedCylinders requires a square periodic cross-section")
        L = float(sides[0])
        ri, g, cs, k_in, k_out, r_in, r_out = [], [], [], [], [], [], []
        def per_instance(v, n):
            return list(v) if isinstance(v, list) else [float(v)] * n
        if sheath is not None:
            a = np.asarray(axolemma.surface.instances["radii"], float); o = np.asarray(sheath.surface.instances["radii"], float)
            n = len(a)
            ri += a.tolist(); g += (a / o).tolist(); cs += np.asarray(axolemma.surface.instances["centers"], float)[:, :2].tolist()
            k_in += per_instance(ksym(axolemma, "PackedMyelinatedCylinders axolemma", in_time=False), n)
            k_out += per_instance(ksym(sheath, "PackedMyelinatedCylinders sheath", in_time=False), n)
            r_in += [axolemma.surface_relaxivity.inside] * n; r_out += [sheath.surface_relaxivity.inside] * n
        if membrane is not None:
            m = np.asarray(membrane.surface.instances["radii"], float)
            n = len(m)
            ri += m.tolist(); g += [1.0] * n; cs += np.asarray(membrane.surface.instances["centers"], float)[:, :2].tolist()
            k_in += [0.0] * n
            k_out += per_instance(ksym(membrane, "PackedMyelinatedCylinders membrane", in_time=False), n)
            r_in += [0.0] * n; r_out += [membrane.surface_relaxivity.inside] * n
        uniform = lambda v: v[0] if all(x == v[0] for x in v) else v          # one number when every cylinder has it
        return PackedMyelinatedCylinders(np.asarray(ri), np.asarray(g), np.asarray(cs), L,
                                         N_max=int(2 ** np.ceil(np.log2(max(len(ri), 2)))),
                                         orientation=tuple(surfaces[0].axis or (0, 0, 1)),
                                         kappa_inner=uniform(k_in), kappa_outer=uniform(k_out),
                                         rho_inner=uniform(r_in), rho_outer=uniform(r_out),
                                         compartments=comps, seed_pools=seed_pools, split_lumens=split_lumens)

    for w in walls:
        if w.mt_reactivity.inside > 0 or w.mt_reactivity.outside > 0:
            raise SpecError(f"wall {w.name!r} has mt_reactivity (inside={w.mt_reactivity.inside}, "
                            f"outside={w.mt_reactivity.outside}) but geometry_from_spec does not walk MT: the "
                            f"spec carries no dwell time and walk never passes MT to a driver")

    if not walls:
        if dom.boundary == ["open"] * 3:
            return FreeDiffusion()
        if dom.boundary == ["reflect", "open", "open"]:
            return Box1D(dom.box_max[0] - dom.box_min[0], surface_relaxivity_t2=rho2_dom)
        raise SpecError("a wall-less spec is free diffusion (open) or a 1-D slab (reflect in x)")
    kinds = [w.surface.kind for w in walls]
    if any(k == "label_volume" for k in kinds):
        if len({w.surface.file for w in walls}) != 1:
            raise SpecError("a label_volume spec's walls are all faces of ONE segmented image; these cite "
                            f"{sorted({w.surface.file for w in walls})}")
        if len(spec.seeding.pools) != 1:
            raise SpecError(f"a label_volume is walked one pool at a time; the spec seeds {spec.seeding.pools}")
        w = walls[0]
        # LabelVolume takes ONE surface relaxivity for every voxel face; a spec that gives two sides or two walls
        # different values would be walked at one of them
        rho_of = {x.name: (x.surface_relaxivity.inside, x.surface_relaxivity.outside) for x in walls}
        if len({v for pair in rho_of.values() for v in pair}) > 1:
            raise SpecError(f"a label_volume walks ONE surface relaxivity at every voxel face, but the walls give "
                            f"(inside, outside) {rho_of}; the pool-id convention is that 'inside' is the wall's "
                            f"inside_pool (the higher pool id of the pair). Give every wall and side the same value")
        if len({(repr(x.permeability), repr(x.permeability_table)) for x in walls}) > 1:
            raise SpecError("a label_volume walks ONE permeability at every voxel face, but its walls give different "
                            "permeabilities or permeability tables")
        labels, vox, origin, pool_map = label_volume_arrays(w.surface)
        by_id = {p.id: p.name for p in spec.pools}
        order = {p.name: p.id for p in spec.pools}
        pools = dict(sorted(pool_map.items(), key=lambda kv: order[kv[1]]))
        g = LabelVolume(labels, vox, origin=origin,
                        periodic=[b == "periodic" for b in dom.boundary], pools=pools,
                        pool=by_id[spec.seeding.pools[0]], surface_relaxivity_t2=rho2(w),
                        permeability=kappa(w, "LabelVolume"))
        # the image the spec cites, as the spec cites it: a geometry built from a spec must be written
        # back citing the SAME file, and not a private copy of its voxels in the surface cache
        g.source = {"file": w.surface.file, "format": w.surface.format, "sha256": w.surface.sha256,
                    "crop": (list(int(x) for x in w.surface.crop) if w.surface.crop is not None else None)}
        return g
    if any(k == "sphere_union" for k in kinds) or (len(walls) > 1 and any(w.surface.instances for w in walls)
                                                    and any(k == "swept_polyline" for k in kinds)):
        if len(walls) != 1 or len(spec.seeding.pools) != 1:
            raise SpecError("a multi-surface (or multi-pool) sphere-union / strand spec is walked pool by pool by "
                            "dmipy_sim.walk; it has no single Geometry")
        w = walls[0]; s = w.surface
        seeded = spec.seeding.pools[0]
        pool = "intra" if seeded == w.inside_pool else "extra"
        box = (dom.box_min, dom.box_max) if "reflect" in dom.boundary else None
        if s.kind == "sphere_union":
            if w.permeability.in_to_out > 0 or w.permeability.out_to_in > 0:
                raise SpecError(f"wall {w.name!r} has permeability but SphereUnion is a single reflecting "
                                f"surface; geometry_from_spec has no permeable sphere-union constructor")
            centers, radii = sphere_union_arrays(s)
            return SphereUnion(centers, radii, pool=pool, feature_radius=spec.validity.smallest_feature,
                               surface_relaxivity_t2=rho2(w), box=box)
    if any(k == "mesh" for k in kinds):
        if len(walls) != 1:
            raise SpecError("a multi-surface mesh spec is walked pool by pool by dmipy_sim.walk; it has no "
                            "single Geometry")
        from ..geometry.mesh import Mesh
        from ..compartments import Compartments, Pool as CPool
        w = walls[0]; s = w.surface
        pools = {p.name: p for p in spec.pools}
        comps = {}
        for n in ("extra", "intra"):
            kw = {k: getattr(pools[n], k) for k in ("D", "T2", "T1") if getattr(pools[n], k) is not None}
            if w.surface_relaxivity.inside > 0 and n == "intra": kw["surface_relaxivity_t2"] = w.surface_relaxivity.inside
            if w.surface_relaxivity.outside > 0 and n == "extra": kw["surface_relaxivity_t2"] = w.surface_relaxivity.outside
            if kw: comps[n] = CPool(**kw)
        if w.permeability_table is not None:
            raise SpecError(f"wall {w.name!r} has a permeability table, but a Mesh's walk carries no label of the "
                            f"surface a facet belongs to and walks one permeability per crossing direction")
        perm = None
        if w.permeability.in_to_out > 0 or w.permeability.out_to_in > 0:
            perm = ({"intra_to_extra": w.permeability.in_to_out, "extra_to_intra": w.permeability.out_to_in}
                    if w.permeability.in_to_out != w.permeability.out_to_in else w.permeability.in_to_out)
        m = Mesh.from_ply(mesh_surface_file(s), scale=file_unit_scale(s.scale), periodic=[b == "periodic" for b in dom.boundary],
                          voxel_min=dom.box_min, voxel_max=dom.box_max, feature_radius=spec.validity.smallest_feature,
                          permeability=perm, compartments=(Compartments(**comps) if comps else None),
                          pool={1: "intra", 0: "extra"}[spec.seeding.pools[0]],
                          box_reflect=("reflect" in dom.boundary), seeding=spec.seeding)
        # the file the spec cites, as the spec cites it (a relative, portable citation, same as label_volume's
        # rule above) kept beside the resolved path this process actually read the bytes from
        m.source = dict(m.source, cite=s.file)
        return m
    if walls and all(w.surface.kind == "plane" for w in walls):
        return _slab_from_planes(walls, dom, ksym, rho2)
    if len(walls) == 1:
        w = walls[0]; s = w.surface
        if s.instances:
            if s.kind == "swept_polyline":
                if w.permeability.in_to_out > 0 or w.permeability.out_to_in > 0:
                    raise SpecError(f"wall {w.name!r} has permeability but PackedCurvedCylinders has no "
                                    f"permeable wall; geometry_from_spec reflects off every tube's outer wall")
                cls_, radii = polyline_arrays(s)
                return PackedCurvedCylinders(cls_, radii, interior=(spec.seeding.pools[0] == w.inside_pool),
                                         box=((dom.box_min, dom.box_max) if "reflect" in dom.boundary else None),
                                         surface_relaxivity_t2=rho2(w))
            if s.kind == "cylinder" and len(spec.pools) == 3:
                return packed_cell(None, None, w)                  # plain cylinders with a (empty) sheath pool
            centers = np.asarray(s.instances["centers"], float)
            pool = {(0, 1): None, (0,): "extra", (1,): "intra"}.get(tuple(sorted(spec.seeding.pools)))
            if pool is None and tuple(sorted(spec.seeding.pools)) != (0, 1):
                raise SpecError(f"a packed cell seeds pools [0, 1], [0] or [1]; the spec seeds {spec.seeding.pools}")
            if s.kind == "cylinder":
                return PackedCylinders(s.instances["radii"], centers[:, :2], packed_periods(dom, "cylinder"),
                                       orientation=tuple(s.axis or (0, 0, 1)),
                                       surface_relaxivity_t2=rho2(w), permeability=kappa(w, "PackedCylinders"), pool=pool)
            if s.kind == "sphere":
                return PackedSpheres(s.instances["radii"], centers, packed_periods(dom, "sphere"),
                                     surface_relaxivity_t2=rho2(w),
                                     permeability=kappa(w, "PackedSpheres"), pool=pool)
        if s.kind == "sphere":
            refuse_pose(s, "Sphere")
            return Sphere(s.radius, surface_relaxivity_t2=rho2(w), permeability=kappa(w, "Sphere"))
        if s.kind == "cylinder":
            refuse_pose(s, "Cylinder", length=True)
            return Cylinder(s.radius, tuple(s.axis or (0, 0, 1)), surface_relaxivity_t2=rho2(w),
                            permeability=kappa(w, "Cylinder"))
        if s.kind == "ellipsoid":
            refuse_pose(s, "Ellipsoid", rotation=True)
            return Ellipsoid(s.semiaxes, surface_relaxivity_t2=rho2(w), permeability=kappa(w, "Ellipsoid"))
        if s.kind == "swept_polyline":
            if w.permeability.in_to_out > 0 or w.permeability.out_to_in > 0:
                raise SpecError(f"wall {w.name!r} has permeability but CurvedCylinder has no permeable wall; "
                                f"geometry_from_spec reflects at the tube wall only")
            return CurvedCylinder(np.asarray(s.centerline), s.radius, surface_relaxivity_t2=rho2(w))
    if len(walls) == 2:
        a, b = walls
        chain = None
        for x, y in ((a, b), (b, a)):
            if x.outside_pool is not None and x.outside_pool == y.inside_pool:
                chain = (x, y); break
        if chain is not None:
            inner, outer = chain
            n_pools = len(spec.pools)
            if n_pools == 2 and outer.outside_pool is None:
                # a PermeableShell: inner.inside_pool is confined at r < r_inner; inner.outside_pool
                # (== outer.inside_pool) is the shell between the two radii; outer.outside_pool is void.
                kind = inner.surface.kind
                refuse_pose(inner.surface, f"PermeableShell ({kind})", length=True)
                refuse_pose(outer.surface, f"PermeableShell ({kind})", length=True)
                return PermeableShell(inner.surface.radius, outer.surface.radius, ksym(inner, "PermeableShell"),
                                      kind=kind, orientation=tuple(inner.surface.axis or (0, 0, 1)),
                                      surface_relaxivity_t2=rho2(inner))
            if n_pools == 3 and outer.outside_pool is not None:
                # a myelinated cylinder: the structural roles are read off the wall chain, not the pool
                # NAMES -- inner.inside_pool is intra, the shared pool is myelin, outer.outside_pool is extra.
                intra_id, myelin_id, extra_id = inner.inside_pool, inner.outside_pool, outer.outside_pool
                by_id = {p.id: p for p in spec.pools}
                intra_p, myelin_p, extra_p = by_id[intra_id], by_id[myelin_id], by_id[extra_id]
                # the pack reads pool NAMES and water_fraction off `.compartments` -- built always, straight
                # from the spec's three pools (D and water fraction); T2/T1 are replay knobs (SUBSTRATE.md 4.6, #540) and never go in.
                # a pool's D is the spec's: an unstated one is refused by the geometry by name, never read as frozen
                comps = Compartments(extra=CPool(D=extra_p.D, water_fraction=extra_p.water_fraction),
                                     intra=CPool(D=intra_p.D, water_fraction=intra_p.water_fraction),
                                     myelin=CPool(D=myelin_p.D, water_fraction=myelin_p.water_fraction))
                if inner.surface.kind == "swept_polyline":
                    if (inner.permeability.in_to_out > 0 or inner.permeability.out_to_in > 0
                            or outer.permeability.in_to_out > 0 or outer.permeability.out_to_in > 0):
                        raise SpecError(f"walls {inner.name!r}/{outer.name!r} carry permeability but "
                                        f"CurvedMyelinatedCylinder has no permeable shell wall; "
                                        f"geometry_from_spec reflects at both r_in and r_out")
                    seeded_role = {intra_id: "intra", myelin_id: "myelin", extra_id: "extra"}[spec.seeding.pools[0]]
                    return CurvedMyelinatedCylinder(np.asarray(inner.surface.centerline), inner.surface.radius,
                                                    outer.surface.radius, pool=seeded_role,
                                                    surface_relaxivity_t2=rho2(inner))
                if inner.surface.instances:
                    return packed_cell(inner, outer, None)
                refuse_pose(inner.surface, "MyelinatedCylinder", length=True)
                refuse_pose(outer.surface, "MyelinatedCylinder", length=True)
                for x in (inner, outer):
                    if x.permeability_table is not None:
                        raise SpecError(f"wall {x.name!r} has a permeability table but MyelinatedCylinder walks one "
                                        f"permeability per wall, constant in time")
                return MyelinatedCylinder(inner.surface.radius, outer.surface.radius,
                                          tuple(inner.surface.axis or (0, 0, 1)),
                                          kappa_inner=kappa(inner, "MyelinatedCylinder axolemma"),
                                          kappa_outer=kappa(outer, "MyelinatedCylinder sheath"),
                                          compartments=comps)
    if len(walls) == 3 and len(spec.pools) in (3, 4) and kinds == ["cylinder"] * 3 and all(w.surface.instances for w in walls):
        for x in walls:
            for y in walls:
                rest = [w for w in walls if w is not x and w is not y]
                if (x is not y and x.outside_pool is not None and x.outside_pool == y.inside_pool
                        and y.outside_pool is not None and len(rest) == 1
                        and (len(spec.pools) == 3 or x.inside_pool != rest[0].inside_pool)):
                    return packed_cell(x, y, rest[0])
    raise SpecError(f"no geometry matches walls {kinds}")
