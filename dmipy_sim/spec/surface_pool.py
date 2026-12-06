"""A pool that lives on a wall's surface: the declaration and its refusals.

A pool of a substrate spec MAY live on one instance of a wall's surface instead of in a volume::

    "pools": [..., {"id": 2, "name": "lamella", "on_surface": {"wall": "<wall name>", "instance": 0}, "D": 2e-9}]
    "seeding": {"pools": [2], "rule": "uniform_by_area", ...}

Its walkers are confined to that surface instance: they never cross into a volume pool and no volume walker enters
them (the pool is sealed). It contributes NO volume to water fractions; its water per area is the reader's business
(a phantom states it), not the walk's, so the pool carries no ``water_fraction``. In this revision the only surface a
pool may live on is a straight ``cylinder``; any other kind is refused by name (``surface_pool_kind``).

This module reads that declaration from a spec DICT and resolves the surface instance (radius, centre, axis, the
axial extent of the domain) for :func:`dmipy_sim.engine.surface_pool.walk_surface_pool`. The substrate spec's
dataclasses and validator (``dmipy_replay.spec.substrate``, which refuses unknown pool keys and seeding rules) do not
carry ``on_surface`` or ``uniform_by_area`` yet; until they do, a spec holding a surface pool is read here and nowhere
else, and :func:`surface_pool_of` refuses a ``SubstrateSpec`` object by name (it cannot hold one).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

#: The surface kinds a pool may live on in this revision.
SURFACE_POOL_KINDS = ("cylinder",)
#: The seeding rule of a surface pool: uniform by area on its surface instance.
SURFACE_SEEDING_RULE = "uniform_by_area"
#: The keys of an ``on_surface`` declaration.
ON_SURFACE_KEYS = ("wall", "instance")


class SurfacePoolError(ValueError):
    """A surface-pool declaration that does not describe a walkable surface pool; ``code`` names the rule
    (``surface_pool_kind``, ``surface_pool_wall``, ``surface_pool_instance``, ``surface_pool_seeding``,
    ``surface_pool_axis``, ``surface_pool_domain``, ``surface_pool_volume``, ``surface_pool_declaration``)."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


class SurfacePool(NamedTuple):
    """One resolved surface pool: a straight cylinder surface of ``radius`` (m) about the line through ``center``
    along the unit ``axis``, with the in-plane frame ``e1``, ``e2`` (``e1 x e2 = axis``) that defines the angle
    ``phi`` (``phi = 0`` along ``e1``), the axial extent ``[z_min, z_max]`` of the domain (m, along ``axis`` from
    ``center``) the walkers start in, the pool's diffusivity ``D`` (m^2/s), and where it came from (``pool`` name and
    id, ``wall`` name, ``instance`` index)."""
    pool: str
    pool_id: int
    wall: str
    instance: int
    radius: float
    center: tuple
    axis: tuple
    e1: tuple
    e2: tuple
    z_min: float
    z_max: float
    D: float

    def to_dict(self):
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self._asdict().items()}


def _fail(code, msg):
    raise SurfacePoolError(code, msg)


def surface_pools(spec):
    """The names of the pools of ``spec`` (a dict) that declare ``on_surface``."""
    return [p.get("name") for p in (spec.get("pools") or []) if p.get("on_surface") is not None]


def _instance_geometry(surface, instance, where):
    """``(radius, center (3,))`` of instance ``instance`` of a cylinder ``surface`` (dict): the per-instance arrays
    ``instances.radii`` / ``instances.centers`` when the surface has them, else its own ``radius`` / ``center``
    (instance 0 only)."""
    inst = surface.get("instances") or {}
    if inst:
        radii, centers = inst.get("radii"), inst.get("centers")
        n = len(next(iter(inst.values())))
        if not (isinstance(instance, int) and 0 <= instance < n):
            _fail("surface_pool_instance", f"{where} names instance {instance!r}; the wall's surface has {n} "
                                           f"instance(s), 0..{n - 1}")
        if radii is None:
            _fail("surface_pool_instance", f"{where}: the wall's surface has instances but no instances.radii")
        r = float(radii[instance])
        c = centers[instance] if centers is not None else (surface.get("center") or [0.0, 0.0, 0.0])
    else:
        if instance != 0:
            _fail("surface_pool_instance", f"{where} names instance {instance!r}; the wall's surface has one "
                                           "(no instances), instance 0")
        if surface.get("radius") is None:
            _fail("surface_pool_instance", f"{where}: the cylinder states no radius")
        r = float(surface["radius"])
        c = surface.get("center") or [0.0, 0.0, 0.0]
    c = [float(x) for x in c]
    if len(c) == 2:                          # a cell's in-plane centre: the axis coordinate is 0
        c = c + [0.0]
    if len(c) != 3 or not all(math.isfinite(x) for x in c):
        _fail("surface_pool_instance", f"{where}: the instance's centre {c!r} is not a 3-vector")
    if not (math.isfinite(r) and r > 0):
        _fail("surface_pool_instance", f"{where}: the instance's radius {r!r} is not a positive length")
    return r, np.asarray(c, np.float64)


def surface_pool_of(spec, pool=None):
    """The :class:`SurfacePool` of the pool ``pool`` (a name or id; the one surface pool when None) of ``spec``, a
    substrate spec DICT carrying an ``on_surface`` pool.

    Refused by name (:class:`SurfacePoolError`, its ``code``):

    * ``surface_pool_declaration``: ``spec`` is not a dict, the pool does not exist or declares no ``on_surface``,
      the declaration's keys are not exactly ``wall`` and ``instance``, the pool states no positive ``D``;
    * ``surface_pool_wall``: the declaration names a wall the spec does not have;
    * ``surface_pool_kind``: the wall's surface is not a ``cylinder`` (the only kind of this revision);
    * ``surface_pool_instance``: the instance is not one of the surface's;
    * ``surface_pool_volume``: the pool states a ``water_fraction`` (a surface pool holds no volume; its water per
      area is the reader's), or a wall names the pool as its inside or outside (it is sealed, no wall bounds it);
    * ``surface_pool_seeding``: the pool is not seeded, or is seeded with another pool, or under a rule other than
      ``uniform_by_area``;
    * ``surface_pool_axis``: the cylinder's axis is not along one of the domain's box axes (the axial extent the
      walkers start in is then not an interval of the box);
    * ``surface_pool_domain``: the domain's boundary along the axis is ``reflect`` (a wall the surface walk does not
      interact with), or the surface instance does not fit inside the domain's cross-section.
    """
    from dmipy_replay.spec.substrate import SubstrateSpec
    if isinstance(spec, SubstrateSpec):
        _fail("surface_pool_declaration", "a SubstrateSpec cannot carry a surface pool in this revision (its pools "
                                          "take no 'on_surface'); pass the spec as a dict")
    if not isinstance(spec, dict):
        _fail("surface_pool_declaration", f"the spec is a dict; got {type(spec).__name__}")
    pools = spec.get("pools") or []
    named = surface_pools(spec)
    if pool is None:
        if len(named) != 1:
            _fail("surface_pool_declaration", f"name the surface pool: the spec declares {named}")
        pool = named[0]
    sel = [p for p in pools if p.get("name") == pool or (isinstance(pool, int) and p.get("id") == pool)]
    if not sel:
        _fail("surface_pool_declaration", f"no pool {pool!r}; pools are {[p.get('name') for p in pools]}")
    p = sel[0]
    name, pid = p.get("name"), p.get("id")
    where = f"pool {name!r}.on_surface"
    decl = p.get("on_surface")
    if decl is None:
        _fail("surface_pool_declaration", f"pool {name!r} declares no on_surface: it is a volume pool")
    if not isinstance(decl, dict) or sorted(decl) != sorted(ON_SURFACE_KEYS):
        _fail("surface_pool_declaration", f"{where} must hold exactly {list(ON_SURFACE_KEYS)}; got {decl!r}")
    D = p.get("D")
    if not (isinstance(D, (int, float)) and math.isfinite(D) and D > 0):
        _fail("surface_pool_declaration", f"pool {name!r}.D must be a positive diffusivity (m^2/s); got {D!r}")
    if p.get("water_fraction") is not None:
        _fail("surface_pool_volume", f"pool {name!r} states water_fraction {p['water_fraction']!r}: a surface pool "
                                     "contributes no volume to water fractions (its water per area is the reader's)")
    walls = {w.get("name"): w for w in spec.get("walls") or []}
    for w in walls.values():
        if pid in (w.get("inside_pool"), w.get("outside_pool")):
            _fail("surface_pool_volume", f"wall {w.get('name')!r} names the surface pool {name!r} as a side: a "
                                         "surface pool is sealed and no wall bounds it")
    wname = decl["wall"]
    if wname not in walls:
        _fail("surface_pool_wall", f"{where} names wall {wname!r}; the spec's walls are {sorted(walls)}")
    surface = walls[wname].get("surface") or {}
    kind = surface.get("kind")
    if kind not in SURFACE_POOL_KINDS:
        _fail("surface_pool_kind", f"{where}: wall {wname!r} is a {kind!r} surface; a pool may live on "
                                   f"{list(SURFACE_POOL_KINDS)} only in this revision")
    r, c = _instance_geometry(surface, decl["instance"], where)
    seed = spec.get("seeding") or {}
    sp = list(seed.get("pools") or [])
    if pid not in sp:
        _fail("surface_pool_seeding", f"pool {name!r} is not seeded (seeding.pools {sp})")
    if sp != [pid]:
        _fail("surface_pool_seeding", f"pool {name!r} is seeded together with {sp}: a surface pool is walked on its "
                                      "own (seeding.pools [its id])")
    if seed.get("rule") != SURFACE_SEEDING_RULE:
        _fail("surface_pool_seeding", f"pool {name!r} is seeded by {seed.get('rule')!r}; a surface pool is seeded "
                                      f"{SURFACE_SEEDING_RULE!r}")
    a = np.asarray(surface.get("axis") or [0.0, 0.0, 1.0], np.float64)
    a = a / np.linalg.norm(a)
    j = int(np.argmax(np.abs(a)))
    if abs(abs(a[j]) - 1.0) > 1e-12:
        _fail("surface_pool_axis", f"{where}: the cylinder's axis {a.tolist()} is not along a box axis")
    a = np.zeros(3); a[j] = 1.0                     # +x, +y or +z exactly
    dom = spec.get("domain") or {}
    lo, hi, bc = dom.get("box_min"), dom.get("box_max"), dom.get("boundary")
    if lo is None or hi is None or bc is None:
        _fail("surface_pool_domain", "the spec's domain states no box_min / box_max / boundary")
    if bc[j] == "reflect":
        _fail("surface_pool_domain", f"the domain reflects along the cylinder's axis (boundary[{j}] 'reflect'), a "
                                     "wall the surface walk does not interact with: 'periodic' or 'open'")
    others = [i for i in range(3) if i != j]
    for i in others:
        if not (float(lo[i]) <= c[i] - r and c[i] + r <= float(hi[i])):
            _fail("surface_pool_domain", f"{where}: the instance (centre {c.tolist()}, radius {r!r}) leaves the "
                                         f"domain's box along axis {i}")
    e1 = np.zeros(3); e1[others[0]] = 1.0
    e2 = np.cross(a, e1)
    c_axis = c.copy(); c_axis[j] = 0.0               # the centre's foot on the axis' origin: z is the box coordinate
    return SurfacePool(pool=str(name), pool_id=int(pid), wall=str(wname), instance=int(decl["instance"]),
                       radius=float(r), center=tuple(float(x) for x in c_axis), axis=tuple(float(x) for x in a),
                       e1=tuple(float(x) for x in e1), e2=tuple(float(x) for x in e2),
                       z_min=float(lo[j]), z_max=float(hi[j]), D=float(D))
