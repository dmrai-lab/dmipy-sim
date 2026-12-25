"""Write ``docs/abilities.md``: one row per shape a substrate spec can state, one column per ability, each cell
ASKED OF THE CODE -- a smallest spec of the shape with the ability goes through a public planning entry
(``dmipy_sim.spec.walk.walk_cost``, ``plan_position_integrals``, ``walk``, ``engine.core.walk_cost``) and the cell is
``yes`` (accepted), ``no: <first words of the refusal>`` or ``unknown`` (neither: the entry failed without a named
refusal, or accepted and silently dropped the ability).  Shapes come from ``SURFACE_KINDS`` and ``SURFACE_POOL_KINDS``,
the backend list from ``backends.JAX_CAPABILITIES``.  Command: ``python tools/ability_table.py [--check] [path]``.
"""
import copy, inspect, os, re, sys, tempfile, warnings
import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["DMIPY_SIM_SURFACE_DIR"] = tempfile.mkdtemp(prefix="abilities-")     # meshes write their surface here
warnings.simplefilter("ignore")
import dmipy_sim as d
from dmipy_replay import envelope_of
from dmipy_replay.spec.substrate import SURFACE_KINDS, SpecError, SubstrateSpec
from dmipy_sim.engine import backends, core
from dmipy_sim.geometry import mesh_shapes
from dmipy_sim.engine.surface_pool import walk_surface_pool
from dmipy_sim.spec import build, surface_pool, walk as spec_walk

ABILITIES = ["closed walls", "permeable walls", "surface relaxation", "field of a magnetic sheath", "magnetisation transfer",
             "periodic domain", "adaptive steps", "exact path integrals", "compiled backend"]
T, N, D, R, L = 2e-3, 2, 2e-9, 2e-6, 2e-5
ENV = envelope_of("prisma", B0_list=(3.0,), chi_max=1e-6, rho2_max=1e-5)
CL = np.array([[0, 0, -1e-5], [0, 0, 1e-5]])
LABELS = np.zeros((6, 6, 6), np.uint8)
LABELS[2:4, 2:4, 2:4] = 1
V, F = mesh_shapes.icosphere(R, subdivisions=1)
#: the smallest geometry of each surface kind (its spec is what the code writes for it); packed kinds, both pools
SMALLEST = {
    "sphere": lambda: d.Sphere(R), "cylinder": lambda: d.Cylinder(R, (0, 0, 1)),
    "ellipsoid": lambda: d.Ellipsoid([R, 1.5 * R, 2 * R]), "plane": lambda: d.PermeableSlab1D(L / 2, 0.0),
    "swept_polyline": lambda: strands_spec(),
    "sphere_union": lambda: d.SphereUnion([[0, 0, 0], [R / 2, 0, 0]], [R, R]), "mesh": lambda: d.Mesh(V, F),
    "label_volume": lambda: d.LabelVolume(LABELS, 1e-6, pools={0: "extra", 1: "intra"}, pool="intra"),
}
PACKED = {"cylinder": lambda pool: d.PackedCylinders([R], [[0, 0]], L, pool=pool),
          "sphere": lambda pool: d.PackedSpheres([R], [[0, 0, 0]], L, pool=pool)}
G = 0.7                                                                 # inner over outer size of a sheathed shape
#: the same shape at a scale: a sheath is the layer between the shape and its copy at ``G``
SCALED = {
    "sphere": lambda s: d.Sphere(R * s), "ellipsoid": lambda s: d.Ellipsoid([R * s, 1.5 * R * s, 2 * R * s]),
    "sphere_union": lambda s: d.SphereUnion([[0, 0, 0], [R / 2, 0, 0]], [R * s, R * s]),
    "mesh": lambda s: d.Mesh(V * s, F),
}


def sheathed_spec(shape):
    """The spec of ``shape`` with a magnetic layer (myelin) between an inner and an outer wall; ``None`` for a shape
    the table has no layer for (one plane, a label volume)."""
    water = d.Compartments(intra=d.Pool(D=D), myelin=d.Pool(D=0.0), extra=d.Pool(D=D))
    if shape == "swept_polyline":
        return strands_spec(g_ratio=G)
    if shape.startswith("packed cylinder"):
        return d.PackedMyelinatedCylinders([G * R], G, [[0, 0]], L, N_max=2, compartments=water).spec
    cylinder = d.MyelinatedCylinder(G * R, R, (0, 0, 1), compartments=water).spec
    if shape == "cylinder":
        return cylinder
    shape = shape.removeprefix("packed ").split(" (")[0]
    if shape not in SCALED:
        return None
    dd, outer = cylinder.to_dict(), SCALED[shape](1.0).spec.to_dict()       # the same two walls, of the other shape
    dd["id"], dd["domain"] = f"abilities/sheathed-{shape}", outer["domain"]
    for wall, scale in zip(dd["walls"], (G, 1.0)):
        wall["surface"] = SCALED[shape](scale).spec.to_dict()["walls"][0]["surface"]
    return SubstrateSpec.from_dict(dd)


def ask_sheath(shape):
    """The code's own route for the field of the sheathed shape (``field_source_kind``, which refuses by name)."""
    spec = sheathed_spec(shape)
    if spec is None:
        return "not asked"
    return {None: "unknown", "strands": "yes, with adaptive steps"}.get(spec_walk.field_source_kind(spec), "yes")


def strands_spec(g_ratio=None):
    """A bundle of two straight-ish strands (an EPFL strand list: intra and extra pools, a reflecting voxel)."""
    from dmipy_sim.io.strands import write_strands
    from dmipy_sim.spec.producers import strands_spec as spec_of_strands
    path = write_strands(os.path.join(os.environ["DMIPY_SIM_SURFACE_DIR"], "two.txt"),
                         [CL, CL + [4 * R, 0, 0]], [R, R], L)
    return spec_of_strands(path, g_ratio=g_ratio)


def shapes():
    """(row name, spec builder) for every kind of ``SURFACE_KINDS``, the packed ones inside and outside, and the
    pool that lives on a surface (``SURFACE_POOL_KINDS``)."""
    rows = [(k, SMALLEST.get(k)) for k in SURFACE_KINDS]
    for k in SURFACE_KINDS:
        for pool, side in (("intra", "inside"), ("extra", "outside")):
            if k in PACKED:
                rows.append((f"packed {k} ({side})", lambda k=k, pool=pool: PACKED[k](pool)))
    rows += [(f"surface water on {k}", ("surface_pool", k)) for k in surface_pool.SURFACE_POOL_KINDS]
    return rows


def surface_water_spec(kind):
    surf = {"kind": kind, "axis": [0.0, 0.0, 1.0], "instances": {"centers": [[0.0, 0.0, 0.0]], "radii": [R]}}
    return {"substrate_spec_version": "0.1", "id": "abilities/surface-pool",
            "domain": {"box_min": [-L / 4] * 3, "box_max": [L / 4] * 3, "boundary": ["periodic", "periodic", "open"]},
            "pools": [{"id": 0, "name": "extra", "D": None, "water_fraction": 1.0},
                      {"id": 1, "name": "lamella", "on_surface": {"wall": "sheath", "instance": 0}, "D": D}],
            "walls": [{"name": "sheath", "surface": surf, "inside_pool": 0, "outside_pool": None,
                       "permeability": {"in_to_out": 0.0, "out_to_in": 0.0}}],
            "seeding": {"pools": [1], "rule": "uniform_by_area", "weights": "water_fraction"}}


class _Accepted(Exception):
    """The stub was handed the walk: nothing refused it."""


class _Stub(backends.Backend):
    """A backend that declares no capability beyond the common path: what a native backend must walk is asked of it."""
    name = "stub"

    def refuses(self, request):
        return None

    def walk_batch(self, request, r0, keys, **kw):
        raise _Accepted()


def edit(spec, ability, z_periodic=True):
    """``spec`` (a SubstrateSpec or a dict) with ``ability`` stated in it; returns the same kind of object."""
    dd = copy.deepcopy(spec if isinstance(spec, dict) else spec.to_dict())
    for w in dd["walls"]:
        if ability == "permeable walls":
            w["permeability"] = {"in_to_out": 1e-5, "out_to_in": 1e-5}
            if w["outside_pool"] is None and not isinstance(spec, dict):    # a membrane needs water on its far side
                w["outside_pool"] = 0
                dd["pools"][0].update(water_fraction=1.0, D=D)
        if ability == "magnetisation transfer" and isinstance(spec, dict):
            w["mt_reactivity"] = {"inside": 1e-5, "outside": 1e-5}
        if ability == "surface relaxation":
            w["surface_relaxivity"] = {"inside": 1e-6, "outside": 1e-6}
    if ability == "periodic domain":
        dd["domain"]["boundary"] = ["periodic", "periodic", "periodic" if z_periodic else dd["domain"]["boundary"][2]]
    return dd if isinstance(spec, dict) else SubstrateSpec.from_dict(dd)


def reached(spec, ability):
    """True when the spec as the code reads it back still carries the ability (accepted-and-dropped is not a yes)."""
    try:
        back = build.geometry_from_spec(spec).spec
    except SpecError:                                              # a bundle has no single geometry: the spec is it
        back = spec
    if ability == "permeable walls":
        return any(w.permeability.in_to_out > 0 for w in back.walls)
    if ability == "surface relaxation":
        return any(w.surface_relaxivity.inside or w.surface_relaxivity.outside for w in back.walls) \
            or bool(back.domain.surface_relaxivity)
    if ability == "periodic domain":
        return "periodic" in back.domain.boundary
    return True


def attempt(spec, ability):
    """Plan ``spec`` (with ``ability`` stated) through the entry that owns the ability; raises what the code raises."""
    if ability == "exact path integrals":
        clock = {"anchor_s": "0", "entries": [{"kind": "instant", "time_s": "0"}, {"kind": "instant", "time_s": "0.001"}]}
        spec_walk.plan_position_integrals(spec, T, clock)
    elif ability == "magnetisation transfer":                       # the spec entry has no MT; the geometry's does
        core.walk_cost(N, D, build.geometry_from_spec(spec), T, kappa_MT=1e-5, dwell_time=1e-3)
    elif ability == "adaptive steps":
        spec_walk.walk(spec, N, 1e-3, envelope=ENV, adaptive_steps=True, require_gpu=False, K=4)
    elif ability == "compiled backend":
        plan(spec, backend=_Stub())
    else:
        plan(spec)


def plan(spec, **kw):
    """A walk of one geometry is costed; a pool-by-pool bundle has no cost entry, so it is walked for two walkers."""
    if spec_walk._needs_bundle_walk(spec):
        return spec_walk.walk(spec, N, 1e-3, envelope=ENV, K=4, require_gpu=False, **kw)
    return spec_walk.walk_cost(spec, N, T, envelope=ENV, **kw)


#: the keyword of ``walk_surface_pool`` an ability would need, if it had one
SURFACE_POOL_KEYWORD = {"field of a magnetic sheath": "field_basis", "adaptive steps": "adaptive_steps", "exact path integrals": "position_integrals",
                        "compiled backend": "backend"}


def ask_surface_pool(spec, ability):
    """A pool on a surface is read and walked by its own entry: the ability is stated in the spec dict, the entry
    walks it for two walkers; an ability the entry accepted, resolved to the same pool and does not speak of in the
    walk's notes is ``unknown``."""
    word = SURFACE_POOL_KEYWORD.get(ability)
    if word and word not in inspect.signature(walk_surface_pool).parameters:
        raise ValueError(f"walk_surface_pool takes no {word}")
    edited = edit(spec, ability)
    notes = walk_surface_pool(edited, N, T, K=4, sub_steps=2).work["surface_notes"]
    if edited != spec and surface_pool.surface_pool_of(edited) == surface_pool.surface_pool_of(spec) \
            and notes == walk_surface_pool(spec, N, T, K=4, sub_steps=2).work["surface_notes"]:
        return "unknown"
    return "yes"


def ask_spec(spec, ability):
    edited = edit(spec, ability)
    try:
        attempt(edited, ability)
    except (ValueError, TypeError, NotImplementedError):
        if ability != "periodic domain":
            raise
        edited = edit(spec, ability, z_periodic=False)               # a cylinder is periodic across its axis only
        attempt(edited, ability)
    return "yes" if reached(edited, ability) else "unknown"


def ask(shape, spec, ability):
    """The cell for ``spec``, the smallest one of ``shape``, with ``ability``: yes / no: <refusal> / unknown."""
    try:
        if ability == "field of a magnetic sheath" and not isinstance(spec, dict):
            return ask_sheath(shape)
        return (ask_surface_pool if isinstance(spec, dict) else ask_spec)(spec, ability)
    except _Accepted:
        return "yes"
    except (ValueError, NotImplementedError, TypeError) as e:        # SpecError is a ValueError: a refusal by name
        words = re.sub(r"^spec '[^']*': |substrate '[^']*': ", "", " ".join(str(e).split()))
        return "no: " + " ".join(words.split()[:14]).replace("|", "/")
    except (KeyError, AttributeError, IndexError, RuntimeError, AssertionError, ArithmeticError):   # no refusal by name
        return "unknown"


def spec_of(x):
    return x if isinstance(x, SubstrateSpec) else x.spec


def plain(spec):
    """``spec`` closed (no permeability, no relaxivity), every pool at one D: the base each ability is added to."""
    dd = spec.to_dict()
    for w in dd["walls"]:
        w["permeability"], w["surface_relaxivity"] = {"in_to_out": 0.0, "out_to_in": 0.0}, {"inside": 0.0, "outside": 0.0}
    return SubstrateSpec.from_dict(dd).replace(D={p.name: D for p in spec.pools})


def table():
    rows = [f"| shape | {' | '.join(ABILITIES)} |", "|" + "---|" * (len(ABILITIES) + 1)]
    for name, build_ in shapes():
        spec = surface_water_spec(build_[1]) if isinstance(build_, tuple) else plain(spec_of(build_())) if build_ else None
        cells = [ask(name, spec, a) if spec is not None else "unknown" for a in ABILITIES]
        rows.append(f"| {name} | {' | '.join(cells)} |")
    return rows


HEADER = """# What the simulator can do, per shape
Each row is a shape a substrate spec can state; each cell was asked of the code, not typed: a smallest spec of that shape with that ability went through a public planning entry.
`yes` = accepted; `no: ...` = the first words of the refusal the code gave; `unknown` = the code neither did it nor refused it by name (a finding); `not asked` = the table has no spec that states it.
The field is asked of the shape with a magnetic layer (myelin) between it and a copy of itself at 0.7 of its size; `yes` = the code has a field route for it.
Backend capabilities the JAX kernels declare: {caps}. Other abilities state what the spec entry (`walk_cost`, `plan_position_integrals`, `walk`) does.
Make it again: `python tools/ability_table.py` (`--check` compares without writing). Do not edit by hand.

"""


def render():
    return HEADER.format(caps=", ".join(sorted(backends.JAX_CAPABILITIES))) + "\n".join(table()) + "\n"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else os.path.join(os.path.dirname(__file__), "..", "docs", "abilities.md")
    text = render()
    if "--check" in sys.argv:
        sys.exit(0 if open(path).read() == text else 1)
    open(path, "w").write(text)
