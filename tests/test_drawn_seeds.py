"""Seeds drawn ahead of the walk: `draw_seeds(spec, StratifiedByVoxel, seed)` returns a `DrawnSeeds` that `walk`
takes in place of the seeding it was drawn from, with the same walk to the bit -- what a producer draws for its
next block on the CPU while the device walks this one (dmipy-sim#258)."""
import numpy as np
import pytest

from dmipy_sim.io.strands import write_tck
from dmipy_replay.phantom import Grid
from dmipy_sim.spec import DrawnSeeds, StratifiedByVoxel, disco_spec, draw_seeds
from dmipy_sim import walk
from tests.conftest import spec_without_source
from tests._envelope import TEST_BAND_HZ, battery_reach, stated, walk_envelope


def test_a_walk_from_drawn_seeds_is_the_walk_from_the_seeding(spec_grid):
    """The drawn seeds ARE the seeding's start positions and weights, so the walks agree in every channel the producer
    accumulates. The walk is the fixed-step one on the spec without its field source: the adaptive producer (which the
    strand field needs) costs a minute of program build for a claim about where walkers START, and a field read along
    the walk is a function of the positions, which are compared."""
    spec, grid, _ = spec_grid
    spec = spec_without_source(spec)
    want = np.zeros(grid.shape, np.int64); want[0] = 6
    seeding = StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want})
    drawn = draw_seeds(spec, seeding, 11)
    assert isinstance(drawn, DrawnSeeds) and set(drawn.positions) == {"extra", "intra"} and drawn.seed == 11 and drawn.drawn_from is seeding
    assert drawn.n_walkers == sum(len(P) for P in drawn.positions.values()) > 0
    kw = dict(T_max=4e-4, block_h=2e-4, seed=11, require_gpu=False)
    a = walk(spec, seeding=seeding, **kw, envelope=walk_envelope(of=spec)); b = walk(spec, seeding=drawn, **kw, envelope=walk_envelope(of=spec))
    np.testing.assert_array_equal(a.position_coeffs, b.position_coeffs)
    np.testing.assert_array_equal(a.boundary_endpoint, b.boundary_endpoint)
    np.testing.assert_array_equal(a.compartment, b.compartment)
    np.testing.assert_array_equal(np.asarray(a.weights), np.asarray(b.weights))
    np.testing.assert_array_equal(a.start_voxel, b.start_voxel)
    np.testing.assert_array_equal(np.bincount(a.start_voxel), np.bincount(drawn.start_voxel))
    assert a.work["seeding"]["positions_sha256"] == drawn.positions_sha256
    assert a.n_walkers == drawn.n_walkers


def test_draw_seeds_numpy_backend_matches_jax(spec_grid):
    """``draw_seeds(backend="numpy")`` -- for a node without JAX, or asked for explicitly (dmipy-sim#686) -- draws
    the identical seeds as the default: the extra pool's membership test is the one thing this draw runs through
    `PackedCurvedCylinders` (`_Boundary.contains` -> `inside_any`), and the numpy classifier behind it agrees with
    the JAX one element for element, so the stratified draw lands the same points in the same voxels with the
    same weights. The intra pool is drawn by segment volume either way (no classifier involved), so it is
    unaffected by construction; checked here anyway, for the one output `draw_seeds` promises."""
    spec, grid, _ = spec_grid
    want = np.zeros(grid.shape, np.int64); want[0] = 6
    seeding = StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want})
    a = draw_seeds(spec, seeding, 11, backend="jax")
    b = draw_seeds(spec, seeding, 11, backend="numpy")
    assert set(a.positions) == set(b.positions) == {"extra", "intra"}
    for name in a.positions:
        np.testing.assert_array_equal(a.positions[name], b.positions[name])
        np.testing.assert_array_equal(np.asarray(a.weights[name]), np.asarray(b.weights[name]))
    assert a.n_walkers == b.n_walkers > 0


def test_draw_seeds_backend_must_match_its_context(spec_grid):
    """A context's pool tests are built at one backend; a `draw_seeds(context=, backend=)` naming another is
    refused rather than silently drawing at the context's own backend."""
    from dmipy_sim.spec import WalkContext
    spec, grid, _ = spec_grid
    ctx = WalkContext(spec)      # the default backend, "jax"
    want = np.zeros(grid.shape, np.int64); want[0] = 2
    seeding = StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want})
    with pytest.raises(ValueError, match="backend"):
        draw_seeds(spec, seeding, 1, context=ctx, backend="numpy")


def test_drawn_seeds_are_checked(spec_grid):
    spec, grid, _ = spec_grid
    with pytest.raises(ValueError, match="different pools"):
        DrawnSeeds(positions={"extra": np.zeros((2, 3))}, weights={"intra": np.ones(2)}, grid=grid, seed=0)
    with pytest.raises(ValueError, match="positions must be"):
        DrawnSeeds(positions={"extra": np.zeros((2, 2))}, weights={"extra": np.ones(2)}, grid=grid, seed=0)
    with pytest.raises(TypeError, match="StratifiedByVoxel"):
        draw_seeds(spec, "extra", 0)


def test_a_walk_context_is_kept_across_walks(spec_grid):
    """A walk with a `WalkContext` equals the walk without one; the same context serves a second walk with another
    seeding; a context of another spec, or one given beside `field_far`, is refused."""
    from dmipy_sim.spec import WalkContext
    spec, grid, _ = spec_grid
    spec = spec_without_source(spec)      # the context's kept geometries, not the field tier (a strand field is read by the adaptive producer)
    want = np.zeros(grid.shape, np.int64); want[0] = 5
    seeding = StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want})
    kw = dict(T_max=8e-4, block_h=2e-4, require_gpu=False)
    ctx = WalkContext(spec)
    assert ctx.key == WalkContext.key_of(spec, None) and ctx.field_basis() is None
    a = walk(spec, seeding=seeding, seed=3, **kw, envelope=walk_envelope(of=spec)); b = walk(spec, seeding=seeding, seed=3, context=ctx, **kw, envelope=walk_envelope(of=spec))
    np.testing.assert_array_equal(a.position_coeffs, b.position_coeffs); np.testing.assert_array_equal(np.asarray(a.weights), np.asarray(b.weights))
    drawn = draw_seeds(spec, seeding, 4, context=ctx)
    c = walk(spec, seeding=drawn, seed=4, context=ctx, **kw, envelope=walk_envelope(of=spec)); d = walk(spec, seeding=seeding, seed=4, **kw, envelope=walk_envelope(of=spec))
    np.testing.assert_array_equal(c.position_coeffs, d.position_coeffs)
    assert len(ctx.tests._bounds) > 0 and all(len(b_._geom) > 0 for b_ in ctx.tests._bounds.values())   # the geometries, kept
    with pytest.raises(TypeError, match="not both"):
        walk(spec, seeding=seeding, seed=3, context=ctx, field_far="x.npy", **kw, envelope=walk_envelope(of=spec))
    with pytest.raises(TypeError, match="WalkContext"):
        walk(spec, seeding=seeding, seed=3, context="ctx", **kw, envelope=walk_envelope(of=spec))


def test_a_pool_the_seeding_wants_nowhere_is_not_walked(spec_grid, tmp_path):
    """A round of a pass may hold none of a sparse pool: the seeding's zero map draws that pool empty, the walk
    carries the other pools only, its pack certifies them, and a merge with a shard that holds the pool counts
    the union; a pool wanted somewhere that no draw lands in, or a seeding with nothing in it, is refused."""
    from dmipy_sim.replay.bank import build_replay_pack, merge_packs, voxel_fidelity_volumes
    from dmipy_replay.spec.substrate import SpecError
    spec, grid, _ = spec_grid
    spec = spec_without_source(spec)      # pack mechanics, not the field tier
    want = np.zeros(grid.shape, np.int64); want[0] = 6
    none = np.zeros(grid.shape, np.int64)
    kw = dict(T_max=8e-4, block_h=2e-4, require_gpu=False, K=3)
    drawn = draw_seeds(spec, StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": none}), 5)
    assert len(drawn.positions["intra"]) == 0 and drawn.n_walkers == len(drawn.positions["extra"]) > 0
    w = walk(spec, seeding=drawn, seed=5, **kw, envelope=walk_envelope(of=spec))
    intra = next(p.id for p in spec.pools if p.name == "intra")
    assert w.n_walkers == drawn.n_walkers and intra not in set(np.unique(w.compartment).tolist())
    both = walk(spec, seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": want, "intra": want}), seed=6, **kw, envelope=walk_envelope(of=spec))
    a = _float_pack(w, id="t/none", license="x", citation="x", K=3, voxel_grid=grid, out_path=str(tmp_path / "none.rpk"))
    b = _float_pack(both, id="t/both", license="x", citation="x", K=3, voxel_grid=grid, out_path=str(tmp_path / "both.rpk"))
    _, _, ca = voxel_fidelity_volumes(a); _, _, cb = voxel_fidelity_volumes(b)
    assert ca["extra"].sum() == drawn.n_walkers and ca.get("intra", np.zeros(1)).sum() == 0 and cb["intra"].sum() > 0
    m = merge_packs([a, b], id="t/union", overlap="recertify", out_path=str(tmp_path / "union.rpk"))
    _, _, cm = voxel_fidelity_volumes(m)
    assert m.n_walkers == a.n_walkers + b.n_walkers and cm["intra"].sum() == cb["intra"].sum()
    assert cm["extra"].sum() == ca["extra"].sum() + cb["extra"].sum()
    with pytest.raises(SpecError, match="nothing to walk"):
        walk(spec, seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": none, "intra": none}), seed=5, **kw, envelope=walk_envelope(of=spec))
    wide = Grid(shape=(3, 2, 2), voxel_size_m=(10e-6,) * 3, origin_m=(5e-6,) * 3)   # its third column is past the box
    far = np.zeros(wide.shape, np.int64); far[2, 0, 0] = 4
    with pytest.raises(SpecError, match="no seed landed"):
        draw_seeds(spec, StratifiedByVoxel(grid=wide, walkers_per_voxel={"extra": np.zeros(wide.shape, np.int64), "intra": far}), 5)


def _float_pack(*a, **k):
    """``build_replay_pack`` in the float containers: this module compares packs and replays to the bit, which the
    derived integer default does not promise."""
    from dmipy_sim.replay.bank import build_replay_pack
    k.setdefault("position_container", None); k.setdefault("blt_container", None); k.setdefault("field_container", None)
    if isinstance(k.get("envelope"), dict):                          # the test's certificate settings: its envelope and battery
        settings = k.pop("envelope")
        k.update(stated(settings, G_max=settings.get("G_max", battery_reach(a[0].T_window, settings)), of=a[0]))
    return build_replay_pack(*a, **{"envelope": walk_envelope(G_max=battery_reach(a[0].T_window), band_hz=TEST_BAND_HZ,
                                                              of=a[0]), **k})       # the walk's own bands, read on its battery
