"""A periodic cell of myelinated and plain cylinders: :class:`~dmipy_sim.geometry.PackedMyelinatedCylinders` with a
g-ratio of 1 for a cylinder without a sheath.

Exact, not statistical:

* a cell whose every cylinder is myelinated walks as it always has: every array a walk returns, with and without the
  field, and the forward signal, hash to the values recorded for it;
* a plain cylinder's wall is the plain packing's wall, step for step: the same start, step and trial words fed to
  :func:`~dmipy_sim.geometry.packed.packed_wall_kernel` and to the cell's kernel end at the same position, with the
  same crossings, encounters and contact, bit for bit, on sparse and dense cells, near walls and across gaps, at
  every prefix of the bounce loop; also where a step meets a (reflecting) sheathed cylinder and a plain wall;
* negating the axial component of a step leaves every in-plane quantity of the step bit-identical and negates the
  axial displacement; a step whose in-plane part is sheared by its axial part is the control that fails it;
* the walk accumulates the continuous position: a walker that crosses the cell's boundary has the displacement its
  steps add up to, not the difference of the folded positions;
* the spec of a mixed cell walks back to the same cell; refusals are by name;
* a spec states the pools a cell seeds, literally: by default every pool that holds water, so no walker starts in a
  dry sheath; the cell built from its spec seeds exactly those pools, start for start.
"""
import hashlib
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dmipy_sim.compartments import Compartments, Pool
from dmipy_sim.geometry import PackedMyelinatedCylinders, pack_cylinders
from dmipy_sim.geometry._boundary import bounce_budget
from dmipy_sim.geometry.base import placement
from dmipy_sim.geometry.myelin import concentric_wall_kernel
from dmipy_sim.geometry.packed import packed_wall_kernel
from dmipy_sim.geometry.packing import periodic_min_gap
from dmipy_sim.math.step_law import LONGEST_STEP

D = 2e-9
R = 2e-6
OUTER = np.array([R, 0.8 * R, R, 0.9 * R])
L = 4.4 * R
CENTRES = np.array([[0.0, 0.0], [2.2, 0.0], [0.0, 2.2], [2.2, 2.2]]) * R
COMPS = Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D))


def _cell(g, order=None, **kw):
    g = np.asarray(g, float)
    o = np.arange(4) if order is None else np.asarray(order)
    return PackedMyelinatedCylinders(OUTER[o] * g, g, CENTRES[o], L, N_max=4, compartments=kw.pop("compartments", COMPS),
                                     **kw)


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def _events_sha(ev):
    return _sha(np.concatenate([np.asarray(x).ravel().view(np.uint8) for x in (ev.offsets, ev.t, ev.label)]))


# ── refusals ────────────────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [np.nan, 0.0, -0.5, 1.2, np.inf])
def test_a_g_ratio_outside_zero_one_is_refused_by_name(bad):
    with pytest.raises(ValueError, match=r"every g-ratio is finite and in \(0, 1\]"):
        _cell([0.7, bad, 0.7, 1.0])


def test_a_myelinated_cylinder_without_a_sheath_in_float32_is_refused_by_name():
    with pytest.raises(ValueError, match="sheath of positive thickness"):
        _cell([0.7, 1.0 - 1e-12, 0.7, 1.0])


def test_overlapping_outer_walls_are_refused_by_name():
    c = CENTRES.copy(); c[1] = [1.5 * R, 0.0]                       # cylinder 1's wall inside cylinder 0's
    with pytest.raises(ValueError, match="overlap"):
        PackedMyelinatedCylinders(OUTER * [0.7, 1.0, 0.7, 1.0], [0.7, 1.0, 0.7, 1.0], c, L, N_max=4, compartments=COMPS)


def test_an_axolemma_property_on_a_plain_cylinder_is_refused_by_name():
    with pytest.raises(ValueError, match="kappa_inner is the axolemma of a myelinated cylinder"):
        _cell([0.7, 1.0, 0.7, 1.0], kappa_inner=[1e-5, 1e-5, 1e-5, 1e-5])
    with pytest.raises(ValueError, match="rho_inner is the axolemma"):
        _cell([0.7, 1.0, 0.7, 1.0], rho_inner=[1e-5, 2e-5, 1e-5, 0.0])
    g = _cell([0.7, 1.0, 0.7, 1.0], kappa_inner=1e-5)                 # a scalar is the myelinated cylinders' axolemma
    np.testing.assert_array_equal(np.asarray(g._kappa_inner_jax), np.float32([1e-5, 0.0, 1e-5, 0.0]))


@pytest.mark.parametrize("bad", ["sheath", ("extra", "extra"), (), 3])
def test_an_unknown_seed_pool_is_refused_by_name(bad):
    with pytest.raises(ValueError, match="seed_pools is None"):
        _cell([0.7, 1.0, 0.7, 1.0], seed_pools=bad)


def test_a_cell_without_a_myelinated_cylinder_has_no_field_source():
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.fields.susceptibility_field import field_grid_of
    plain = _cell([1.0] * 4)
    for f in (HollowCylinderField.of, field_grid_of):
        with pytest.raises(ValueError, match="no myelinated cylinder"):
            f(plain)
    mixed = _cell([0.7, 1.0, 0.7, 1.0])
    fb = HollowCylinderField.of(mixed)                                  # the sheaths of cylinders 0 and 2 only
    np.testing.assert_array_equal(fb.centers, CENTRES[[0, 2]])
    np.testing.assert_allclose(fb.inner_radii, 0.7 * OUTER[[0, 2]])


# ── the spec ────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_spec_of_a_mixed_cell_walks_back_to_the_same_cell():
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.spec import geometry_from_spec
    g = _cell([0.7, 0.7, 1.0, 1.0], order=[0, 2, 1, 3], kappa_inner=1e-5, kappa_outer=[0.0, 0.0, 4e-5, 2e-5],
              rho_outer=1e-6, seed_pools=("extra", "intra"))           # myelinated first: the spec's order
    spec = g.spec
    assert [(w.name, w.inside_pool, w.outside_pool, len(w.surface.instances["radii"])) for w in spec.walls] == [
        ("axolemma", 1, 2, 2), ("sheath", 2, 0, 2), ("membrane", 1, 0, 2)]
    assert spec.validity.smallest_feature == pytest.approx(0.3 * R)                    # the thinnest sheath
    assert spec.validity.thinnest_shell == pytest.approx(0.3 * R) and spec.seeding.pools == [0, 1]
    back = geometry_from_spec(spec)
    assert type(back) is PackedMyelinatedCylinders
    for name in ("_inner_radii_np", "_outer_radii_np", "_centers_np"):
        np.testing.assert_allclose(getattr(back, name)[:4], getattr(g, name)[:4], rtol=1e-15)
    for name in ("_kappa_inner_jax", "_kappa_outer_jax", "_rho_inner_jax", "_rho_outer_jax", "plain_mask"):
        np.testing.assert_array_equal(np.asarray(getattr(back, name))[:4], np.asarray(getattr(g, name))[:4])
    assert back.seed_pools == g.seed_pools
    assert back.spec.to_dict() == spec.to_dict()
    a = _walk_geometry(64, D, g, 1e-3, 2.5e-4, seed=1, K=4, require_gpu=False)
    b = _walk_geometry(64, D, back, 1e-3, 2.5e-4, seed=1, K=4, require_gpu=False)
    np.testing.assert_array_equal(a.position_coeffs, b.position_coeffs)
    np.testing.assert_array_equal(a.boundary_bands, b.boundary_bands)
    # a cell in any order comes back with its myelinated cylinders first
    mixed = geometry_from_spec(_cell([0.7, 1.0, 0.7, 1.0]).spec)
    np.testing.assert_array_equal(mixed.plain_mask[:4], [False, False, True, True])
    np.testing.assert_allclose(mixed._centers_np[:4], CENTRES[[0, 2, 1, 3]])


def test_a_cell_of_plain_cylinders_is_one_wall_and_walks_back_to_the_same_class():
    from dmipy_sim.spec import geometry_from_spec
    g = _cell([1.0] * 4, kappa_outer=[4e-5, 0.0, 4e-5, 2e-5])
    spec = g.spec
    (w,) = spec.walls
    assert (w.inside_pool, w.outside_pool, len(spec.pools)) == (1, 0, 3) and spec.validity.thinnest_shell is None
    back = geometry_from_spec(spec)
    assert type(back) is PackedMyelinatedCylinders and back.plain_mask[:4].all()
    np.testing.assert_array_equal(np.asarray(back._kappa_outer_jax), np.asarray(g._kappa_outer_jax))
    assert back.spec.to_dict() == spec.to_dict()


def _split_cell(**kw):
    return _cell([0.7, 0.7, 1.0, 1.0], kappa_outer=[0.0, 0.0, 4e-5, 2e-5], **kw)


@pytest.mark.parametrize(("ratios", "seed_pools", "digest"), [
    ([0.7, 0.7, 1.0, 1.0], None, "1d232a91cd34c17fe53ccc8b61be7cc9e470df4e16232208f914492d37654936"),
    ([0.7, 0.7, 1.0, 1.0], ("extra",), "0641a1abaea1ffc559c730d58732a86b932b6e190d9cade17f0283228a8eafc0"),
    ([0.7, 0.7, 1.0, 1.0], ("intra",), "b1191a5adaa349edc012acae0b2953e10f7f8b9ab6c0749b5f420dbf7248fca6"),
    ([0.7, 0.7, 1.0, 1.0], ("extra", "intra"), "2bd80d43ca20172dd2caaf2620fefa5083f6bf7646cd5c1b772551bdefda626a"),
    ([0.7] * 4, None, "e7d5fb4714f51b9ab369f361b3dbcbea1ffcca27a22e66cfd9790abde11b9007"),
    ([1.0] * 4, None, "dccffa8e9abf9b97765cc7373861536faa16925639530a0f1d0c67013fbebf83"),
    (None, None, "01c195e49ac29cd97463da79cf06b635e8c5f195629ddf59fd0a6f14d24773b6"),
], ids=["mixed-wet", "mixed-extra", "mixed-lumens", "mixed-extra-lumens", "sheathed", "plain", "fixture"])
def test_legacy_lumen_seed_positions_keep_their_bits(ratios, seed_pools, digest):
    from dmipy_replay.spec.substrate import load_spec
    from dmipy_sim.spec import geometry_from_spec

    if ratios is None:
        spec = load_spec(Path(__file__).parents[1] / "fixtures/substrates/packed_myelinated_cylinders.sub.json")
    else:
        spec = _cell(ratios, seed_pools=seed_pools).spec
    g = geometry_from_spec(spec)
    assert _sha(g.init_positions(4096, jax.random.PRNGKey(7))) == digest


def test_both_split_pools_seed_the_same_bits_in_the_same_order():
    from dmipy_sim.spec import geometry_from_spec, spec_of

    g = _split_cell(seed_pools=("extra", "intra"))
    legacy = geometry_from_spec(spec_of(g))
    split = geometry_from_spec(spec_of(g, split_lumens=True))
    key = jax.random.PRNGKey(7)
    np.testing.assert_array_equal(split.init_positions(4096, key), legacy.init_positions(4096, key))
    for actual, expected in zip(placement(split, 4096, key), placement(legacy, 4096, key)):
        np.testing.assert_array_equal(actual, expected)


def test_split_spec_walk_records_the_named_lumen_ids():
    from dmipy_sim import walk
    from dmipy_sim.spec import spec_of
    from tests._envelope import walk_envelope

    g = _split_cell(seed_pools=("extra", "intra_exchanging"))
    spec = spec_of(g, split_lumens=True)
    w = walk(spec, 64, 1e-3, envelope=walk_envelope(of=spec), seed=7, require_gpu=False)
    start = np.asarray(w.position_coeffs[:, 0, 0, :])
    encoded = g.classify_positions_exact(start)
    assert set(np.asarray(encoded)) == {0, 3, 4}
    exchanging = spec.pool("intra_exchanging").id
    np.testing.assert_array_equal(w.compartment, np.where(encoded == 0, 0, exchanging))


@pytest.mark.parametrize(("name", "allowed"), [
    ("intra_exchanging", (3, 4)),
    ("intra_sealed", (1, 2)),
])
def test_only_the_selected_lumen_kind_is_seeded_by_area(name, allowed):
    from dmipy_sim.spec import geometry_from_spec, spec_of

    spec = spec_of(_split_cell(), split_lumens=True)
    spec = replace(spec, seeding=replace(spec.seeding, pools=[0, spec.pool(name).id]))
    g = geometry_from_spec(spec)
    n = 4096
    positions, labels = placement(g, n, jax.random.PRNGKey(7))
    assert np.isin(labels, (0, *allowed)).all()
    np.testing.assert_array_equal(labels, g.classify_positions_exact(np.asarray(positions)))
    np.testing.assert_array_equal(g.pool_of(labels), np.where(labels == 0, 0, spec.pool(name).id))
    # Each of the three multinomial counts has a binomial marginal. Bonferroni bounds the two-sided
    # family error at 1e-3. At 4096 rows even the smallest expected nonzero count exceeds 200.
    areas = np.pi * (OUTER * [0.7, 0.7, 1.0, 1.0]) ** 2
    selected = np.r_[L ** 2 - np.pi * np.sum(OUTER ** 2), areas[np.asarray(allowed) - 1]]
    p = selected / selected.sum()
    counts = np.bincount(np.asarray(labels), minlength=5)[[0, *allowed]]
    z = (counts - n * p) / np.sqrt(n * p * (1 - p))
    assert np.max(np.abs(z)) < NormalDist().inv_cdf(1 - 1e-3 / (2 * len(p))), z


def test_swapped_split_lumen_wall_roles_are_refused_by_name():
    from dmipy_replay.spec.substrate import SpecError
    from dmipy_sim.spec import geometry_from_spec, spec_of

    spec = spec_of(_split_cell(), split_lumens=True)
    axolemma, sheath, membrane = spec.walls
    swapped = replace(spec, walls=[replace(axolemma, inside_pool=membrane.inside_pool), sheath,
                                   replace(membrane, inside_pool=axolemma.inside_pool)])
    with pytest.raises(SpecError, match="axolemma.*intra_exchanging.*intra_sealed"):
        geometry_from_spec(swapped)


def test_mixed_lumen_spellings_are_refused_by_name():
    from dmipy_replay.spec.substrate import SpecError
    from dmipy_sim.spec import geometry_from_spec, spec_of, validate

    for ratios, name in (([0.7] * 4, "intra_sealed"), ([1.0] * 4, "intra_exchanging")):
        spec = spec_of(_cell(ratios), split_lumens=True)
        mixed = replace(spec, pools=[*spec.pools, replace(spec.pool(name), id=len(spec.pools), name="intra")])
        for check in (validate, geometry_from_spec):
            with pytest.raises(SpecError, match=f"'intra'.*'{name}'"):
                check(mixed)


@pytest.mark.parametrize(("field", "value"), [("D", 1e-9), ("water_fraction", 0.5)])
def test_split_lumen_transport_inputs_must_match(field, value):
    from dmipy_replay.spec.substrate import SpecError
    from dmipy_sim.spec import geometry_from_spec, spec_of

    spec = spec_of(_split_cell(), split_lumens=True)
    pools = [replace(p, **{field: value}) if p.name == "intra_exchanging" else p for p in spec.pools]
    with pytest.raises(SpecError, match=f"intra_sealed.*intra_exchanging.*{field}"):
        geometry_from_spec(replace(spec, pools=pools))


@pytest.mark.parametrize(("ratios", "names"), [
    ([0.7, 0.7, 1.0, 1.0], ("intra_sealed", "intra_exchanging")),
    ([0.7] * 4, ("intra_sealed",)),
    ([1.0] * 4, ("intra_exchanging",)),
])
def test_split_spec_round_trips_the_cell_and_seeding(ratios, names):
    from dmipy_replay.spec.substrate import SubstrateSpec
    from dmipy_sim.spec import geometry_from_spec, spec_of

    g = _cell(ratios, seed_pools=("extra", names[-1]), kappa_outer=4e-5, rho_outer=1e-6)
    spec = spec_of(g, split_lumens=True)
    assert set(p.name for p in spec.pools) == {"extra", "myelin", *names}
    assert [spec.pool(i).name for i in spec.seeding.pools] == ["extra", names[-1]]
    back = geometry_from_spec(SubstrateSpec.from_json(spec.to_json()))
    assert back.seeded_pools == g.seeded_pools
    assert spec_of(back, split_lumens=True).to_dict() == spec.to_dict()
    np.testing.assert_array_equal(back.init_positions(4096, jax.random.PRNGKey(7)),
                                  g.init_positions(4096, jax.random.PRNGKey(7)))


# ── the all-myelinated cell is today's walk ─────────────────────────────────────────────────────────────────────────

#: The arrays of the all-myelinated reference walks whose hashes are recorded per CPU family
#: (``tests/recorded_bits.py``): a walk of the same cell, seed and settings returns those bytes on its family's hosts.
FIELD_ARRAYS = ("position_coeffs", "boundary_endpoint", "boundary_bands", "compartment", "comp_events", "bound_start",
                "bound_events", "field_coeffs", "qv_positions", "qv_boundary", "qv_field", "qv_field_increments")
NO_FIELD_ARRAYS = ("position_coeffs", "boundary_endpoint", "boundary_bands", "compartment", "comp_events",
                   "qv_positions", "qv_boundary")
RECORDED_WALKS = ("field", "no_field", "forward")
G_ALL = [0.7, 0.8, 0.7, 0.75]


def _hashes(w, names):
    return {n: (_events_sha(getattr(w, n)) if n.endswith("events") else _sha(getattr(w, n))) for n in names}


def recorded_hashes(which):
    """The hashes of the all-myelinated reference walk ``which`` (one of :data:`RECORDED_WALKS`): per array of the walk
    for ``"field"`` and ``"no_field"``, per output for ``"forward"``, in the form of a family's values in
    ``tests/recorded_bits.py``; ``tools/record_recorded_bits.py`` prints them, the ``test_recorded_bits_*`` tests
    assert them."""
    from dmipy_sim.engine.core import _walk_geometry
    if which == "field":
        from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
        geo = _cell(G_ALL, kappa_inner=4e-5, kappa_outer=4e-5)
        w = _walk_geometry(300, D, geo, 4e-3, 5e-5, tiers="all", seed=3, require_gpu=False, K=8, kappa_MT=4e-5,
                           dwell_time=1e-3, equilibrate_binding="off", field_basis=HollowCylinderField.of(geo), K_c3=8,
                           field_read_interval=1.25e-5)
        return _hashes(w, FIELD_ARRAYS)
    if which == "no_field":
        geo = _cell(G_ALL, kappa_inner=4e-5, kappa_outer=4e-5)
        w = _walk_geometry(300, D, geo, 4e-3, 5e-5, tiers="all", seed=3, require_gpu=False, K=8)
        return _hashes(w, NO_FIELD_ARRAYS)
    if which == "forward":
        from dmipy_replay import pgse
        from dmipy_sim.engine._fused import simulate_fused
        geo = _cell(G_ALL, compartments=Compartments(intra=Pool(D=D, T2=0.08), myelin=Pool(D=0.0, T2=0.015),
                                                     extra=Pool(D=D, T2=0.06)),
                    kappa_inner=4e-5, kappa_outer=4e-5, rho_inner=1e-5, rho_outer=2e-5)
        wf = pgse([[1, 0, 0], [0, 1, 0]], 2e-3, 8e-3, bvalues=[1e9, 1e9], n_t=100, slew_rate=np.inf)
        out = simulate_fused(300, waveform=wf, geometry=geo, seed=3, require_gpu=False, return_walker_signals=True,
                             return_compartments="full")
        return [_sha(a) for a in out]
    raise ValueError(f"no recorded walk {which!r}; the recorded walks are {RECORDED_WALKS}")


def test_recorded_bits_the_all_myelinated_walk_with_the_field(recorded_bits):
    assert recorded_hashes("field") == recorded_bits["field"]


def test_recorded_bits_the_all_myelinated_walk_without_the_field(recorded_bits):
    assert recorded_hashes("no_field") == recorded_bits["no_field"]


def test_recorded_bits_the_all_myelinated_forward_signal(recorded_bits):
    assert recorded_hashes("forward") == recorded_bits["forward"]


# ── a plain wall is the plain packing's wall, step for step ─────────────────────────────────────────────────────────

def _dense_cell():
    radii = np.array([1.0, 1.3, 0.8, 1.1, 0.9, 1.2]) * 1e-6
    c, Lc, _ = pack_cylinders(radii, target_vf=0.45, seed=1)
    return radii / 0.999, c, Lc                                          # walls almost touching: min gap ~ 2 nm


def _gap_cell():
    r = 1e-6
    return np.array([r, r]), np.array([[0.0, 0.0], [2 * r + 0.05 * r, 0.0]]), 20 * r


def _starts(rng, radii, centres, Lc, step_max, n, sides):
    """``n`` starts and steps: half uniform in the cell, half at a stated offset from a wall (the nudge, 1e-3 and 0.1
    of a step, up to two steps) on the side ``sides`` allows, each with a step up to ``step_max`` in any direction."""
    nudge = 1e-4 * radii.min()
    pts = rng.uniform(-Lc / 2, Lc / 2, (n // 2, 2))
    k = rng.integers(0, len(radii), n - n // 2)
    off = rng.choice([nudge * 1.5, 1e-3 * step_max, 0.1 * step_max, 0.5 * step_max, step_max, 2 * step_max], len(k))
    sign = rng.choice(sides, len(k))
    ang = rng.uniform(0, 2 * np.pi, len(k))
    rad = np.maximum(radii[k] + sign * off, 0.1 * radii[k])
    near = centres[k] + rad[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
    pts = np.concatenate([pts, near])
    pts = (pts + Lc / 2) % Lc - Lc / 2
    th = rng.uniform(0, 2 * np.pi, n)
    length = step_max * rng.uniform(0.0, 1.0, n) ** 0.5
    return pts.astype(np.float32), np.stack([np.cos(th), np.sin(th)], 1).astype(np.float32), length.astype(np.float32)


def _owner(pts, radii, centres, Lc):
    q = pts[:, None, :] - centres[None]
    q -= Lc * np.round(q / Lc)
    d2 = np.sum(q * q, -1)
    inside = d2 < radii[None] ** 2
    return inside.any(1), np.argmax(inside, 1)


def _pair(radii, centres, Lc, kappa, plain, n, seed, *, budget=None, sheath=None, coins=None):
    """Feed ``n`` steps to the plain packing's kernel and to the cell's kernel; return both results and the inputs.
    ``plain`` marks the cylinders that are plain in the cell (the others are myelinated with inner radius
    ``sheath * radius`` and impermeable, so the plain kernel sees their outer wall as a reflecting disk)."""
    rng = np.random.default_rng(seed)
    f32 = np.float32
    N = len(radii)
    nudge = f32(1e-4 * min(radii.min(), (radii * (sheath if sheath is not None else 1.0)).min()))
    eps = f32(1e-7 * radii.min())
    step_max = LONGEST_STEP * radii.min() / 6
    min_gap = periodic_min_gap(centres, radii, Lc)
    kap = np.where(plain, kappa, 0.0).astype(f32)
    inner = np.where(plain, radii, radii * (sheath if sheath is not None else 1.0))
    cj, rj = jnp.asarray(centres, f32), jnp.asarray(radii, f32)
    Dj = jnp.full((N,), f32(D))
    kod = jnp.asarray(kap) / jnp.maximum(Dj, 1e-30)                     # the cell kernel's own arithmetic
    rho_over_D = f32(1e5)
    w_p = packed_wall_kernel(cj, rj, f32(Lc), eps, nudge, step_max, min_gap, count=True, budget=budget)
    w_u = concentric_wall_kernel(cj, jnp.asarray(inner, f32), rj, f32(Lc), Dj, Dj, Dj, jnp.zeros(N, f32), jnp.asarray(kap),
                                 jnp.full((N, 4), rho_over_D), eps, nudge, step_max, min_gap, count=True, budget=budget)
    B = w_p.bounce_loop.budget if coins is None else coins          # ``coins``: the length the words are drawn at
    sides = [1.0, -1.0] if sheath is None else [1.0]
    pts, dirs, ls = _starts(rng, radii, centres, Lc, step_max, n, sides)
    inside, own = _owner(pts, radii, centres, Lc)
    keep = ~inside | plain[own]                                          # never inside a myelinated cylinder
    pts, dirs, ls, inside, own = pts[keep], dirs[keep], ls[keep], inside[keep], own[keep]
    keys = jax.random.split(jax.random.PRNGKey(seed), len(pts))
    words = jax.vmap(lambda k: jax.random.bits(k, (B,), dtype=jnp.uint32))(keys)     # the plain packing's draw
    pool = jnp.asarray(inside.astype(np.int32)); k0 = jnp.asarray(own.astype(np.int32))
    hp = jax.jit(jax.vmap(lambda p, d, l, s, key: w_p(p, d, l, s, kod, rho_over_D, key)))(
        jnp.asarray(pts), jnp.asarray(dirs), jnp.asarray(ls), jnp.asarray(inside), keys)
    hu = jax.jit(jax.vmap(lambda p, d, l, pl, k, u: w_u(p, d, l, pl, k, f32(0.5), u)))(
        jnp.asarray(pts), jnp.asarray(dirs), jnp.asarray(ls), pool, k0, words[:, :w_u.bounce_loop.budget])
    return w_p, w_u, hp, hu, pool


def _assert_pairs_equal(hp, hu, pool, what):
    np.testing.assert_array_equal(np.asarray(hu.xy), np.asarray(hp.r), err_msg=f"{what}: end position")
    np.testing.assert_array_equal(np.asarray(hu.pool != pool), np.asarray(hp.crossed), err_msg=f"{what}: crossing")
    np.testing.assert_array_equal(np.asarray(hu.n_hits), np.asarray(hp.n_hits), err_msg=f"{what}: encounters")
    np.testing.assert_array_equal(np.asarray(hu.dlog_rho), np.asarray(hp.dlog_w), err_msg=f"{what}: contact")
    np.testing.assert_array_equal(np.asarray(hu.exhausted), np.asarray(hp.exhausted), err_msg=f"{what}: exhausted")


CELLS = {"sparse": lambda: (OUTER, CENTRES, L), "dense": _dense_cell, "gap": _gap_cell}


@pytest.mark.parametrize("kappa", [4e-3, 4e-2], ids=["kappa_moderate", "kappa_large"])
def test_a_plain_wall_is_the_plain_packings_wall_step_for_step(kappa):
    """6,000 paired steps over three cells of plain cylinders (sparse, dense with a 2 nm gap, two walls 0.05 R apart),
    the starts within two steps of a wall on both sides and uniform in the cell: the end position, the crossing, the
    encounters (reflections plus crossings) and the contact are bit-identical, with the derived budget (compiled) and at
    every prefix of the loop (a budget of one, two and three encounters, each primitive evaluated on its own), each
    prefix with its own words. At the large
    permeability some steps reject their first encounter and transmit at a later one, which a one-trial-per-step
    rule cannot do."""
    n_steps = n_later = n_cross = n_reject = 0
    for i, (name, make) in enumerate(CELLS.items()):
        radii, centres, Lc = make()
        plain = np.ones(len(radii), bool)
        w_p, w_u, hp, hu, pool = _pair(radii, centres, Lc, kappa, plain, 2000, seed=10 + i)
        assert w_u.bounce_loop.budget == w_p.bounce_loop.budget, f"{name}: the plain cell takes the plain packing's budget"
        assert w_u.n_cand == w_p.n_cand
        _assert_pairs_equal(hp, hu, pool, name)
        n_steps += len(pool)
        crossed = np.asarray(hp.crossed); n_cross += int(crossed.sum())
        for b in (1, 2, 3):
            with jax.disable_jit():                                      # each primitive as IEEE arithmetic: a loop of
                _, _, hp_b, hu_b, pool_b = _pair(radii, centres, Lc, kappa, plain, 2000, seed=10 + i, budget=b)
            # one iteration compiled whole lets the compiler fuse the two kernels' arithmetic differently (1 ulp)
            _assert_pairs_equal(hp_b, hu_b, pool_b, f"{name}, budget {b}")
        # the first encounter's own decision, on the full walk's first uniform: the loop stopped after one encounter
        with jax.disable_jit():
            _, _, _, hu_1, pool_1 = _pair(radii, centres, Lc, kappa, plain, 2000, seed=10 + i, budget=1,
                                          coins=w_p.bounce_loop.budget)
        hit1 = np.asarray(hu_1.n_hits) > 0
        first_in = np.asarray(hu_1.pool != pool_1)
        n_reject += int((hit1 & ~first_in).sum())
        n_later += int((hit1 & ~first_in & crossed).sum())          # rejected first, crossed after it
    assert n_steps >= 6000
    assert n_cross > 0 and n_reject > 0
    if kappa == 4e-2:
        assert n_later > 0, "no step transmitted at a later encounter after rejecting its first"


def test_a_plain_wall_beside_a_myelinated_cylinder_is_the_plain_packings_wall():
    """In a cell of myelinated and plain cylinders, a walker outside the sheaths meets a myelinated cylinder's
    outer wall, impermeable, as a reflecting disk: the steps that meet it and a plain wall, in either order, are the
    plain packing's steps on the same disks (the myelinated ones at zero permeability), bit for bit."""
    radii, centres, Lc = _dense_cell()
    plain = np.array([True, False, True, False, True, False])
    total = 0
    for kappa, seed in ((4e-3, 21), (4e-2, 22)):
        w_p, w_u, hp, hu, pool = _pair(radii, centres, Lc, kappa, plain, 3000, seed=seed, sheath=0.7,
                                       budget=None)
        assert w_u.bounce_loop.budget >= w_p.bounce_loop.budget
        _, _, hp, hu, pool = _pair(radii, centres, Lc, kappa, plain, 3000, seed=seed, sheath=0.7,
                                   budget=w_u.bounce_loop.budget)
        _assert_pairs_equal(hp, hu, pool, f"mixed, kappa {kappa}")
        total += len(pool)
        assert np.asarray(hp.crossed).any()
    assert total >= 4000


# ── the axial component of a step ───────────────────────────────────────────────────────────────────────────────────

DT_AXIAL = 1e-5


def _move(geo):
    from dmipy_sim.engine.physics import make_myelin_substep
    geo.count_walls = True
    try:
        sub = make_myelin_substep(geo, DT_AXIAL, rho_weights=jnp.full((geo.N_max, 4), 1e5, jnp.float32))
    finally:
        geo.count_walls = False
    return sub, jax.jit(jax.vmap(sub.move))


def test_negating_the_axial_step_changes_nothing_in_plane_and_negates_the_axial_displacement():
    """6,000 paired single steps on a cell of myelinated and plain cylinders, every pool started in, a diffusing
    sheath: the step ``(x, y, z)`` and ``(x, y, -z)`` give the same in-plane end, pool, contact channels, surface
    weight and encounters, bit for bit, and each moves the axial coordinate by its own ``z``. The control shears the
    in-plane step by the axial component; the same comparison then fails on most pairs."""
    geo = _cell([0.7, 1.0, 0.7, 1.0], compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=D), extra=Pool(D=D)),
                kappa_inner=4e-3, kappa_outer=4e-3)
    sub, move = _move(geo)
    n = 6000
    rng = np.random.default_rng(3)
    r = np.zeros((n, 3), np.float32)
    r[:, :2] = rng.uniform(-L / 2, L / 2, (n, 2))
    r[: n // 2, 2] = rng.normal(0.0, 1e-6, n // 2)
    comp = jnp.asarray(geo.classify_positions_exact(r)).astype(jnp.int32)
    h = float(np.sqrt(6 * D * DT_AXIAL))                                # the longest step the kernel is built for
    th = rng.uniform(0, 2 * np.pi, n)
    s = np.stack([np.cos(th), np.sin(th), rng.choice([-1.0, 1.0], n)], 1) * (h * np.sqrt(rng.uniform(0, 0.5, (n, 1))))
    s = s.astype(np.float32)
    u = jnp.asarray(rng.uniform(0, 1, n), jnp.float32)
    us = jnp.asarray(rng.uniform(0, 1, (n, sub.bounce_loop.budget)), jnp.float32)
    flip = np.array([1, 1, -1], np.float32)

    def run(steps):
        return move(jnp.asarray(r), jnp.asarray(steps), comp, u, us)

    a, b = run(s), run(s * flip)
    pools = np.asarray(geo.pool_of(comp))
    assert set(np.unique(pools)) == {0, 1, 2} and (np.asarray(a[4][0]) > 0).sum() > 500   # every pool; walls met
    np.testing.assert_array_equal(np.asarray(a[0])[:, :2], np.asarray(b[0])[:, :2])
    for x, y in zip(a[1:4], b[1:4]):                                     # pool, contact channels, surface weight
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    for x, y in zip(a[4], b[4]):                                         # encounters, crossings, exhaustion
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    np.testing.assert_array_equal(np.asarray(a[0])[:, 2], r[:, 2] + s[:, 2])
    np.testing.assert_array_equal(np.asarray(b[0])[:, 2], r[:, 2] + (s * flip)[:, 2])
    z0 = slice(n // 2, n)                                                # from z = 0 the displacement negates exactly
    np.testing.assert_array_equal(np.asarray(a[0])[z0, 2], -np.asarray(b[0])[z0, 2])

    def sheared(steps):
        out = steps.copy()
        out[:, 0] += 0.5 * steps[:, 2]
        return out

    c, e = run(sheared(s)), run(sheared(s * flip))
    differs = np.any(np.asarray(c[0])[:, :2] != np.asarray(e[0])[:, :2], axis=1)
    assert differs.mean() > 0.9, "the control (a sheared in-plane step) must fail the comparison"


# ── the walk accumulates the continuous position ────────────────────────────────────────────────────────────────────

def test_a_walker_crossing_the_cell_boundary_keeps_the_displacement_of_its_steps():
    """The step folds the in-plane position into the cell; the walk accumulates the continuous one. Every recorded
    block increment is a short continuous move (never a jump across the cell), the displacement is their sum, and
    walkers that crossed the boundary have a displacement the folded difference of their in-cell positions misses."""
    from dmipy_sim.engine.core import _walk_geometry
    geo = _cell([0.7, 1.0, 0.7, 1.0], kappa_outer=[0.0, 4e-5, 0.0, 4e-5], seed_pools=("extra",))
    n = 256
    w = _walk_geometry(n, D, geo, 20e-3, 5e-5, seed=2, K=4, require_gpu=False, raw_subset=n)
    raw = np.asarray(w.raw_positions, np.float64)                        # (n, blocks + 1, 3)
    inc = np.diff(raw, axis=1)[..., :2]                                  # 0.45 um rms per axis; a fold would be ~ L
    assert np.abs(inc).max() < 0.5 * L, "a block increment jumped across the cell"
    disp = np.asarray(w.position_coeffs, np.float64)[:, 0, 1, :2]        # the walk's exact displacement
    np.testing.assert_allclose(disp, inc.sum(axis=1), rtol=0, atol=1e-10)       # float32 rounding of ~1e-12
    np.testing.assert_allclose(np.asarray(w.position_coeffs, np.float64)[:, 0, 0, :2], raw[:, 0, :2], atol=1e-10)
    fold = lambda x: (x + L / 2) % L - L / 2
    folded = fold(raw[:, -1, :2]) - fold(raw[:, 0, :2])
    assert (np.abs(raw[:, 0, :2]) <= L / 2).all()                       # the walk starts in the cell
    crossed = (np.abs(raw[:, -1, :2]) > L / 2).any(axis=1)              # and these end outside it
    assert crossed.sum() > 20, "too few walkers crossed the cell boundary for the check to resolve"
    assert (np.abs(folded[crossed] - disp[crossed]).max(axis=1) > 0.5 * L).all()


# ── seeding without the sheaths ─────────────────────────────────────────────────────────────────────────────────────

def test_no_walker_starts_in_a_sheath_when_the_sheath_is_not_seeded():
    """``seed_pools=("extra", "intra")`` places the walkers by area among the lumens and the extra pool; with the
    myelinated cylinders impermeable no walker is ever in a sheath, in the walk and in the forward signal's path."""
    from dmipy_replay import pgse
    from dmipy_sim.engine._fused import simulate_fused
    from dmipy_sim.engine.core import _walk_geometry
    geo = _cell([0.7, 1.0, 0.7, 1.0], kappa_outer=[0.0, 4e-5, 0.0, 4e-5], seed_pools=("extra", "intra"))
    r0 = np.asarray(geo.init_positions(4000, jax.random.PRNGKey(0)))
    pools = np.asarray(geo.pool_of(geo._init_compartments))
    assert (pools != 2).all() and (pools == 1).sum() > 500 and (pools == 0).sum() > 500
    np.testing.assert_array_equal(np.asarray(geo.pool_of(geo.classify_positions_exact(r0))), pools)
    w = _walk_geometry(500, D, geo, 4e-3, 5e-5, seed=3, K=8, require_gpu=False, raw_subset=500)
    assert (np.asarray(w.raw_compartment) != 2).all()
    assert w.work["start"]["start_law"] == "seeded" and w.work["start"]["reachable_pools_seeded"] is True
    assert w.work["start"]["spatial_equilibrium"] is None                # the unseeded sheaths are sealed: reachability only
    assert (np.asarray(w.raw_compartment) != np.asarray(w.raw_compartment)[:, :1]).any(), "the plain walls exchange"
    wf = pgse([[1, 0, 0]], 2e-3, 8e-3, bvalues=[1e9], n_t=50, slew_rate=np.inf)
    out = simulate_fused(500, waveform=wf, geometry=geo, seed=3, require_gpu=False, return_compartments="full")
    assert (np.asarray(out[-1]) != 2).all() and (np.asarray(out[-2]) != 2).all()
    many = PackedMyelinatedCylinders(np.full(300, 0.1e-6), 1.0, np.stack(np.meshgrid(np.arange(15), np.arange(20)), -1)
                                     .reshape(-1, 2) * 0.5e-6 - 4.75e-6, 10e-6, N_max=300, compartments=COMPS,
                                     seed_pools=("intra",))
    many.init_positions(4096, jax.random.PRNGKey(1))                     # 300 equal lumens: whole counts, none negative
    assert (np.asarray(many.pool_of(many._init_compartments)) == 1).all() and len(many._init_compartments) == 4096
    default = _cell([0.7, 1.0, 0.7, 1.0])                  # the default seeds every pool that holds water, by area
    default.init_positions(4000, jax.random.PRNGKey(0))
    assert (np.asarray(default.pool_of(default._init_compartments)) == 2).sum() > 100


def test_a_position_is_classified_into_the_cylinder_whose_wall_holds_it():
    """Cylinders of unequal radii: a point inside a small cylinder can lie nearer the centre of a larger neighbour;
    the label is the cylinder whose outer wall holds the point (the wall kernel's rule), never the nearest centre."""
    radii = np.array([1.0e-6, 0.8e-6, 1.2e-6, 0.9e-6])
    c, Lc, _ = pack_cylinders(radii, target_vf=0.45, seed=3)
    for g in (np.ones(4), np.full(4, 0.7)):
        geo = PackedMyelinatedCylinders(radii * g, g, c, Lc, N_max=4, compartments=COMPS)
        p = np.zeros((200_000, 3), np.float32)
        p[:, :2] = np.random.default_rng(0).uniform(-Lc / 2, Lc / 2, (200_000, 2))
        q = p[:, None, :2] - c[None]
        q -= Lc * np.round(q / Lc)
        inside = np.hypot(q[..., 0], q[..., 1]) < radii
        truth = np.where(inside.any(1), np.argmax(inside, 1) + 1, 0)
        got = np.asarray(geo.classify_positions_exact(p))
        lumen_or_sheath = np.where(got > 4, got - 4, got)                   # the cylinder, either pool
        near_wall = (np.abs(np.hypot(q[..., 0], q[..., 1]) - radii) < 1e-12).any(1)
        assert (lumen_or_sheath[~near_wall] == truth[~near_wall]).all()


# ── a spec states the seeded pools ──────────────────────────────────────────────────────────────────────────────────

DRY = Compartments(intra=Pool(D=D), myelin=Pool(D=0.0, water_fraction=0.0), extra=Pool(D=D))
MIXED, PLAIN = [0.7, 1.0, 0.7, 1.0], [1.0] * 4


def _start_pools(geo, n=4000, key=0):
    """The start pool of each of ``n`` walkers placed with ``PRNGKey(key)``, and the start positions. The start labels
    are the cell's private ``_init_compartments``, read here on purpose: they are what ``init_positions`` placed."""
    r0 = np.asarray(geo.init_positions(n, jax.random.PRNGKey(key)))
    return np.asarray(geo.pool_of(geo._init_compartments)), r0


def test_a_cell_with_a_dry_sheath_and_its_spec_seed_no_sheath():
    """Exact counts of the walkers that start in a sheath (pool 2), ``init_positions(4000, PRNGKey(0))``: the cell
    seeded without its sheaths, the same cell rebuilt from its spec and the default cell, each with a dry sheath; and
    the default cell with a sheath that holds water, which seeds it by area."""
    from dmipy_sim.spec import geometry_from_spec
    a = _cell(MIXED, compartments=DRY, seed_pools=("extra", "intra"))
    b = geometry_from_spec(a.spec)
    c = _cell(MIXED, compartments=DRY)
    assert [int((_start_pools(g)[0] == 2).sum()) for g in (a, b, c)] == [0, 0, 0]
    assert a.spec.seeding.pools == b.spec.seeding.pools == c.spec.seeding.pools == [0, 1]
    assert np.bincount(_start_pools(c)[0], minlength=3).tolist() == [2115, 1885, 0]
    wet = _cell(MIXED)
    assert np.bincount(_start_pools(wet)[0], minlength=3).tolist() == [1756, 1546, 698]
    assert wet.spec.seeding.pools == [0, 1, 2]


#: (g-ratios, compartments, seed_pools): the cells whose spec must build them back, start for start
ROUND_TRIP = [
    (MIXED, COMPS, None), (MIXED, DRY, None), (PLAIN, COMPS, None), (PLAIN, DRY, None), (G_ALL, COMPS, None),
    (G_ALL, DRY, None),
    (MIXED, COMPS, ("extra",)), (MIXED, COMPS, ("intra",)), (MIXED, COMPS, ("extra", "intra")),
    (MIXED, COMPS, ("myelin",)), (MIXED, COMPS, ("extra", "intra", "myelin")),
    (MIXED, DRY, ("extra",)), (MIXED, DRY, ("intra",)), (MIXED, DRY, ("extra", "intra")),
    (G_ALL, DRY, ("intra",)), (PLAIN, COMPS, ("extra",)),
]


@pytest.mark.parametrize("g, comps, seed_pools", ROUND_TRIP)
def test_a_cell_built_from_its_spec_seeds_the_pools_the_cell_seeds(g, comps, seed_pools):
    from dmipy_sim.spec import geometry_from_spec
    cell = _cell(g, compartments=comps, seed_pools=seed_pools)
    spec = cell.spec
    assert spec.seeding.pools == [i for i, n in enumerate(("extra", "intra", "myelin")) if n in cell.seeded_pools]
    back = geometry_from_spec(spec)
    assert back.seed_pools == cell.seed_pools and back.seeded_pools == cell.seeded_pools
    assert back.spec.to_dict() == spec.to_dict()
    order = np.argsort(np.asarray(g) == 1.0, kind="stable")             # the spec's order: myelinated cylinders first
    ordered = _cell(np.asarray(g)[order], order=order, compartments=comps, seed_pools=seed_pools)
    pools, r0 = _start_pools(ordered)
    pools_back, r0_back = _start_pools(back)
    np.testing.assert_array_equal(pools_back, pools)
    np.testing.assert_array_equal(r0_back, r0)
    assert set(np.unique(pools)) <= {("extra", "intra", "myelin").index(n) for n in cell.seeded_pools}


def test_naming_every_pool_that_holds_water_is_the_default_seeding():
    assert _cell(MIXED, seed_pools=("myelin", "extra", "intra")).seed_pools is None
    assert _cell(MIXED, compartments=DRY, seed_pools=("intra", "extra")).seed_pools is None
    assert _cell(MIXED, compartments=DRY).seeded_pools == ("extra", "intra")


def test_a_seeded_pool_that_holds_no_water_is_refused_by_name():
    with pytest.raises(ValueError, match="pool 'myelin' is seeded but has water_fraction 0"):
        _cell(MIXED, compartments=DRY, seed_pools=("extra", "myelin"))


def test_a_spec_seeding_a_pool_the_cell_cannot_seed_is_refused_by_name():
    """The refusals of a spec's seeding that remain: a pool that holds no water and an empty or out-of-range list (the
    format's validation), and seeded pools of no area in the cell (the class's)."""
    import dataclasses
    from dmipy_sim.spec import geometry_from_spec
    from dmipy_replay.spec.substrate import SpecError
    spec = _cell(MIXED, compartments=DRY).spec
    for pools, what in (([0, 1, 2], "is seeded but has water_fraction 0"), ([], "must be non-empty pool ids"),
                        ([0, 3], "must be non-empty pool ids")):
        bad = dataclasses.replace(spec, seeding=dataclasses.replace(spec.seeding, pools=pools))
        with pytest.raises(SpecError, match=what):
            geometry_from_spec(bad)
    four = dataclasses.replace(spec, pools=list(spec.pools) + [dataclasses.replace(spec.pools[1], id=3, name="glia")],
                               seeding=dataclasses.replace(spec.seeding, pools=[0, 3]))
    with pytest.raises(SpecError, match="no geometry matches walls"):  # a pool that is not one of the cell's
        geometry_from_spec(four)
    plain = _cell(PLAIN, seed_pools=("myelin",))                        # the sheaths of plain cylinders have no area
    with pytest.raises(ValueError, match="hold no pool of positive area"):
        plain.init_positions(64, jax.random.PRNGKey(0))


@pytest.mark.parametrize("comps, seed_pools", [(DRY, ("extra", "intra")), (DRY, None), (COMPS, ("intra",))])
def test_a_walk_through_the_spec_seeds_the_pools_the_cell_seeds(comps, seed_pools):
    """``walk(cell)`` reduces the cell to its spec and walks the cell built from it, with the field of its sheaths (the
    myelin pool is a field source): its walkers start in the pools the cell seeds, as many in each as the walk's
    placement (``seed_walkers``) puts there on the cell itself; so does the cell walked as itself with the field read in
    the walk. No walker starts in a sheath: it holds no water, or ``seed_pools`` leaves it out."""
    from dmipy_sim import walk
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from tests._envelope import walk_envelope
    cell = _cell(MIXED, compartments=comps, seed_pools=seed_pools)
    from dmipy_sim.engine.physics import seed_walkers
    labels = seed_walkers(cell, 64, 1)[3]                                 # the walk's own placement on the cell itself
    want = np.bincount(np.asarray(cell.pool_of(labels)), minlength=3).tolist()
    seeded = {("extra", "intra", "myelin").index(n) for n in cell.seeded_pools}
    assert {i for i, c in enumerate(want) if c} <= seeded and want[2] == 0
    assert cell.spec.field_source_pools                                   # the walk reads the sheaths' field
    w = walk(cell, 64, 1e-3, envelope=walk_envelope(of=cell), seed=1, require_gpu=False, raw_subset=64)
    assert w.field_coeffs is not None
    assert np.bincount(np.asarray(w.compartment), minlength=3).tolist() == want
    assert np.bincount(np.asarray(w.raw_compartment)[:, 0], minlength=3).tolist() == want
    f = _walk_geometry(64, D, cell, 1e-3, 2.5e-4, seed=1, K=4, require_gpu=False, raw_subset=64,
                       field_basis=HollowCylinderField.of(cell), K_c3=4, field_read_interval=1.25e-4)
    assert np.bincount(np.asarray(f.compartment), minlength=3).tolist() == want


KIN = [4e-5, 0.0, 4e-5, 0.0]                                             # the axolemma of the myelinated cylinders


@pytest.mark.parametrize("comps, seed_pools, kappa_inner, kappa_outer, stationary", [
    (COMPS, None, KIN, 4e-5, True),                                       # every pool seeded
    (DRY, None, 0.0, [0.0, 4e-5, 0.0, 4e-5], True),                     # a dry sheath unseeded, sealed
    (DRY, None, KIN, 4e-5, False),                                        # a dry sheath unseeded behind open faces fills
    (COMPS, ("extra", "intra"), 0.0, [0.0, 4e-5, 0.0, 4e-5], True),      # a wet sheath unseeded, sealed
    (COMPS, ("extra", "intra"), 0.0, 4e-5, False),                        # a wet sheath unseeded behind its open face
    (COMPS, ("extra", "intra"), [4e-5, 0.0, 0.0, 0.0], 0.0, False),       # one cylinder's open axolemma is enough
    (COMPS, ("intra",), KIN, [0.0, 0.0, 0.0, 0.0], False),               # lumen -> sheath reachable, sheath wet
    (COMPS, ("intra",), 0.0, [4e-5, 0.0, 4e-5, 0.0], True),              # sheaths sealed inside, plain walls sealed
    (COMPS, ("intra",), 0.0, [0.0, 4e-5, 0.0, 0.0], False),              # a plain wall opens the extra pool
])
def test_the_start_record_states_whether_the_placement_is_the_stationary_law(comps, seed_pools, kappa_inner,
                                                                             kappa_outer, stationary):
    """The placement is uniform over the seeded pools. The start record names its law (``start_law="seeded"``) and
    records the reachability check under its own name: every pool that is not seeded is sealed from every seeded pool
    (each face read per cylinder; a dry pool behind an open face fills like any other) exactly when ``stationary``.
    It never claims ``spatial_equilibrium: true`` from reachability alone -- in exact geometry the seeded law is not
    stationary -- so a reachable-only placement is not established, and a placement that leaves a reachable pool empty
    is out of equilibrium."""
    from dmipy_sim.engine import physics
    geo = _cell(MIXED, compartments=comps, seed_pools=seed_pools, kappa_inner=kappa_inner, kappa_outer=kappa_outer)
    assert geo.placement_is_stationary is stationary
    start = physics.start_record(geo, False, D, 5e-6)
    assert start["start_law"] == "seeded" and start["reachable_pools_seeded"] is stationary
    assert start["spatial_equilibrium"] is (None if stationary else False)
    assert start["start_law_tv_bound"] is None
    assert start["transient_coefficient"] == physics.TRANSIENT_COEFFICIENT
    read = physics.start_error(start, D, 5e-6, 1e-3)
    if stationary:
        # reachability only: the read's start term is unchanged from before the start law was named, when this
        # record stated spatial_equilibrium: true
        assert read == dict(relative_error=0.0, flag=None)
    else:
        assert read["flag"] == physics.START_OUT_OF_EQUILIBRIUM
        assert read["relative_error"] == pytest.approx(physics.transient_error(D, 5e-6, 1e-3))
