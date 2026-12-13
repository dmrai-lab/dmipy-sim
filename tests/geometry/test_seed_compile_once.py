"""The seedings' side pins compile once and place every walker where the reference commit placed it.

A placement of a mixed-cylinder cell ran its side pins (``myelin._pin_seeds``, ``packed._seed_keep_side``) as eager JAX
over batches whose sizes are drawn, so every call met new shapes and compiled every primitive again: about 22 s a
placement of 10,240 walkers, 11 of 12 profile samples in the compiler. The pins now pad their batches to one shape
(:func:`~dmipy_sim.geometry.base.seed_rows`), and the object searches (``_inside_any``, ``_nearest_wall``) test the
objects near a point instead of every object, in the same arithmetic.

What these tests hold, and what a cheaper check would miss:

* ``test_*_equal_the_pins_code``: the new pins against the code of the reference commit (dmipy-sim 7f3bb9c21597, copied
  verbatim below), bit for bit, on points set on and within float32 ulps of the walls, at the cell's edges, on ties
  between two walls and far from every wall (the search's fallback). A statistical check (every walker in its pool)
  passes a pin that moves a corrected walker by an ulp; only the bits see that.
* ``test_a_nudge_one_ulp_off_is_caught``: the planted defects (the nudge one float32 ulp up, and a
  ``nudge * (1 + 1e-7)``) change the bits, so the comparison has teeth. At a production nudge (``1e-4 R``) one ulp of
  the nudge is below the float32 resolution of ``R - nudge`` and moves no walker; the test's nudge is ``R / 2``.
* ``test_plan_triples_place_the_pins_bits``: whole placements (``WalkContext.place``'s path: three seedings of 4096
  walkers each) for six (seed, n, first walker) triples in each of two seed sets, with JAX's 64-bit mode off and on, against
  the sha256 the pin placed on this test's cell (recorded with the reference commit's tree).
* ``test_a_placement_compiles_its_pins_once``: five placements; the pins compile on the first seeding only.

Measured on an AMD Ryzen 7 PRO 8700GE, 2 cores of a loaded host): about 25 s for the file, most of it the
pin's own code compiling per shape.
"""
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dmipy_sim.compartments import Compartments, Pool
from dmipy_sim.geometry import PackedMyelinatedCylinders, myelin, packed
from dmipy_sim.geometry._boundary import keep_side_radial
from dmipy_sim.geometry.base import placement
from dmipy_sim.geometry.myelin import pin_to_pool
from dmipy_sim.engine.physics import seed_keys


# ── the reference commit (dmipy-sim 7f3bb9c21597), verbatim ────────────────────────────────────────────────────────────────
def _pin_seeds_at_pin(xy, centers, L, R_in, R_out, pool, nudge):
    f32 = jnp.float32

    def _one(p, c, ri, ro, pl):
        q = p - c
        if L is not None:
            q = q - f32(L) * jnp.floor(q / f32(L) + f32(0.5))
        return pin_to_pool(p, q, ri, ro, pl, f32(nudge))

    return np.asarray(jax.vmap(_one)(jnp.asarray(xy, f32), jnp.asarray(centers, f32), jnp.asarray(R_in, f32),
                                     jnp.asarray(R_out, f32), jnp.asarray(pool, jnp.int32)))


def _seed_keep_side_at_pin(pts, L, radii, centers, want_inside):
    L_j, radii_j, centers_j = jnp.float32(L), jnp.asarray(radii, jnp.float32), jnp.asarray(centers, jnp.float32)
    nudge = jnp.float32(1e-4 * float(np.min(radii)))

    def _one(p):
        q = p[None, :] - centers_j
        q = q - L_j * jnp.round(q / L_j)                        # minimum-image
        d2 = jnp.sum(q * q, axis=-1)
        k = jnp.argmin(jnp.sqrt(d2) - radii_j)                  # nearest wall
        p_out, _ = keep_side_radial(p, q[k], radii_j[k], want_inside, nudge)
        return p_out

    return np.asarray(jax.vmap(_one)(jnp.asarray(pts)))


def _inside_any_at_pin(pts, L, radii, centers):
    inside = np.zeros(len(pts), dtype=bool)
    for k in range(len(radii)):
        dq = pts - centers[k]
        dq -= L * np.round(dq / L)   # minimum-image
        inside |= np.sum(dq ** 2, axis=1) < radii[k] ** 2
    return inside


# ── inputs ───────────────────────────────────────────────────────────────────────────────────────────────────────────
D = 2e-9
COMPS = Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D))


def mixed_cell():
    """A periodic cell of 256 cylinders on a jittered 16 x 16 lattice (2.5 um apart, outer radii 0.6-1.0 um), three in
    four sheathed (g 0.6-0.8) and the rest plain: the mixed-cylinder family's kinds of wall, small."""
    rng = np.random.default_rng(946)
    s, n = 2.5e-6, 16
    L = n * s
    grid = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2)
    centers = (grid + 0.5) * s - L / 2 + rng.uniform(-0.08 * s, 0.08 * s, (n * n, 2))
    outer = rng.uniform(0.6e-6, 1.0e-6, n * n)
    g = np.where(rng.uniform(size=n * n) < 0.75, rng.uniform(0.6, 0.8, n * n), 1.0)
    return PackedMyelinatedCylinders(outer * g, g, centers, L, N_max=n * n, compartments=COMPS)


def _near_walls(rng, centers, radii, n, spread):
    """``n`` float64 points at ``radius * (1 + d)`` from a random object's centre, ``d`` within ``spread`` (a few float32
    ulps when small), every third on the wall exactly; the object's index with them."""
    k = rng.integers(0, len(radii), n)
    ndim = centers.shape[1]
    u = rng.standard_normal((n, ndim))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    d = rng.uniform(-spread, spread, n)
    d[::3] = 0.0
    return centers[k] + u * (radii[k] * (1.0 + d))[:, None], k


def _packs(ndim):
    """``(name, L, radii, centers, extra points)``: a dense pack; a clustered one (the objects in one corner, so most
    points have none in the grid cells around them: the search over every object); one of two objects (a grid under
    three cells: every object searched); and a lattice of equal objects symmetric about the origin, with points on
    its mirror planes, whose wall gaps to two objects tie exactly (the first object wins)."""
    rng = np.random.default_rng(ndim)
    out = []
    for name, n, L, box, r in (("dense", 64, 20e-6, 1.0, (0.6e-6, 1.1e-6)), ("clustered", 30, 60e-6, 0.25, (0.5e-6, 1.0e-6)),
                               ("two", 2, 8e-6, 1.0, (1.0e-6, 1.0e-6))):
        side = int(np.ceil(n ** (1.0 / ndim)))
        grid = np.stack(np.meshgrid(*[np.arange(side)] * ndim, indexing="ij"), -1).reshape(-1, ndim)[:n]
        s = box * L / side
        centers = (grid + 0.5) * s - L / 2 + rng.uniform(-0.1 * s, 0.1 * s, (n, ndim))
        centers[0] = L / 2 - 0.3e-6                                  # an object across the cell's edge
        out.append((name, L, rng.uniform(*r, n), centers, np.zeros((0, ndim))))
    s = 4e-6
    grid = np.stack(np.meshgrid(*[np.arange(4)] * ndim, indexing="ij"), -1).reshape(-1, ndim)
    ties = rng.uniform(-2 * s, 2 * s, (400, ndim))
    ties[:200, 0] = 0.0
    ties[200:, 1] = 0.0
    out.append(("ties", 4 * s, np.full(len(grid), 1e-6), (grid - 1.5) * s, ties))
    return out


@pytest.fixture(params=[False, True], ids=["x64-off", "x64-on"])
def mode(request):
    if request.param:
        request.getfixturevalue("x64")
    return request.param


def _pin_inputs(rng, n=3000, nudge_frac=1e-4):
    cell = mixed_cell()
    N = cell.N_actual
    inner, outer, centers = cell._inner_radii_np[:N], cell._outer_radii_np[:N], cell._centers_np[:N]
    pool = rng.integers(0, 3, n)
    xy_in, k_in = _near_walls(rng, centers, inner, n // 2, 4e-7)
    xy_out, k_out = _near_walls(rng, centers, outer, n - n // 2, 4e-7)
    xy, k = np.concatenate([xy_in, xy_out]), np.concatenate([k_in, k_out])
    xy = (xy + cell._L_float / 2) % cell._L_float - cell._L_float / 2      # wrapped: the minimum image matters
    return xy.astype(np.float32), centers[k], cell._L_float, inner[k], outer[k], pool, float(nudge_frac * inner.min())


def _bits_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# ── the tests ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_pin_seeds_equal_the_pins_code(mode):
    rng = np.random.default_rng(1)
    xy, c, L, ri, ro, pool, nudge = _pin_inputs(rng)
    for args in ((xy, c, L, ri, ro, pool, nudge),                                      # the periodic cell
                 (xy[:1777], np.zeros((1777, 2)), None, ri[:1777], ro[:1777], pool[:1777], nudge)):   # no cell
        new, ref = myelin._pin_seeds(*args), _pin_seeds_at_pin(*args)
        assert not _bits_equal(ref, args[0]), "the inputs pin no point: the comparison would hold nothing"
        assert _bits_equal(new, ref)


@pytest.mark.parametrize("ndim", [2, 3])
def test_seed_keep_side_equals_the_pins_code(mode, ndim):
    rng = np.random.default_rng(10 + ndim)
    for name, L, radii, centers, extra in _packs(ndim):
        near, _ = _near_walls(rng, centers, radii, 1500, 4e-7)
        anywhere = rng.uniform(-L / 2, L / 2, (500, ndim))
        pts = np.concatenate([near, anywhere, extra])
        pts = ((pts + L / 2) % L - L / 2).astype(np.float32)
        for want_inside in (True, False):
            new = packed._seed_keep_side(pts, L, radii, centers, want_inside)
            ref = _seed_keep_side_at_pin(pts, L, radii, centers, want_inside)
            assert not _bits_equal(ref, pts), f"{name}: the inputs pin no point"
            assert _bits_equal(new, ref), f"{name} ({ndim}-D, want_inside={want_inside})"


@pytest.mark.parametrize("ndim", [2, 3])
def test_inside_any_equals_the_pins_code(ndim):
    rng = np.random.default_rng(20 + ndim)
    for name, L, radii, centers, _ in _packs(ndim):
        near, _ = _near_walls(rng, centers, radii, 3000, 1e-12)           # within float64 ulps of a wall
        pts = np.concatenate([near, rng.uniform(-L / 2, L / 2, (3000, ndim))])
        pts = (pts + L / 2) % L - L / 2
        for r, c in ((radii, centers), (radii.astype(np.float32), centers.astype(np.float32))):
            got, ref = packed._inside_any(pts, L, r, c), _inside_any_at_pin(pts, L, r, c)
            assert ref.any() and not ref.all(), f"{name}: the inputs test no boundary"
            assert np.array_equal(got, ref), f"{name} ({ndim}-D, {r.dtype})"


def test_a_nudge_one_ulp_off_is_caught():
    rng = np.random.default_rng(2)
    xy, c, L, ri, ro, pool, _ = _pin_inputs(rng)
    nudge = float(np.float32(0.5 * ri.min()))
    ref = _pin_seeds_at_pin(xy, c, L, ri, ro, pool, nudge)
    assert _bits_equal(myelin._pin_seeds(xy, c, L, ri, ro, pool, nudge), ref)
    one_ulp = float(np.nextafter(np.float32(nudge), np.float32(1)))
    for planted in (one_ulp, nudge * (1 + 1e-7)):                     # one float32 ulp up; a relative 1e-7 change
        assert not _bits_equal(myelin._pin_seeds(xy, c, L, ri, ro, pool, planted), ref), planted


#: Six (seed, n, first walker) triples in each of two sets of fixed 64-bit seeds (10,240 walkers, first walker 0 each).
PLAN_TRIPLES = {
    "set-a": [(2876268386873479541, 10240, 0), (4116796360808799121, 10240, 0), (6257950015361326409, 10240, 0),
            (3995527547259267916, 10240, 0), (5608198505700495245, 10240, 0), (5041457052702447034, 10240, 0)],
    "set-b": [(7989706218781590075, 10240, 0), (2725379056696084959, 10240, 0), (7290506786158600613, 10240, 0),
                   (5668222025196630709, 10240, 0), (9222453931871337242, 10240, 0), (3239702745193725895, 10240, 0)],
}
#: The sha256 of each triple's starts on :func:`mixed_cell` as the pin (dmipy-sim 7f3bb9c21597) placed them, recorded on
#: the reference commit's tree; the same with JAX's 64-bit mode off and on (the seeding states every dtype).
PIN_SHA256 = {
    "set-a": [
        "578d1bb54fca812ffa8a702abe181003403e53c0e5ca0fab461bd6119ff402b1",
        "9de9e32766f1f93778a21f041d08bc14b799b658c19be18bb6b64aa2942acd52",
        "560a6ce4334ad97591f32cbcf1249b03b70d996840257b5c28afba82b5a136ea",
        "11350f05f94c19a70fd9ee667bbc38d610ef456b0bab7316eed609e8c5faffb9",
        "fd8810a44ca7ae28e8556a9c7645fe546efbf55c81804fad3ead3345f3bfa49a",
        "9734859bb8252e6360a6d726b1e00723fb9aad8aa68471bf4a9a26a704649eca",
    ],
    "set-b": [
        "827a7a9413a301dd28cfbcc4ffb5f818337cd3105d41b1580d5b8404b008895d",
        "66a75da25ea94f2191cbd206124646c28263feb154141b4ab3f727d43b11a881",
        "582cfc0f45c31516eed78508e9d7157857e4234174f94b1ffdd357e1003b0512",
        "de12ab09be33873fa72a21d1bd20c793e0f072c97324247e0fbe01902326b2a8",
        "a3245558be0fdcf909bdf95c7755c67fcca580be769917a67ca7492165ff05e7",
        "ae0f87747389a6206443bed092e4007daa48b1ae1c275a070209a3b0ed1730d6",
    ],
}


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()


def place_triples():
    """``{plan: [sha256 of the starts]}`` of :data:`PLAN_TRIPLES` on :func:`mixed_cell`, by ``WalkContext.place``'s
    path: :func:`~dmipy_sim.geometry.base.placement` of the triple's walkers under the seed's placement key."""
    cell = mixed_cell()
    return {plan: [_sha(placement(cell, n, seed_keys(seed)[1], first)[0]) for seed, n, first in triples]
            for plan, triples in PLAN_TRIPLES.items()}


def test_plan_triples_place_the_pins_bits(mode):
    assert place_triples() == PIN_SHA256


def test_a_placement_compiles_its_pins_once():
    lowered = []

    def listen(event, secs, **kw):                # every program lowered for compilation, the disk cache or not
        if event == "/jax/core/compile/jaxpr_to_mlir_module_duration":
            lowered.append(secs)
    per_call = {"_pin_seeds": [], "_seed_keep_side": []}

    def counted(mod, name):
        inner = getattr(mod, name)

        def wrapper(*a, **kw):
            n0 = len(lowered)
            out = inner(*a, **kw)
            per_call[name].append(len(lowered) - n0)
            return out
        return wrapper

    cell = mixed_cell()
    mp = pytest.MonkeyPatch()
    jax.monitoring.register_event_duration_secs_listener(listen)
    try:
        mp.setattr(myelin, "_pin_seeds", counted(myelin, "_pin_seeds"))
        mp.setattr(packed, "_seed_keep_side", counted(packed, "_seed_keep_side"))
        jax.clear_caches()                    # what an earlier test compiled would hide the first seeding's compiles
        for seed, n, first in PLAN_TRIPLES["set-a"][:5]:
            placement(cell, n, seed_keys(seed)[1], first)
    finally:
        mp.undo()
        jax.monitoring.unregister_event_duration_listener(listen)
    for name, counts in per_call.items():
        assert len(counts) == 15, f"{name}: {len(counts)} calls for five placements of three seedings each"
        assert counts[0] > 0, f"{name}: the first seeding compiled nothing (the count would hold nothing)"
        assert counts[1:] == [0] * 14, f"{name} compiled again after its first call: {counts}"
