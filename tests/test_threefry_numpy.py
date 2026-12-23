"""The key derivation a native walk makes in NumPy is JAX's, bit for bit.

``dmipy_sim._threefry`` reproduces JAX's partitionable threefry (split, fold_in, random bits, randint, permutation) so
the walk a native backend takes derives its walkers' keys, its placement keys and its placement without importing JAX;
the seeding's float32 corrections have NumPy twins held to the eager JAX operations they replace."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from dmipy_sim import Compartments, Pool, _threefry as tf
from dmipy_sim._random import seed_key
from dmipy_sim.engine import physics
from dmipy_sim.geometry import PackedMyelinatedCylinders
from dmipy_sim.geometry._boundary import keep_side_radial, keep_side_radial_host
from dmipy_sim.geometry.base import placement, placement_seed
from dmipy_sim.geometry.myelin import _pin_seeds, _pin_seeds_host

SEEDS = [0, 1, 5, 2**31, 2**32 + 7, 2**63 + 12345, 2**64 - 1]


def test_numpy_threefry_is_available_for_the_default_jax_configuration():
    assert tf.available() == bool(jax.config.jax_threefry_partitionable)


@pytest.mark.parametrize("seed", SEEDS)
def test_keys_are_jax_keys(seed):
    k = np.asarray(seed_key(seed))
    jk = jnp.asarray(k)
    np.testing.assert_array_equal(tf.seed_key(seed), k)
    np.testing.assert_array_equal(tf.split(k), np.asarray(jax.random.split(jk)))
    np.testing.assert_array_equal(tf.split(k, 5), np.asarray(jax.random.split(jk, 5)))
    for d in (0, 1, 7, 2**31, 2**32 - 1):
        np.testing.assert_array_equal(tf.fold_in(k, d), np.asarray(jax.random.fold_in(jk, d)))
    idx = np.array([0, 1, 2, 99999, 2**32 - 1], np.uint32)
    ref = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(jk, jnp.asarray(idx))
    np.testing.assert_array_equal(tf.fold_in_many(k, idx), np.asarray(ref))


@pytest.mark.parametrize("seed", SEEDS)
def test_draws_are_jax_draws(seed):
    k = np.asarray(seed_key(seed))
    jk = jnp.asarray(k)
    assert placement_seed(k) == placement_seed(jk) == int(jax.random.randint(jk, (), 0, 2**30, dtype=jnp.int32))
    assert int(tf.random_bits32(k)) == int(jax.random.bits(jk, (), jnp.uint32))
    for n in (1, 2, 3, 17, 1000, 4096, 12345):
        np.testing.assert_array_equal(tf.random_bits32(k, n), np.asarray(jax.random.bits(jk, (n,), jnp.uint32)))
        np.testing.assert_array_equal(tf.permutation(k, n), np.asarray(jax.random.permutation(jk, n)))


def _cell(**kw):
    radii = np.array([2.0, 1.6, 2.0, 1.8]) * 1e-6
    ratios = np.array([0.7, 1.0, 0.7, 1.0])
    centres = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * 4.4e-6
    return PackedMyelinatedCylinders(radii * ratios, ratios, centres, 8.8e-6, N_max=4,
                                     compartments=Compartments(intra=Pool(D=2e-9), myelin=Pool(D=0.0), extra=Pool(D=2e-9)),
                                     **kw)


@pytest.mark.parametrize("first,n", [(0, 64), (37, 5000), (1500, 3000)])
def test_the_placement_of_a_host_key_is_the_placement_of_the_jax_key(first, n):
    a, b = _cell(), _cell()
    pos_key = np.asarray(seed_key(11))
    r_host, lab_host = placement(a, n, tf.split(pos_key)[0], first)
    r_jax, lab_jax = placement(b, n, jax.random.split(jnp.asarray(pos_key))[0], first)
    assert isinstance(r_host, np.ndarray) and isinstance(lab_host, np.ndarray)
    np.testing.assert_array_equal(r_host.view(np.uint32), np.asarray(r_jax).view(np.uint32))
    np.testing.assert_array_equal(lab_host, np.asarray(lab_jax))


def test_seed_walkers_on_the_host_is_seed_walkers_on_jax():
    a, b = _cell(), _cell()
    m_h, r_h, k_h, l_h = physics.seed_walkers(a, 3000, 9, None, first_walker=123, host=True)
    m_j, r_j, k_j, l_j = physics.seed_walkers(b, 3000, 9, None, first_walker=123)
    assert isinstance(k_h, np.ndarray) and isinstance(r_h, np.ndarray)
    np.testing.assert_array_equal(m_h, np.asarray(m_j))
    np.testing.assert_array_equal(k_h, np.asarray(k_j))
    np.testing.assert_array_equal(r_h.view(np.uint32), np.asarray(r_j).view(np.uint32))
    np.testing.assert_array_equal(l_h, np.asarray(l_j))


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("want", [True, False])
def test_the_host_side_pull_is_the_eager_jax_pull(ndim, want):
    rng = np.random.default_rng(1)
    n = 100000
    R = rng.uniform(0.5e-6, 3e-6, n).astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi, (n, ndim))
    u = ang / np.linalg.norm(ang, axis=1, keepdims=True)
    rel = 1 + rng.choice([0, 1e-7, -1e-7, 1e-6, -1e-6, 3e-6, 0.5, 2.0], n) * rng.uniform(0, 1, n)
    q = (u * (R * rel)[:, None]).astype(np.float32)
    pos = (q + rng.normal(0, 1e-6, (n, ndim))).astype(np.float32)
    nudge = np.float32(1e-4 * R.min())
    ref = np.asarray(jax.vmap(lambda p, qk, rk: keep_side_radial(p, qk, rk, want, jnp.float32(nudge))[0])(
        jnp.asarray(pos), jnp.asarray(q), jnp.asarray(R)))
    got = keep_side_radial_host(pos, q, R, want, nudge)
    assert (ref != pos).any(axis=1).sum() > n // 10                    # the sample reaches the pull
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


def test_the_host_side_pin_is_the_eager_jax_pin():
    rng = np.random.default_rng(3)
    n, L = 30000, 8.8e-6
    centres = rng.uniform(-L / 2, L / 2, (n, 2))
    R_in = rng.uniform(0.8e-6, 1.6e-6, n)
    R_out = R_in * 1.4
    r = np.where(rng.random(n) < 0.5, R_in, R_out) * (1 + rng.choice([0, 1e-7, -1e-7, 1e-6, -1e-6, 0.3], n) * rng.random(n))
    ang = rng.uniform(0, 2 * np.pi, n)
    xy = centres + r[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    pool = rng.integers(0, 3, n)
    nudge = np.float32(1e-4 * R_in.min())
    ref = _pin_seeds(xy, centres, L, R_in, R_out, pool, nudge)
    got = _pin_seeds_host(xy, centres, L, R_in, R_out, pool, nudge)
    assert (np.asarray(ref, np.float32) != np.asarray(xy, np.float32)).any(axis=1).sum() > 100
    np.testing.assert_array_equal(got.view(np.uint32), np.asarray(ref, np.float32).view(np.uint32))


def test_the_deferred_device_arrays_are_the_arrays_built_at_construction():
    g = _cell(kappa_inner=1e-6)
    names = ("_inner_radii_jax", "_outer_radii_jax", "_centers_jax", "_D_intra_jax", "_D_myelin_jax", "_D_extra_jax",
             "_kappa_inner_jax", "_kappa_outer_jax", "_rho_inner_jax", "_rho_outer_jax", "_L_jax", "_eps", "_nudge")
    host = {name: g.device_host(name) for name in names}
    assert "_deferred_device" in vars(g) and "_L_jax" in vars(g)["_deferred_device"]
    for name in names:
        built = getattr(g, name)
        assert built.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(built).view(np.uint32), np.asarray(host[name], np.float32).view(np.uint32))
        assert name in vars(g)                                        # built once, kept
    assert not vars(g)["_deferred_device"]


def test_the_budget_a_native_walk_records_is_the_budget_of_the_kernel_it_does_not_build():
    from dmipy_sim.engine.physics import make_myelin_substep
    for dt in (1e-7, 7e-7, 2.5e-6):
        g = _cell()
        assert g.derived_bounce_budget(dt) == int(make_myelin_substep(g, dt).bounce_loop.budget)


def test_a_deferred_device_array_first_read_inside_a_trace_is_a_concrete_array():
    """A geometry's array is built when first read, and a read can be the first thing a jitted program does: the array
    kept on the geometry must be a value, never a tracer of that program."""
    g = _cell()
    seen = {}

    @jax.jit
    def program(x):
        seen["centres"] = g._centers_jax
        seen["L"] = g._L_jax
        return x + seen["centres"].sum() + seen["L"]

    program(jnp.float32(0.0))
    for name in ("_centers_jax", "_L_jax"):
        assert not isinstance(vars(g)[name], jax.core.Tracer)
        np.asarray(vars(g)[name])                                   # converts: a concrete array
    np.testing.assert_array_equal(np.asarray(g._centers_jax), g.device_host("_centers_jax"))
