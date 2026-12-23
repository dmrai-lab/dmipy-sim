"""The reflected piece average follows the walk's path at a wall."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dmipy_sim.engine.position_integrals import _edge_steps
from dmipy_sim.geometry.packed import PackedCylinders


def test_reflected_path_integrates_each_piece():
    radius = 3e-6
    geometry = PackedCylinders([radius], [[0.0, 0.0]], 4 * radius, pool="intra")
    start = jnp.array([0.75 * radius, 0, 0], dtype=jnp.float32)
    displacement = jnp.array([0.5 * radius, 0, 0], dtype=jnp.float32)
    after, mean_move, exhausted = geometry.path_step(start, displacement, jax.random.PRNGKey(0), jnp.bool_(True))
    assert not exhausted
    assert float(after[0]) == pytest.approx(0.75 * radius, abs=1e-10)
    # Both pieces span the same radial interval. The whole-step chord
    # would report zero mean displacement.
    assert float(mean_move[0]) == pytest.approx(0.125 * radius, abs=1e-10)


def test_integral_edges_are_on_the_physics_grid():
    np.testing.assert_array_equal(_edge_steps([0, 2.5e-3, 80e-3], 2.5e-3 / 581, 0.1), [0, 581, 18592])
    with pytest.raises(ValueError, match="nearest"):
        _edge_steps([0, 0.00011], 0.0001, 0.1)


def test_requested_bands_share_the_walk_with_integrals(tmp_path):
    from dmipy_sim import FreeDiffusion, walk
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.spec import spec_of

    spec = spec_of(FreeDiffusion())
    spec = spec.replace(D={pool.name: 2.3e-9 for pool in spec.pools})
    edges = [0.0, 0.0025, 0.01, 0.0125]
    plan = dict(edges_s=edges, step_s=0.00025 / 58, block_s=0.00025, sub_steps=58, band_hz=None,
                bands_per_window=0, pulse_shapes=["square"], gradient_t_per_m_max=1.2, rounding_budget=0.0002,
                integral_storage="stretches", sequence_notice="square lobes, not playable on a scanner")
    plain = walk(spec, 32, 0.02, seed=2831, backend="jax", require_gpu=False, position_integrals=plan)
    bands = {**plan, "band_hz": 400.0, "bands_per_window": 16, "pulse_shapes": ["square", "trapezoid"]}
    hybrid = walk(spec, 32, 0.02, seed=2831, backend="jax", require_gpu=False, position_integrals=bands)
    np.testing.assert_allclose(plain.integrals, hybrid.integrals, rtol=2e-6, atol=1e-14)
    pack = build_replay_pack(hybrid, id="free-hybrid", license="CC0-1.0", citation="", out_path=tmp_path / "hybrid.rpk")
    assert pack.K == 16
    assert pack.arrays["position_integrals"].shape == (32, 3, 3)
    assert pack.meta["walk_params"]["position_integrals"]["band_hz"] == 400.0
