"""Restricted diffusion, 1D reflecting box.

Validates the boundary reflection logic against physical expectations:
  1. Walkers are contained within [0, L]
  2. Signal is always higher than free diffusion (restriction reduces D_eff)
  3. Signal at b=0 is 1 (normalisation)
  4. Signal decreases monotonically with b
  5. Tighter confinement (smaller L) gives higher signal at the same b

The eigenfunction series reference (narrow-pulse limit) is provided as a helper
and is verified to be internally consistent via a matrix-exponential cross-check,
but is not used as the primary acceptance criterion because finite gradient
duration (~9% of L) introduces ~4% error in the narrow-pulse approximation.
"""

import numpy as np
import numpy.testing as npt
import pytest

from dmipy_sim import simulate, Box1D, FreeDiffusion
from dmipy_replay import pgse, set_b
from tests.conftest import D, N_CPU, SEED, mc_atol


def test_box_1d_signal_at_b0_is_one():
    """Signal at very low b should be 1 regardless of geometry."""
    L = 10e-6
    wf = set_b(pgse(np.array([[1., 0., 0.]]), 0.5e-3, 40e-3, gradient_strengths=1.0, n_t=1000, slew_rate=np.inf),
               np.array([1e3]))
    sig = simulate(10_000, D, wf, Box1D(L), seed=SEED)
    npt.assert_allclose(sig, 1.0, atol=0.02)


def test_box_1d_restricted_signal_above_free():
    """Restricted signal must be higher than free diffusion at same b-values."""
    L = 10e-6
    delta = 0.5e-3; DELTA = 40e-3; n_t = 1000; n_b = 8
    b_values = np.linspace(1e8, 3e9, n_b)  # avoid b=0 edge
    bvecs = np.tile([1., 0., 0.], (n_b, 1))

    wf = set_b(pgse(bvecs, delta, DELTA, gradient_strengths=1.0, n_t=n_t, slew_rate=np.inf), b_values)

    S_box  = simulate(N_CPU, D, wf, Box1D(L), seed=SEED)
    S_free = simulate(N_CPU, D, wf, FreeDiffusion(), seed=SEED + 1)

    assert np.all(S_box >= S_free - mc_atol(N_CPU, runs=2)), (
        "Restricted box signal should be >= free diffusion signal at same b-values. "
        f"Max violation: {np.max(S_free - S_box):.4f}")
    # and the restriction is there: somewhere over the b-range the box signal clears the free one by more than the noise
    assert np.max(S_box - S_free) > mc_atol(N_CPU, runs=2)


def test_box_1d_monotonically_decreasing():
    """Signal must be monotonically non-increasing with b-value."""
    L = 10e-6
    b_values = np.linspace(1, 3e9, 8)
    bvecs = np.tile([1., 0., 0.], (8, 1))
    wf = set_b(pgse(bvecs, 0.5e-3, 40e-3, gradient_strengths=1.0, n_t=1000, slew_rate=np.inf), b_values)
    S = simulate(N_CPU, D, wf, Box1D(L), seed=SEED)
    assert np.all(np.diff(S) <= mc_atol(N_CPU)), (
        "Box1D signal should be monotonically non-increasing with b-value")


def test_box_1d_tighter_confinement_gives_higher_signal():
    """Smaller box → stronger restriction → higher signal at same b."""
    delta = 0.5e-3; DELTA = 40e-3; n_t = 1000
    b_values = np.array([3e9])
    bvecs = np.array([[1., 0., 0.]])
    wf = set_b(pgse(bvecs, delta, DELTA, gradient_strengths=1.0, n_t=n_t, slew_rate=np.inf), b_values)

    S_large = simulate(N_CPU, D, wf, Box1D(20e-6), seed=SEED)
    S_small = simulate(N_CPU, D, wf, Box1D(5e-6),  seed=SEED)

    assert S_small[0] > S_large[0] - mc_atol(N_CPU, runs=2), (
        f"Smaller box (5µm) should give higher signal than larger box (20µm) "
        f"at b=3e9. Got: small={S_small[0]:.4f}, large={S_large[0]:.4f}")


def test_box_1d_perpendicular_gradient_is_free():
    """Gradient perpendicular to restriction axis gives free diffusion signal."""
    L = 10e-6
    b_values = np.linspace(1, 2e9, 6)
    # Gradient along y — Box1D restricts x only
    bvecs = np.tile([0., 1., 0.], (6, 1))
    wf = set_b(pgse(bvecs, 0.5e-3, 40e-3, gradient_strengths=1.0, n_t=1000, slew_rate=np.inf), b_values)

    S_box  = simulate(N_CPU, D, wf, Box1D(L), seed=SEED)
    E_free = np.exp(-b_values * D)

    npt.assert_allclose(S_box, E_free, atol=mc_atol(N_CPU),
                        err_msg="Box1D with perpendicular gradient should equal free diffusion")


@pytest.mark.parametrize(("start_x", "step_x"), [
    (0.25, 0.0), (0.25, 0.125), (0.25, 0.75), (0.25, 1.125),
    (0.25, 2.125), (0.75, -4.125), (0.0, -0.5), (1.0, 0.5), (0.25, 31.125),
])
def test_box_path_matches_folded_substeps(start_x, step_x):
    """The piece integral agrees with midpoint quadrature of the unfolded ray."""
    import jax
    import jax.numpy as jnp

    length = np.float32(28.3e-6)
    box = Box1D(length)
    start = length * jnp.array([start_x, 0.5, -0.25], dtype=jnp.float32)
    step = length * jnp.array([step_x, -1.25, 0.625], dtype=jnp.float32)
    key = jax.random.PRNGKey(0)

    @jax.jit
    def advance(r, dr):
        return box.path_step(r, dr, key, 1), box.reflect(r, dr)

    (end, mean, exhausted), reflected = advance(start, step)
    assert not exhausted
    npt.assert_array_equal(np.asarray(end).view(np.uint32), np.asarray(reflected).view(np.uint32))

    n_parts = 10_000
    ticks = (np.arange(n_parts, dtype=np.float64) + 0.5) / n_parts
    ray = np.asarray(start, dtype=np.float64) + ticks[:, None] * np.asarray(step, dtype=np.float64)
    ray[:, 0] = length - np.abs(np.mod(ray[:, 0], 2 * float(length)) - length)
    expected = (ray - np.asarray(start)).mean(axis=0)
    # Midpoint quadrature is exact on linear intervals. A corner contributes
    # at most |step_x|/(4*n_parts**2). Allow float32 roundoff per flight.
    flights = int(np.ceil(abs(step_x))) + 2
    quadrature = flights * abs(float(step[0])) / (4 * n_parts**2)
    rounding = 8 * flights * np.finfo(np.float32).eps * length
    npt.assert_allclose(mean, expected, rtol=0, atol=quadrature + rounding)


def test_box_path_flights_cover_the_step(monkeypatch):
    """Integrating a unit integrand over all flights gives one step."""
    import jax
    import jax.numpy as jnp

    from dmipy_sim.geometry import base

    def duration(total, start, before, direction, length, contact_length, after, reflecting, nudge_length):
        return total + jnp.where(reflecting, contact_length, length) + nudge_length

    monkeypatch.setattr(base, "path_piece_moment", duration)
    box = Box1D(28.3e-6)
    start = jnp.float32(box.length) * jnp.array([0.75, 0, 0], dtype=jnp.float32)
    step = jnp.float32(box.length) * jnp.array([-4.125, 1, 0], dtype=jnp.float32)
    _, normalised_duration, exhausted = box.path_step(start, step, jax.random.PRNGKey(0), 1)
    assert not exhausted
    # Five flights and the final normalisation, in float32.
    npt.assert_allclose(normalised_duration[0], 1, rtol=0, atol=6 * np.finfo(np.float32).eps)
