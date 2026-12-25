"""The reflected piece average follows the walk's path at a wall."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
    origin = jnp.zeros(3, dtype=jnp.float32)
    almost_axial = jnp.array([1e-8 * radius, 0, 0.1 * radius], dtype=jnp.float32)
    end, _, _ = geometry.path_step(origin, almost_axial, jax.random.PRNGKey(0), jnp.bool_(True))
    np.testing.assert_array_equal(end, geometry.reflect(origin, almost_axial))


def _instant(time):
    return dict(kind="instant", time_s=time)


def _stretch(left, right):
    return dict(kind="stretch", from_s=left, to_s=right)


def _walk(entries, *, geometry=None, duration="0.02", anchor="0", n=32, envelope=None, step=None, bounce_budget=None,
          **declaration):
    from dmipy_sim import FreeDiffusion, walk

    geometry = FreeDiffusion() if geometry is None else geometry
    spec = geometry.spec.replace(D={pool.name: 2e-9 for pool in geometry.spec.pools})
    return walk(spec, n, duration, seed=2831, envelope=envelope, bounce_budget=bounce_budget, position_integrals={
        "entries": entries, "anchor_s": anchor, "step_s": step,
        "gradient_t_per_m_max": 1.2, "q_rad_per_m_max": 1e6, "rounding_budget": 0.001,
        **declaration,
    })


def _pack(walk, out_path=None):
    from dmipy_sim.replay.bank import build_replay_pack

    return build_replay_pack(walk, id="ideal-position-example", license="CC0-1.0", citation="", out_path=out_path)


def _decoded(pack):
    from dmipy_replay.replay.codec import decode_chunks

    record = pack.meta["compression"]["channels"]["position_integrals"]
    count = pack.meta["walk_params"]["n_walkers"]
    return [
        np.zeros((count, 3)) if row["zero"] else row["number_step"] * decode_chunks(
            pack.arrays[row["stream"]], pack.arrays[row["chunks"]], row["bits"], record["chunk_walkers"],
            count, (3,), codec=record["codec"], check_padding=True)
        for row in record["entries"]
    ]


def test_integral_edges_are_on_the_physics_grid():
    from fractions import Fraction

    times = (Fraction(0), Fraction("0.0025"), Fraction("0.08"))
    walk = _walk([_instant(str(t)) for t in times], step="1/232400", duration="0.1", n=4)
    step = Fraction(walk.plan["step_s"])
    assert [time / step for time in times] == [0, 581, 18592]
    with pytest.raises(ValueError, match=r"11/100000 s.*nearest 1/10000 and 1/5000 s"):
        _walk([_instant("0"), _instant("0.00011")], step="0.0001")


def test_timed_rows_use_unwrapped_steps_midpoints_and_declared_anchor(monkeypatch, tmp_path):
    import json
    from fractions import Fraction

    from safetensors import safe_open
    from dmipy_sim.engine import position_integrals

    monkeypatch.setattr(position_integrals, "pair_step", lambda key: jnp.array([1.0, 0, 0], dtype=jnp.float32))
    times = ["0", "0.001", "0.003"]
    entries = [_instant(t) for t in times] + [_stretch(times[0], times[2]), _stretch(times[1], times[2])]
    walk = _walk(entries, duration="0.004", anchor=times[1], n=4)
    path = tmp_path / "ideal.rpk"
    pack = _pack(walk, path)
    record = pack.meta["compression"]["channels"]["position_integrals"]
    step = float(Fraction(record["step_s"]))
    speed = np.sqrt(6 * walk.diffusivity / step)
    with safe_open(path, framework="numpy") as file:
        assert json.loads(file.metadata()["rpk"])["compression"]["channels"]["position_integrals"] == record
        assert set(file.keys()) == set(pack.arrays)
    assert record["bands_per_window"] == 0
    assert record["entries"][1]["zero"]
    assert record["entries"][1]["stream"] is None
    assert record["pool_at_instants"] == "comp_static"
    assert record["notice"].endswith("not playable on a scanner")
    expected = speed * np.array([-0.001, 0.0, 0.002, 0.003 * 0.0005, 0.002 * 0.001])
    for row, item, value in zip(_decoded(pack), record["entries"], expected, strict=True):
        np.testing.assert_allclose(row[:, 0], value, atol=item["rounding_max"] + abs(value) * 2e-6, rtol=0)
        np.testing.assert_array_equal(row[:, 1:], 0)


def test_periodic_path_step_keeps_the_unwrapped_endpoint():
    radius = 3e-6
    geometry = PackedCylinders([radius], [[0.0, 0.0]], 4 * radius, pool="extra")
    start = jnp.array([1.95 * radius, 0, 0], dtype=jnp.float32)
    displacement = jnp.array([0.1 * radius, 0, 0], dtype=jnp.float32)
    end, mean, exhausted = geometry.path_step(start, displacement, jax.random.PRNGKey(1), jnp.int32(0))
    assert not exhausted
    np.testing.assert_allclose(end, start + displacement, rtol=2e-7)
    np.testing.assert_allclose(mean, displacement / 2, rtol=2e-7)


def test_requested_bands_share_the_walk_with_integrals(tmp_path):
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay import Envelope
    from scipy.stats import norm

    zero = _instant("0")
    instant = _instant("0.0025")
    stretches = [_stretch("0", "0.0025"), _stretch("0.01", "0.0125")]
    step = "1/4000"
    plain = _walk([zero, instant, *stretches], step=step)
    just_instants = _walk([zero, instant], step=step)
    just_stretches = _walk([zero, *stretches], step=step)
    envelope = Envelope("requested band", 400.0, 1.2, (), None, None, None)
    hybrid = _walk([zero, instant, *stretches], step=step, envelope=envelope)
    assert hybrid.plan["step_s"] == plain.plan["step_s"]
    for both, only, banded in zip(plain.rows, (*just_instants.rows, *just_stretches.rows), hybrid.rows, strict=True):
        np.testing.assert_array_equal(both, only)
        np.testing.assert_array_equal(both, banded)
    pack = _pack(hybrid, tmp_path / "hybrid.rpk")
    assert pack.K == 16
    assert np.stack(_decoded(pack)[1:], axis=1).shape == (32, 3, 3)
    assert pack.meta["walk_params"]["position_integrals"]["band_hz"] == 400.0
    for rounded, entry, decoded in zip(hybrid.rows, hybrid.plan["entries"][1:], _decoded(pack)[1:], strict=True):
        np.testing.assert_array_equal(rounded * entry["number_step"], decoded)
    _, first, last = _decoded(pack)[1:]
    strength = 1.2
    square = GAMMA * strength * (first[:, 0] - last[:, 0])
    duration, width, gap = hybrid.T, 0.0025, 0.01
    modes = np.arange(1, 16385)
    omega = np.pi * modes / duration
    weights = np.sqrt(2 / duration) * (1 - np.cos(omega * width) - np.cos(omega * gap)
                                        + np.cos(omega * (gap + width))) / omega
    coeff = hybrid.bands.position_coeffs[:, 0, :, 0]
    band = GAMMA * strength * (coeff[:, 2:] @ weights[:pack.K] - coeff[:, 1] * width * gap / duration)
    # The free piecewise-linear path has the covariance of the conditional
    # mean of a Brownian path on the step grid, so its discarded phase variance
    # is bounded by the continuum bridge series. The final tail is bounded by
    # the integral of k^-4 using |cos(a)-cos(b)-cos(c)+cos(d)| <= 4.
    tail = slice(pack.K, None)
    tail_variance = np.sum(2 * hybrid.diffusivity * (weights[tail] / omega[tail])**2)
    tail_variance += 64 * hybrid.diffusivity * duration**3 / (3 * np.pi**4 * modes[-1]**3)
    path_error = GAMMA * strength * np.sqrt(tail_variance) + pack.meta["fidelity"]["err_max"]
    phase_errors = np.abs(square - band)
    sampling_error = norm.isf(0.001) * phase_errors.std(ddof=1) / np.sqrt(len(phase_errors))
    rounding_error = pack.meta["walk_params"]["position_integrals"]["rounding_signal_bound"]
    assert phase_errors.mean() <= path_error + rounding_error + sampling_error


def test_optional_bands_keep_the_positions_across_windows():
    from dmipy_replay import Envelope

    entries = [_instant("0"), _instant("0.001"), _instant("0.1"), _instant("0.2"), _stretch("0.05", "0.15")]
    envelope = Envelope("requested band", 20.0, 1.2, (), None, None, None)
    plain = _walk(entries, duration="0.2", n=4)
    hybrid = _walk(entries, duration="0.2", n=4, envelope=envelope)
    assert hybrid.bands.n_windows == 2
    for banded, idealised in zip(hybrid.rows, plain.rows, strict=True):
        np.testing.assert_array_equal(banded, idealised)


@pytest.mark.parametrize(("kwargs", "refusal"), [
    ({"surface_relaxivity_t2": 1e-6}, "local_time_instants"),
    ({"permeability": 1e-6}, "permeability"),
])
def test_unavailable_wall_physics_is_refused(kwargs, refusal):
    from dmipy_sim import Sphere

    with pytest.raises(ValueError, match=refusal):
        _walk([_instant("0"), _instant("0.001")], geometry=Sphere(3e-6, **kwargs))


def test_field_on_idealised_walk_is_refused():
    from dmipy_sim import FreeDiffusion, walk

    with pytest.raises(ValueError, match="field_instants"):
        walk(FreeDiffusion(), 4, "0.001", position_integrals={}, K_c3=1)


def test_sealed_waters_share_the_start_labels_at_every_instant():
    from dmipy_sim.geometry import PermeabilitySchedule

    radius = 3e-6
    schedule = PermeabilitySchedule([0.0005], [0, 0])
    geometry = PackedCylinders([radius], [[0.0, 0.0]], 3 * radius, permeability=schedule)
    walk = _walk([_instant("0"), _instant("0.001")], duration="0.001", geometry=geometry)
    pack = _pack(walk)
    record = pack.meta["compression"]["channels"]["position_integrals"]
    assert record["pool_at_start"] == record["pool_at_instants"] == "comp_static"
    np.testing.assert_array_equal(np.unique(pack.arrays["comp_static"]), [0, 1])
    np.testing.assert_array_equal(pack.arrays["comp_static"], walk.compartment)


def _lattice_walk(ratio, *, pool="extra"):
    from fractions import Fraction

    radius, gap = 10e-6, 3.1e-9
    geometry = PackedCylinders([radius], [[0.0, 0.0]], 2 * radius + gap, pool=pool)
    step = Fraction(str(ratio**2 * radius * gap / (6 * 2e-9)))
    duration = str(32 * step)
    return _walk([_instant("0"), _instant(duration)], duration=duration, step=str(step), geometry=geometry, n=16)


@pytest.mark.parametrize(("ratio", "loss", "scatter"), [
    (0.56, 1.9, 0.2),
    (1.095, 6.75, 0.2),
    (2.24, 20.4, 0.8),
])
def test_exterior_step_loss_follows_the_measured_neck_curve(ratio, loss, scatter):
    pack = _pack(_lattice_walk(ratio))
    row = pack.meta["fidelity"]["exterior_step_model"]
    assert row["step_m"] > row["gap_m"]
    assert row["step_over_neck"] == pytest.approx(ratio, rel=1e-7)
    assert pack.meta["fidelity"]["exterior_step_error"] == pytest.approx(loss, abs=scatter)
    assert pack.meta["walk_params"]["position_integrals"]["exterior_pools"] == [0]
    assert "Signal error is unmeasured" in row["note"]
    np.testing.assert_array_equal(pack.arrays["comp_static"], 0)


def test_exterior_step_loss_is_unmeasured_above_the_curve():
    pack = _pack(_lattice_walk(3.3))
    assert pack.meta["fidelity"]["exterior_step_error"] == "unmeasured"


def test_narrowest_neck_can_belong_to_a_pair_with_a_wider_gap():
    centers = np.array([[-7, 0], [7, 0], [-0.655, 5], [0.655, 5]]) * 1e-6
    geometry = PackedCylinders(np.array([3, 3, 0.5, 0.8]) * 1e-6, centers, 20.005e-6)
    assert geometry.min_gap == pytest.approx(5e-9, rel=1e-9)
    assert geometry.exterior_neck.gap == pytest.approx(10e-9, rel=1e-9)
    effective_radius = 2 * 0.5e-6 * 0.8e-6 / (0.5e-6 + 0.8e-6)
    assert geometry.exterior_neck.length == pytest.approx(np.sqrt(effective_radius * 10e-9), rel=1e-9)


def test_exterior_step_loss_is_absent_for_inside_walkers():
    pack = _pack(_lattice_walk(0.56, pool="intra"))
    assert "exterior_step_error" not in pack.meta["fidelity"]
    assert "exterior_pools" not in pack.meta["walk_params"]["position_integrals"]
    np.testing.assert_array_equal(pack.arrays["comp_static"], 1)


def test_ordinary_and_idealised_packs_share_the_exterior_step_curve(tmp_path):
    from dmipy_replay import Envelope
    from dmipy_sim import CoefficientWalk, walk

    ideal = _lattice_walk(0.56)
    envelope = Envelope("narrow lattice", 100.0, 0.08, (), None, None, None)
    ordinary = walk(ideal.spec, 16, ideal.T, ideal.T / 32, seed=2831, envelope=envelope, sub_steps=1, K=2)
    stated = _pack(ordinary).meta["fidelity"]
    expected = _pack(ideal).meta["fidelity"]
    assert stated["exterior_step_model"]["step_over_neck"] == pytest.approx(expected["exterior_step_model"]["step_over_neck"])
    assert stated["exterior_step_error"] == pytest.approx(expected["exterior_step_error"])
    path = tmp_path / "ordinary.walk"
    ordinary.save(path)
    reloaded = _pack(CoefficientWalk.load(path)).meta["fidelity"]
    assert reloaded["exterior_step_model"] == stated["exterior_step_model"]
    assert reloaded["exterior_step_error"] == stated["exterior_step_error"]


def test_half_neck_planner_proposes_an_exact_clock_and_counts_its_steps():
    from fractions import Fraction

    from dmipy_sim import plan_position_integrals

    radius, gap = 3e-6, 5.4e-9
    duration = "1/1000"
    declaration = dict(anchor_s="0", entries=[_instant("0"), _instant(duration)])
    spec = PackedCylinders([radius], [[0.0, 0.0]], 2 * radius + gap, pool="extra").spec
    spec = spec.replace(D={"extra": 2e-9, "intra": 2e-9})
    plan = plan_position_integrals(spec, duration, declaration)
    finer = plan["half_neck"]
    step = Fraction(finer["step_s"])
    assert Fraction(duration) / step == finer["steps"]
    assert np.sqrt(6 * 2e-9 * float(step)) <= np.sqrt(radius * gap) / 2
    assert 0 < finer["additional_steps_per_walker"] == finer["steps"] - plan["steps"]
    assert finer["step_count_factor"] == finer["steps"] / plan["steps"]
    assert finer["target_diffusivity_loss_percent"] == [1.5, 2.0]
    assert plan["exterior_step_model"]["step_over_neck"] > 0.5

    inside = PackedCylinders([radius], [[0, 0]], 2 * radius + gap, pool="intra").spec
    inside = plan_position_integrals(inside.replace(D={"extra": 2e-9, "intra": 2e-9}), duration, declaration)
    assert "half_neck" not in inside
    assert inside["step_s"] == plan["step_s"]


def test_exterior_bounce_budget_follows_the_cell_and_reports_exhaustion(monkeypatch):
    import re

    from dmipy_sim.engine import position_integrals
    from dmipy_sim.math.step_law import LONGEST_STEP

    radius, gap = 3e-6, 5.4e-9
    side = 2 * radius + gap
    geometry = PackedCylinders([radius], [[0.0, 0.0]], side, pool="extra")
    seed_walkers = position_integrals.seed_walkers

    def seed_neck(geometry, n, seed, *, first_walker):
        start = np.broadcast_to(np.array([side / 2, 0, 0], np.float32), (n, 3))
        return seed_walkers(geometry, n, seed, r0=start, first_walker=first_walker)

    monkeypatch.setattr(position_integrals, "seed_walkers", seed_neck)
    monkeypatch.setattr(position_integrals, "pair_step",
                        lambda key: jnp.array([LONGEST_STEP, 0, 0], dtype=jnp.float32))
    step, duration = "43/10000000", "43/312500"
    entries = [_instant("0"), _instant(duration), _stretch("0", duration)]
    kwargs = dict(geometry=geometry, duration=duration, step=step, n=4)
    default = _walk(entries, **kwargs)
    assert default.work["bounce_budget"] > 32
    assert default.work["exhausted_steps"] == 0
    override = _walk(entries, bounce_budget=2 * default.work["bounce_budget"], **kwargs)
    for left, right in zip(default.rows, override.rows, strict=True):
        assert left.tobytes() == right.tobytes()
    with pytest.raises(ValueError, match=r"[1-9]\d* walker-steps exhausted bounce_budget=32") as error:
        _walk(entries, bounce_budget=32, **kwargs)
    assert int(re.search(r"\d+(?= walker-steps)", str(error.value)).group()) % 4 == 0
    with pytest.raises(ValueError, match="bounce_budget must be a positive integer"):
        _walk(entries, bounce_budget=0, **kwargs)


def test_step_law_rejects_an_on_grid_but_coarse_step():
    entries = [_instant("0"), _instant("0.001"), _instant("0.02")]
    with pytest.raises(ValueError, match="step law limit"):
        _walk(entries, step="0.001")
    walk = _walk(entries, n=4)
    assert walk.plan["shortest_interval_s"] == "1/1000"
    assert walk.plan["step_rule_substeps"]["declared times"] > 1


def test_coarse_step_refusal_names_the_opt_in():
    with pytest.raises(ValueError, match=r"exceeds the step law limit .*Set position_integrals.step_above_law"):
        _walk([_instant("0"), _instant("0.001")], step="0.001")


@pytest.mark.parametrize("value", [False, 1, "true", None])
def test_step_above_law_requires_literal_true(value):
    with pytest.raises(ValueError, match=r"position_integrals.step_above_law: state true or omit"):
        _walk([_instant("0"), _instant("0.001")], step_above_law=value)


@pytest.mark.parametrize(("step", "reason"), [
    (None, "requires a stated step_s"),
    ("1/2000", "must exceed the step law limit"),
    ("1/4000", "must exceed the step law limit"),
])
def test_step_above_law_requires_an_explicit_coarser_step(step, reason):
    with pytest.raises(ValueError, match=rf"position_integrals.step_above_law: .*{reason}"):
        _walk([_instant("0"), _instant("0.001")], step=step, step_above_law=True)


def test_coarse_clock_still_requires_grid_alignment():
    with pytest.raises(ValueError, match=r"position_integrals.step_s: .*off the step grid"):
        _walk([_instant("0"), _instant("0.001")], step="0.0011", step_above_law=True)


def test_coarse_clock_can_exceed_the_law_substep_cap():
    from dmipy_sim import plan_position_integrals
    from dmipy_sim.engine.physics import MAX_SUB_STEPS

    radius = 3e-6
    geometry = PackedCylinders([radius], [[0, 0]], (2 * radius + 5.4e-9, 4 * radius))
    spec = geometry.spec.replace(D={"extra": 2e-9, "intra": 2e-9})
    duration = "1"
    declaration = dict(anchor_s="0", entries=[_instant("0"), _instant(duration)], step_s="1/10000")
    with pytest.raises(ValueError, match="the shortest interval needs too many sub-steps"):
        plan_position_integrals(spec, duration, declaration)
    plan = plan_position_integrals(spec, duration, {**declaration, "step_above_law": True})
    assert max(plan["step_rule_substeps"].values()) > MAX_SUB_STEPS
    assert plan["steps"] == 10_000


def _narrow_gap_cell(gap, *, pool=None):
    radius = 3e-6
    center = radius + gap / 2
    return PackedCylinders([radius, radius], [[-center, 0], [center, 0]], (5 * radius, 4 * radius), pool=pool)


@pytest.mark.parametrize("factor", [4, 16])
def test_coarse_packed_walk_records_and_saves_both_pools(factor, tmp_path):
    import json
    from fractions import Fraction

    from safetensors import safe_open
    from dmipy_sim import plan_position_integrals

    gap = 5.4e-9
    geometry = _narrow_gap_cell(gap)
    spec = geometry.spec.replace(D={"extra": 2e-9, "intra": 2e-9})
    duration = "0.000096"
    entries = [_instant("0"), _instant(duration), _stretch("0", duration)]
    declaration = dict(anchor_s="0", entries=entries)
    fine = plan_position_integrals(spec, duration, declaration)
    assert fine["steps"] == 16
    step = str(factor * Fraction(fine["step_s"]))
    coarse = _walk(entries, geometry=geometry, duration=duration, step=step, step_above_law=True)
    assert coarse.plan["steps"] == 16 // factor
    assert coarse.work["exhausted_steps"] == 0
    assert coarse.work["bounce_budget"] > 32
    path = tmp_path / "coarse.rpk"
    pack = _pack(coarse, path)
    with safe_open(path, framework="numpy") as file:
        meta = json.loads(file.metadata()["rpk"])
        for key in file.keys():
            np.testing.assert_array_equal(file.get_tensor(key), pack.arrays[key])
    record = meta["compression"]["channels"]["position_integrals"]
    assert meta["walk_params"]["position_integrals"] == record
    assert record["step_above_law"] == {
        "limit_s": fine["step_s"], "factor": factor, "rule": "step law",
        "min_gap_m": pytest.approx(gap, rel=1e-10), "pools": [0, 1],
    }
    assert record["exterior_pools"] == [0]
    assert meta["fidelity"]["exterior_step_error"] == "unmeasured"
    np.testing.assert_array_equal(np.unique(pack.arrays["comp_static"]), [0, 1])
    for row, descriptor, decoded in zip(coarse.rows, record["entries"][1:], _decoded(pack)[1:], strict=True):
        np.testing.assert_array_equal(row * descriptor["number_step"], decoded)


def test_default_packed_walk_matches_the_law_step_byte_for_byte(tmp_path):
    radius = 3e-6
    geometry = PackedCylinders([radius], [[0, 0]], (2 * radius + 5.4e-9, 4 * radius))
    duration = "0.000096"
    entries = [_instant("0"), _instant(duration), _stretch("0", duration)]
    default = _walk(entries, geometry=geometry, duration=duration)
    explicit = _walk(entries, geometry=geometry, duration=duration, step="3/500000")
    default_path, explicit_path = tmp_path / "default.rpk", tmp_path / "explicit.rpk"
    pack = _pack(default, default_path)
    _pack(explicit, explicit_path)
    assert "step_above_law" not in pack.meta["walk_params"]["position_integrals"]
    assert default_path.read_bytes() == explicit_path.read_bytes()


def test_coarse_step_reflects_off_the_next_periodic_image(monkeypatch):
    from dmipy_sim.engine import position_integrals
    from dmipy_sim.math.step_law import LONGEST_STEP

    radius, gap, side = 3e-6, 5.4e-9, 8.4e-6
    geometry = PackedCylinders([radius], [[0, 0]], (side, 2 * radius + gap), pool="extra")
    start = np.float32(4.15e-6)
    seed_walkers = position_integrals.seed_walkers

    def seed_at_bisector(geometry, n, seed, *, first_walker):
        r0 = np.broadcast_to(np.array([start, 0, 0], np.float32), (n, 3))
        return seed_walkers(geometry, n, seed, r0=r0, first_walker=first_walker)

    monkeypatch.setattr(position_integrals, "seed_walkers", seed_at_bisector)
    monkeypatch.setattr(position_integrals, "pair_step",
                        lambda key: jnp.array([LONGEST_STEP, 0, 0], dtype=jnp.float32))
    duration = "0.000096"
    entries = [_instant("0"), _instant(duration)]
    coarse = _walk(entries, geometry=geometry, duration=duration, step=duration, step_above_law=True, n=1)
    length = LONGEST_STEP * np.sqrt(6 * coarse.diffusivity * coarse.T)
    expected = 2 * (side - radius - start) - length
    _, displacement = _decoded(_pack(coarse))
    rounding = coarse.plan["entries"][1]["rounding_max"]
    np.testing.assert_allclose(displacement[0], [expected, 0, 0], rtol=0, atol=rounding + 4 * np.spacing(start))


def test_coarse_step_refuses_an_exhausted_bounce_loop(monkeypatch):
    from dmipy_sim.engine import position_integrals
    from dmipy_sim.math.step_law import LONGEST_STEP

    geometry = _narrow_gap_cell(5.4e-9, pool="extra")
    seed_walkers = position_integrals.seed_walkers

    def seed_in_gap(geometry, n, seed, *, first_walker):
        r0 = np.zeros((n, 3), dtype=np.float32)
        return seed_walkers(geometry, n, seed, r0=r0, first_walker=first_walker)

    monkeypatch.setattr(position_integrals, "seed_walkers", seed_in_gap)
    monkeypatch.setattr(position_integrals, "pair_step",
                        lambda key: jnp.array([LONGEST_STEP, 0, 0], dtype=jnp.float32))
    duration = "0.000096"
    entries = [_instant("0"), _instant(duration)]
    args = dict(geometry=geometry, duration=duration, step=duration, step_above_law=True, n=1)
    coarse = _walk(entries, **args)
    assert coarse.work["exhausted_steps"] == 0
    with pytest.raises(ValueError, match="1 walker-steps exhausted bounce_budget=32"):
        _walk(entries, bounce_budget=32, **args)


def _compare_moments(displacement, diffusivity_time, exact, q):
    """Simultaneous normal Monte Carlo intervals for the mean and two moment statistics."""
    from scipy.stats import norm

    # At most 15 comparisons across free water and the two pores at two times.
    critical = norm.isf(0.001 / (2 * 15))
    samples = np.stack((np.cos(q * displacement), displacement**2, displacement**4))
    signal, second, fourth = samples.mean(axis=1)
    estimate = np.array([signal, second / (2 * diffusivity_time), fourth / second**2 - 3])
    # Form each influence value from the paired displacement before averaging.
    influence = np.stack((samples[0], samples[1] / (2 * diffusivity_time),
                          samples[2] / second**2 - 2 * fourth / second**3 * samples[1]))
    for observed, target, se in zip(estimate, exact, influence.std(axis=1, ddof=1) / np.sqrt(len(displacement)), strict=True):
        assert observed == pytest.approx(target, abs=critical * se)


def test_free_instant_pair_matches_gaussian_signal_and_moments():
    time = 0.008
    q = 2e5
    walk = _walk([_instant("0"), _instant("0.001"), _instant("0.009")], duration="0.009", n=1536)
    _, first, last = _decoded(_pack(walk))
    pair = last[:, 0] - first[:, 0]
    _compare_moments(pair, time, [np.exp(-q**2 * time * walk.diffusivity), walk.diffusivity, 0], q)


def _neumann_reference(shape, geometry, radius, diffusivity, times, q):
    from dmipy_sim.math.step_law import SteppedPore

    # Project x, x², x³ and exp(iqx) onto the continuous Neumann eigenfunctions.
    # The radial integration resolves 16 modes per angular order. Angular orders
    # above 6 contribute less than 1e-10 at the tested qR = 0.8.
    pore = SteppedPore(shape, 2 * radius, diffusivity, geometry, n_modes=(6, 16))
    positions, weights = pore.positions(n_rad=96)
    if shape == "cylinder":
        theta = 2 * np.pi * np.arange(48) / 48
        xy = positions[:, 0, None] * np.exp(1j * theta)
        positions = np.stack((xy.real, xy.imag, np.zeros_like(xy.real)), axis=-1).reshape(-1, 3)
        weights = np.repeat(weights / 48, 48)
    axis = 0 if shape == "cylinder" else 2
    x = positions[:, axis]
    weights = weights / weights.sum()
    modes = pore.modes_at(positions)
    modes /= np.sqrt((modes**2) @ weights)[:, None]
    c1, c2, c3, cphase = (modes @ (weights * value) for value in (x, x**2, x**3, np.exp(1j * q * x)))
    for time in times:
        decay = np.exp(-diffusivity * time * pore.lam)
        second = 2 * (weights @ x**2 - decay @ c1**2)
        fourth = 2 * (weights @ x**4) + decay @ (6 * c2**2 - 8 * c1 * c3)
        yield decay @ np.abs(cphase)**2, second / (2 * time), fourth / second**2 - 3


@pytest.mark.parametrize("shape", ["cylinder", "sphere"])
def test_sealed_pore_instant_signal_diffusivity_and_kurtosis(shape):
    from dmipy_sim import Cylinder, Sphere

    radius = 2.5e-6
    geometry = Sphere(radius) if shape == "sphere" else Cylinder(radius, (0, 0, 1))
    short, long = "0.0002", "0.008"
    walk = _walk([_instant("0"), _instant(short), _instant(long)], geometry=geometry, duration=long, n=1536)
    q = 0.8 / radius
    times = (float(short), float(long))
    exact = list(_neumann_reference(shape, geometry, radius, walk.diffusivity, times, q))
    axis = 2 if shape == "sphere" else 0
    for end, time, reference in zip(_decoded(_pack(walk))[1:], times, exact, strict=True):
        _compare_moments(end[:, axis], time, reference, q)
    if shape == "sphere":
        assert exact[-1][-1] == pytest.approx(-3 / 7, abs=0.0002)


def test_square_lobes_on_stretches_converge_to_instant_pair():
    from dmipy_analytic.constants import GAMMA
    from scipy.stats import norm

    n = 1536
    width, separation = 0.00025, 0.008
    q = 8e4
    gradient = q / (GAMMA * width)
    entries = [_instant("0"), _instant("0.008"), _stretch("0", "0.00025"), _stretch("0.008", "0.00825")]
    walk = _walk(entries, duration="0.00825", n=n)
    _, end, first, last = _decoded(_pack(walk))
    square = np.cos(GAMMA * gradient * (last[:, 0] - first[:, 0]))
    instant = np.cos(q * end[:, 0])
    exact = np.exp(-q**2 * walk.diffusivity * np.array([separation - width / 3, separation]))
    critical = norm.isf(0.001 / 4)
    for samples, expected in ((square, exact[0]), (square - instant, exact[0] - exact[1])):
        se = samples.std(ddof=1) / np.sqrt(n)
        assert samples.mean() == pytest.approx(expected, abs=critical * se + 2 * walk.plan["rounding_budget"])


def test_box_square_pulse_echoes_match_plane_and_free_diffusion():
    from dmipy_analytic.constants import GAMMA
    from dmipy_analytic.restricted.matrix_method import MatrixPore

    from dmipy_sim import Box1D

    width, strength, diffusion = 28.3e-6, 0.157, 2e-9
    separation_ms = 100
    widths_ms = range(1, 11)
    entries = [_instant("0")]
    for pulse_ms in widths_ms:
        entries.extend((_stretch("0", f"{pulse_ms}/1000"),
                        _stretch("0.1", f"{separation_ms + pulse_ms}/1000")))
    # Share one 110 ms walk across all echoes, with at least ten steps
    # per pulse. Near the second lobe, a cosine variance of about 1/2
    # gives a four-SE half-width of about 0.016 with 32,768 walkers.
    # The reference peak rises about 0.020 above the higher shoulder
    # (5 and 10 ms). The normal tail bound for 20 comparisons is 0.00127.
    n_walkers = 32_768
    result = _walk(entries, geometry=Box1D(width), duration="0.11", step="0.0001", n=n_walkers)
    pore = MatrixPore("plane", width, diffusion, n_modes=24)
    plane_reference, plane_mc = [], []
    for index, pulse_ms in enumerate(widths_ms):
        first, last = result.plan["entries"][1 + 2 * index:3 + 2 * index]
        start_area, end_area = result.rows[2 * index:2 + 2 * index]
        phase = GAMMA * strength * (first["number_step"] * start_area - last["number_step"] * end_area)
        samples = np.cos(phase[:, :2])
        observed = samples.mean(axis=0)
        se = samples.std(axis=0, ddof=1) / np.sqrt(n_walkers)

        grad = np.r_[np.full(pulse_ms, strength), np.zeros(separation_ms - pulse_ms),
                     np.full(pulse_ms, -strength)]
        plane = pore.signal(grad, 1e-3).real
        delta, separation = pulse_ms * 1e-3, separation_ms * 1e-3
        free = np.exp(-diffusion * (GAMMA * strength * delta)**2 * (separation - delta / 3))
        np.testing.assert_array_less(np.abs(observed - [plane, free]), 4 * se,
                                     err_msg=f"pulse width {pulse_ms} ms")
        plane_reference.append(plane)
        plane_mc.append(observed[0])

    # The second lobe peaks at 7–8 ms. Its broad rise and fall are
    # resolved by the walk, while the finer peak location is the oracle's.
    assert 7 <= 5 + np.argmax(plane_reference[4:]) <= 8
    assert max(plane_mc[6:8]) > max(plane_mc[4], plane_mc[-1])


def test_box_walk_refuses_an_exhausted_path(monkeypatch):
    from dmipy_sim import Box1D
    from dmipy_sim.engine import position_integrals

    monkeypatch.setattr(position_integrals, "pair_step",
                        lambda key: jnp.array([1.0, 0, 0], dtype=jnp.float32))
    duration = "0.001"
    entries = [_instant("0"), _stretch("0", duration)]
    kwargs = dict(geometry=Box1D(0.1e-6), duration=duration, step=duration, step_above_law=True, n=1)
    with pytest.raises(ValueError, match=r"position_integrals: 1 walker-steps exhausted bounce_budget=1"):
        _walk(entries, bounce_budget=1, **kwargs)
    with pytest.raises(ValueError, match=r"position_integrals: 1 walker-steps exhausted bounce_budget=32"):
        _walk(entries, **kwargs)
    assert _walk(entries, bounce_budget=64, **kwargs).work["exhausted_steps"] == 0


@pytest.mark.parametrize("physics", ["permeability", "local_time_instants"])
def test_plane_walk_refuses_unavailable_wall_physics(physics):
    from dmipy_sim import Box1D
    from dmipy_sim.geometry import PermeableSlab1D

    geometry = (PermeableSlab1D(28.3e-6, permeability=1e-6) if physics == "permeability"
                else Box1D(28.3e-6, surface_relaxivity_t2=1e-6))
    with pytest.raises(ValueError, match=rf"^{physics}:"):
        _walk([_instant("0"), _stretch("0", "0.001")], geometry=geometry)
