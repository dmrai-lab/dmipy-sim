"""FIELD_ROUNDOFF_VERSION 2: the complete walk-level field roundoff record of the CPU walk.

Version 1 bounded only the float32 accumulation; version 2 records the three named components (``read``,
``projection``, ``accumulation``), ``l1_M`` per window and per-mode, and ``per_voxel`` totals in version 1's
shape. The science tests: T1 the harness of the walk's coefficient error against the float64 reference per
walker, window, channel and mode (on this box the CPU side), T2 the CPU harness at the walk and per-voxel level,
T3 ``||M||_1`` against an independent float64 computation from the mode basis.
"""

import math
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from dmipy_replay import read_rpk
from dmipy_replay.replay.compression import cosine_mode_scale
from dmipy_sim.coefficient_walk import CoefficientWalk
from dmipy_sim.engine.field_roundoff import (_accumulation_bound_channels, field_roundoff_v2, projection_constants)
from dmipy_sim.replay.container import write_rpk
from dmipy_sim.replay.field_roundoff import validate_field_roundoff
from tests.data.field_roundoff.make_fixture import H, cell, fixture_pack, fixture_walk


def _walk(accumulation_dtype):
    from dmipy_sim import walk
    from dmipy_replay import Envelope
    envelope = Envelope(name="fixture", band_hz=4000.0, G_max=0.08, B0_list=(3.0,),
                        chi_max=1e-7, rho2_max=0.0, max_refocusing_pulses=2)
    return walk(cell().spec, 16, 4 * H, H, envelope=envelope, seed=3, require_gpu=False, K=4,
                K_c3=4, field_read_interval=H, accumulation_dtype=accumulation_dtype)


@pytest.fixture(scope="module")
def walks():
    """The fixture cell walked twice on the same seed: float32 accumulation (the production CPU walk) and the
    float64 reference accumulation of the same float32 walk."""
    import jax
    with jax.enable_x64():
        return _walk("float32"), _walk("float64")


def _read_count(walked):
    return (int(walked.n_blocks) // int(walked.n_windows)) * int(walked.reads_per_block)


def _E_per_mode(walked, model):
    """E per (walker, window, mode, channel) from the record's components:
    E_acc + (rho_c + c_P (F_c + rho_c)) ||M_m||_1."""
    names = list(walked.field_basis.channel_names)
    comp = model["components"]
    rho = np.asarray([comp["read"]["rho"][n] for n in names])
    F = np.asarray([comp["projection"]["F"][n] for n in names])
    c_P = float(comp["projection"]["c_P"])
    acc = _accumulation_bound_channels(walked.qv_field, _read_count(walked))              # (walkers, windows, n_ch)
    l1 = np.stack([np.asarray(model["l1_M"][str(w)], np.float64) for w in range(walked.n_windows)])
    read_proj = (rho + c_P * (F + rho))[None, None, None, :] * l1[:, :, None, None]       # (win, modes, 1, n_ch)
    return acc[:, :, None, :] + read_proj                                              # (walkers, windows, modes, n_ch)


def test_v2_record_is_complete_and_per_voxel_keeps_version_1_shape(x64, tmp_path):
    path = tmp_path / "v2.rpk"
    pack = fixture_pack(fixture_walk(), str(path))
    term = pack.fidelity["terms"]["field_roundoff"]
    assert term["version"] == 2 and term["backend"] == "jax"
    comp = term["components"]
    assert set(comp) == {"read", "projection", "accumulation"}
    assert set(comp["read"]) == {"rho", "source", "basis"} and comp["read"]["basis"] == "sup_over_substrate"
    assert set(comp["read"]["rho"]) == set(fixture_walk().field_basis.channel_names)
    assert "@" in comp["read"]["source"] and len(comp["read"]["source"].split("@")[1]) == 64
    assert set(comp["projection"]) == {"c_P", "delta_M", "u_p", "form", "F"}
    assert comp["projection"]["form"] == "sup" and set(comp["projection"]["F"]) == set(comp["read"]["rho"])
    assert {"u_a", "n_terms", "form", "stages"} <= set(comp["accumulation"])
    assert comp["accumulation"]["form"] == "cpu_gamma_sqrtNQ"
    assert set(term["l1_M"]) == {str(w) for w in range(pack.n_windows)}
    for modes in term["l1_M"].values():
        assert len(modes) == 4 and all(m > 0 for m in modes)
    # per_voxel keeps version 1's shape
    row = term["per_voxel"]["0"]
    assert set(row) >= {"n_walkers", "weight_sum", "iso_mean", "iso_max", "aniso_mean", "aniso_max"}
    assert term["n_walkers"] == pack.n_walkers and row["n_walkers"] == pack.n_walkers
    for family in ("iso", "aniso"):
        assert 0 < row[f"{family}_mean"] <= row[f"{family}_max"]


def test_walk_file_round_trips_the_model(x64, tmp_path):
    walked = fixture_walk()
    path = tmp_path / "w.walk"
    walked.save(path)
    restored = CoefficientWalk.load(path)
    assert restored.field_roundoff_model == walked.field_roundoff_model
    np.testing.assert_array_equal(restored.field_roundoff, walked.field_roundoff)


def test_version_one_record_is_refused(x64, tmp_path):
    """A version-1 record handed to a version 2 walk is refused by name: field_roundoff_model_incomplete."""
    pack = fixture_pack(fixture_walk())
    meta = deepcopy(pack.meta)
    term = meta["fidelity"]["terms"]["field_roundoff"]
    v1 = {k: term[k] for k in ("n_walkers", "weights", "per_voxel")}                      # version 1's shape
    meta["fidelity"]["terms"]["field_roundoff"] = v1
    with pytest.raises(ValueError, match="field_roundoff_model_incomplete"):
        write_rpk(tmp_path / "v1.rpk", pack.arrays, meta)
    for component in ("read", "projection", "accumulation"):
        broken = deepcopy(pack.meta)
        del broken["fidelity"]["terms"]["field_roundoff"]["components"][component]
        with pytest.raises(ValueError, match="field_roundoff_model_incomplete"):
            validate_field_roundoff(broken)
    broken = deepcopy(pack.meta)
    del broken["fidelity"]["terms"]["field_roundoff"]["l1_M"]
    with pytest.raises(ValueError, match="field_roundoff_model_incomplete"):
        validate_field_roundoff(broken)


def test_T3_l1_M_equals_an_independent_float64_mode_basis(walks):
    """The record's ||M_m||_1 equals an independent float64 computation from the mode basis: the block table's
    entries written out per entry with math.cos/math.sin (not the vectorised table), the trapezoid weights of the
    read intervals, and the per-read weights accumulated in read order."""
    walked, _ = walks
    model = walked.field_roundoff_model
    T_win, n_bw = walked.T_window, int(walked.n_blocks) // int(walked.n_windows)
    K_c3, m = int(walked.K_c3), int(walked.m)
    fr = walked.block["field_read"]
    sub_steps, n_read = int(fr["steps_per_block"]), int(fr["n_read"])
    dt_step = T_win / n_bw / sub_steps
    q, r = divmod(sub_steps, n_read)
    intervals = (n_read,) * q + ((r,) if r else ())
    # the table per entry: table[b, k, j] = (pi k / n_bw)^j / j! * cos^(j)(pi k (2b+1) / (2 n_bw))
    table = np.empty((n_bw, K_c3, m + 1))
    for b in range(n_bw):
        for k in range(K_c3):
            theta = math.pi * k * (2 * b + 1) / (2.0 * n_bw)
            wh = math.pi * k / n_bw
            deriv = (math.cos(theta), -math.sin(theta), -math.cos(theta), math.sin(theta))
            fact = 1.0
            for j in range(m + 1):
                if j:
                    fact *= j
                table[b, k, j] = (wh ** j) * deriv[j % 4] / fact
    half, tau, blk = [], [], []
    for b in range(n_bw):
        start = 0
        for length in intervals:
            half.append(0.5 * length * dt_step)
            tau.append((start + 0.5 * length) / sub_steps - 0.5)
            blk.append(b)
            start += length
    half, tau, blk = np.asarray(half), np.asarray(tau), np.asarray(blk)
    n_int = len(half)
    # per-interval mode weights, accumulated onto the reads in read order (the record sums per interval)
    M = np.zeros((n_int + 1, K_c3))
    for i in range(n_int):
        g = np.array([sum(table[blk[i], k, j] * tau[i] ** j for j in range(m + 1)) for k in range(K_c3)])
        M[i] += half[i] * g
        M[i + 1] += half[i] * g
    l1 = np.abs(M).sum(axis=0)
    np.testing.assert_allclose(model["l1_M"]["0"], l1, rtol=1e-12, atol=0)
    assert model["l1_M"]["0"][0] == pytest.approx(T_win, rel=1e-12)      # mode 0: the trapezoid of 1 over the window


def test_delta_M_matches_the_block_table_rounding_count(x64):
    """The record's delta_M is the relative error of the block table as the backend computes it: evaluated on the
    device in the accumulation dtype with the exactly reduced phase and accurate float32 cos/sin, m + 8 roundings
    per entry -- not zero, and not a float64-rounded-once table."""
    walked = fixture_walk()
    comp = walked.field_roundoff_model["components"]["projection"]
    u = float(np.finfo(np.dtype(walked.block["precision"])).eps) / 2
    delta_M, u_p, c_P = projection_constants(walked.block["precision"], walked.m)
    assert comp["delta_M"] == delta_M and delta_M > 0
    assert comp["u_p"] == u_p == u and comp["c_P"] == c_P == pytest.approx(delta_M + u_p + delta_M * u_p, rel=1e-15)
    gamma = lambda k: k * u / (1 - k * u)
    assert delta_M == pytest.approx(gamma(int(walked.m) + 8), rel=1e-15)


def test_projection_component_adds_to_the_bound(walks):
    """The walk's stored bound is the three components' sum, and the projection part alone is at least the product
    rounding u_p F ||M||_1 (dropping the projection component must fail here)."""
    walked, _ = walks
    model = walked.field_roundoff_model
    bound = field_roundoff_v2(walked.qv_field, _read_count(walked), walked.field_basis.channel_names, model,
                              counted_wall_band=False)
    np.testing.assert_array_equal(bound, walked.field_roundoff)
    comp = model["components"]
    names = list(walked.field_basis.channel_names)
    u_p = float(comp["projection"]["u_p"])
    rho = np.asarray([comp["read"]["rho"][n] for n in names])
    F = np.asarray([comp["projection"]["F"][n] for n in names])
    l1_max = max(max(modes) for modes in model["l1_M"].values())
    acc = _accumulation_bound_channels(walked.qv_field, _read_count(walked))       # (walkers, windows, n_ch)
    read_part = rho * l1_max
    proj = float(comp["projection"]["c_P"]) * (F + rho) * l1_max
    proj_min = u_p * F * l1_max                                    # at least the one product rounding, largest mode
    iso = np.asarray([n.startswith("iso_") for n in names])
    total_ch = acc + read_part + proj
    total = np.stack((total_ch[..., iso].max(axis=-1, initial=0), total_ch[..., ~iso].max(axis=-1, initial=0)), axis=-1)
    total *= 1 + 8 * np.finfo(np.float64).eps
    assert np.all(walked.field_roundoff >= total * (1 - 1e-12))
    base_ch = acc + read_part
    base = np.stack((base_ch[..., iso].max(axis=-1, initial=0), base_ch[..., ~iso].max(axis=-1, initial=0)), axis=-1)
    residual = walked.field_roundoff - base
    proj_family = np.stack((proj_min[iso].max(initial=0), proj_min[~iso].max(initial=0)), axis=-1)
    assert np.all(residual >= proj_family * (1 - 1e-12))


def test_T1_cpu_side_harness_error_within_E_per_walker_window_channel_mode(walks):
    """T1 (on this box the CPU side): the production float32 walk's coefficient error against the float64 reference
    is within E per walker, window, channel and mode."""
    w32, w64 = walks
    assert w32.field_coeffs.shape == w64.field_coeffs.shape
    model = w32.field_roundoff_model
    E = _E_per_mode(w32, model)                                                     # (walkers, windows, modes, n_ch)
    scale = np.asarray(cosine_mode_scale(int(w32.K_c3) - 1, w32.T_window), np.float64)
    u32 = 2.0 ** -24
    fc32 = np.asarray(w32.field_coeffs, np.float64)
    fc64 = np.asarray(w64.field_coeffs, np.float64)
    err = np.abs(fc32 - fc64)
    bound = scale[None, None, :, None] * E * (1 + 2 * u32) + 2 * u32 * np.abs(fc64)
    assert np.all(err <= bound), f"max ratio {(err / bound).max():.3f}"


def test_T2_cpu_harness_walk_and_per_voxel_level(walks, x64, tmp_path):
    """T2: the same CPU harness at the walk's and the pack's per-voxel level: each walker's family error is within
    the stored bound, and the per_voxel mean and max enclose the walkers' errors."""
    w32, w64 = walks
    E = _E_per_mode(w32, w32.field_roundoff_model)                                  # (walkers, windows, modes, n_ch)
    scale = np.asarray(cosine_mode_scale(int(w32.K_c3) - 1, w32.T_window), np.float64)
    u32 = 2.0 ** -24
    fc32 = np.asarray(w32.field_coeffs, np.float64)
    fc64 = np.asarray(w64.field_coeffs, np.float64)
    err_a = np.abs(fc32 - fc64) / scale[None, None, :, None]                        # in the projection's units
    names = list(w32.field_basis.channel_names)
    iso = np.asarray([n.startswith("iso_") for n in names])
    err_family = np.stack((err_a[..., iso].max(axis=-1), err_a[..., ~iso].max(axis=-1)), axis=-1)
    assert np.all(err_family <= np.asarray(w32.field_roundoff, np.float64) * (1 + 2 * u32))
    pack = fixture_pack(w32, str(tmp_path / "f32.rpk"))
    term = pack.fidelity["terms"]["field_roundoff"]
    row = term["per_voxel"]["0"]
    for i, family in enumerate(("iso", "aniso")):
        walker_err = err_family[:, 0, i]
        assert row[f"{family}_mean"] >= walker_err.mean() * (1 - 1e-9)
        assert row[f"{family}_max"] >= walker_err.max()


def test_accumulation_states_the_cpu_walk_stage_list(walks):
    """The record's accumulation component states the CPU walk's own stage list from the code -- the block
    moments' chain, the ring projection's chain and the window accumulator's additions, each with its term count
    and precision (a stage omitted from the composition must fail here)."""
    from dmipy_sim.engine.accumulate import RING
    walked, _ = walks
    acc = walked.field_roundoff_model["components"]["accumulation"]
    n_bw = int(walked.n_blocks) // int(walked.n_windows)
    rpb = int(walked.reads_per_block)
    expected = [
        dict(name="block_moments", n=rpb, precision=walked.block["precision"]),
        dict(name="ring_projection", n=min(n_bw, RING) * (int(walked.m) + 1), precision=walked.block["precision"]),
        dict(name="window_accumulator", n=-(-n_bw // int(RING)), precision=walked.block["precision"]),
    ]
    stages = [{k: st[k] for k in ("name", "n", "precision")} for st in acc["stages"]]
    assert stages == expected
    assert acc["n_terms"] == n_bw * rpb + 1


def _trace_operations(fn, *inputs):
    """Unroll scans in the production kernels and index equations by the value they produce."""
    import jax

    with jax.disable_jit():
        graph = jax.make_jaxpr(fn)(*inputs).jaxpr
    return graph.outvars[0], {out: eq for eq in graph.eqns for out in eq.outvars}


@pytest.mark.parametrize("periodic", [(False, False, False), (True, False, True)], ids=["clamped", "wrapped"])
def test_cpu_recorded_rho_matches_traced_raster_read(periodic):
    """Trace one float32 read and charge its arithmetic to every stored channel."""
    import jax.numpy as jnp
    from dmipy_sim.engine.field_roundoff import field_roundoff_model
    from dmipy_sim.fields.susceptibility_field import FieldGrid

    nodes = np.linspace(-1, 0.75, 24).reshape(2, 3, 4)
    tensor = np.arange(6)[:, None, None, None] * nodes
    origin = np.array([3.14159265e-3, -1.23456789e-3, 0.0]) if any(periodic) else np.zeros(3)
    pitch = np.full(3, 2e-6)
    field = FieldGrid(dict(iso_local=nodes, iso_P=tensor, aniso_G=-2 * tensor,
                           shape=nodes.shape, voxel_size=pitch), origin, periodic=periodic)
    arrays, read, _ = field.device_read()
    position = jnp.array(origin + [0.6e-6, 1.4e-6, 2.8e-6], dtype=jnp.float32)
    _, operations = _trace_operations(read, arrays, position)
    # Count scalar arithmetic, all three coordinate lanes, and one lane
    # of each channel-wise operation. Floor, selection and indexing are exact.
    coordinate_ops = interpolation_ops = 0
    exact = {"broadcast_in_dim", "dynamic_slice", "floor", "gather", "select_n", "slice", "squeeze"}
    rounded = {"add", "sub", "mul", "div", "rem"}
    for result, equation in operations.items():
        primitive = equation.primitive.name
        if result.aval.dtype != np.dtype("float32") or primitive in exact:
            continue
        assert primitive in rounded, primitive
        assert result.aval.shape in {(), (3,), (len(field.channel_names),)}
        if "grid_coordinates" in str(equation.source_info.name_stack):
            coordinate_ops += 3 if result.aval.shape == (3,) else 1
        else:
            interpolation_ops += 1
    assert coordinate_ops > 0 and interpolation_ops > 0

    model = field_roundoff_model(field, T_win=4 * H, n_blocks=4, K_c3=4, m=2, sub_steps=8,
                                 n_read=8, read_count=4, n_windows=1, acc_dtype=np.float32, fixed_step=True)
    components = model["components"]
    names = field.channel_names
    assert set(components["read"]["rho"]) == set(names)
    grids = field.grids()
    F = np.abs(grids).max(axis=(1, 2, 3))
    np.testing.assert_array_equal([components["projection"]["F"][name] for name in names], F)
    u = 2.0**-24
    expected_rho = interpolation_ops * u / (1 - interpolation_ops * u) * F
    origin_error = np.abs(np.asarray(arrays[1], np.float64) - origin)
    gamma_coord = coordinate_ops * u / (1 - coordinate_ops * u)
    for axis, wrapped in enumerate(periodic):
        neighbor = np.roll(grids, -1, axis=axis + 1)
        differences = np.moveaxis(np.abs(grids - neighbor), axis + 1, -1)
        if not wrapped:
            differences = differences[..., :-1]
        slope = differences.max(axis=(1, 2, 3))
        index_error = gamma_coord * (nodes.shape[axis] + 0.5) + origin_error[axis] / pitch[axis] / (1 - coordinate_ops * u)
        expected_rho += index_error * slope
    rho = np.array([components["read"]["rho"][name] for name in names])
    assert np.any(F == 0) and np.any(F > 0)
    assert np.all(rho[F > 0] > 0)
    np.testing.assert_allclose(rho, expected_rho, rtol=1e-14, atol=0)


def test_cpu_raster_read_bounds_high_index_coordinate_roundoff(x64, record_property):
    """Alternating nodes expose the error of float32 interpolation coordinates."""
    import jax
    import jax.numpy as jnp
    from dmipy_sim.engine.field_roundoff import field_supremum, read_roundoff_rho
    from dmipy_sim.fields.susceptibility_field import FieldGrid, grid_channels_at

    rng = np.random.default_rng(1)
    origin = np.zeros(3)
    h = np.full(3, 2e-6)
    ratios = {}
    # Keep the first size to reproduce the random stream for the requested sizes.
    for n in (8, 64, 512, 4096):
        nodes = np.broadcast_to(np.where(np.arange(n) % 2 == 0, 1., -1.)[:, None, None], (n, 2, 2))
        tensor = np.zeros((6, *nodes.shape))
        for wrapped in (False, True):
            periodic = (wrapped,) * 3
            field = FieldGrid(dict(iso_local=nodes, iso_P=tensor, shape=nodes.shape, voxel_size=h),
                              origin, periodic=periodic)
            arrays, read, _ = field.device_read()
            i = rng.uniform(0.6 * n, n - 1.2, 400)
            points = np.column_stack(((i + 0.5) * h[0], np.full(i.size, 0.7e-6),
                                      np.full(i.size, 1.3e-6))).astype(np.float32)
            actual = np.asarray(jax.jit(jax.vmap(read, in_axes=(None, 0)))(arrays, points))
            reference = np.asarray(jax.jit(jax.vmap(
                lambda p: grid_channels_at(jnp.asarray(field.grids()), jnp.asarray(origin), jnp.asarray(h),
                                           periodic, p)))(points.astype(np.float64)))
            F = field_supremum(field, field.channel_names)
            rho, _ = read_roundoff_rho(field, F, field.channel_names)
            errors = np.abs(actual - reference)
            assert np.all(errors[:, 1:] == 0)
            ratios[n, wrapped] = float(errors[:, 0].max() / rho[0])
    for n in (64, 512, 4096):
        for wrapped in (False, True):
            record_property(f"raster_{n}_periodic_{wrapped}", ratios[n, wrapped])
    assert max(ratios.values()) <= 1, ratios


@pytest.mark.parametrize("read", ["exact", "near_far"])
def test_cpu_closed_form_read_bounds_small_source_coordinate_roundoff(x64, read, record_property):
    """Compare both reads at identical float32 positions well away from phase jumps."""
    from dmipy_sim.engine.field_roundoff import field_supremum, read_roundoff_rho
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField

    centers = np.array([[-0.3e-3, 0.2e-3], [0.94385713e-3, 0.86732457e-3]])
    field = HollowCylinderField(centers, [2e-5, 8e-9], [3e-5, 16e-9], L=2e-3, read=read)
    theta = np.linspace(0, 2 * np.pi, 257, endpoint=False)
    direction = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    radii = np.array([1.13, 1.45, 1.79, 2.19, 3.17]) * field.inner_radii[1]
    xy = centers[1] + radii[:, None, None] * direction
    points = np.column_stack((xy.reshape(-1, 2), np.zeros(xy.size // 2))).astype(np.float32)
    offsets = np.linalg.norm(points[:, :2].astype(np.float64) - centers[1], axis=1)
    in_sheath = offsets < field.outer_radii[1]
    assert np.all(offsets > field.inner_radii[1]) and in_sheath.any() and (~in_sheath).any()
    actual = _cpu_cylinder_channels(field, points)
    reference = field.channels(points, dtype=np.float64)
    F = field_supremum(field, field.channel_names)
    rho, _ = read_roundoff_rho(field, F, field.channel_names)
    errors = np.abs(actual - reference)
    ratio = float(np.max(errors / rho))
    record_property("closed_form_worst_ratio", ratio)
    assert ratio <= 1, ratio


def _cpu_cylinder_channels(field, points, labels=None):
    import jax

    arrays, read, _ = field.cpu_walk_read()
    if labels is None:
        return np.asarray(jax.jit(jax.vmap(lambda p: read(arrays, p)))(points))
    return np.asarray(jax.jit(jax.vmap(lambda p, label: read(arrays, p, label)))(points, labels))


def test_cpu_source_sum_depth_is_guarded_by_sequential_loss(record_property):
    """One unit term then N - 1 terms of u/2: every small term is lost by a sequential float32 sum.

    The sequential loop's error is (N - 1) u / 2, far above what a balanced tree's depth ceil(log2 N) could charge,
    so the model must charge the portable depth N - 1 (XLA may re-tree the reduction)."""
    import jax
    import jax.numpy as jnp
    from dmipy_sim.engine.field_roundoff import U32, source_sum_additions, source_sum_roundoff

    n = 7_000
    u = 2.0**-24
    terms = np.full((n, 2), u / 2, np.float32)
    terms[0] = 1.0
    reference = math.fsum(terms[:, 0].astype(np.float64))
    absolute = math.fsum(np.abs(terms[:, 0]).astype(np.float64))
    loop = np.float32(0)
    for t in terms[:, 0]:
        loop = np.float32(loop + t)
    loop_error = abs(float(loop) - reference)
    jnp_sum = np.asarray(jax.jit(lambda x: jnp.sum(x, axis=0))(jnp.asarray(terms)))
    jnp_error = float(np.abs(jnp_sum.astype(np.float64) - reference).max())
    assert loop_error == pytest.approx((n - 1) * u / 2, rel=1e-3)  # the construction loses every small term
    bound = source_sum_roundoff(absolute, 0.0, additions=source_sum_additions(n), unit_roundoff=U32)
    tree_bound = source_sum_roundoff(absolute, 0.0, additions=math.ceil(math.log2(n)), unit_roundoff=U32)
    for name, value in (("sequential_loop_error", loop_error), ("jnp_sum_error", jnp_error), ("charged_bound", bound),
                        ("log2_depth_bound", tree_bound)):
        record_property(name, value)
    assert tree_bound < loop_error  # the construction separates the two charges
    assert loop_error <= bound
    assert jnp_error <= bound


@pytest.mark.parametrize("n", [150, 7_000, 10_000])
def test_cpu_source_sum_roundoff_bounds_sequential_cancellation(n, record_property):
    """Two strong orthogonal sources cancel after a run of individually lost weak terms."""
    import jax
    import jax.numpy as jnp
    from dmipy_sim.engine.field_roundoff import U32, source_sum_roundoff
    from dmipy_sim.fields.hollow_cylinder import cylinder_local_basis

    b = 2.0**-20
    centers = np.empty((n, 2))
    weak = np.arange(n - 2)
    centers[1:-1] = b * np.column_stack((3 * (weak % 100), 2**14 + 3 * (weak // 100)))
    centers[0] = [0., 2 * b]
    centers[-1] = [2 * b, 0.]
    displacements = jnp.asarray(-centers, jnp.float32)
    inner, outer = jnp.full((n,), b / 2, jnp.float32), jnp.full((n,), b, jnp.float32)
    terms = np.asarray(jax.jit(cylinder_local_basis)(displacements, inner, outer, jnp.arange(n), None))[:, 1]
    actual = np.add.accumulate(terms, dtype=np.float32)[-1]
    reference = math.fsum(terms)
    absolute = math.fsum(np.abs(terms))
    assert 0 < abs(reference) < absolute / 10_000
    error = abs(float(actual) - reference)
    assert 0 < error  # the construction must actually lose terms
    bound = source_sum_roundoff(absolute, 0.0, additions=n - 1, unit_roundoff=U32)
    record_property("actual_sum_error", error)
    record_property("sequential_sum_bound", bound)
    assert error <= bound


def test_cpu_cylinder_roundoff_fits_large_cell_phase_cap(x64, record_property):
    """Check a 7,000-source periodic read and the read-to-phase chain for a 135 ms window."""
    from dmipy_sim.engine.field_roundoff import field_roundoff_model, field_roundoff_v2
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField

    centers = (np.indices((100, 70)).reshape(2, -1).T + 0.5) * 2e-6 - 1e-4
    field = HollowCylinderField(centers, np.full(len(centers), 0.4e-6), np.full(len(centers), 0.6e-6),
                                L=200e-6, read="exact")
    values = _cpu_cylinder_channels(field, np.array([[0, 0, 0]], dtype=np.float32))
    assert values.dtype == np.float64 and np.isfinite(values).all()
    model = field_roundoff_model(field, T_win=0.135, n_blocks=128, K_c3=16, m=3, sub_steps=8,
                                 n_read=4, read_count=256, n_windows=1, acc_dtype=np.float64, fixed_step=True)
    # Keep the read and projection contributions with a zero-QV sampled sequence.
    iso, aniso = field_roundoff_v2(np.zeros((1, 1, len(field.channel_names))), 256, field.channel_names, model,
                                counted_wall_band=False)[0, 0]
    phase = 468.14775 * max(6 * iso, 3 * aniso)
    record_property("large_cell_phase_rad", phase)
    assert phase <= 0.01


def _closed_form_wall_ratios(field, xy):
    from dmipy_sim.engine.field_roundoff import field_supremum, read_roundoff_rho

    points = np.column_stack((xy.reshape(-1, 2), np.zeros(xy.size // 2))).astype(np.float32)
    wrapped = points[:, :2].astype(np.float64)
    wrapped -= field.L * np.floor(wrapped / field.L + 0.5)
    delta = wrapped[:, None, :] - field.centers
    delta -= field.L * np.floor(delta / field.L + 0.5)
    distance = np.linalg.norm(delta, axis=-1)
    ids = np.arange(1, len(field.centers) + 1)
    inside = distance < field.outer_radii
    assert np.all(inside.sum(axis=1) <= 1)
    labels = np.where(inside, np.where(distance < field.inner_radii, ids, -ids), 0).sum(axis=1)
    actual = _cpu_cylinder_channels(field, points, labels.astype(np.int32))
    # The independent positional reference classifies the exact float32 points in float64.
    reference = field.channels(points, dtype=np.float64)
    F = field_supremum(field, field.channel_names)
    rho, _ = read_roundoff_rho(field, F, field.channel_names)
    ratios = (np.abs(actual - reference) / rho).max(axis=-1)
    return ratios.reshape(xy.shape[:-1])


@pytest.mark.parametrize("read", ["exact", "near_far"])
def test_cpu_closed_form_reads_follow_labels_at_tiny_source_walls(x64, read, record_property):
    """The tiny source exposes near-wall errors on both sides of each radius."""
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField

    centers = np.array([[-0.3e-3, 0.2e-3], [0.94385713e-3, 0.86732457e-3]])
    field = HollowCylinderField(centers, [2e-5, 8e-9], [3e-5, 16e-9], L=2e-3, read=read)
    theta = np.linspace(0, 2 * np.pi, 257, endpoint=False)
    direction = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    radii = np.array([field.inner_radii[1], field.outer_radii[1]])
    ring = radii[:, None] * (1 + np.array([-3e-7, -1e-7, 1e-7, 3e-7]))
    xy = centers[1] + ring[..., None, None] * direction
    ratios = _closed_form_wall_ratios(field, xy)
    record_property("tiny_source_wall_worst_ratio", float(ratios.max()))
    assert np.all(ratios <= 1), ratios.max(axis=-1)

    smooth = centers[1] + (np.array([1.13, 1.45, 1.79, 2.19, 3.17]) * radii[0])[:, None, None] * direction
    shifted = _closed_form_wall_ratios(field, smooth + field.L)
    record_property("one_period_worst_ratio", float(shifted.max()))
    assert np.all(shifted <= 1), shifted.max()
    for periods in (10, 100, 1000):
        points = np.column_stack(((smooth + periods * field.L).reshape(-1, 2), np.zeros(smooth.size // 2)))
        with pytest.raises(ValueError, match="field_read_outside_cell"):
            field.channels(points, labels=np.zeros(len(points), np.int32))


@pytest.mark.parametrize("read", ["exact", "near_far"])
def test_cpu_closed_form_reads_follow_labels_in_drop_like_cell(x64, read, record_property):
    """A 40-source cell exercises smooth reads and both sides of each wall over three band widths."""
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField

    L = 60e-6
    centers = np.random.default_rng(3).uniform(-0.45 * L, 0.45 * L, (40, 2))
    a, b = 0.4e-6, 0.6e-6
    field = HollowCylinderField(centers, np.full(40, a), np.full(40, b), L=L, read=read)
    theta = np.linspace(0, 2 * np.pi, 513, endpoint=False)
    direction = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    smooth = centers[0] + np.array([1.5 * a, 2 * b])[:, None, None] * direction
    ring = np.array([a, b])[:, None] * (1 + np.array([-1e-4, -1e-5, -1e-6, 1e-6, 1e-5, 1e-4]))
    bands = centers[0] + ring[..., None, None] * direction
    for name, xy in (("smooth", smooth), ("walls", bands)):
        ratios = _closed_form_wall_ratios(field, xy)
        record_property(f"drop_like_{name}_worst_ratio", float(ratios.max()))
        assert np.all(ratios <= 1), ratios.max(axis=-1)


@pytest.mark.parametrize("read", ["exact", "near_far"])
@pytest.mark.parametrize("rule", [None, "fixed", "salted-hash/2", "salted-hash/3"],
                         ids=["ordinary", "weighted", "salted-hash-2", "salted-hash-3"])
def test_walk_closed_form_reads_use_carried_compartment(x64, read, rule):
    import jax
    from dmipy_sim.compartments import Compartments, Pool
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.fields.salted import RULE_SALT_GROUP, SALT_GROUP_RULE, g_channel_layout
    from dmipy_sim.geometry.myelin import PackedMyelinatedCylinders

    D, L = 1e-11, 60e-6
    center = np.array([-22.375e-6, -14.21e-6])
    centers = center[None, :]
    outer = np.array([0.6e-6])
    if rule in ("salted-hash/2", RULE_SALT_GROUP):
        centers = center + 10e-6 * np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
        # The first outer wall puts sampled exterior starts inside after float32 field wrapping.
        outer = 1e-6 * np.array([0.625, 0.7, 0.8, 0.9])
    g_ratio = np.full(len(outer), 2 / 3)
    geometry = PackedMyelinatedCylinders(outer * g_ratio, g_ratio, centers, L, N_max=4,
                                        compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=D), extra=Pool(D=D)))
    field = HollowCylinderField.of(geometry, read=read)
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    directions = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    xy = field.centers[0] + field.outer_radii[0] * directions
    points = np.column_stack((xy, np.zeros(len(xy)))).astype(np.float32)
    options = {}
    if rule is not None:
        # Connected weighted walks seed exterior water. Non-unit columns make the
        # sampled full basis come from the weighted reader.
        exterior = np.asarray(jax.vmap(geometry.classify_position)(points)) == 0
        points = points[exterior]
        weights, sketch = np.array([[0.5]]), None
        if rule != "fixed":
            salt_options = dict(S=4, group_rule=SALT_GROUP_RULE) if rule == RULE_SALT_GROUP else {}
            weights, _, sketch = g_channel_layout(field.outer_radii, [2**64], rule=rule, G_group=1,
                                                  moment_order=1, **salt_options)
        options = dict(field_weights=weights, field_sketch=sketch,
                       field_selections=[dict(columns=list(range(weights.shape[1])), selector="all")])
    walked = _walk_geometry(len(points), D, geometry, 2 * H, H, r0=points, K=2, K_c3=2, sub_steps=2,
                            field_basis=field, field_read_interval=H, raw_subset=len(points), require_gpu=False,
                            **options)
    iso_local = walked.raw_field[..., 0]
    expected = (walked.raw_compartment == 2).astype(np.float32) / np.float32(3)
    np.testing.assert_array_equal(iso_local, expected)
    assert walked.field_roundoff_model["components"]["read"]["basis"] == "sup_over_substrate"
    if rule is not None:
        reference = walked.weighted_field_reference
        assert reference.shape[0] > 0
        np.testing.assert_array_equal(reference[..., 0, :], 0)
    else:
        assert expected[:, 0].any() and np.any(expected[:, 0] == 0)
        outside = points + np.array([10 * L, 0, 0])
        with pytest.raises(ValueError, match="field_read_outside_cell"):
            _walk_geometry(len(points), D, geometry, 2 * H, H, r0=outside, K=2, K_c3=2, sub_steps=2,
                           field_basis=field, field_read_interval=H, require_gpu=False)


@pytest.mark.parametrize("read", ["exact", "near_far"])
def test_unlabelled_walk_measures_band_charge_per_window(read):
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.engine.field_roundoff import window_read_weights
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.geometry.base import FreeDiffusion

    L, D = 60e-6, 1e-12
    center = np.array([-22.375e-6, -14.21e-6])
    b = 0.6e-6
    field = HollowCylinderField(center[None, :], [0.4e-6], [b], L=L, read=read)
    points = np.array([[center[0] + b, center[1], 0], [0, 0, 0]], dtype=np.float32)
    walked = _walk_geometry(len(points), D, FreeDiffusion(), 4 * H, H, r0=points, K=2, K_c3=2, sub_steps=2,
                            window_T=2 * H, field_basis=field, field_read_interval=H, raw_subset=len(points),
                            require_gpu=False)
    read_component = walked.field_roundoff_model["components"]["read"]
    assert read_component["basis"] == "sup_over_substrate_plus_counted_wall_band"
    # The first endpoint of the first window is in the band, and the raw block endpoints let us
    # independently check every other read is well beyond the coordinate uncertainty.
    pos = walked.raw_positions
    distances = np.linalg.norm(pos[..., :2].astype(np.float64) - center, axis=-1)
    assert abs(distances[0, 0] - b) <= abs(np.spacing(points[0, 0]))
    assert np.min(np.abs(distances[:, 1:, None] - np.array([0.4e-6, b]))) > 2e-10
    counts = np.array([[1, 0], [0, 0]], np.int32)
    names = field.channel_names
    model = walked.field_roundoff_model
    peak = np.abs(window_read_weights(2 * H, 2, 2, walked.m, 2, 2)).max()
    expected = field_roundoff_v2(walked.qv_field, 2, names, model, counted_wall_band=True,
                                 wall_band_counts=counts, max_read_weight=peak)
    np.testing.assert_array_equal(walked.field_roundoff, expected)
    smooth = field_roundoff_v2(walked.qv_field, 2, names, model, counted_wall_band=False)
    np.testing.assert_array_equal(walked.field_roundoff[1], smooth[1])
    assert np.all(walked.field_roundoff[0, 0] > smooth[0, 0])


@pytest.mark.parametrize("read", ["exact", "near_far"])
def test_walk_refuses_a_read_position_outside_the_cell_during_the_walk(x64, read, monkeypatch):
    """A walker whose read position drifts beyond one cell translation (±1.5 L) DURING the walk is refused by name
    at the walk's runtime check: the start positions pass the input range check, the drifted read position does
    not. A monkeypatched ``read_pos_of`` shifts the read one full period out mid-walk."""
    import jax.numpy as jnp
    from dmipy_sim.engine import accumulate
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.geometry.base import FreeDiffusion

    L, D = 60e-6, 1e-12
    center = np.array([-22.375e-6, -14.21e-6])
    b = 0.6e-6
    field = HollowCylinderField(center[None, :], [0.4e-6], [b], L=L, read=read)
    points = np.array([[center[0] + b, center[1], 0], [0, 0, 0]], dtype=np.float32)
    assert np.all(np.abs(points[:, :2]) < 1.5 * L)          # the starts are inside the cell

    Kind = accumulate.Kind

    class DriftingKind(Kind):
        """A kind whose field read position drifts one full period out of the cell mid-walk."""

        def __new__(cls, *args, **kwargs):
            read_pos_of = kwargs["read_pos_of"]

            def drifted(c):
                return read_pos_of(c).at[0].add(jnp.asarray(2.0 * L, read_pos_of(c).dtype))

            kwargs["read_pos_of"] = drifted
            return super().__new__(cls, *args, **kwargs)

    monkeypatch.setattr(accumulate, "Kind", DriftingKind)
    with pytest.raises(ValueError, match="field_read_outside_cell"):
        _walk_geometry(len(points), D, FreeDiffusion(), 4 * H, H, r0=points, K=2, K_c3=2, sub_steps=2,
                       window_T=2 * H, field_basis=field, field_read_interval=H, raw_subset=len(points),
                       require_gpu=False)


def _sum_chain(output, operations):
    """Return the sequential float32 additions' terms, and the initial value."""
    terms = []
    while operations[output].primitive.name == "add":
        assert output.aval.dtype == np.dtype("float32")
        output, term = operations[output].invars
        terms.append(term)
    return terms, output


def _moment_term_roundings(term, operations):
    """Count device arithmetic from the midpoint and endpoint reads, plus the half-interval cast."""
    from jax.extend.core import Literal

    pending = [term]
    visited = set()
    count = 0
    half_casts = 0
    while pending:
        value = pending.pop()
        if isinstance(value, Literal):
            assert value.aval.dtype == np.dtype("float32")
            half_casts += 1
            continue
        if value in visited or value not in operations:
            continue
        visited.add(value)
        eq = operations[value]
        if "field_moment_term" not in str(eq.source_info.name_stack):
            continue
        if eq.primitive.name in ("add", "mul"):
            assert value.aval.dtype == np.dtype("float32")
            count += 1
        else:
            assert eq.primitive.name == "broadcast_in_dim"
        pending.extend(eq.invars)
    assert half_casts == 1
    return count + half_casts


@pytest.mark.parametrize("blocks", [4, 17], ids=["partial-ring", "full-and-tail"])
def test_cpu_stage_counts_match_traced_float32_arithmetic(blocks):
    """Compare the fixed-step record with dataflow through a moment, a ring and a window."""
    import jax.numpy as jnp
    from dmipy_replay import Envelope
    from dmipy_sim import walk
    from dmipy_sim.engine.accumulate import Kind, moment_scan, ring_scan

    block_h = H / 8
    window_T = blocks * block_h
    envelope = Envelope(name="fixture", band_hz=4000.0, G_max=0.08, B0_list=(3.0,),
                        chi_max=1e-7, rho2_max=0.0, max_refocusing_pulses=2)
    walked = walk(cell().spec, 2, 2 * window_T, block_h, envelope=envelope, seed=3, require_gpu=False,
                  K=4, K_c3=4, window_T=window_T, field_read_interval=2 * block_h / 5,
                  sub_steps=25, accumulation_dtype="float32")
    assert walked.field_coeffs.shape[:2] == (2, 2)
    acc = walked.field_roundoff_model["components"]["accumulation"]
    block, ring, window = acc["stages"]
    assert [s["name"] for s in (block, ring, window)] == ["block_moments", "ring_projection", "window_accumulator"]
    assert all(s["precision"] == "float32" for s in (block, ring, window))

    # One dynamic read lane suffices: the same field-independent loops run for every
    # walker and window. Supply positions without tracing unrelated wall and field physics.
    kind = Kind(inner=lambda pos, _: (pos + jnp.float32(0.1), None), pos_of=lambda pos: pos,
                read_pos_of=lambda pos: pos)
    cadence = walked.block["field_read"]
    assert (cadence["steps_per_block"], cadence["n_read"]) == (25, 10)

    def moments(pos, previous):
        _, values = moment_scan(kind, (pos, previous, None, None), cadence["steps_per_block"], walked.m,
                                dtype=jnp.float32, read=lambda p: p[:1], n_ch=1,
                                n_read=cadence["n_read"], dt_f=cadence["dt_f"])
        return values[4]

    output, operations = _trace_operations(moments, jnp.ones(3, jnp.float32), jnp.ones(1, jnp.float32))
    increments, zero = _sum_chain(output, operations)
    assert operations[zero].primitive.name == "broadcast_in_dim"
    assert block["n"] == len(increments)
    for increment in increments:
        stack = operations[increment]
        assert stack.primitive.name in ("stack", "concatenate")
        assert block["c_j"] == [_moment_term_roundings(term, operations) for term in stack.invars]

    def window_projection(field_moments):
        # A distinct dynamic moment for each block prevents folding away a ring term.
        def interval(carry, b):
            return carry, None, (jnp.zeros((walked.m + 1, 3), jnp.float32), None,
                                 jnp.zeros(3, jnp.float32), None, field_moments[b],
                                 jnp.zeros(1, jnp.float32), jnp.zeros(1, jnp.float32), None, None)

        return ring_scan(interval, None, blocks, walked.K, walked.m, has_blt=False, dtype=jnp.float32,
                         K_c3=walked.K_c3, n_ch=1)[3]

    output, operations = _trace_operations(window_projection, jnp.ones((blocks, walked.m + 1, 1), jnp.float32))
    rings, zero = _sum_chain(output, operations)
    assert operations[zero].primitive.name == "broadcast_in_dim"
    assert window["n"] == len(rings)
    ring_counts = []
    for projected in rings:
        terms, first_product = _sum_chain(projected, operations)
        products = [first_product, *terms]
        assert all(operations[p].primitive.name == "mul" and p.aval.dtype == np.dtype("float32") for p in products)
        # The first product seeds the sum, so a ring of n terms has n - 1 adds.
        ring_counts.append(len(products))
    assert ring["n"] == max(ring_counts)
    traced_blocks = sum(ring_counts) // len(block["c_j"])
    traced_intervals = traced_blocks * len(increments)
    assert acc["n_terms"] == traced_intervals + 1  # includes the initial endpoint read

    # Pin the helper's gamma independently, then use its result at the traced
    # length to check the stored total. A shared error in the helper and writer
    # would otherwise pass a comparison using the helper alone.
    qv = np.asarray(walked.qv_field)
    u = float(np.finfo(qv.dtype).eps) / 2
    assert acc["u_a"] == u
    qv_nu = (traced_intervals + 11) * u
    sum_nu = (traced_intervals + 4) * u
    pad = 1 + 8 * np.finfo(np.float64).eps
    qv_exact = qv.astype(np.float64) / (1 - qv_nu / (1 - qv_nu))
    expected_acc = (sum_nu / (1 - sum_nu)) * np.sqrt(traced_intervals * qv_exact) * pad
    accumulation = _accumulation_bound_channels(qv, traced_intervals)
    assert np.any(expected_acc > 0)
    np.testing.assert_allclose(accumulation, expected_acc, rtol=1e-14, atol=0)

    model = walked.field_roundoff_model
    components = model["components"]
    names = walked.field_basis.channel_names
    rho = np.array([components["read"]["rho"][name] for name in names])
    projection = components["projection"]
    F = np.array([projection["F"][name] for name in names])
    l1 = np.array([max(model["l1_M"][str(w)]) for w in range(walked.n_windows)])
    channel_totals = accumulation + l1[:, None] * (rho + projection["c_P"] * (F + rho))
    expected_total = np.stack([
        channel_totals[..., [i for i, name in enumerate(names) if name.startswith(prefix)]].max(axis=-1)
        for prefix in ("iso_", "aniso_")
    ], axis=-1) * pad
    np.testing.assert_allclose(walked.field_roundoff, expected_total, rtol=1e-14, atol=0)


def test_reader_opens_the_regenerated_writer_fixture():
    path = Path(__file__).parents[1] / "data" / "field_roundoff" / "field_roundoff.rpk"
    expected, _ = path.with_suffix(".sha256").read_text().split()
    assert sha256(path.read_bytes()).hexdigest() == expected
    pack = read_rpk(str(path))
    assert pack.meta["walk_params"]["block"]["field_roundoff_version"] == 2
    term = pack.fidelity["terms"]["field_roundoff"]
    assert term["version"] == 2 and term["backend"] == "jax"
    for name in ("read", "projection", "accumulation"):
        assert name in term["components"]
    block_moments = term["components"]["accumulation"]["stages"][0]
    assert block_moments["name"] == "block_moments" and block_moments["c_j"] == [3, 4, 5, 6]
    assert len(term["l1_M"]) == pack.n_windows
