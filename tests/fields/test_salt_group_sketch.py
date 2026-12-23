"""Exact and periodic near/far references for a source-quartile sketch with salt groups."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from dmipy_sim.fields.hollow_cylinder import (
    HollowCylinderField, _shift_fixed_columns, image_tail_bound, lattice_regular_part, series_tail,
)
from dmipy_sim.fields.salted import (RULE_SALT_GROUP, SALT_GROUP_RULE, check_sketch_record, g_channel_layout,
                                     salt_groups, signed_buckets, sketch_record)
from dmipy_sim.fields.weighted import far_sketch_read, far_sketch_tables
from dmipy_sim.replay.weighted_field import check_weight_rule
from tests.fields.test_salted_field import N_GROUPED, compact_modes, forty_cell, make_grouped_walk
from tests.replay.test_weighted_field import H, K, K_POSITION, assert_same_bits, run_walk


@pytest.mark.parametrize("order", [0, 10, 511])
def test_fixed_column_shift_preserves_taylor_bytes(order):
    rng = np.random.default_rng(42)
    alpha = rng.normal(size=(5, 512)) + 1j * rng.normal(size=(5, 512))
    tau = np.array([-.25+.125j, 0j, .0625-.25j])
    scale = .03125
    expected = np.broadcast_to(alpha, (len(tau), *alpha.shape)).copy()
    for i in range(order + 1):
        for j in range(alpha.shape[1] - 2, i - 1, -1):
            expected[..., j] += tau[:, None] * expected[..., j + 1]
    expected = expected[..., :order + 1] * scale ** np.arange(order + 1)
    assert_same_bits(_shift_fixed_columns(alpha, tau, order, scale), expected, "fixed-column series")


# Key word 0, key word 1, salt group at S=32, salt group at S=4.
SALT_GROUP_VECTORS = (
    (0x00000000, 0x00000000, 24, 0),
    (0x00000001, 0x00000000, 21, 1),
    (0x00000000, 0x00000001, 30, 2),
    (0x00000001, 0x00000001, 2, 2),
    (0xffffffff, 0x00000000, 7, 3),
    (0x00000000, 0xffffffff, 5, 1),
    (0xffffffff, 0xffffffff, 17, 1),
    (0x80000000, 0x80000000, 3, 3),
    (0x12345678, 0x90abcdef, 22, 2),
    (0x90abcdef, 0x12345678, 28, 0),
    (0xdeadbeef, 0x10203040, 19, 3),
    (0x00c0ffee, 0xdeadbeef, 1, 1),
    (0x13579bdf, 0x2468ace0, 1, 1),
    (0x01234567, 0x89abcdef, 20, 0),
    (0x89abcdef, 0x01234567, 5, 1),
    (0xa5a5a5a5, 0x5a5a5a5a, 20, 0),
)

# Salt group ID, source index, sign, zero-based bucket at four buckets per source quartile.
SOURCE_VECTORS = (
    (0, 0, -1, 0),
    (0, 1, -1, 1),
    (0, 2, +1, 2),
    (0, 3, +1, 0),
    (1, 0, -1, 3),
    (1, 1, -1, 0),
    (1, 2, -1, 0),
    (1, 3, -1, 1),
    (2, 11, +1, 1),
    (3, 15, -1, 1),
    (4, 23, -1, 3),
    (7, 64, -1, 1),
    (15, 63, +1, 1),
    (16, 85, +1, 1),
    (31, 128, -1, 0),
    (32, 127, +1, 3),
    (128, 255, -1, 0),
    (255, 256, -1, 2),
)


def _mix(x):
    """Scalar SplitMix64 with explicit integer wraparound."""
    mask = (1 << 64) - 1
    x = (x + 0x9E3779B97F4A7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return x ^ (x >> 31)


def _scalar_salt_group(key, S):
    domain = int.from_bytes(sha256(b"salted-hash/3:group").digest()[:8], "little")
    k0, k1 = map(int, key)
    return (_mix((k0 | (k1 << 32)) ^ domain) >> 32) % S


def _scalar_weights(radii, salt_group, G):
    """Signed selection matrix from the scalar hash and radius-derived source quartiles."""
    domain = int.from_bytes(sha256(b"salted-hash/3").digest()[:8], "little")
    quartiles = np.searchsorted(np.quantile(radii, [0.25, 0.5, 0.75]), radii, side="left")
    weights = np.zeros((len(radii), 4 * G))
    for i, q in enumerate(quartiles):
        z = _mix(int(salt_group) ^ domain ^ _mix(i))
        weights[i, q * G + (z >> 32) % G] = 1 if z & 1 else -1
    return weights


def _layout(field, S):
    return g_channel_layout(field.outer_radii, [2**64], rule=RULE_SALT_GROUP, S=S, group_rule=SALT_GROUP_RULE)


def _periodic_source_fields(field, points):
    """Direct (source, point, 12) fields in float64, before any sketch or near/far split."""
    import jax.numpy as jnp
    from dmipy_analytic.fields import hollow_cylinder_basis

    L = field.L
    delta = (points[None, :, :2] - field.centers[:, None] + L / 2) % L - L / 2
    rho = np.concatenate((delta, np.zeros_like(delta[..., :1])), axis=-1)
    a, b = field.inner_radii[:, None], field.outer_radii[:, None]
    fields = hollow_cylinder_basis(rho, [0., 0., 1.], a, b)
    images = lattice_regular_part(jnp.asarray(delta[..., 0] + 1j * delta[..., 1]), L)
    tail = (b**2 - a**2) * np.asarray(images)
    fields[..., 1] -= tail.real / 2
    fields[..., 2] += tail.real / 2
    fields[..., 3] += tail.imag / 2
    fields[..., 6] += tail.real / 12
    fields[..., 7] -= tail.real / 12
    fields[..., 9] -= tail.imag / 12
    return fields


@pytest.fixture(scope="module")
def salt_group_walk():
    geom = forty_cell()
    field = HollowCylinderField.of(geom, read="exact")
    weights, selections, spec = _layout(field, S=4)
    walk, _ = run_walk(geometry=geom, n=N_GROUPED, raw_subset=N_GROUPED, first_walker=17, walker_batch_size=19,
                       field_weights=weights, field_sketch=spec, field_selections=selections,
                       start_voxel=np.zeros(N_GROUPED, np.int32))
    return walk, weights, spec


def test_salt_group_exact_walk_matches_scalar_source_sums(salt_group_walk, x64):
    walk, _, spec = salt_group_walk
    subset = walk.weighted_groups[1]
    ids = np.array([_scalar_salt_group(key, spec["S"]) for key in subset["keys"]])
    weights = np.stack([_scalar_weights(walk.field_basis.outer_radii, g, spec["G"]) for g in ids])
    points = np.asarray(walk.raw_positions[subset["rows"]], dtype=np.float64)
    fields = _periodic_source_fields(walk.field_basis, points.reshape(-1, 3))
    fields = fields.reshape(weights.shape[1], *points.shape[:2], 12)
    sums = np.einsum("srtc,rsk->rktc", fields, weights)
    expected = compact_modes(sums).transpose(0, 2, 1, 3, 4)
    sketch = [subset["columns"].index(c) for c in spec["columns"]]
    # Same float32 accumulation budget as the exact per-walker sketch fixture.
    np.testing.assert_allclose(subset["coeffs"][:, :, sketch], expected, rtol=0,
                               atol=np.max(np.abs(expected)) * 2**-13)
    codes = signed_buckets(None, fields.shape[0], spec["G"], RULE_SALT_GROUP, S=spec["S"])
    assert codes.shape == (spec["S"], fields.shape[0])
    assert codes.dtype == np.int8 and codes.nbytes == spec["S"] * fields.shape[0]
    assert len(np.unique(ids)) == spec["S"]
    first, second = np.flatnonzero(ids == ids[0])[:2]
    actual_ids = salt_groups(subset["keys"], spec["S"])
    np.testing.assert_array_equal(codes[actual_ids[first]], codes[actual_ids[second]])
    assert np.unique(codes[actual_ids], axis=0).shape[0] == spec["S"]


@pytest.mark.parametrize("S", [4, 32])
def test_far_sketch_matches_exact_in_every_cell(S, x64):
    from dmipy_analytic.fields import hollow_cylinder_basis

    field = HollowCylinderField.of(forty_cell(), read="near_far", order=10, near_cells=1)
    weights, _, spec = _layout(field, S)
    tables = far_sketch_tables(field, weights, spec)
    nf = field.near_far()
    G, cs = nf["cells_per_side"], nf["cell_size"]
    ix, iy = np.indices((G, G)).reshape(2, -1)
    centers = -field.L / 2 + cs * (np.column_stack((ix, iy)) + 0.5)
    rng = np.random.default_rng(16)
    points = centers[:, None, :] + cs * rng.uniform(-0.5, 0.5, (G * G, 3, 2))
    points[:, 0] = centers
    points = np.column_stack((points.reshape(-1, 2), np.zeros(points.shape[0] * points.shape[1])))
    fields = _periodic_source_fields(field, points)
    n_col = len(spec["columns"])
    assert tables["coefficients"].shape == (G * G, S, n_col, nf["order"] + 1)
    assert tables["coefficients"].dtype.str == "<c16" and tables["coefficients"].flags.c_contiguous
    assert tables["table_bytes"] == G**2 * S * n_col * (nf["order"] + 1) * 16
    assert tables["sha256"] == sha256(tables["coefficients"].tobytes()).hexdigest()
    assert tables["byte_definition"] == (
        "little-endian complex128 (binary64 real then imaginary), C order (cell, salt_group, column, power)"
    )

    channels = np.zeros(12)
    channels[[1, 2, 3]] = 0.5
    channels[[6, 7, 9]] = 1 / 12
    far_sources = np.ones((G * G, len(fields)), dtype=bool)
    rows, slots = np.nonzero(nf["near"] >= 0)
    far_sources[rows, nf["near"][rows, slots]] = False
    delta = (centers[:, None] - field.centers + field.L / 2) % field.L - field.L / 2
    d = np.where(far_sources, np.linalg.norm(delta, axis=-1), np.inf)
    rho, order = nf["half_diagonal"], nf["order"]
    areas = field.outer_radii**2 - field.inner_radii**2
    source_bound = (series_tail(rho / d, order) / d**2 + image_tail_bound(rho, field.L, order)) * areas
    center_fields = fields[:, ::3, :]
    offsets = np.concatenate((delta, np.zeros_like(delta[..., :1])), axis=-1)
    nearest = hollow_cylinder_basis(offsets, [0., 0., 1.], field.inner_radii, field.outer_radii)
    nonlocal_fields = center_fields.transpose(1, 0, 2) - np.where(far_sources[..., None], 0, nearest)
    nonlocal_values = -2 * nonlocal_fields[..., 1] + 2j * nonlocal_fields[..., 3]
    # The separate roundoff allowance covers float64 lattice cancellation, FFT and reductions.
    eps = np.finfo(np.float64).eps
    roundoff = 4096 * eps * (np.abs(fields).sum(axis=0).max() + areas.sum() / field.L**2)
    for g in range(S):
        explicit = _scalar_weights(field.outer_radii, g, spec["G"])
        np.testing.assert_allclose(tables["bound"][:, g], source_bound @ np.abs(explicit),
                                   atol=0, rtol=64 * (order + 3) * eps)
        exact = np.einsum("spk,sc->pck", fields, explicit)
        ref = far_sketch_read(field, tables, points, g)
        bound = np.repeat(tables["bound"][:, g], 3, axis=0)[..., None] * channels
        err = np.abs(ref - exact)
        assert np.all(err <= bound + roundoff), (S, g, float(np.max(err - bound)), roundoff)

        # The constant term is the exact periodic sum less the near sources' nearest-image field.
        np.testing.assert_allclose(tables["coefficients"][:, g, :, 0], nonlocal_values @ explicit,
                                   atol=roundoff, rtol=0)


def test_positive_single_bucket_sketch_matches_fixed_series(monkeypatch, x64):
    from dmipy_sim.fields import salted

    field = HollowCylinderField.of(forty_cell(), read="near_far", order=10, near_cells=1)
    S = 4
    weights, _, spec = g_channel_layout(field.outer_radii, [2**64], rule=RULE_SALT_GROUP, S=S,
                                       G_group=1, group_rule=SALT_GROUP_RULE)

    def positive_bucket(_keys, n_sources, G, rule, *, S):
        assert G == 1 and rule == RULE_SALT_GROUP
        return np.ones((S, n_sources), dtype=np.int8)

    monkeypatch.setattr(salted, "signed_buckets", positive_bucket)
    sketch = far_sketch_tables(field, weights, spec)
    fixed = field.weighted_near_far(weights[:, spec["columns"]])
    near_counts = (field.near_far()["near"] >= 0).sum(axis=1)
    cell = near_counts.argmax()
    assert near_counts[cell] > 0
    expected = fixed["coefficients"][cell]
    # A per-power scale also checks the high powers whose coefficients are much smaller.
    scale = np.abs(expected).max(axis=0)
    error = np.abs(sketch["coefficients"][cell] - expected)
    assert np.all(error <= 64 * np.finfo(np.float64).eps * scale)


def test_salt_group_record_rederives_the_walk_assignment(salt_group_walk):
    walk, weights, spec = salt_group_walk
    meta = walk.work["weighted_field"]
    record = meta["sketch"]
    keys = walk.weighted_groups[1]["keys"]
    assert check_sketch_record(record, meta["sketch_columns"], weights.shape[1], S=spec["S"]) == RULE_SALT_GROUP
    check_weight_rule({"weights": meta}, weights)
    assert set(record) == {"rule", "G", "edges", "edges_sha256", "S", "group_rule"}
    assert record["rule"] == RULE_SALT_GROUP
    assert record["S"] == spec["S"] and record["G"] == spec["G"]
    assert record["edges"] == [float(e).hex() for e in spec["edges"]]
    assert record["edges_sha256"] == sha256(np.asarray(spec["edges"], dtype="<f8").tobytes()).hexdigest()
    assert record["group_rule"] == "(sm64(K ^ D_group) >> 32) % S"
    bound = json.dumps({"sketch": record, "sketch_columns": spec["columns"]}, sort_keys=True, separators=(",", ":"))
    assert meta["sketch_sha256"] == sha256(bound.encode("ascii")).hexdigest()
    np.testing.assert_array_equal(salt_groups(keys, record["S"]), [_scalar_salt_group(k, spec["S"]) for k in keys])

    for bad, name in [(dict(record, S=32), "S"), (dict(record, group_rule="other"), "group_rule")]:
        with pytest.raises(ValueError, match=rf"weighted_field\.sketch\.{name}"):
            check_weight_rule({"weights": dict(meta, sketch=bad)}, weights)
    other = sketch_record(spec["columns"], weights.shape[1], rule=RULE_SALT_GROUP, G=spec["G"],
                          edges=spec["edges"], S=32, group_rule=SALT_GROUP_RULE)
    with pytest.raises(ValueError, match=r"weighted_field\.sketch\.S"):
        check_sketch_record(other["sketch"], spec["columns"], weights.shape[1], S=spec["S"])


def test_salt_group_layout_only_changes_the_salt_specification():
    radii = np.linspace(1e-6, 2e-6, 40)
    weights, selections, prior = g_channel_layout(radii, [2**64], groups="quartile")
    current, selected, sketch = g_channel_layout(radii, [2**64], rule=RULE_SALT_GROUP, S=4, group_rule=SALT_GROUP_RULE)
    np.testing.assert_array_equal(weights, current)
    assert selections == selected
    assert sketch == dict(prior, rule=RULE_SALT_GROUP, S=4, group_rule=SALT_GROUP_RULE)
    with pytest.raises(ValueError, match=r"g_channel_layout\.group_rule"):
        g_channel_layout(radii, [2**64], rule=RULE_SALT_GROUP, S=4)
    with pytest.raises(ValueError, match=r"field_sketch\.group_rule"):
        sketch_record(sketch["columns"], weights.shape[1], rule=RULE_SALT_GROUP, G=sketch["G"], edges=sketch["edges"], S=4)


@pytest.mark.parametrize("read", ["exact", "near_far"])
def test_public_walk_records_the_salt_groups(read):
    from dmipy_sim import walk
    from tests._envelope import walk_envelope

    geometry = forty_cell()
    field = HollowCylinderField.of(geometry, read="exact")
    weights, _, sketch = _layout(field, S=32)
    spec = geometry.spec
    result = walk(spec, n_walkers=8, T_max=4 * H, block_h=H, K=K_POSITION, block_order=0, K_c3=K,
                  field_read_interval=H, events_capacity=24, envelope=walk_envelope(of=spec),
                  field_source_read=read, field_weights=weights, field_mask=np.ones(8, bool),
                  field_sketch=sketch, require_gpu=False)
    record = result.work["weighted_field"]
    assert check_sketch_record(record["sketch"], record["sketch_columns"], weights.shape[1], S=32) == RULE_SALT_GROUP
    assert np.any(result.weighted_field_coeffs[:, :, sketch["columns"]] != 0)


def walk_ab_base(root):
    """Resolve the walk comparison's base commit from an override, CI merge, or local main ancestry."""
    override = os.environ.get("DMIPY_SIM_AB_BASE")
    try:
        if override is not None:
            args = ["rev-parse", "--verify", "--end-of-options", f"{override}^{{commit}}"]
        elif os.environ.get("GITHUB_ACTIONS") == "true":
            args = ["rev-parse", "--verify", "HEAD^1^{commit}"]
        else:
            remote_main = subprocess.run(["git", "show-ref", "--verify", "--quiet", "refs/remotes/origin/main"],
                                         cwd=root)
            main = "refs/remotes/origin/main" if remote_main.returncode == 0 else "refs/heads/main"
            args = ["merge-base", main, "HEAD"]
        return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.STDOUT, text=True).strip()
    except subprocess.CalledProcessError as exc:
        pytest.fail(f"walk_ab_base_unavailable: git {' '.join(args)}: {exc.output.strip()}", pytrace=False)
    except OSError as exc:
        pytest.fail(f"walk_ab_base_unavailable: {exc}", pytrace=False)


def test_salted_hash_2_walk_matches_main_baseline(tmp_path, record_property):
    """The grouped fixture produces identical /2 coefficient bytes on main and the current checkout."""
    root = Path(__file__).resolve().parents[2]
    base = walk_ab_base(root)
    record_property("walk_ab_base", base)
    worktree = tmp_path / "base"
    output = tmp_path / "coefficients.npz"
    checkout = subprocess.run(["git", "worktree", "add", "--quiet", "--detach", str(worktree), base],
                              cwd=root, capture_output=True, text=True)
    if checkout.returncode:
        pytest.fail(f"walk_ab_base_unavailable: worktree for {base}: {checkout.stderr.strip()}", pytrace=False)
    # Import the base package before adding the current test harness so both walks
    # use the same fixture code, including its original seeding and voxel labels.
    script = """
from pathlib import Path
import sys
import dmipy_sim

assert Path(dmipy_sim.__file__).resolve().parent == Path.cwd() / "dmipy_sim"
sys.path.insert(0, sys.argv[1])
import tests.conftest  # configure the same persistent JAX cache as the parent
import numpy as np
from tests.fields.test_salted_field import make_grouped_walk

walk, *_ = make_grouped_walk()
np.savez(sys.argv[2], coefficients=walk.weighted_groups[1]["coeffs"])
"""
    try:
        subprocess.run([sys.executable, "-c", script, str(root), str(output)], cwd=worktree,
                       env={**os.environ, "PYTHONPATH": str(worktree)}, check=True)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(worktree)], cwd=root, check=True)

    with np.load(output, allow_pickle=False) as baseline:
        expected = baseline["coefficients"]
    actual = make_grouped_walk()[0].weighted_groups[1]["coeffs"]
    assert_same_bits(actual, expected, f"salted-hash/2 coefficients against base {base}")


@pytest.mark.parametrize("invalid", [{}, {"S": 0}, {"S": 257}, {"S": True}, {"S": 4.0}])
def test_exact_walk_refuses_missing_or_invalid_salt_group_count(invalid):
    geometry = forty_cell()
    field = HollowCylinderField.of(geometry, read="exact")
    weights, _, spec = _layout(field, S=4)
    del spec["S"]
    with pytest.raises(ValueError, match=r"field_sketch\.S"):
        run_walk(geometry=geometry, field_weights=weights, field_mask=np.ones(N_GROUPED, bool),
                 field_sketch=spec | invalid, n=N_GROUPED)


def test_salt_group_golden_vectors():
    vectors = np.array(SALT_GROUP_VECTORS, dtype=np.uint32)
    keys = vectors[:, :2]
    np.testing.assert_array_equal(salt_groups(keys, 32), vectors[:, 2])
    np.testing.assert_array_equal(salt_groups(keys, 4), vectors[:, 3])
    np.testing.assert_array_equal(salt_groups(keys, 1), np.zeros(len(keys), dtype=np.uint8))
    salt_id, source, sign, bucket = np.array(SOURCE_VECTORS).T
    codes = signed_buckets(None, 257, 4, RULE_SALT_GROUP, S=256)[salt_id, source]
    np.testing.assert_array_equal(np.sign(codes), sign)
    np.testing.assert_array_equal(np.abs(codes) - 1, bucket)


def _binomial_count_bound(n, p, comparisons):
    """Two-sided Bernstein bound with a 1% family-wise probability over the declared comparisons."""
    log = np.log(2 * comparisons / 0.01)
    return np.sqrt(2 * log * n * p * (1 - p)) + 2 * log / 3


def test_salt_group_assignment_balances_the_walk_key_stream():
    from dmipy_sim.engine.physics import seed_keys, walker_keys

    n = 32768
    _, _, walker_key = seed_keys(3)
    keys = np.asarray(walker_keys(walker_key, 17, n))
    for S in (4, 32):
        counts = np.bincount(salt_groups(keys, S), minlength=S)
        assert np.all(np.abs(counts - n / S) <= _binomial_count_bound(n, 1 / S, 4 + 32)), (S, counts)


def test_every_salt_group_pair_has_independent_signs_and_buckets():
    S, n_sources, G = 32, 8192, 4
    codes = signed_buckets(None, n_sources, G, RULE_SALT_GROUP, S=S)
    left, right = np.triu_indices(S, k=1)
    comparisons = 2 * len(left)
    for name, agree, p in [
        ("signs", (codes[left] > 0) == (codes[right] > 0), 0.5),
        ("buckets", np.abs(codes[left]) == np.abs(codes[right]), 1 / G),
    ]:
        counts = agree.sum(axis=1)
        assert np.all(np.abs(counts - n_sources * p) <= _binomial_count_bound(n_sources, p, comparisons)), (
            name, counts.min(), counts.max())
