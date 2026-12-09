"""The released g-channel layouts and their pinned spec digests: 8 salted-hash/1 buckets + P1..P5 (13 columns), and
four salted-hash/2 sketches of 4 buckets, one per outer-radius quartile, + P1..P5 (21 columns); P1 dense in both."""
import hashlib
import json

import numpy as np
import pytest

from dmipy_sim.fields.salted import (LAYOUT_G, LAYOUT_G_GROUP, LAYOUT_MOMENT_ORDER, LAYOUT_SPEC_SHA256,
                                     LAYOUT_SPEC_SHA256_GROUPED, g_channel_layout, grouped_spec_json,
                                     sketch_record, spec_json, validate_sketch)


def test_pinned_digest_is_the_canonical_spec_of_the_layout():
    spec = spec_json(LAYOUT_G, range(1, LAYOUT_MOMENT_ORDER + 1))
    assert hashlib.sha256(spec.encode()).hexdigest() == LAYOUT_SPEC_SHA256


def test_layout_binds_the_pinned_spec_through_the_walk_record():
    radii = np.linspace(0.5e-6, 2.5e-6, 37)
    W, selections, sketch = g_channel_layout(radii, [2 ** 62])
    assert W.shape == (37, 13)
    assert selections[0] == {"columns": [0], "selector": "all"}
    assert sorted(selections[0]["columns"] + selections[1]["columns"]) == list(range(13))
    assert np.all(W[:, sketch["columns"]] == 0)
    record = sketch_record(sketch["columns"], W.shape[1])
    assert record["sketch"]["spec_sha256"] == LAYOUT_SPEC_SHA256


def test_layout_columns_are_the_legendre_moments_of_the_radius():
    radii = np.array([0.5, 1.0, 1.7, 2.5]) * 1e-6
    W, _, _ = g_channel_layout(radii, [0])
    x = 2 * (radii - radii.min()) / (radii.max() - radii.min()) - 1
    np.testing.assert_allclose(W[:, 0], x)                                          # P1
    np.testing.assert_allclose(W[:, 9], (3 * x ** 2 - 1) / 2)                       # P2
    np.testing.assert_allclose(W[:, 12], (63 * x ** 5 - 70 * x ** 3 + 15 * x) / 8)  # P5


def test_another_moment_order_has_another_digest():
    W, _, sketch = g_channel_layout(np.linspace(1, 2, 5) * 1e-6, [0], moment_order=4)
    assert sketch_record(sketch["columns"], W.shape[1])["sketch"]["spec_sha256"] != LAYOUT_SPEC_SHA256


@pytest.mark.parametrize("radii", [[1e-6], [1e-6, 1e-6], [1e-6, np.nan]])
def test_degenerate_radii_are_refused(radii):
    with pytest.raises(ValueError, match="g_channel_layout requires"):
        g_channel_layout(radii, [0])


def test_a_walk_with_the_layout_records_the_pinned_spec():
    """End to end: the CPU producer walking the layout (two groups, salted sketch) records LAYOUT_SPEC_SHA256."""
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from tests.replay.test_weighted_field import N, cell, run_walk

    geometry = cell()
    radii = HollowCylinderField.of(geometry, read="exact").outer_radii
    W, selections, sketch = g_channel_layout(radii, [2 ** 63], moment_order=LAYOUT_MOMENT_ORDER)
    walk, _ = run_walk(geometry=geometry, field_weights=W, field_selections=selections, field_sketch=sketch,
                       start_voxel=np.zeros(N, np.int32))
    record = walk.work["weighted_field"]
    assert record["sketch"]["spec_sha256"] == LAYOUT_SPEC_SHA256
    assert [g["columns"] for g in walk.weighted_groups] == [selections[0]["columns"], selections[1]["columns"]]


def test_default_layout_is_unchanged():
    """The 13-column salted-hash/1 layout, byte for byte as before the grouped layout existed."""
    radii = np.linspace(0.5e-6, 2.5e-6, 37)
    W, selections, sketch = g_channel_layout(radii, [2 ** 62, 7])
    for other in (g_channel_layout(radii, [2 ** 62, 7], G=LAYOUT_G), g_channel_layout(radii, [2 ** 62, 7], groups=None)):
        assert np.array_equal(other[0], W) and other[1:] == (selections, sketch)
    digest = hashlib.sha256(np.ascontiguousarray(W, "<f8").tobytes()
                            + json.dumps([selections, sketch], sort_keys=True).encode()).hexdigest()
    assert digest == "70fd7ec400d1f4dac911f7c8d10893e50d37cd282020e21f64c4adb550406dc3"
    assert LAYOUT_SPEC_SHA256 == "c87f172b1ee3fca8a0c3b982da977ae269200d49f23561470bfa46df78a5b46e"


def test_pinned_grouped_digest_is_the_canonical_spec_of_the_layout():
    blocks = [list(range(1 + 4 * q, 5 + 4 * q)) for q in range(4)]
    spec = grouped_spec_json(LAYOUT_G_GROUP, range(1, LAYOUT_MOMENT_ORDER + 1), blocks)
    assert hashlib.sha256(spec.encode()).hexdigest() == LAYOUT_SPEC_SHA256_GROUPED
    fields = json.loads(spec)
    assert fields["rule"] == "salted-hash/2" and fields["G_g"] == 4 and fields["group_columns"] == blocks
    assert fields["group_rule"] == "outer-radius quartile, q = #(b_i > e_k)"
    assert fields["domain"] == "sha256('salted-hash/2')[:8] little-endian"


def quartile_layout(radii, thresholds=(2 ** 62,)):
    return g_channel_layout(radii, list(thresholds), groups="quartile")


def test_grouped_layout_columns():
    radii = np.random.default_rng(3).uniform(0.5e-6, 2.5e-6, 41)
    W, selections, sketch = quartile_layout(radii)
    assert W.shape == (41, 21)
    assert selections == [{"columns": [0], "selector": "all"},
                          {"columns": list(range(1, 21)), "selector": {"g-subset/1": [2 ** 62]}}]
    assert sketch["rule"] == "salted-hash/2" and sketch["G"] == 4 and sketch["columns"] == list(range(1, 17))
    W1, _, _ = g_channel_layout(radii, [2 ** 62])
    assert np.array_equal(W[:, 0], W1[:, 0])                     # P1
    assert np.array_equal(W[:, 17:], W1[:, 9:])                  # P2..P5
    edges = np.quantile(radii, [0.25, 0.5, 0.75])
    assert sketch["edges"] == edges.tolist()
    q = np.searchsorted(edges, radii, side="left")              # #(e_k < b_i), counted independently
    for group in range(4):
        for j in range(4):
            np.testing.assert_array_equal(W[:, 1 + 4 * group + j], (q == group).astype(float))
    assert validate_sketch(sketch, W, None, outer_radii=radii) == tuple(range(1, 17))


@pytest.mark.parametrize("n", [4, 37, 40, 101])
def test_grouped_layout_partitions_the_sources(n):
    radii = np.random.default_rng(n).uniform(0.5e-6, 2.5e-6, n)
    W, _, sketch = quartile_layout(radii)
    masks = W[:, 1:17].reshape(n, 4, 4)
    assert np.all((masks == 0) | (masks == 1))
    assert np.all(masks == masks[:, :, :1])                     # one mask per block
    np.testing.assert_array_equal(masks[:, :, 0].sum(axis=1), np.ones(n))      # the four masks sum to 1
    order = np.argsort(radii)
    groups = np.argmax(masks[:, :, 0], axis=1)
    assert np.all(np.diff(groups[order]) >= 0)                  # groups grow with the radius
    counts = np.bincount(groups, minlength=4)
    assert counts.max() - counts.min() <= 1 + (n < 8)            # quartiles


def test_grouped_record_binds_spec_and_edges():
    radii = np.linspace(0.5e-6, 2.5e-6, 37)
    other = radii * 1.1
    records = []
    for b in (radii, other):
        W, _, sketch = quartile_layout(b)
        record = sketch_record(sketch["columns"], W.shape[1], rule=sketch["rule"], G=sketch["G"],
                               edges=sketch["edges"])
        assert record["sketch"]["spec_sha256"] == LAYOUT_SPEC_SHA256_GROUPED
        assert [float.fromhex(h) for h in record["sketch"]["edges"]] == sketch["edges"]
        assert record["sketch"]["edges_sha256"] == hashlib.sha256(np.asarray(sketch["edges"], "<f8").tobytes()).hexdigest()
        records.append(record["sketch"])
    assert records[0]["spec"] == records[1]["spec"]              # one released spec on every substrate
    assert records[0]["edges_sha256"] != records[1]["edges_sha256"]


def test_grouped_layout_refusals():
    radii = np.linspace(1e-6, 2e-6, 9)
    with pytest.raises(ValueError, match="g_channel_layout.groups"):
        g_channel_layout(radii, [0], groups="tertile")
    with pytest.raises(ValueError, match="g_channel_layout.G is the salted-hash/1 bucket count"):
        g_channel_layout(radii, [0], groups="quartile", G=8)
    with pytest.raises(ValueError, match="g_channel_layout.G_group"):
        g_channel_layout(radii, [0], groups="quartile", G_group=17)


def test_a_walk_with_the_grouped_layout_records_the_pinned_spec():
    """End to end: the CPU producer walking the grouped layout records LAYOUT_SPEC_SHA256_GROUPED and the edges."""
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from tests.replay.test_weighted_field import N, cell, run_walk

    geometry = cell()
    radii = HollowCylinderField.of(geometry, read="exact").outer_radii
    W, selections, sketch = quartile_layout(radii, [2 ** 63])
    walk, _ = run_walk(geometry=geometry, field_weights=W, field_selections=selections, field_sketch=sketch,
                       start_voxel=np.zeros(N, np.int32))
    record = walk.work["weighted_field"]
    assert record["sketch"]["spec_sha256"] == LAYOUT_SPEC_SHA256_GROUPED
    assert record["sketch_columns"] == list(range(1, 17))
    assert record["sketch"]["edges"] == [float(e).hex() for e in np.quantile(radii, [0.25, 0.5, 0.75])]
    assert [g["columns"] for g in walk.weighted_groups] == [selections[0]["columns"], selections[1]["columns"]]
