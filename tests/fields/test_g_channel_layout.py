"""The released g-channel layout (8 salted buckets + P1..P5, P1 dense) and its pinned spec digest."""
import hashlib

import numpy as np
import pytest

from dmipy_sim.fields.salted import (LAYOUT_G, LAYOUT_MOMENT_ORDER, LAYOUT_SPEC_SHA256, g_channel_layout,
                                     sketch_record, spec_json)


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
