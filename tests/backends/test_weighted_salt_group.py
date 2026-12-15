"""Producer dispatch of a planned salt-group far series."""

from types import SimpleNamespace

import numpy as np
import pytest

from dmipy_sim import walk
from dmipy_sim.engine import backends
from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
from dmipy_sim.fields.salted import RULE, RULE_GROUPED, RULE_SALT_GROUP, SALT_GROUP_RULE, g_channel_layout, sketch_record
from dmipy_sim.fields.weighted import far_sketch_tables
from dmipy_sim.spec.build import geometry_from_spec
from tests._envelope import walk_envelope
from tests.backends.test_backend_hook import coefficient_batch
from tests.fields.test_salted_field import forty_cell


class _WeightedStill(backends.Backend):
    """Return stationary coefficients and record the received weighted arguments."""

    name = "weighted-still"
    capabilities = frozenset({backends.PACKED_MYELINATED, backends.FIELD_IN_WALK, backends.WEIGHTED_FIELD,
                              backends.WEIGHTED_SALT_GROUP, "weighted_near_far"})
    weighted_capacity = 21

    def __init__(self):
        self.weighted_calls = []

    def walk_weighted(self, request, r0, keys, *, mask, selections, weights, digest, start_voxel, sketch, partition,
                      **table_arguments):
        self.weighted_calls.append((request, sketch, table_arguments))
        rows = np.flatnonzero(mask)
        metadata = sketch_record(sketch["columns"], weights.shape[1], rule=sketch["rule"], G=sketch["G"],
                                 edges=sketch.get("edges"), S=sketch.get("S"), group_rule=sketch.get("group_rule"))
        coeffs = np.zeros((len(rows), request.n_windows, weights.shape[1], 2, request.K_c3), np.float32)
        result = SimpleNamespace(digest=digest, shape=weights.shape, selections_digest=None, metadata=metadata,
                                 rows=rows, coeffs=coeffs)
        return coefficient_batch(request, r0, precision="float32", comp=np.zeros(len(r0), np.int8)), result


class _LegacyWeightedStill(_WeightedStill):
    capabilities = _WeightedStill.capabilities - {backends.WEIGHTED_SALT_GROUP}


@pytest.fixture(scope="module")
def planned_walk():
    spec = forty_cell().spec
    field = HollowCylinderField.of(geometry_from_spec(spec), read="near_far")
    weights, _, sketch = g_channel_layout(field.outer_radii, [2**63], rule=RULE_SALT_GROUP, S=4,
                                         group_rule=SALT_GROUP_RULE, G_group=1, moment_order=1)
    plan = far_sketch_tables(field, weights, sketch)
    settings = dict(n_walkers=4, T_max=4e-6, block_h=1e-6, K=2, K_c3=2, field_read_interval=1e-6,
                    block_order=0, envelope=walk_envelope(of=spec), require_gpu=False, walker_batch_size=2, field_pilot="jax",
                    field_source_read="near_far", field_weights=weights, field_mask=np.array([True, False, True, False]),
                    field_sketch=dict(sketch, far_table_sha256=plan["sha256"]), field_sketch_table=plan["coefficients"])
    return spec, field.outer_radii, settings


def test_salt_group_table_arrives_unchanged(planned_walk):
    spec, radii, settings = planned_walk
    backend = _WeightedStill()
    result = walk(spec, backend=backend, **settings)
    assert len(backend.weighted_calls) == 2
    source_ids = tuple(range(1, len(radii) + 1))
    for request, sketch, table_arguments in backend.weighted_calls:
        lumen = source_ids + (0,) * (request.geometry.N_max - len(source_ids))
        assert request.field_source_labels == (0,) + lumen + tuple(-i for i in lumen)
        assert table_arguments["salt_table"] is settings["field_sketch_table"]
        assert sketch["S"] == settings["field_sketch"]["S"]
        assert sketch["group_rule"] == settings["field_sketch"]["group_rule"]
        assert sketch["far_table_sha256"] == settings["field_sketch"]["far_table_sha256"]
    assert result.work["far_table_sha256"] == settings["field_sketch"]["far_table_sha256"]


def test_salt_group_table_requires_declared_backend_capability(planned_walk):
    spec, _, settings = planned_walk
    backend = _LegacyWeightedStill()
    with pytest.raises(ValueError, match="weighted_salt_group"):
        walk(spec, backend=backend, **settings)
    assert not backend.weighted_calls


def test_routed_salt_group_sketch_requires_table(planned_walk):
    spec, _, settings = planned_walk
    backend = _WeightedStill()
    with pytest.raises(ValueError, match="field_sketch_table is required"):
        walk(spec, backend=backend, **(settings | dict(field_sketch_table=None)))
    assert not backend.weighted_calls


@pytest.mark.parametrize("field_read", ["exact", "near_far"])
def test_jax_reader_refuses_a_salt_group_table(planned_walk, field_read):
    spec, _, settings = planned_walk
    with pytest.raises(ValueError, match="field_sketch_table.*JAX"):
        walk(spec, **(settings | dict(field_source_read=field_read)))


@pytest.mark.parametrize("rule", [RULE, RULE_GROUPED])
def test_legacy_sketch_dispatch_omits_salt_table(planned_walk, rule):
    spec, radii, settings = planned_walk
    weights, _, sketch = g_channel_layout(radii, [2**63], rule=rule, moment_order=1)
    backend = _LegacyWeightedStill()
    settings = settings | dict(field_weights=weights, field_sketch=sketch, field_source_read="exact")
    with pytest.raises(ValueError, match="field_sketch_table requires field_sketch.rule"):
        walk(spec, backend=backend, **settings)
    assert not backend.weighted_calls

    walk(spec, backend=backend, **(settings | dict(field_sketch_table=None)))
    assert len(backend.weighted_calls) == 2
    for _, received, table_arguments in backend.weighted_calls:
        assert received == sketch
        assert not table_arguments


@pytest.mark.parametrize(("alter", "refusal"), [
    (lambda table: table.astype(np.complex64), "requires a C-contiguous little-endian complex128"),
    (np.asfortranarray, "requires a C-contiguous little-endian complex128"),
    (lambda table: table[:-1], "requires shape"),
], ids=["dtype", "order", "shape"])
def test_salt_group_table_refuses_wrong_array_layout(planned_walk, alter, refusal):
    spec, _, settings = planned_walk
    backend = _WeightedStill()
    settings = settings | dict(field_sketch_table=alter(settings["field_sketch_table"]))
    with pytest.raises(ValueError, match=f"field_sketch_table {refusal}"):
        walk(spec, backend=backend, **settings)
    assert not backend.weighted_calls


@pytest.mark.parametrize("name", ["group_rule", "far_table_sha256"])
def test_routed_salt_group_sketch_requires_plan_metadata(planned_walk, name):
    spec, _, settings = planned_walk
    backend = _WeightedStill()
    sketch = {key: value for key, value in settings["field_sketch"].items() if key != name}
    with pytest.raises(ValueError, match=rf"field_sketch\.{name}"):
        walk(spec, backend=backend, **(settings | dict(field_sketch=sketch)))
    assert not backend.weighted_calls
