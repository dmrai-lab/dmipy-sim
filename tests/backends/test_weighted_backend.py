"""Weighted dispatch and admission with a CPU reference backend."""
from types import SimpleNamespace

import numpy as np
import pytest

from dmipy_sim.engine import backends, core
from dmipy_sim.engine.physics import seed_walkers
from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
from dmipy_sim.fields.salted import g_channel_layout
from dmipy_sim.fields.selections import bind_group_rows
from dmipy_sim.fields.weighted import MAP_SAMPLE_WALKERS, check_modes
from tests.backends.test_backend_hook import _Still, coefficient_batch
from tests.replay.test_weighted_field import TEST_HOST, cell, make_pack, run_walk


N = 16
FIRST = 17


class _RoundoffBatch(backends.CoefficientBatch):
    pass


class _Reference(_Still):
    """A host backend that walks each supplied batch with the CPU reference kernels."""
    name = "weighted-reference"
    capabilities = frozenset({backends.PACKED_MYELINATED, backends.FIELD_IN_WALK,
                              backends.STORAGE_WINDOWS, "weighted_field"})
    weighted_capacity = 68
    with_reference = False

    def __init__(self):
        super().__init__()
        self.next_walker = FIRST
        self.weighted_requests = []

    def walk_weighted(self, request, r0, keys, *, mask, selections, weights, digest, start_voxel, sketch, partition,
                      roundoff_voxel):
        first = self.next_walker
        self.next_walker += len(r0)
        self.weighted_requests.append((request, weights.copy(), selections, start_voxel, sketch))
        _, _, expected_keys, _ = seed_walkers(request.geometry, len(r0), request.seed, r0, first_walker=first)
        np.testing.assert_array_equal(keys, expected_keys)
        walk, _ = run_walk(
            geometry=request.geometry, n=len(r0), seed=request.seed, first_walker=first, r0=r0,
            field_basis=request.field, K=request.K, K_c3=request.K_c3, block_order=request.m,
            sub_steps=request.sub_steps, field_read_interval=request.field_read_interval, raw_subset=0,
            field_mask=mask, field_selections=selections, field_weights=weights, field_partition=partition,
            start_voxel=start_voxel, field_sketch=sketch)
        record = walk.work["weighted_field"]
        assert digest == record["sha256"]
        result = SimpleNamespace(
            digest=record["sha256"], shape=weights.shape, coeffs=walk.weighted_field_coeffs,
            rows=walk.weighted_field_rows, indices=walk.weighted_field_rows,
            weighted_groups=walk.weighted_groups if selections is not None else None,
            selections_digest=record.get("selections_digest"),
            metadata={key: record[key] for key in ("sketch", "sketch_columns") if key in record})
        if selections is not None:
            result.weighted_groups = [
                bind_group_rows(
                    {key: group[key] for key in ("columns", "selector", "dense")},
                    group["rows"], group["rows"], group["keys"], group["coeffs"])
                for group in result.weighted_groups
            ]
            if self.with_reference:
                for returned, group in zip(result.weighted_groups, walk.weighted_groups):
                    if len(selections) == 1:
                        returned["reference"] = walk.weighted_field_reference[:, :, group["columns"]]
                    else:
                        returned["reference"] = group["reference"]
        elif self.with_reference:
            result.reference = walk.weighted_field_reference
        batch = coefficient_batch(request, r0, precision="float32", comp=np.zeros(len(r0), np.int8))
        batch = batch._replace(position_coeffs=walk.position_coeffs,
                               boundary_endpoint=walk.boundary_endpoint, boundary_bands=walk.boundary_bands,
                               qv_positions=walk.qv_positions, qv_boundary=walk.qv_boundary,
                               field_bands=walk.field_coeffs.swapaxes(-1, -2), field_qv=walk.qv_field,
                               field_qv_increments=walk.qv_field_increments)

        batch = _RoundoffBatch(*batch)
        ordinary = np.nextafter(walk.field_roundoff.sum(axis=1), np.inf)
        bounds = np.concatenate((ordinary[:, None, :], walk.field_roundoff_columns), axis=1)
        active = np.column_stack((np.ones(len(r0), bool), walk.field_roundoff_active))
        voxels = np.unique(roundoff_voxel)
        voxel_count = np.stack([active[roundoff_voxel == voxel].sum(axis=0) for voxel in voxels])
        batch.roundoff = SimpleNamespace(walker=bounds, active=active, voxel=voxels, voxel_count=voxel_count)
        return batch, result


@pytest.fixture(scope="module")
def layout():
    geometry = cell(static=True)
    field = HollowCylinderField.of(geometry, read="exact")
    weights, selections, sketch = g_channel_layout(field.outer_radii, [2**63], groups="quartile")
    assert weights.shape == (len(field.centers), 21)
    return dict(geometry=geometry, n=N, first_walker=FIRST, raw_subset=0, walker_batch_size=N // 2,
                field_basis=field, field_weights=weights, field_selections=selections, field_sketch=sketch,
                start_voxel=np.zeros(N, np.int32), field_pilot="jax")


def test_weighted_backend_parity_every_column_and_digests(layout, record_property):
    backend = _Reference()
    actual, _ = run_walk(**layout, backend=backend)
    expected, _ = run_walk(**layout)
    assert actual.work["backend"] == backend.name
    assert len(backend.weighted_requests) == 2
    for i, (request, weights, selections, voxels, sketch) in enumerate(backend.weighted_requests):
        assert request.field is layout["field_basis"]
        assert weights.tobytes() == layout["field_weights"].tobytes()
        assert selections == layout["field_selections"]
        assert sketch == layout["field_sketch"]
        np.testing.assert_array_equal(voxels, layout["start_voxel"][i * (N // 2):(i + 1) * (N // 2)])
    got, want = actual.work["weighted_field"], expected.work["weighted_field"]
    for key in ("sha256", "selections_digest", "sketch", "sketch_columns"):
        assert got[key] == want[key]
    assert len(actual.weighted_groups) == len(expected.weighted_groups) == 2
    errors = np.empty(21)
    for got, want in zip(actual.weighted_groups, expected.weighted_groups):
        assert got["columns"] == want["columns"]
        assert got["rows_digest"] == want["rows_digest"]
        assert len(want["rows"]) > 0
        a, b = got["coeffs"], want["coeffs"]
        assert a.flags.c_contiguous
        check_modes(a, b, "weighted backend admission")
        scale = np.maximum(np.abs(a).max(axis=(-2, -1), keepdims=True),
                           np.abs(b).max(axis=(-2, -1), keepdims=True))
        errors[got["columns"]] = (np.abs(a - b) / np.where(scale > 0, scale, 1)).max(axis=(0, 1, 3, 4))
    record_property("weighted_column_peak_relative_errors", errors.tolist())
    record_property("weighted_selections_digest", actual.work["weighted_field"]["selections_digest"])
    record_property("weighted_sketch", actual.work["weighted_field"]["sketch"])


def test_weighted_backend_routes_voxel_mask_and_keeps_stable_indices(layout):
    from dmipy_sim.replay.weighted_field import encode_walk_field

    backend = _Reference()
    weights = np.ones((len(layout["field_basis"].centers), 1))
    settings = layout | dict(field_weights=weights, field_partition=[0], field_selections=None, field_sketch=None,
                             field_voxel_thresholds=[2**63])
    actual, _ = run_walk(**settings, backend=backend)
    expected, _ = run_walk(**settings)
    check_modes(actual.weighted_field_coeffs, expected.weighted_field_coeffs, "weighted backend admission")
    np.testing.assert_array_equal(actual.weighted_field_indices, expected.weighted_field_indices)
    np.testing.assert_array_equal(actual.weighted_field_keys, expected.weighted_field_keys)
    assert actual.work["weighted_field_map"] == {"reference_available": False}
    with pytest.raises(ValueError, match="weighted_field_map: .*requires a write-time sample and reference"):
        encode_walk_field(actual, None, None, window=0)


@pytest.mark.parametrize("selection", ["mask", "reordered-group"])
def test_weighted_backend_binds_single_group_reference(layout, selection):
    settings = layout | dict(field_weights=np.column_stack((layout["field_weights"][:, 0],
                                                            -layout["field_weights"][:, 0])),
                             field_sketch=None, field_selections=None, field_voxel_thresholds=[2**63])
    if selection == "reordered-group":
        settings |= dict(field_selections=[dict(columns=[1, 0], selector={"g-subset/1": [2**63]})],
                         field_voxel_thresholds=None)
    backend = _Reference()
    backend.with_reference = True
    actual, _ = run_walk(**settings, backend=backend)
    expected, _ = run_walk(**settings)
    assert actual.work["weighted_field_map"] == {"reference_available": True}
    group = actual.weighted_groups[0]
    assert group["reference"].flags.c_contiguous
    np.testing.assert_array_equal(group["reference"], expected.weighted_field_reference[:, :, group["columns"]])
    np.testing.assert_array_equal(actual.weighted_field_reference, expected.weighted_field_reference)


def test_weighted_backend_refuses_undeclared_capability(layout):
    class Undeclared(_Reference):
        capabilities = _Reference.capabilities - {"weighted_field"}

    backend = Undeclared()
    with pytest.raises(ValueError, match=r"field_weights: backend 'weighted-reference'.*weighted_field"):
        run_walk(**layout, backend=backend)
    assert not backend.weighted_requests
    assert not backend.requests


def test_weighted_backend_refuses_capacity_before_walking(layout, monkeypatch):
    backend = _Reference()
    limit = backend.weighted_capacity
    width = layout["field_weights"].shape[1]
    wide = np.pad(layout["field_weights"], ((0, 0), (0, limit + 1 - width)))
    dense, sparse = layout["field_selections"]
    selections = [dense, dict(sparse, columns=sparse["columns"] + list(range(width, limit + 1)))]

    def no_walk(*args, **kwargs):
        pytest.fail("capacity must be checked before seeding or walking")

    monkeypatch.setattr(core, "seed_walkers", no_walk)
    with pytest.raises(ValueError, match=r"field_weights: backend 'weighted-reference'.*69.*weighted_capacity.*68"):
        run_walk(**(layout | dict(field_weights=wide, field_selections=selections)), backend=backend)
    assert not backend.weighted_requests
    assert not backend.requests


def test_weighted_default_jax_backend_requires_cpu(layout, monkeypatch):
    monkeypatch.setattr(core.jax, "default_backend", lambda: "gpu")
    with pytest.raises(ValueError, match="field_weights requires the CPU JAX producer"):
        run_walk(**layout)


def _wrong_binding(group):
    keys = group["keys"].copy()
    keys[0, 0] ^= np.uint32(1)
    return bind_group_rows(group, group["rows"], group["indices"], keys, group["coeffs"])


@pytest.mark.parametrize(("field", "corrupt", "message"), [
    pytest.param("digest", lambda result: "0" * 64, "weight digest different from the request", id="weight-digest"),
    pytest.param("shape", lambda result: (result.shape[0], result.shape[1] + 1),
                 "weight shape different from the request", id="weight-shape"),
    pytest.param("selections_digest", lambda result: "0" * 64, "different selections_digest", id="selections-digest"),
    pytest.param("metadata", lambda result: result.metadata | {"sketch": {}},
                 "did not return the requested sketch digest and layout", id="sketch-metadata"),
    pytest.param("rows", lambda group: group["rows"][1:], "different rows for selection group 0", id="rows"),
    pytest.param("binding", _wrong_binding, "different binding for selection group 0", id="binding"),
    pytest.param("weighted_groups", lambda result: result.weighted_groups[:-1],
                 "different number of selection groups", id="group-count"),
    pytest.param(None, lambda result: None, "returned no weighted result", id="no-result"),
    pytest.param("coeffs", lambda group: group["coeffs"][..., :-1],
                 "returned weighted coefficients of shape", id="coefficient-shape"),
    pytest.param("coeffs", lambda group: group["coeffs"].astype(np.complex64),
                 "returned weighted coefficients .*dtype complex64", id="coefficient-dtype"),
    pytest.param("reference", lambda group: group["reference"][..., :-1],
                 "returned weighted reference of shape", id="reference-shape"),
    pytest.param("reference", lambda group: group["reference"].astype(np.float64),
                 "returned weighted reference .*dtype float64", id="reference-dtype"),
])
def test_weighted_backend_refuses_wrong_result(layout, field, corrupt, message):
    class WrongResult(_Reference):
        with_reference = True

        def walk_weighted(self, *args, roundoff_voxel, **kwargs):
            batch, result = super().walk_weighted(*args, roundoff_voxel=roundoff_voxel, **kwargs)
            group = result.weighted_groups[0]
            if field is None:
                return batch, corrupt(result)
            if field == "binding":
                result.weighted_groups[0] = corrupt(group)
            elif field in group:
                group[field] = corrupt(group)
            else:
                setattr(result, field, corrupt(result))
            return batch, result

    with pytest.raises(ValueError, match=rf"^field_weights: backend 'weighted-reference'.*{message}"):
        run_walk(**layout, backend=WrongResult())


def test_weighted_backend_refuses_wrong_partition_modes(layout):
    class WrongPartition(_Reference):
        def walk_weighted(self, *args, roundoff_voxel, **kwargs):
            batch, result = super().walk_weighted(*args, roundoff_voxel=roundoff_voxel, **kwargs)
            result.coeffs[0, 0, 0, 0, 0] += 1
            return batch, result

    weights = np.ones((len(layout["field_basis"].centers), 1))
    settings = layout | dict(field_weights=weights, field_partition=[0], field_selections=None, field_sketch=None,
                             field_voxel_thresholds=[2**63])
    with pytest.raises(ValueError, match=r"^field_partition: field modes differ"):
        run_walk(**settings, backend=WrongPartition())


@pytest.mark.parametrize("evidence", ["cpu", "perturbed", "missing-first-batch"])
def test_weighted_backend_writer_checks_reference(layout, evidence):
    from dmipy_sim.replay.weighted_field import plan_weighted_field

    class Reference(_Reference):
        with_reference = True

        def walk_weighted(self, *args, roundoff_voxel, **kwargs):
            batch, result = super().walk_weighted(*args, roundoff_voxel=roundoff_voxel, **kwargs)
            if len(self.weighted_requests) == 1:
                group = result.weighted_groups[0]
                if evidence == "perturbed":
                    group["reference"][0, 0, 0, 0, 0] += 1
                elif evidence == "missing-first-batch":
                    del group["reference"]
            return batch, result

    settings = layout | {"walker_batch_size": MAP_SAMPLE_WALKERS - 1}
    walk, env = run_walk(**settings, backend=Reference())
    cpu, _ = run_walk(**settings)
    maxima = np.empty((1, settings["field_weights"].shape[1], 2, TEST_HOST["K"]))
    for group in cpu.weighted_groups:
        maxima[:, group["columns"]] = np.abs(group["coeffs"]).max(axis=(0, 1))
    plan = plan_weighted_field(maxima, TEST_HOST, seed=cpu.seed, headroom=2)
    assert walk.work["weighted_field_map"] == {"reference_available": evidence != "missing-first-batch"}
    if evidence == "missing-first-batch":
        with pytest.raises(ValueError, match=r"weighted_field_map: group 0 requires a write-time sample and reference"):
            make_pack(walk, env, weighted_field_plan=plan)
    elif evidence == "perturbed":
        with pytest.raises(ValueError, match=r"group 0: weighted_field_map: field modes differ"):
            make_pack(walk, env, weighted_field_plan=plan)
    else:
        for actual, expected in zip(walk.weighted_groups, cpu.weighted_groups):
            assert actual["reference"].dtype == expected["reference"].dtype == np.float32
            np.testing.assert_array_equal(actual["reference"], expected["reference"])
        pack = make_pack(walk, env, weighted_field_plan=plan)
        assert {"weighted_field_g0_codes", "weighted_field_g1_codes",
                "s1/weighted_field_g0_codes", "s1/weighted_field_g1_codes"} <= pack.arrays.keys()
