"""Exact packed-cell stratification, independent starts, and backend pool labels."""

import hashlib

import jax
import numpy as np
import pytest
from scipy.integrate import quad

from dmipy_replay.phantom import Grid
from dmipy_replay.spec.substrate import SpecError

import dmipy_sim as d
from dmipy_sim.engine import backends
from dmipy_sim.spec import StratifiedByVoxel, draw_seeds, geometry_from_spec, plan_packed_seeding, spec_of
from tests._envelope import walk_envelope
from tests.backends.test_backend_hook import coefficient_batch
from tests.conftest import spec_without_source


L = 12e-6
D = 2e-9
NAMES = ("extra", "intra_exchanging", "intra_sealed", "myelin")


def _cell(*, split=True, seeded=NAMES, kappa_inner=0, kappa_outer=0, sheath_water=0.4, sheath_ratio=0.75):
    i, j = np.indices((5, 4))
    centers = np.column_stack((-6 + 2.4 * i.ravel() + 0.3 * (j.ravel() % 2), -5 + 3 * j.ravel())) * 1e-6
    ratios = np.where((i + j).ravel() % 2 == 0, sheath_ratio, 1.0)
    outer = (0.90 + 0.04 * ((i + 2 * j).ravel() % 4)) * 1e-6
    pools = d.Compartments(intra=d.Pool(D=D), extra=d.Pool(D=D),
                           myelin=d.Pool(D=0, water_fraction=sheath_water))
    geometry = d.PackedMyelinatedCylinders(
        outer * ratios, ratios, centers, L, N_max=32, compartments=pools,
        seed_pools=seeded, kappa_inner=kappa_inner, kappa_outer=kappa_outer)
    return spec_without_source(spec_of(geometry, split_lumens=split))


def _grid(**kw):
    return Grid(**(dict(shape=(2, 2, 1), voxel_size_m=(L / 2, L / 2, L)) | kw))


def _counts(grid):
    return {name: ((i + 2) * np.arange(1, 5)).reshape(grid.shape) for i, name in enumerate(NAMES)}


def _array(mapping):
    return np.concatenate([mapping[name] for name in sorted(mapping)])


def _labels(grid, points):
    wrapped = points.copy()
    wrapped[:, :2] = (points[:, :2] + L / 2) % L - L / 2
    ijk, inside = grid.bin(wrapped)
    assert inside.all()
    return np.ravel_multi_index(tuple(ijk.T), grid.shape).astype(np.int32)


def _cross_section_oracle(geom, grid):
    """Integrate clipped vertical chords for each disc in micrometres."""
    centers, inner, outer = (a * 1e6 for a in geom.cylinder_sections())
    step = np.asarray(grid.step_m[:2]) * 1e6
    corner = np.asarray(grid.corner_m[:2]) * 1e6
    fractions = {name: np.zeros(grid.n_voxels) for name in NAMES}
    for v, ijk in enumerate(np.ndindex(grid.shape)):
        a = corner + step * ijk[:2]
        lo, hi = np.minimum(a, a + step), np.maximum(a, a + step)

        def overlap(center, r):
            x0, y0 = lo - center
            x1, y1 = hi - center
            a, b = max(-r, x0), min(r, x1)
            if a >= b:
                return 0.0
            edges = [s * np.sqrt(r * r - y * y) for y in (y0, y1) if abs(y) < r for s in (-1, 1)]
            def chord(x):
                half = np.sqrt(max(0, r * r - x * x))
                return max(0, min(half, y1) - max(-half, y0))
            return quad(chord, a, b, points=[x for x in edges if a < x < b], epsabs=2e-13, epsrel=2e-13)[0]

        for c, ri, ro, sheathed in zip(centers, inner, outer, geom.sheathed):
            for ix, iy in np.ndindex(3, 3):
                image = c + 12 * np.array([ix - 1, iy - 1])
                lumen = overlap(image, ri)
                outside = overlap(image, ro)
                fractions["intra_sealed" if sheathed else "intra_exchanging"][v] += lumen
                fractions["myelin"][v] += outside - lumen
                fractions["extra"][v] -= outside
        fractions["extra"][v] += np.prod(np.abs(step))
    return {name: f / np.prod(np.abs(step)) for name, f in fractions.items()}


@pytest.fixture(scope="module")
def split_cell():
    spec = _cell()
    geom = geometry_from_spec(spec)
    grid = _grid()
    counts = _counts(grid)
    return spec, geom, grid, counts, draw_seeds(spec, StratifiedByVoxel(grid, counts), seed=13)


def test_packed_count_per_voxel_and_pool(split_cell):
    _, _, grid, counts, drawn = split_cell
    for name in counts:
        labels = drawn.voxel_by_pool[name]
        assert labels.dtype == np.int32
        assert len(drawn.positions[name]) == len(labels) == len(drawn.weights[name])
        np.testing.assert_array_equal(np.bincount(labels, minlength=grid.n_voxels), counts[name].ravel())


def test_packed_weights_are_the_exact_seeded_water_share(split_cell):
    spec, geom, grid, _, drawn = split_cell
    expected = _cross_section_oracle(geom, grid)
    for name, weights in drawn.weights.items():
        total = np.bincount(drawn.voxel_by_pool[name], weights, minlength=grid.n_voxels)
        water_fraction = spec.pool(next(p.id for p in spec.pools if p.name == name)).water_fraction
        np.testing.assert_allclose(total, expected[name] * water_fraction, rtol=1e-12, atol=0)
        record = drawn.pool_record[name]
        np.testing.assert_allclose(record["volume_fraction"], expected[name], rtol=1e-12, atol=0)
        assert np.all(np.asarray(record["trials"]) >= len(weights) / grid.n_voxels / 2)
        assert np.all((np.asarray(record["acceptance"]) > 0) & (np.asarray(record["acceptance"]) <= 1))
        assert not np.allclose(record["acceptance"], expected[name], rtol=1e-12, atol=0)


def test_packed_positions_are_in_the_named_pool_and_wrapped_tile(split_cell):
    spec, geom, grid, _, drawn = split_cell
    classifier = jax.jit(jax.vmap(geom.classify_position))
    for name, points in drawn.positions.items():
        assert np.all((-L / 2 <= points[:, :2]) & (points[:, :2] < L / 2))
        np.testing.assert_array_equal(drawn.voxel_by_pool[name], _labels(grid, points))
        np.testing.assert_array_equal(drawn.voxel_by_pool[name], _labels(grid, points.astype(np.float32).astype(float)))
        encoded = np.asarray(classifier(points.astype(np.float32)))
        expected = next(p.id for p in spec.pools if p.name == name)
        np.testing.assert_array_equal(geom.pool_of(encoded), expected)
        if name.startswith("intra"):
            assert np.all((encoded >= 1) & (encoded <= geom.N_actual))
    # A periodic image of the cylinder centred on the lower face extends into the opposite edge tile.
    _, ri, _ = geom.cylinder_sections()
    assert np.any(drawn.positions["intra_sealed"][:, 0] > L / 2 - ri[0])


def test_packed_grid_must_tile_the_cell(split_cell):
    spec, _, _, counts, _ = split_cell
    for grid in (_grid(voxel_size_m=(L / 2 * (1 + 1e-8), L / 2, L)),
                 _grid(origin_m=(0, 0, 0)),
                 _grid(shape=(2, 2, 2), voxel_size_m=(L / 2,) * 3)):
        with pytest.raises(SpecError, match="grid must tile the packed cell"):
            draw_seeds(spec, StratifiedByVoxel(grid, counts), seed=13)


def test_proportional_counts_and_unsplit_intra():
    spec = _cell(split=False, seeded=("extra", "intra", "myelin"), sheath_water=1.0)
    grid = _grid(axes="LAS")
    totals = np.array([11, 23, 57, 91]).reshape(grid.shape)
    planned = plan_packed_seeding(spec, grid, totals)
    np.testing.assert_array_equal(sum(planned.walkers_per_voxel.values()), totals)
    oracle = _cross_section_oracle(geometry_from_spec(spec), grid)
    oracle["intra"] = oracle["intra_sealed"] + oracle["intra_exchanging"]
    exact = {name: oracle[name] * totals.ravel() for name in ("extra", "intra", "myelin")}
    for v, total in enumerate(totals.ravel()):
        rounded = {name: int(q[v]) for name, q in exact.items()}
        priority = sorted(rounded, key=lambda n: -(exact[n][v] - rounded[n]))
        for name in priority[:total - sum(rounded.values())]:
            rounded[name] += 1
        assert rounded == {name: q.ravel()[v] for name, q in planned.walkers_per_voxel.items()}
    drawn = draw_seeds(spec, planned, seed=13)
    assert set(drawn.positions) == {"extra", "intra", "myelin"}
    np.testing.assert_array_equal(drawn.voxel_by_pool["intra"], _labels(grid, drawn.positions["intra"]))
    assert len(drawn.positions["intra"])


def test_packed_draw_independence_named_voxels_and_digest(split_cell):
    spec, _, grid, counts, full = split_cell
    same = draw_seeds(spec, StratifiedByVoxel(grid, counts), seed=13)
    assert same.positions_sha256 == full.positions_sha256
    for name in NAMES:
        np.testing.assert_array_equal(full.positions[name], same.positions[name])
    np.testing.assert_array_equal(full.start_voxel, _array(full.voxel_by_pool))
    data = _array(full.positions).astype("<f8").tobytes() + full.start_voxel.astype("<i4").tobytes()
    assert full.positions_sha256 == hashlib.sha256(data).hexdigest()

    changed = {name: n.copy() for name, n in counts.items()}
    changed["extra"][0, 0, 0] += 1
    other = draw_seeds(spec, StratifiedByVoxel(grid, changed), seed=13)
    assert other.positions_sha256 != full.positions_sha256
    assert draw_seeds(spec, StratifiedByVoxel(grid, counts), seed=14).positions_sha256 != full.positions_sha256
    for name in NAMES:
        np.testing.assert_array_equal(other.positions[name][other.voxel_by_pool[name] != 0],
                                      full.positions[name][full.voxel_by_pool[name] != 0])
    named = np.array([True, False, False, True]).reshape(grid.shape)
    sparse = draw_seeds(spec, StratifiedByVoxel(grid, {n: np.where(named, a, 0) for n, a in counts.items()}), seed=13)
    for name in NAMES:
        assert named.ravel()[sparse.voxel_by_pool[name]].all()
        keep = named.ravel()[full.voxel_by_pool[name]]
        np.testing.assert_array_equal(sparse.positions[name], full.positions[name][keep])
        np.testing.assert_array_equal(sparse.weights[name], full.weights[name][keep])

    w = _walk(spec, seeding=sparse, raw_subset=sparse.n_walkers)
    np.testing.assert_array_equal(w.start_voxel, sparse.start_voxel)
    np.testing.assert_array_equal(w.weights, _array(sparse.weights))
    np.testing.assert_array_equal(w.start_voxel, _labels(grid, w.raw_positions[:, 0].astype(float)))
    assert w.work["seeding"]["positions_sha256"] == sparse.positions_sha256
    assert w.work["seeding"]["pools"] == sparse.pool_record


def _walk(spec, **kw):
    args = dict(T_max=80e-6, block_h=20e-6, K=2, seed=13, envelope=walk_envelope(of=spec), require_gpu=False)
    return d.walk(spec, **(args | kw))


def test_unseeded_sealed_lumen_gets_no_walkers_and_rejects_nonzero_counts():
    spec = _cell(seeded=("extra", "intra_exchanging"))
    grid = _grid()
    counts = {name: 8 for name in ("extra", "intra_exchanging")} | {"intra_sealed": 0}
    drawn = draw_seeds(spec, StratifiedByVoxel(grid, counts), seed=13)
    assert not len(drawn.positions.get("intra_sealed", []))
    counts["intra_sealed"] = np.ones(grid.shape, dtype=int)
    with pytest.raises(SpecError, match="intra_sealed.*not in spec.seeding.pools"):
        _walk(spec, seeding=StratifiedByVoxel(grid, counts))


class _TransportCell(backends.Backend):
    name = "transport-cell"
    capabilities = frozenset({backends.PACKED_MYELINATED})

    def walk_batch(self, request, r0, keys, *, out=None):
        geometry = request.geometry
        encoded = jax.vmap(geometry.classify_position)(r0)
        return coefficient_batch(request, r0, comp=geometry.transport_pool_of(encoded))


def test_backend_records_spec_labels_for_transport_lumens(tmp_path):
    spec = _cell(seeded=("extra", "intra_exchanging"))
    grid = _grid()
    seeding = StratifiedByVoxel(grid, {"intra_exchanging": 8, "extra": 7})
    w = _walk(spec, seeding=seeding, backend=_TransportCell(), raw_subset=60)
    pid = next(p.id for p in spec.pools if p.name == "intra_exchanging")
    expected = np.repeat([0, pid], [28, 32])
    np.testing.assert_array_equal(w.compartment, expected)
    np.testing.assert_array_equal(w.raw_compartment, np.broadcast_to(expected[:, None], w.raw_compartment.shape))
    path = tmp_path / "stratified.safetensors"
    w.save(path)
    saved = d.CoefficientWalk.load(path)
    np.testing.assert_array_equal(saved.start_voxel, w.start_voxel)
    assert saved.work["seeding"] == w.work["seeding"]
    np.testing.assert_array_equal(saved.take([5, 17]).start_voxel, w.start_voxel[[5, 17]])


@pytest.mark.parametrize(("seeded", "inner", "outer", "reason"), [
    (("extra", "intra_sealed"), 0, 0, "intra_sealed is seeded"),
    (("extra", "intra_exchanging"), 1e-5, 0, "sheathed cylinder.*permeability"),
    (("extra", "intra_exchanging"), 0, 1e-5, "sheathed cylinder.*permeability"),
], ids=["seeded-sealed", "inner-wall", "outer-wall"])
def test_backend_refuses_ambiguous_split_lumens(seeded, inner, outer, reason):
    spec = _cell(seeded=seeded, kappa_inner=inner, kappa_outer=outer)
    with pytest.raises(ValueError, match="split lumen pools.*" + reason):
        _walk(spec, n_walkers=12, backend=_TransportCell())


def _stratified_mean_se(values, labels, weights, strata):
    weights = weights / weights.sum()
    variance = 0.0
    for group in np.unique(strata[labels]):
        rows = strata[labels] == group
        n = rows.sum()
        variance += weights[rows].sum() ** 2 * np.var(values[rows], ddof=1) / n
    return weights @ values, np.sqrt(variance)


def test_weighted_fid_and_pgse_agree_with_uniform_and_analytic_limits():
    from scipy.special import j1, jnp_zeros

    spec = _cell(seeded=("extra", "intra_exchanging", "intra_sealed"), sheath_ratio=0.6)
    geom = geometry_from_spec(spec)
    grid = _grid()
    totals = (200 * np.arange(1, 5)).reshape(grid.shape)
    planned = plan_packed_seeding(spec, grid, totals)
    duration, block = 1.5e-3, 25e-6
    kwargs = dict(T_max=duration, block_h=block, K=2, raw_subset=int(totals.sum()))
    stratified = _walk(spec, seeding=planned, **kwargs)
    uniform = _walk(spec, n_walkers=int(totals.sum()), seed=161, **kwargs)
    oracle = _cross_section_oracle(geom, grid)
    seeded = [spec.pool(pid) for pid in spec.seeding.pools]
    pool_ids = np.array([p.id for p in seeded])
    assert np.array_equal(np.bincount(stratified.start_voxel), totals.ravel())
    decay = np.array([np.exp(-duration / t2) for t2 in (0.008, 0.012, 0.02)])
    seeding = (stratified, uniform)
    labels = [stratified.start_voxel, _labels(grid, uniform.raw_positions[:, 0].astype(float))]
    columns = [np.searchsorted(pool_ids, w.compartment) for w in seeding]
    delta = stratified.h
    separation = duration - delta
    q = np.sqrt(0.45 / (D * (separation - delta / 3)))
    free = np.exp(-D * q ** 2 * (separation - delta / 3))
    signals = []
    for w, col in zip(seeding, columns):
        paths = np.asarray(w.raw_positions, dtype=np.float64)
        # One block per rectangular lobe, integrated on the raw block-end clock.
        phase = q * ((paths[:, -2] + paths[:, -1]) - (paths[:, 0] + paths[:, 1])) / 2
        fid = decay[col]
        signals.append(np.column_stack((fid, fid * np.cos(phase[:, 2]), fid * np.cos(phase[:, 0]))))
    for voxel in range(grid.n_voxels):
        s, u = (v == voxel for v in labels)
        expected = np.average(decay, weights=[oracle[p.name][voxel] for p in seeded])
        for k in range(3):
            s_mean, s_se = _stratified_mean_se(signals[0][s, k], columns[0][s], stratified.weights[s], pool_ids)
            u_mean = signals[1][u, k].mean()
            u_se = signals[1][u, k].std(ddof=1) / np.sqrt(u.sum())
            assert abs(s_mean - u_mean) <= 4 * np.hypot(s_se, u_se), (voxel, k, s_mean, u_mean)
            if k == 0:
                assert s_mean == pytest.approx(expected, rel=1e-12)
            if k == 1:
                # The trapezoid on each lobe subtracts delta/6 to the free b-value's time factor.
                discretisation = free * np.expm1(D * q ** 2 * delta / 6)
                assert abs(s_mean - expected * free) <= 4 * s_se + discretisation
                assert abs(u_mean - expected * free) <= 4 * u_se + discretisation

    # Transverse restricted narrow-pulse limit, pooled across voxels so starts
    # are uniform on each lumen. The disc's Fourier average is 2 J1(qR)/(qR).
    # At finite delay the Neumann spectral gap bounds the residual covariance.
    _, radii, _ = geom.cylinder_sections()
    qr = 1.6e6 * radii
    form = (2 * j1(qr) / qr) ** 2
    exact = np.average(form, weights=radii ** 2)
    mixing_bound = np.exp(-D * duration * (jnp_zeros(1, 1)[0] / radii.max()) ** 2)
    for i, w in enumerate(seeding):
        lumen = w.compartment != 0
        pos = np.asarray(w.raw_positions, dtype=np.float64)
        values = np.cos(1.6e6 * (pos[lumen, -1, 0] - pos[lumen, 0, 0]))
        if i == 0:
            strata = labels[i][lumen] * len(seeded) + columns[i][lumen]
            estimate, se = _stratified_mean_se(values, strata, w.weights[lumen], np.arange(4 * len(seeded)))
        else:
            estimate, se = values.mean(), values.std(ddof=1) / np.sqrt(lumen.sum())
        assert abs(estimate - exact) <= 4 * se + mixing_bound


def test_uniform_walk_preserves_geometry_placement():
    from dmipy_sim.engine.physics import seed_walkers

    spec = _cell(split=False, seeded=("extra", "intra"))
    w = _walk(spec, n_walkers=64, raw_subset=64)
    geometry = geometry_from_spec(spec)
    _, positions, _, encoded = seed_walkers(geometry, 64, 13)
    np.testing.assert_array_equal(w.raw_positions[:, 0], positions)
    np.testing.assert_array_equal(w.compartment, geometry.pool_of(encoded))
    assert w.weights is None and w.start_voxel is None
