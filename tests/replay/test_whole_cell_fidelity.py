"""Cell-wide per-pool measurements, pooled declarations and strict reads."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from tests._arithmetic import ARITHMETIC_SETTINGS, run_under
from tests.data.replay_fidelity.make_fixture import build_pack, load_walk, write_gridded

DATA = Path(__file__).resolve().parents[1] / "data" / "replay_fidelity"


def assert_whole_cell_certificate(pack):
    fid = pack.meta["fidelity"]
    pv = fid["per_voxel"]
    assert pv["floor_median"] == pv["floor_max"] == fid["floor_max"] > 0
    assert pv["err_max"] == fid["err_max"]
    assert pv["within_2x_floor_fraction"] == float(fid["err_max"] <= 2 * fid["floor_max"])
    assert pv["scope"] == "whole_cell"
    assert pv["pools"] == [0] and pv["n_voxels"] == 1
    assert pv["walkers_min"] == pack.n_walkers and pv["thin_voxels"] == 0
    domain = pack.meta["substrate"]["domain"]
    lo, hi = np.asarray(domain["box_min"]), np.asarray(domain["box_max"])
    grid = pv["grid"]
    assert grid["shape"] == [1, 1, 1] and grid["attach"] == "substrate"
    np.testing.assert_array_equal(grid["voxel_size_m"], hi - lo)
    np.testing.assert_array_equal(grid["origin_m"], (lo + hi) / 2)
    assert "voxel_certificate" not in pack.arrays


def cell_grid_for(walk):
    from dmipy_replay.phantom import Grid

    lo, hi = walk.spec.domain.box_min, walk.spec.domain.box_max
    return Grid(shape=(1, 1, 1), voxel_size_m=tuple(b - a for a, b in zip(lo, hi, strict=True)),
                origin_m=tuple((a + b) / 2 for a, b in zip(lo, hi, strict=True)), attach="substrate")


@pytest.mark.parametrize("single_window", [True, False], ids=["one-window", "multiple-windows"])
def test_gridless_walk_matches_explicit_cell_grid(tmp_path, single_window):
    from dmipy_replay import read_rpk
    from dmipy_sim.replay.container import save_pack

    walk = load_walk()
    if single_window:
        walk = walk.window(0)
    path = tmp_path / "cell.rpk"
    explicit = tmp_path / "explicit.rpk"
    built = build_pack(walk, out_path=str(path))
    build_pack(walk, voxel_grid=cell_grid_for(walk), out_path=str(explicit))
    reopened, reference = read_rpk(path), read_rpk(explicit)
    fid = reopened.fidelity
    pv = fid["per_voxel"]
    assert pv == reference.fidelity["per_voxel"]
    assert "scope" not in pv
    labels, counts = np.unique(walk.compartment, return_counts=True)
    assert pv["pools"] == labels.tolist() and pv["n_voxels"] == 1
    assert pv["walkers_min"] == counts.min()
    np.testing.assert_array_equal(reopened.arrays["voxel_certificate"], reference.arrays["voxel_certificate"])
    np.testing.assert_array_equal(reopened.arrays["voxel_certificate"][0, :, 0], counts)
    assert np.isnan(reopened.arrays["voxel_certificate"][..., 2]).all()
    np.testing.assert_array_equal(reopened.arrays["voxel_ijk"], [[0, 0, 0]])
    assert reopened.digest == built.digest
    if not single_window:
        window_path = tmp_path / "window.rpk"
        save_pack(reopened.window(1), window_path)
        window = read_rpk(window_path)
        assert window.fidelity["per_voxel"] == reference.fidelity["windows"][1]["per_voxel"]
        assert window.fidelity["per_voxel"]["floor_max"] >= window.fidelity["floor_max"]


@pytest.fixture
def thin_cell(tmp_path):
    """Two identical paths in the main pool and a single distinct path in the thin pool."""
    from dmipy_replay import read_rpk

    original = load_walk().window(0)
    labs = np.asarray(original.compartment)
    common, rare = np.unique(labs)
    ids = np.r_[np.flatnonzero(labs == common)[:2], np.flatnonzero(labs == rare)[:1]]
    walk = original.take(ids)
    position = np.array(walk.position_coeffs)
    # Pool means have distinct phases, but the two paths within the main pool have identical phases.
    position[1] = position[0]
    walk = replace(walk, position_coeffs=position)
    path = tmp_path / "thin.rpk"
    build_pack(walk, position_container=None, out_path=str(path))
    return read_rpk(path)


def test_one_walker_pool_is_flagged_thin(thin_cell):
    pv = thin_cell.fidelity["per_voxel"]
    rows = thin_cell.arrays["voxel_certificate"]
    np.testing.assert_array_equal(rows[0, :, 0], [2, 1])
    assert np.isnan(rows[0, 1, 1])
    assert pv["walkers_min"] == pv["thin_voxels"] == 1


def test_low_pool_floors_cannot_understate_pack_floor(thin_cell):
    fid = thin_cell.fidelity
    pv = fid["per_voxel"]
    measured = np.nanmax(thin_cell.arrays["voxel_certificate"][..., 1])
    assert measured < fid["floor_max"]
    assert pv["floor_max"] == fid["floor_max"]
    assert pv["floor_max_measured"] == pytest.approx(measured, rel=5e-6)
    assert pv["floor_median"] == pv["floor_max_measured"]


def test_gridded_pack_preserves_reference_bytes(tmp_path):
    path = tmp_path / "gridded.rpk"
    write_gridded(path)
    expected = (DATA / "gridded.sha256").read_text().split()[0]
    assert sha256(path.read_bytes()).hexdigest() == expected


def test_gridded_measured_pack_preserves_reference_bytes(tmp_path):
    """The same pack with the measured certificate (read on the walk's raw subset) is its recorded bytes."""
    path = tmp_path / "gridded-measured.rpk"
    write_gridded(path, fidelity="measured")
    assert sha256(path.read_bytes()).hexdigest() == (DATA / "gridded_measured.sha256").read_text().split()[0]


#: the fixture maker's mode and the file its digest is recorded in
GRIDDED_MODES = {"gridded": "gridded.sha256", "gridded-measured": "gridded_measured.sha256"}


@pytest.mark.parametrize("mode", sorted(GRIDDED_MODES))
@pytest.mark.parametrize("setting", sorted(ARITHMETIC_SETTINGS))
def test_gridded_pack_bytes_do_not_depend_on_the_cpu_arithmetic(tmp_path, setting, mode):
    """The gridded pack is the recorded bytes under every arithmetic setting: its header's per-walker float sums are of
    readings whose bits no CPU feature moves, summed in a fixed order, and its contact layout is chosen from them;
    with the measured certificate too, whose raw subset's gated contact is summed in a fixed order."""
    path = tmp_path / "gridded.rpk"
    run_under(setting, DATA / "make_fixture.py", mode, path)
    expected = (DATA / GRIDDED_MODES[mode]).read_text().split()[0]
    assert sha256(path.read_bytes()).hexdigest() == expected, f"{setting}: {ARITHMETIC_SETTINGS[setting]}"


@pytest.mark.parametrize("coding", ["canonical", "dithered", "linked"])
def test_certificate_field_is_the_readers_to_rounding(coding):
    from dmipy_replay.replay.field import CHANNEL_NAMES, susc_path_decode, susc_path_field
    from dmipy_sim.replay.bank import _certificate_field, _certificate_field_samples
    from dmipy_sim.replay.host_dither import float_field_view
    from tests.replay.test_host_dither import build, field_pm, walk_of, window_arrays

    pack = build(walk_of("sheath_walk" if coding == "canonical" else "cell_walk"),
                 host_dither=(coding != "canonical"), link_field=(coding == "linked"))
    pm, arrays = field_pm(pack), window_arrays(pack, 0)
    assert bool(pm.get("linked")) == (coding == "linked")
    assert (pm.get("dither") is not None) == (coding != "canonical")
    if coding != "canonical":
        # The pinned reader's sampling API takes its float container here. This is the writer's
        # reference view of the actual dithered codes and restored links.
        arrays, pm = float_field_view(arrays, pm)

    n_t, n_w = 17, pack.n_walkers - 1
    B0, chi_iso, chi_aniso = 7.0, 2e-7, -1e-7
    eps = np.finfo(np.float64).eps
    edges = pm["T"] * np.linspace(0.0, 1.0, n_t) ** 2
    for grid in (None, edges):
        samples, names = _certificate_field_samples(arrays, pm, n_t, n_w, grid)
        reference, reader_names = susc_path_decode(arrays, pm, n_t=n_t, n_w=n_w, edges=grid)
        assert tuple(names) == tuple(reader_names) == CHANNEL_NAMES
        # The two products have different addition orders. Use absolute scales so cancellation at
        # field zeros does not spuriously demand relative accuracy there.
        np.testing.assert_allclose(samples, reference.swapaxes(1, 2), rtol=0, atol=16 * eps * np.max(np.abs(reference)))
        for direction in ([1, 2, -2], [0, 0, 1]):
            actual = _certificate_field(samples, direction, B0, chi_iso, chi_aniso, names=names)
            expected = susc_path_field(reference, direction, B0=B0, chi_iso=chi_iso, chi_aniso=chi_aniso,
                                       has_aniso=True)
            scale = B0 * (abs(chi_iso) + abs(chi_aniso)) * np.max(np.abs(reference))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=32 * eps * scale)


def test_certificate_field_refuses_noncanonical_channel_order(monkeypatch):
    from dmipy_replay.replay.field import ISO_CHANNEL_NAMES
    from dmipy_sim.replay import bank

    channels = np.zeros((2, 4, 6), np.float64)
    np.testing.assert_array_equal(
        bank._certificate_field(channels, [0, 0, 1], 3.0, 1e-7, 0.0, names=ISO_CHANNEL_NAMES), np.zeros((2, 4))
    )
    names = (ISO_CHANNEL_NAMES[1], ISO_CHANNEL_NAMES[0], *ISO_CHANNEL_NAMES[2:])
    match = r"susc_field_basis\.channels: .*got \('iso_P_xx', 'iso_local'"
    with pytest.raises(ValueError, match=match):
        bank._certificate_field(channels, [0, 0, 1], 3.0, 1e-7, 0.0, names=names)
    monkeypatch.setattr(bank, "susc_path_coeffs", lambda *_: (channels.swapaxes(1, 2), names))
    with pytest.raises(ValueError, match=match):
        bank._certificate_field_samples({}, {"T": 0.01}, 4, 2)


def certificate_product_digests(path):
    """Record the results of portable arithmetic before the certificate reduces them."""
    portable_callers = {
        "ordered_matmul": {"add", "coded_phases", "_walker_phases", "_certificate_field_samples",
                           "_certificate_field", "_echo_errors"},
        "complex_mul": {"floor_from_sums", "voxel_floor_coded"},
        "abs2": {"floor_sums", "floor_from_sums", "voxel_floor_coded", "_echo_errors"},
        "complex_abs": {"_build_coefficient_window", "_echo_errors", "sig"},
    }
    certificate_functions = {"_frame_eigenpairs", "_echo_errors", "field_channel_weights"}
    digests = {}

    def record(frame, event, result):
        if event != "return" or result is None:
            return
        name = frame.f_code.co_name
        module = frame.f_globals["__name__"]
        if module == "dmipy_sim.math.portable" and name in portable_callers:
            caller = frame.f_back.f_code.co_name
            if caller not in portable_callers[name]:
                return
            if name == "complex_mul":
                # The variance uses only the real component. Empty voxels
                # can produce different NaN sign bits in the imaginary part.
                result = result.real
            name = f"{caller}.{name}"
        elif module != "dmipy_sim.replay.bank" or name not in certificate_functions:
            return
        outputs = result if isinstance(result, tuple) else (result,)
        digests.setdefault(name, []).append([sha256(np.asarray(x).tobytes()).hexdigest() for x in outputs])

    previous = sys.getprofile()
    sys.setprofile(record)
    try:
        write_gridded(path, fidelity="measured")
    finally:
        sys.setprofile(previous)
    return digests


@pytest.mark.parametrize("setting", ["openblas-skylakex", "openblas-haswell", "numpy-without-avx2-or-avx512"])
def test_certificate_products_are_bitwise_portable(tmp_path, setting):
    script = ("import json, sys; from tests.replay.test_whole_cell_fidelity import certificate_product_digests; "
              "print(json.dumps(certificate_product_digests(sys.argv[1])))")
    baseline = json.loads(run_under("default", "-c", script, tmp_path / "default.rpk"))
    changed = json.loads(run_under(setting, "-c", script, tmp_path / "changed.rpk"))
    expected = {"add.ordered_matmul", "coded_phases.ordered_matmul", "_walker_phases.ordered_matmul",
                "_certificate_field_samples.ordered_matmul", "_certificate_field.ordered_matmul",
                "_echo_errors.ordered_matmul", "_frame_eigenpairs", "_echo_errors", "field_channel_weights",
                "floor_from_sums.complex_mul", "voxel_floor_coded.complex_mul",
                "floor_sums.abs2", "floor_from_sums.abs2", "voxel_floor_coded.abs2", "_echo_errors.abs2",
                "_build_coefficient_window.complex_abs", "_echo_errors.complex_abs", "sig.complex_abs"}
    assert baseline.keys() == expected
    assert changed == baseline


@pytest.mark.parametrize("different_pools", [False, True], ids=["same-pools", "different-pools"])
def test_gridless_merge_out_path_opens_strictly(tmp_path, different_pools):
    from dmipy_replay import read_rpk
    from dmipy_sim.replay.bank import merge_packs
    from tests._envelope import shard_containers

    walk = load_walk()
    labels = np.asarray(walk.compartment)
    by_pool = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    if different_pools:
        indices = by_pool
    else:
        splits = [np.array_split(pool, 2) for pool in by_pool]
        indices = [np.sort(np.concatenate(part)) for part in zip(*splits, strict=True)]
    first, second = map(walk.take, indices)
    pieces = (first, replace(second, first_walker=walk.first_walker + first.n_walkers))
    paths = [tmp_path / f"shard-{i}.rpk" for i in range(len(pieces))]
    packs = []
    for path, piece in zip(paths, pieces):
        packs.append(build_pack(piece, out_path=str(path), **shard_containers(packs[:1])))

    path = tmp_path / "merged.rpk"
    merged = merge_packs(paths, id="fixture/merged", out_path=str(path))
    reopened = read_rpk(path)
    assert merged.n_walkers == reopened.n_walkers == walk.n_walkers
    assert merged.source == str(path)
    if different_pools:
        assert_whole_cell_certificate(reopened)
        assert "voxel_ijk" not in reopened.arrays
    else:
        pv = reopened.fidelity["per_voxel"]
        assert "scope" not in pv and pv["shards"] == 2 and pv["recertified"]
        assert pv["floor_max"] >= reopened.fidelity["floor_max"]
        np.testing.assert_array_equal(reopened.arrays["voxel_certificate"][0, :, 0], [len(i) for i in by_pool])
    assert reopened.digest == merged.digest
