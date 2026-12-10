"""Whole-cell declarations, strict read-backs and byte stability on explicit grids."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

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


@pytest.mark.parametrize("single_window", [True, False], ids=["one-window", "multiple-windows"])
def test_gridless_build_declares_and_opens_its_whole_cell(tmp_path, single_window):
    from dmipy_replay import read_rpk
    from dmipy_sim.replay.container import save_pack

    walk = load_walk()
    path = tmp_path / "whole-cell.rpk"
    built = build_pack(walk.window(0) if single_window else walk, out_path=str(path))
    assert_whole_cell_certificate(built)
    reopened = read_rpk(path)
    assert_whole_cell_certificate(reopened)
    assert reopened.digest == built.digest
    if not single_window:
        window_path = tmp_path / "window.rpk"
        save_pack(reopened.window(1), window_path)
        assert_whole_cell_certificate(read_rpk(window_path))


def test_gridded_pack_preserves_reference_bytes(tmp_path):
    path = tmp_path / "gridded.rpk"
    write_gridded(path)
    expected = (DATA / "gridded.sha256").read_text().split()[0]
    assert sha256(path.read_bytes()).hexdigest() == expected


def test_gridless_merge_out_path_opens_strictly(tmp_path):
    from dmipy_replay import read_rpk
    from dmipy_sim.replay.bank import merge_packs
    from tests._envelope import shard_containers

    walk = load_walk()
    middle = walk.n_walkers // 2
    pieces = (walk.take(np.arange(middle)),
              replace(walk.take(np.arange(middle, walk.n_walkers)), first_walker=walk.first_walker + middle))
    paths = [tmp_path / f"shard-{i}.rpk" for i in range(len(pieces))]
    packs = []
    for path, piece in zip(paths, pieces):
        packs.append(build_pack(piece, out_path=str(path), **shard_containers(packs[:1])))

    path = tmp_path / "merged.rpk"
    merged = merge_packs(paths, id="fixture/merged", out_path=str(path))
    reopened = read_rpk(path)
    assert merged.n_walkers == reopened.n_walkers == walk.n_walkers
    assert merged.source == str(path)
    assert_whole_cell_certificate(reopened)
    assert reopened.digest == merged.digest
