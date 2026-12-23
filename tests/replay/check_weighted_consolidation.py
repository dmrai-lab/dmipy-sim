"""Check real weighted-field shard consolidation and assembly on a CPU.

Pass a work directory and two shard paths. A single input is split into two
unequal contiguous walker intervals. The check projects only the weighted
field and the host tensors needed to place and assemble the walkers.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np

from dmipy_replay import read_rpk
from dmipy_replay.phantom import Grid
from dmipy_replay.replay.compression import walker_rows
from dmipy_replay.replay.field import contract
from dmipy_replay.replay.header_columns import read_pack_container
from dmipy_replay.replay.weighted_field import decode_group, host_components
from dmipy_sim.replay import consolidate
from dmipy_sim.replay.bank import merge_packs
from dmipy_sim.replay.container import write_rpk
from dmipy_sim.replay.weighted_field import code_records, counter_rows, counter_runs, descriptor, sparse_axes


def weighted_interval(arrays, meta, start, stop):
    """Slice the validated ordinary and code axes independently."""
    channel = descriptor(meta)
    axes = sparse_axes(channel)
    limits = {axis: np.searchsorted(arrays[axis], [start, stop]) for axis in set(axes.values())}
    result = {}
    for name, axis in axes.items():
        lo, hi = limits[axis]
        values = arrays[name][lo:hi]
        result[name] = values - start if name == axis else values
    for name, record in code_records(channel):
        lo, hi = limits[axes[name]] if name in axes else (start, stop)
        result[name] = arrays[name][lo:hi]
        if "escapes" in record:
            index, value = name + "_escape_index", name + "_escape_value"
            keys = arrays[index]
            a, b = np.searchsorted(keys[:, 0], [lo, hi])
            result[index] = keys[a:b].copy()
            result[index][:, 0] -= lo
            result[value] = arrays[value][a:b]
            record["escapes"] = int(b - a)
    indices, seeds = counter_rows(channel)
    channel["ordinary_counter_runs"] = counter_runs(indices[start:stop], seeds[start:stop])
    meta["walk_params"]["n_walkers"] = stop - start
    return result


def make_field_shard(path, arrays, meta, start, stop):
    meta = deepcopy(meta)
    meta["rpk_schema_version"] = "0.7"  # This projected container writes restored metadata inline.
    channels = meta["compression"]["channels"]
    channels.pop("permeability_weights", None)
    meta["replay_envelope"].pop("permeability_weights", None)
    for name in ("surface_quantisation_sums", "contact_layout"):
        meta["fidelity"].pop(name, None)
    meta.pop("start_pools", None)
    domain = meta["substrate"]["domain"]
    low, high = (np.asarray(domain[key]) for key in ("box_min", "box_max"))
    cell_grid = Grid(shape=(1, 1, 1), origin_m=tuple((low + high) / 2), voxel_size_m=tuple(high - low))
    meta["fidelity"]["per_voxel"]["grid"] = cell_grid.to_meta()
    meta["walk_params"]["first_walker"] += start
    weight = np.asarray(arrays["spin_weights"][start:stop], dtype=np.float64)
    ordinary = {name: data for name, data in arrays.items() if name.split("/")[-1].startswith(
        ("pos_", "susc_", "comp_", "blt_"))}
    tensors = walker_rows(ordinary, start, stop)
    tensors["spin_weights"] = weight / weight.sum()
    tensors.update(weighted_interval(arrays, meta, start, stop))
    write_rpk(path, tensors, meta)


def read_phases(arrays, meta, *, zero_exact=False):
    """Read each walker's directional contraction in batches."""
    from dmipy_sim.replay.weighted_field import state_escape_requirement

    phases = {}
    for start in range(0, meta["walk_params"]["n_walkers"], 256):
        stop = min(start + 256, meta["walk_params"]["n_walkers"])
        header = deepcopy(meta)
        batch = weighted_interval(arrays, header, start, stop)
        if zero_exact:
            batch = {name: np.zeros_like(data) if name.endswith("_escape_value") else data
                     for name, data in batch.items()}
        state_escape_requirement(header, batch, recompute=True)
        for window, record in enumerate(descriptor(header)["windows"]):
            gate = np.sin(np.arange(record["K"], dtype=np.float64) + 1.0)
            for group in range(len(record["groups"])):
                rows, decoded = decode_group(batch, header, group, window=window)
                integrated = np.einsum("wcpk,k->wcp", decoded, gate)
                components = host_components(integrated[..., None])[..., 0]
                phase = contract(components, (0.6, 0.8, 0.0), B0=3.0, chi_iso=1e-7, chi_aniso=0.0)
                phases.setdefault((window, group), []).append((rows + start, phase))
    return {key: (np.concatenate([r for r, _ in parts]), np.concatenate([p for _, p in parts]))
            for key, parts in phases.items()}


def check(directory, paths):
    directory.mkdir(parents=True, exist_ok=True)
    inputs = []
    for path in paths:
        arrays, meta = read_pack_container(path)
        n = meta["walk_params"]["n_walkers"]
        intervals = [(0, n // 3), (n // 3, n)] if len(paths) == 1 else [(0, n)]
        for start, stop in intervals:
            output = directory / f"shard-{len(inputs)}.rpk"
            make_field_shard(output, arrays, meta, start, stop)
            inputs.append(output)
    args = meta["substrate"]["domain"]
    low, high = (np.asarray(args[key]) for key in ("box_min", "box_max"))
    step = (high - low) / [3, 1, 1]
    grid = Grid(shape=(3, 1, 1), origin_m=tuple(low + step / 2), voxel_size_m=tuple(step))
    layout = directory / "layout"
    manifest, index = consolidate.consolidate_shard_set(inputs, layout, grid=grid, id="field-layout")
    print(consolidate.verify_shard_set(layout))
    assembled = merge_packs([read_rpk(path) for path in inputs], id="field-assembly",
                            out_path=str(directory / "assembled.rpk"), overlap="recertify", device="numpy")
    columns = manifest["columns"]
    names = {name for name, _ in code_records(descriptor(manifest["meta"]))}
    stored = {name: consolidate._read_column(layout, column) for name, column in columns.items()
              if name == "row_source" or "sparse_axis" in column or name in names
              or consolidate.escape_code_name(name) is not None}
    source = stored["row_source"].astype(np.int64)
    source[:, 1] += np.r_[0, np.cumsum([shard["n_walkers"] for shard in manifest["shards"]])][source[:, 0]]
    for block in index["rows"]:
        for axis, (lo, hi) in block["sparse"].items():
            if axis.endswith("_rows"):
                stored[axis][lo:hi] += block["start"]
    expected = read_phases(assembled.arrays, assembled.meta)
    zeroed = read_phases(assembled.arrays, assembled.meta, zero_exact=True)
    actual = read_phases(stored, manifest["meta"])
    for key, (rows, phase) in actual.items():
        order = np.argsort(source[rows, 1])
        np.testing.assert_array_equal(source[rows[order], 1], expected[key][0])
        np.testing.assert_array_equal(phase[order].view(np.uint64), expected[key][1].view(np.uint64))
        assert np.any(expected[key][1] != zeroed[key][1]), key
    for name in sorted(names):
        index_name = name + "_escape_index"
        if index_name not in stored:
            continue
        keys = stored[index_name]
        print(name, "exact values per component", np.bincount(keys[:, 2], minlength=2).tolist())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("shards", nargs="+", type=Path)
    args = parser.parse_args()
    if len(args.shards) not in (1, 2):
        parser.error("supply one source to split or two shards")
    check(args.directory, args.shards)
