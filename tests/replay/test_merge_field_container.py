"""The field container's term of a merged pack is each block's own term, the largest over the blocks; a pack states its
worst block's. A block's coefficients are decoded with that block's own steps, so neither the first shard's term nor the
term of the elementwise widest step over blocks (which mixes the widest mode of different blocks) is a charge."""
import numpy as np
import pytest

from dmipy_replay.replay.field import CHANNEL_NAMES
from dmipy_sim.replay import bank
from dmipy_sim.replay import compression as _cx
from dmipy_sim.replay.bank import merge_packs
from tests.test_field_read_interval import _float_pack

KW = dict(B0=7.0, chi_iso=1e-7, chi_aniso=1e-7)


def _meta(K=16):
    return dict(K=K, channels=list(CHANNEL_NAMES), max_refocus_pulses=K // 2)


def _table(K=16, hot=()):
    """One (n_ch, K) block of steps: a flat floor, with the modes in ``hot`` ten times wider."""
    t = np.full((len(CHANNEL_NAMES), K), 1e-4)
    t[:, list(hot)] *= 10.0
    return t


def _term(table):
    return bank.field_quantisation({"susc_path_scale": table}, _meta(), _cx.default_battery(), T=0.1, h=5e-4, **KW)


def test_a_merged_table_is_the_worst_blocks_own_term_not_the_widest_step_of_each_mode():
    a, b = _table(hot=(1,)), _table(hot=(9,))              # each block is wide in a different mode
    own = [_term(a), _term(b)]
    merged = _term(np.stack([a, b]))
    assert merged.eps == max(o.eps for o in own) and merged.block == int(np.argmax([o.eps for o in own]))
    assert merged.eps == own[0].eps or merged.eps == own[1].eps
    mixed = _term(np.maximum(a, b))                         # the elementwise widest step: describes no stored block
    assert mixed.eps > merged.eps * 1.001
    assert _term(np.stack([b, a])).eps == merged.eps and _term(np.stack([b, a])).block == 1 - merged.block


def test_a_single_block_table_is_block_zero():
    t = _term(_table(hot=(3,)))
    assert t.block == 0 and t.eps == _term(_table(hot=(3,))[None]).eps


def test_the_float_container_has_no_term():
    assert bank.field_quantisation({}, _meta(), _cx.default_battery(), T=0.1, h=5e-4, **KW) == (0.0, 0)


@pytest.fixture(scope="module")
def shards(read_walks, read_coarse):
    """Two walks of one spec, each packed in the derived field container: each shard's blocks have their own steps."""
    return [_float_pack(w, id=f"t/q-{i}", license="x", citation="x", K=4, susc_path_K=4, device="numpy", field_container="derived")
            for i, w in enumerate((read_walks[1], read_coarse))]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_a_merged_pack_states_the_largest_shard_term_in_any_order(shards, order):
    own = [s.meta["fidelity"]["err_quantisation_field"] for s in shards]
    assert own[0] != own[1]
    m = merge_packs([shards[i] for i in order], id="t/merged", overlap="recertify")
    f = m.meta["fidelity"]
    assert f["err_quantisation_field"] == pytest.approx(max(own), rel=1e-5)
    rest = [s.meta["fidelity"]["err_max"] - s.meta["fidelity"]["err_quantisation_field"] for s in shards]
    assert f["err_max"] == pytest.approx(max(rest) + max(own), rel=1e-5)
    assert f["err_max"] >= f["terms"]["truncation"] + f["err_quantisation_field"] - 1e-15


@pytest.mark.parametrize("plant", [None, "as derived", "mode 1 in its place"])
def test_what_all_water_of_a_pore_shares_is_not_rounded_away_with_it(plant, monkeypatch):
    """Eight closed pores of 4,000 molecules, each pore with a mean field of its own and very little spread about it. The error is
    judged with the pore as the unit: no number of molecules makes it smaller."""
    rng = np.random.default_rng(5); pores, each, K, T = 8, 4000, 24, 0.05
    names = list(CHANNEL_NAMES)
    coeffs = rng.normal(0.0, 1e-3, (pores * each, len(names), K)).astype(np.float32)
    coeffs[:, :, 0] += np.repeat(rng.uniform(-0.1, 0.1, (pores, len(names))), each, axis=0)
    if plant is not None:
        derive = _cx._group_bits

        def planted(bits):
            bits = np.array(bits)
            if bits[0] == bank.SHARED_FIELD_BITS:
                bits[0] = bits[2]
                bits[1] = bits[2] if plant == "as derived" else bank.SHARED_FIELD_BITS
            return derive(bits)
        monkeypatch.setattr(_cx, "_group_bits", planted)
    ranges = bank.DerivedFieldContainer(floor=1e-2, **KW).ranges(np.abs(coeffs).max(axis=0), names, T)
    depth = [r["bits"] for r in ranges for _ in range(*r["modes"])]
    arrays, meta = bank._quantise_susc_path(coeffs, {}, ranges)
    assert plant is not None or (depth[0] == 16 and max(depth[1:]) < 16)            # the molecules' own modes keep the floor's depth
    step = np.abs(coeffs[:, :, 0]).max(axis=0) / (2 ** (depth[0] - 1) - 1)
    assert np.allclose(arrays["susc_path_scale"][:, 0], step, rtol=1e-5)
    error = (np.rint(coeffs[:, :, 0] / step) * step - coeffs[:, :, 0]).reshape(pores, each, len(names)).mean(axis=1)
    fine = np.abs(coeffs[:, :, 0]).max(axis=0) / (2 ** 15 - 1)
    held = (np.abs(error) <= fine / 2 + 4 * fine / np.sqrt(12 * each)).all()
    assert held is np.bool_(plant is None)
