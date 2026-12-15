"""The re-walk driver (``tools/rewalk.py``): its walker rule holds the toggle-proof bound
at the floor it is given and is the cheapest set of counts that does, and the envelope each substrate is
certified under is its own declaration over the campaign's."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fr():
    spec = importlib.util.spec_from_file_location("rewalk", ROOT / "tools" / "rewalk.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_equal_costs_seed_in_proportion_to_the_water_and_hold_the_floor(fr):
    shares = {"intra": 0.3, "myelin": 0.2, "extra": 0.5}
    n = fr.toggle_proof_counts(shares, 5e-3)
    assert n == {"intra": 12000, "myelin": 8000, "extra": 20000}
    assert fr.toggle_proof_bound(shares, n) <= 5e-3 * (1 + 1e-12)
    assert fr.toggle_proof_counts({"water": 1.0}, 1e-2) == {"water": 10000}


def test_the_cost_weighted_counts_are_the_cheapest_that_hold_the_floor(fr):
    shares, costs, f = {"a": 0.4, "b": 0.6}, {"a": 9.0, "b": 1.0}, 1e-2
    n = fr.toggle_proof_counts(shares, f, costs)
    assert fr.toggle_proof_bound(shares, n) <= f * (1 + 1e-9)
    cost = lambda m: sum(m[p] * costs[p] for p in m)
    for t in np.linspace(0.2, 0.8, 13):                     # every other split on the bound's own surface costs more
        na = shares["a"] ** 2 / (t * f ** 2)
        nb = shares["b"] ** 2 / ((1 - t) * f ** 2)
        assert cost(n) <= cost({"a": na, "b": nb}) * (1 + 1e-3)


def test_a_floor_or_share_that_is_not_positive_is_refused(fr):
    with pytest.raises(ValueError):
        fr.toggle_proof_counts({"water": 1.0}, 0.0)
    with pytest.raises(ValueError):
        fr.toggle_proof_counts({"water": 0.0}, 1e-2)
    with pytest.raises(ValueError):
        fr.toggle_proof_counts({"a": 1.0}, 1e-2, {"a": 0.0})


def test_a_substrate_declaration_is_stated_over_the_campaign_envelope(fr):
    env = fr.substrate_envelope({"rho2_list": [1e-5], "bvals": [0.0, 1e9]}, {"B0_max": 3.0}, max_refocus_pulses=8)
    assert env["scanner"] == fr.ENVELOPE["scanner"]
    assert env["rho2_list"] == [1e-5] and env["bvals"] == [0.0, 1e9]
    assert env["B0_max"] == 3.0 and env["max_refocus_pulses"] == 8
    assert "ogse_periods" in env                             # the library's battery shapes underneath


def test_two_substrates_needing_different_envelopes_each_get_their_own(fr):
    """The refocusing depth was one number per group of substrates (8 for the slab and the bundle, none for the
    pores). It is now a key of each substrate's own row: two substrates of ONE recipe that need different depths get
    them, in the envelope the pack is built under, and a substrate that states none gets none."""
    class Two(fr.Recipe):
        name = "two"

        def __init__(self):
            self.overrides = {}

        def substrates(self):
            return {"deep": dict(id="x/deep", path="packs/deep.rpk", envelope=dict(max_refocus_pulses=8)),
                    "shallow": dict(id="x/shallow", path="packs/shallow.rpk", envelope=dict(max_refocus_pulses=2)),
                    "plain": dict(id="x/plain", path="packs/plain.rpk", envelope={})}

    rec = Two()
    from dmipy_sim.spec import geometry_from_spec  # noqa: F401  (the spec of a free box needs no field)
    import dmipy_sim as d
    spec = d.Cylinder(radius=5e-6, orientation=(0, 0, 1)).spec
    got = {n: fr.pack_envelope(rec.envelope_of(n), spec).max_refocusing_pulses for n in rec.substrates()}
    assert got["deep"] == 8 and got["shallow"] == 2
    assert got["plain"] != 8 and got["plain"] != 2
    # the overrides file still has the last word over a substrate's own statement
    rec.overrides = {"max_refocus_pulses": 4}
    assert {rec.envelope_of(n)["max_refocus_pulses"] for n in ("deep", "shallow", "plain")} == {4}


def test_the_generators_state_each_substrates_envelope_on_its_row_and_keep_no_table_by_name(fr):
    assert not hasattr(fr, "FAMILIES") and not hasattr(fr, "Family")
    ns = fr.argparse.Namespace(T=None, K=None, floor=None, envelope=None, kappas=None, smoke=False)
    slab = fr.Slab(ns)
    assert all(r["envelope"] == dict(max_refocus_pulses=8) for r in slab.substrates().values())
    assert not hasattr(fr.Slab, "envelope")                 # no recipe-wide attribute stands in for the rows


# ------------------------------------------------------------------ the pilot's variance bound
G_MAX = 0.5                       # T/m per axis: the Connectome 2.0 class
D0 = 2e-9
T_WIN = 0.01


def _pilot(diameter_m, n=800, seed=3):
    """A sphere's pilot: the pore confined on every axis, so every feasible waveform is in the bound's scope."""
    import dmipy_sim as d
    from dmipy_sim.engine.core import _walk_geometry
    w = _walk_geometry(n, D0, d.Sphere(radius=0.5 * diameter_m), T_max=T_WIN, K=26, seed=seed, tiers="all",
                                require_gpu=False, window_T=T_WIN, raw_subset=n)
    return w, float(w.block["h"])


N_WF = 2000                       # samples of a test waveform over the window (sample-and-hold)


def _refocused(G):
    """``G`` (n_wf, 3) with zero mean per axis (``int G dt = 0`` for the sample-and-hold), scaled back within
    ``G_MAX``."""
    G = G - G.mean(axis=0)
    top = np.abs(G).max()
    return G * (G_MAX / top) if top > G_MAX else G


def _waveforms(rng, adversary):
    """Feasible refocused waveforms: random slew-limited, PGSE along x and the diagonal, cosine OGSE, and the sign
    pattern of the bound's own maximiser (the adversary)."""
    t = (np.arange(N_WF) + 0.5) * T_WIN / N_WF
    out = []
    for _ in range(20):
        steps = rng.uniform(-1, 1, (N_WF, 3)) * (0.05 * G_MAX)
        out.append(_refocused(np.clip(np.cumsum(steps, axis=0), -G_MAX, G_MAX)))
    for axes in ([1, 0, 0], [1, 1, 1]):
        for d_frac in (0.1, 0.3, 0.45):
            lobe = ((t >= 0.02 * T_WIN) & (t < (0.02 + d_frac) * T_WIN)).astype(float)
            lobe2 = ((t >= 0.52 * T_WIN) & (t < (0.52 + d_frac) * T_WIN)).astype(float)
            out.append(_refocused(G_MAX * (lobe - lobe2)[:, None] * np.asarray(axes, float)[None, :]))
    for periods in (1, 2, 4, 8, 16):
        out.append(_refocused(G_MAX * np.cos(2 * np.pi * periods * t / T_WIN)[:, None] * np.ones(3)[None, :]))
    out.append(_refocused(G_MAX * np.sign(adversary)))
    return out


def _adversary(fr, C, K):
    """The bound's maximiser as a function of time, ``sum_j alpha_j P g_j`` with ``alpha = A^-1/2 u``, ``u`` the top
    eigenvector of ``A^1/2 S A^1/2`` over the three axes."""
    A = fr.projected_gram(T_WIN, K)
    ev, U = np.linalg.eigh(A)
    R, Ri = (U * np.sqrt(ev)) @ U.T, (U / np.sqrt(ev)) @ U.T
    Y = np.einsum("jl,wla->wja", R, C[:, 1:, :] - C[:, 1:, :].mean(0))
    n = Y.shape[0]
    u = np.linalg.eigh(Y.reshape(n, -1).T @ Y.reshape(n, -1))[1][:, -1].reshape(K + 1, 3)
    alpha = Ri @ u
    t = (np.arange(N_WF) + 0.5) * T_WIN / N_WF
    k = np.arange(1, K + 1)
    g = np.concatenate([(t / T_WIN)[None, :], np.sqrt(2 / T_WIN) * np.sin(np.pi * np.outer(k, t) / T_WIN)])
    g = g - g.mean(axis=1, keepdims=True)
    return np.einsum("ja,jt->ta", alpha, g)


def _var(Z):
    Z = np.asarray(Z)
    return float(np.mean(np.abs(Z - Z.mean()) ** 2) * len(Z) / (len(Z) - 1))


def test_the_projected_gram_is_the_quadrature_of_its_functions(fr):
    K, n = 12, 200_000
    t = (np.arange(n) + 0.5) * T_WIN / n
    k = np.arange(1, K + 1)
    g = np.concatenate([(t / T_WIN)[None, :], np.sqrt(2 / T_WIN) * np.sin(np.pi * np.outer(k, t) / T_WIN)])
    g = g - g.mean(axis=1, keepdims=True)
    assert np.allclose(fr.projected_gram(T_WIN, K), g @ g.T * (T_WIN / n), atol=1e-9 * T_WIN)


def test_no_feasible_waveform_or_toggle_exceeds_the_pilot_bound(fr):
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.replay.compression import band_projection
    walk, _ = _pilot(2e-6)
    C = np.asarray(walk.position_coeffs, np.float64)[:, 0]
    K = C.shape[1] - 2
    ph = fr.phase_variance_bound(walk.position_coeffs, T_WIN, G_max=G_MAX)
    V0, _ = fr.toggle_variance_bound(ph["var_phi"], None, D=D0, rho2_max=0.0)
    V3, _ = fr.toggle_variance_bound(ph["var_phi"], walk.raw_boundary, D=D0, rho2_max=3e-6)
    assert 0.0 < ph["var_phi"] < 1.0 and V0 <= V3 <= 1.0
    L_end = np.asarray(walk.raw_boundary, np.float64)[:, 1:].sum(1)
    worst = 0.0
    for G in _waveforms(np.random.default_rng(0), _adversary(fr, C, K)):
        assert np.abs(G).max() <= G_MAX * (1 + 1e-12)
        W = band_projection(G[None], T_WIN / N_WF, T_WIN, K)[0]                 # (K + 2, 3): the replay's weights
        assert np.abs(W[0]).max() < 1e-12 * G_MAX * T_WIN
        phi = GAMMA * np.einsum("wja,ja->w", C, W)                            # the phase the pack serves
        e = np.exp(1j * phi)
        assert _var(e) <= V0 + 1e-12
        worst = max(worst, float(np.var(phi, ddof=1)))
        for rho in (1e-6, 3e-6):
            assert _var(np.exp((rho / D0) * L_end) * e) <= V3 + 1e-12
    assert worst <= ph["var_phi"]
    assert worst >= 0.2 * ph["var_phi"]                    # the adversary reaches the bound's order: it is not slack


def test_a_large_pore_takes_the_whole_toggle_proof_count_and_a_small_one_fewer(fr):
    """A pore wider than the class's dephasing length needs the whole a / f^2; a smaller one, fewer; a free axis is
    never confined, so a plane's bound over all three axes is 1 whatever its width."""
    walk, _ = _pilot(20e-6, n=400)
    ph = fr.phase_variance_bound(walk.position_coeffs, T_WIN, G_max=G_MAX)
    V, _ = fr.toggle_variance_bound(ph["var_phi"], walk.raw_boundary, D=D0, rho2_max=3e-6)
    assert V == pytest.approx(1.0)
    assert fr.pilot_count(V, 5e-3, 4000) == 40000
    small, _ = _pilot(1e-6, n=400)
    ph2 = fr.phase_variance_bound(small.position_coeffs, T_WIN, G_max=G_MAX)
    V2, _ = fr.toggle_variance_bound(ph2["var_phi"], small.raw_boundary, D=D0, rho2_max=3e-6)
    assert V2 < 0.1 and fr.pilot_count(V2, 5e-3, 4000) < 40000
    import dmipy_sim as d
    from dmipy_sim.engine.core import _walk_geometry
    plane = _walk_geometry(200, D0, d.Box1D(length=1e-6), T_max=T_WIN, K=26, seed=5, tiers="all",
                                    require_gpu=False, window_T=T_WIN, raw_subset=200)
    free = fr.phase_variance_bound(plane.position_coeffs, T_WIN, G_max=G_MAX)
    normal = fr.phase_variance_bound(plane.position_coeffs, T_WIN, G_max=G_MAX, axes=(0,))
    assert free["var_phi"] > 1.0 > normal["var_phi"]


def test_a_pore_at_n_min_is_walked_once_and_a_larger_one_afresh(fr, tmp_path, monkeypatch):
    """``plan --pilot n_min`` packs a pore whose count is ``n_min`` from its pilot (walked once, at the pack's seed,
    its receipt saying so); a pore that needs more is walked by ``walk --plan`` at its count from a seed of its own;
    a walk resumed walks nothing."""
    import functools
    import json
    import dmipy_sim.engine.core as core
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.replay.reference import pack_seed
    calls = []
    real = _walk_geometry

    @functools.wraps(real)                                   # walk_cost reads the primitive's signature
    def counted(n, *a, seed=42, **kw):
        calls.append((int(n), int(seed)))
        return real(n, *a, seed=seed, **kw)

    monkeypatch.setattr(core, "_walk_geometry", counted)
    common = ["--floor", "0.05", "--T", str(T_WIN), "--diameters", "1", "20", "--backend", "jax", "--out", str(tmp_path)]
    fr.main(["plan", "pores", "--pilot", "200", "--n-min", "200"] + common)
    plan = tmp_path / "plan_pores.json"
    fr.main(["walk", "pores", "--plan", str(plan), "--allow-jax"] + common)
    rows = {r["name"]: r for r in json.loads(plan.read_text())["rows"]}
    for name, row in rows.items():
        rid = row["id"]
        receipt = json.loads((tmp_path / "receipts" / f"{name}.json").read_text())
        mine = [c for c in calls if c[1] in (pack_seed(rid), pack_seed(rid + fr.AFTER_PILOT))]
        if name.endswith("d01.00um"):
            assert row["pilot"]["pilot_is_pack"] and row["n_walkers"] == 200
            assert mine == [(200, pack_seed(rid))]                         # walked once: the pilot is the pack
            assert receipt["walked_as"] == "pilot" and receipt["n_walkers"] == 200
        else:
            assert not row["pilot"]["pilot_is_pack"] and row["n_walkers"] == 400
            assert mine == [(200, pack_seed(rid)), (400, pack_seed(rid + fr.AFTER_PILOT))]
            assert receipt["walked_as"] == "walk" and receipt["n_walkers"] == 400
        assert row["pilot"]["certified_axes"] == list(fr.Pores.CONFINED[name.split("-")[0]])
    n_calls = len(calls)
    fr.main(["walk", "pores", "--plan", str(plan), "--allow-jax"] + common)
    fr.main(["plan", "pores", "--pilot", "200", "--n-min", "200"] + common)
    assert len(calls) == n_calls                                           # resumed: nothing is walked again


# ------------------------------------------------------------------ --keep-walk and --raw-subset
SMOKE = ["--smoke", "--smoke-n", "120", "--floor", "0.05", "--T", str(T_WIN), "--diameters", "1", "20", "--backend", "jax",
         "--shard", "0/3"]                                  # two pores: a cylinder and a plane


def _receipts(out):
    import json
    return {p.stem: json.loads(p.read_text()) for p in sorted((out / "receipts").glob("*.json"))}


def test_defaults_keep_no_walk_and_certify_derived(fr, tmp_path):
    fr.main(["walk", "pores", "--out", str(tmp_path)] + SMOKE)
    receipts = _receipts(tmp_path)
    assert len(receipts) == 2
    for r in receipts.values():
        assert r["kept_walk"] is None and r["raw_subset"] == 0
        assert r["fidelity"] == "derived" and r["measured_by"] == "walk_free_terms" and r["measured_on"] is None
    assert not list(tmp_path.rglob("*.safetensors"))                    # a walk is kept only on request


def test_keep_walk_saves_the_walked_float_walk_beside_the_receipt(fr, tmp_path):
    from dmipy_sim.coefficient_walk import CoefficientWalk
    keep = tmp_path / "walks"
    fr.main(["walk", "pores", "--out", str(tmp_path / "fam"), "--keep-walk", str(keep)] + SMOKE)
    receipts = _receipts(tmp_path / "fam")
    assert len(receipts) == 2
    fam = fr.Pores(fr.argparse.Namespace(**dict(T=T_WIN, K=None, floor=0.05, envelope=None, smoke=True, diameters=[1.0, 20.0],
                                                raw_subset=0, smoke_n=120)))
    for name, r in receipts.items():
        kept = r["kept_walk"]
        path = keep / (r["id"] + ".safetensors")
        assert kept["path"] == str(path) and path.exists()
        assert kept["sha256"] == fr._sha256(path) and kept["bytes"] == path.stat().st_size
        w = CoefficientWalk.load(path)
        again = fam.walk(name, r["seed"], "jax")                     # the same walk at the receipt's seed
        assert w.n_walkers == again.n_walkers == r["n_walkers"]
        assert np.array_equal(np.asarray(w.position_coeffs), np.asarray(again.position_coeffs))
        assert np.array_equal(np.asarray(w.take(np.arange(10)).position_coeffs), np.asarray(again.position_coeffs)[:10])
        assert not list(keep.rglob("*.part"))


def test_keep_walk_ids_restrict_which_substrates_keep_their_walk(fr, tmp_path):
    first = fr.Pores(fr.argparse.Namespace(**dict(T=T_WIN, K=None, floor=0.05, envelope=None, smoke=True,
                                                  diameters=[1.0, 20.0], raw_subset=0))).substrates()
    names = sorted(first)[0::3]
    ids = tmp_path / "ids.txt"
    ids.write_text(first[names[0]]["id"] + "\n")
    fr.main(["walk", "pores", "--out", str(tmp_path / "a"), "--keep-walk", str(tmp_path / "wa"),
             "--keep-walk-ids", str(ids)] + SMOKE)
    ra = _receipts(tmp_path / "a")
    assert ra[names[0]]["kept_walk"] is not None and ra[names[1]]["kept_walk"] is None
    assert [p.name for p in (tmp_path / "wa").rglob("*.safetensors")] == [Path(first[names[0]]["id"]).name + ".safetensors"]
    fr.main(["walk", "pores", "--out", str(tmp_path / "b"), "--keep-walk", str(tmp_path / "wb"),
             "--keep-walk-ids", names[1]] + SMOKE)                     # a comma list of names, not a file
    rb = _receipts(tmp_path / "b")
    assert rb[names[0]]["kept_walk"] is None and rb[names[1]]["kept_walk"] is not None


def test_keep_walk_ids_without_keep_walk_is_refused(fr, tmp_path):
    with pytest.raises(SystemExit):
        fr.main(["walk", "pores", "--out", str(tmp_path), "--keep-walk-ids", "x"] + SMOKE)


def test_a_pilot_that_is_its_pack_keeps_its_walk_too(fr, tmp_path):
    keep = tmp_path / "walks"
    fr.main(["plan", "pores", "--pilot", "120", "--n-min", "120", "--out", str(tmp_path / "fam"),
             "--keep-walk", str(keep), "--floor", "0.05", "--T", str(T_WIN), "--diameters", "1", "20", "--backend", "jax", "--shard", "0/3"])
    packed = {n: r for n, r in _receipts(tmp_path / "fam").items() if r["walked_as"] == "pilot"}
    assert packed
    for r in packed.values():
        assert (keep / (r["id"] + ".safetensors")).exists() and r["kept_walk"]["sha256"] == fr._sha256(r["kept_walk"]["path"])


def test_raw_subset_builds_a_pack_certified_on_that_subset(fr, tmp_path):
    fr.main(["walk", "pores", "--out", str(tmp_path), "--raw-subset", "40"] + SMOKE)
    for r in _receipts(tmp_path).values():
        assert r["raw_subset"] == 40 and r["fidelity"] == "measured" and r["measured_by"] == "raw_subset" and r["measured_on"] == 40
        assert r["err_max"] is not None


def test_raw_subset_builds_the_bundle_family_certified_on_that_subset(fr, tmp_path):
    fr.main(["walk", "cactus", "--out", str(tmp_path), "--raw-subset", "6", "--smoke", "--smoke-n", "40", "--T", "0.004", "--backend", "jax"])
    receipts = _receipts(tmp_path)
    assert receipts
    for r in receipts.values():
        assert r["raw_subset"] == 6 and r["fidelity"] == "measured" and r["measured_by"] == "raw_subset" and r["measured_on"] == 6


def test_the_slab_field_is_the_lorentz_corrected_field_of_its_magnetised_layer(fr):
    """The slab's basis read by the replay contraction (``iso_P_zz`` formed from the trace identity) is the field of
    an infinite layer of normal x: ``chi B0 / 3`` in B against A with B0 in its plane, ``-2 chi B0 / 3`` along the
    normal, uniform within each compartment."""
    from dmipy_replay.replay.field import contract
    slab = object.__new__(fr.Slab)
    grid = slab.field_grid()
    assert grid.trace_residual < 1e-12
    x = (np.arange(slab.FIELD_NODES) + 0.5) * slab.L / slab.FIELD_NODES
    in_B = x > slab.L / 2
    ch = grid.grids()[:, :, 0, 0]
    for b0_dir, contrast in (([0, 0, 1], 1 / 3), ([0, 1, 0], 1 / 3), ([1, 0, 0], -2 / 3)):
        dB = contract(ch, b0_dir, B0=3.0, chi_iso=slab.CHI, axis=0)
        np.testing.assert_allclose(dB[in_B], dB[in_B][0], atol=1e-20)
        np.testing.assert_allclose(dB[~in_B], dB[~in_B][0], atol=1e-20)
        np.testing.assert_allclose(dB[in_B][0] - dB[~in_B][0], contrast * slab.CHI * 3.0, rtol=1e-12)
