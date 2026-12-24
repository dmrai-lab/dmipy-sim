"""Positions came back float16, and packed geometries reported no compartment at all.

Reported by Marco Pizzolato (issue #78): the intracellular count of an IMPERMEABLE packed
cylinder walk changed over the walk, which it cannot physically do. Two defects compounded.

`comp_traj` was built only for a *permeable* single Cylinder/Sphere; every packed geometry
fell through to a constant 0, so per-compartment occupancy had to be re-derived from the
stored positions. And those positions were cast to float16 IN METRES -- where a micron-scale
coordinate is subnormal, giving a flat ~6e-8 m quantum (12.5% of a 0.5 um coordinate). A
compartment is populated up to its wall and empty beyond, so the quantum can only EJECT
walkers: ~3% of a confined population at R=0.5 um, scaling as ~1/R. The signal never
noticed (|dS| <= 1.3e-5); compartment counting did.
"""
from __future__ import annotations

import numpy as np
import pytest

from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.geometry import Cylinder, PackedCylinders, pack_cylinders

UM = 1e-6
D = 0.6e-9


def _small_pack(R_um=0.5, n=8, seed=0, permeability=None):
    """A dense NON-OVERLAPPING pack of small cylinders -- the regime where f16 bites
    hardest. RSA (`pack_cylinders`) rather than random centres: overlapping cylinders make
    a walker's compartment genuinely ambiguous, which is a different problem from #78."""
    radii = np.full(n, R_um * UM)
    centers, L, _vf = pack_cylinders(radii, target_vf=0.35, seed=seed)
    # No pool declared (the default pool=None): every walker here is placed by hand below, in both
    # pools, and a cell that declares one pool refuses starts in the other water.
    return PackedCylinders(radii=radii, centers=centers, L=L, permeability=permeability)


# ---------------------------------------------------------------- storage dtype

def test_the_kept_positions_are_float32():
    """A walk's kept block ends (its raw subset) are float32: in metres float16 is subnormal (below)."""
    geom = Cylinder(radius=2 * UM, orientation=(0., 0., 1.))
    w = _walk_geometry(n_walkers=64, diffusivity=D, geometry=geom, T_max=2e-3, block_h=5e-4, seed=0,
                              require_gpu=False, raw_subset=64)
    assert w.raw_positions.dtype == np.float32 and w.position_coeffs.dtype == np.float32


def test_f16_in_metres_is_subnormal_and_ejects_confined_walkers_one_way():
    """The mechanism, isolated from the walk: quantization is unbiased in a filled box but
    strictly one-directional for a population confined by a wall."""
    rng = np.random.default_rng(0)
    R = 0.5 * UM
    rr = R * np.sqrt(rng.uniform(0, 1, 200_000))
    th = rng.uniform(0, 2 * np.pi, 200_000)
    P = np.stack([rr * np.cos(th), rr * np.sin(th), np.zeros_like(rr)], 1) + 12 * UM
    assert np.float16(R) < np.finfo(np.float16).tiny * 2      # subnormal territory
    d16 = np.linalg.norm((P.astype(np.float16).astype(np.float64) - 12 * UM)[:, :2], axis=1)
    ejected = (d16 >= R).mean()
    assert ejected > 0.02, "expected the f16 metre quantum to eject ~3% at R=0.5um"
    # and f32 does not
    d32 = np.linalg.norm((P.astype(np.float32).astype(np.float64) - 12 * UM)[:, :2], axis=1)
    assert (d32 >= R).mean() == 0.0


# ---------------------------------------------------------------- comp_traj

def _intra_r0(geom, n, seed=0):
    """Seed inside the pack's cylinders, at chosen counts (both pools' walkers are placed by hand, so
    the intra count of a mixed walk is exact)."""
    rng = np.random.default_rng(seed)
    C = np.asarray(geom._centers_jax)
    Rk = np.asarray(geom._radii_jax)
    k = rng.integers(0, len(Rk), n)
    rr = Rk[k] * 0.5 * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    return np.stack([C[k, 0] + rr * np.cos(th),
                     C[k, 1] + rr * np.sin(th),
                     np.zeros(n)], 1).astype(np.float32)


def _extra_r0(geom, n, seed=0):
    """Seed outside every cylinder, at chosen counts: uniform over the periodic cross-section, kept
    outside every object in the minimum image by the walk's own nudge margin (1e-4·min radius), so no
    float32 rounding pulls a start onto a wall -- the guarantee :func:`_seed_keep_side` gave the old
    draw. The cell declares no pool, so its own seeding (which with pool=None covers both pools) is
    not used here."""
    rng = np.random.default_rng(seed)
    C = np.asarray(geom._centers_jax, np.float64)
    Rk = np.asarray(geom._radii_jax, np.float64)
    L = np.asarray(geom._periods, np.float64)
    margin = 1e-4 * float(np.min(Rk))
    out = []
    while sum(len(a) for a in out) < n:
        m = max(4 * n, 1024)
        p = rng.uniform(-L / 2.0, L / 2.0, (m, 2))
        dq = p[:, None, :] - C[None, :, :]
        dq -= L * np.round(dq / L)                      # minimum image
        outside = (np.sum(dq ** 2, axis=2) > (Rk[None, :] + margin) ** 2).all(axis=1)
        out.append(p[outside])
    xy = np.concatenate(out)[:n]
    return np.column_stack([xy, np.zeros(n)]).astype(np.float32)


def _mixed_r0(geom, n_intra, n_extra, seed=0):
    extra = _extra_r0(geom, n_extra, seed)
    return np.concatenate([_intra_r0(geom, n_intra, seed), extra]).astype(np.float32)


def test_impermeable_pack_confines_intra_walkers_and_comp_traj_says_so():
    """An impermeable wall confines BOTH sides, so an intra-seeded pack stays intra.

    This test previously asserted the opposite -- that `permeability=None` ejects
    intra-seeded walkers on the first step, so "the geometry represents extra-axonal water
    only and comp_traj == 0 is the complete, correct answer". That documented a bug as a
    feature. At kappa = 0 nothing crosses, so a walker reflects on whichever side of the
    wall it starts; measured, the old `reflect` expelled 4000/4000 intra walkers while
    `permeate(kappa=0)` confined all of them, and the two were bit-identical on the extra
    side. Same algorithm, silently wrong on one side (#88).

    `reflect` is now the kappa = 0 case of the one wall interaction, so comp_traj reports a
    real intra history rather than a constant zero standing in for ejection.
    """
    geom = _small_pack(permeability=None)
    out = _walk_geometry(n_walkers=64, diffusivity=D, geometry=geom, T_max=2e-3,
                                block_h=1e-3, seed=0, require_gpu=False,
                                r0=_intra_r0(geom, 64), raw_subset=64)
    comp = np.asarray(out.raw_compartment)
    assert (comp != 0).all(), (
        f"{int((comp == 0).sum())}/{comp.size} intra-seeded samples read as extra-axonal: "
        f"an impermeable wall let walkers out")
    # and the label must not wander between cylinders either
    assert (comp == comp[:, :1]).all(), "a walker changed which cylinder it is in"


def test_permeable_pack_reports_a_real_compartment_history():
    """The #78 regression. `comp_traj` was built only for a *permeable single* Cylinder or
    Sphere -- both branches test `hasattr(geometry, 'radius')`, and a pack carries `_radii_np`
    instead -- so every packed geometry fell through to a constant 0 even when its walkers
    genuinely occupied both pools. A caller then had no option but to re-derive occupancy
    from the stored positions, which is the classification f16 positions get wrong."""
    geom = _small_pack(permeability=1e-6)
    out = _walk_geometry(n_walkers=256, diffusivity=D, geometry=geom, T_max=2e-3,
                                block_h=1e-3, seed=0, require_gpu=False,
                                r0=_mixed_r0(geom, 128, 128), raw_subset=256)
    comp = out.raw_compartment                                             # the per-block track: walkers can cross
    assert out.crossing and out.comp_events is not None                    # a permeable wall: the label is an event list
    assert comp.max() > 0.0, "comp_traj is still constant zero for a permeable pack"
    assert comp.min() >= 0.0 and comp.max() <= 1.0, "occupancy must lie in [0, 1]"
    # both pools present at t=0: seeded-intra label 1, seeded-extra label 0
    assert comp[:128, 0].mean() > 0.5 and comp[128:, 0].mean() < 0.5, (
        "spec convention is 0 = extra-cellular / free, positive = intra")


def test_zero_permeability_conserves_compartments():
    """Marco's check (#78). `permeability=0.0` is a genuine two-pool substrate whose
    membrane never opens, so no walker may change pool and the intra count must be exactly
    constant. A constant-0 comp_traj, or a label re-derived from f16 positions, both fail
    this."""
    geom = _small_pack(permeability=0.0)
    n_intra = 256
    out = _walk_geometry(n_walkers=512, diffusivity=D, geometry=geom, T_max=2e-3,
                                block_h=5e-4, seed=1, require_gpu=False,
                                r0=_mixed_r0(geom, n_intra, 256, seed=1), raw_subset=512)
    comp = out.raw_compartment
    intra = comp > 0.5
    per_save = intra.sum(0)
    assert per_save[0] == n_intra, f"expected {n_intra} intra at t=0, got {per_save[0]}"
    assert per_save.min() == per_save.max(), (
        f"intra count drifted {per_save.min()} -> {per_save.max()} at kappa=0")
