"""Certificate kernels at sizes where a CPU's arithmetic moves last bits: the writer's contact reading
on 256 bands, the measured certificate's gated raw contact, the contact envelope's grid and edge, and the fixed-order
product, plus field sampling, contraction and echo/gate statistics. Each is checked against its recorded bits in this
process and under every arithmetic setting (``tests/_arithmetic.py``): a
BLAS product there gives other bits under OpenBLAS's Prescott / Nehalem kernels, and ``np.geomspace`` under NumPy
without AVX-512, which the checked-in walk (3 bands, 8 blocks) is too small to show."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests._arithmetic import ARITHMETIC_SETTINGS, run_under
from tests.data.replay_fidelity import kernels

DATA = Path(__file__).resolve().parents[1] / "data" / "replay_fidelity"
RECORDED = DATA / "kernels.sha256"


def _mismatches(got):
    want = kernels.recorded(RECORDED)
    assert set(got) == set(want), f"parts {sorted(got)} against recorded {sorted(want)}"
    return [part for part in sorted(want) if got[part] != want[part]]


def test_contact_kernels_are_the_recorded_bits():
    assert _mismatches(kernels.digests()) == []


@pytest.mark.parametrize("setting", sorted(ARITHMETIC_SETTINGS))
def test_contact_kernels_do_not_depend_on_the_cpu_arithmetic(setting):
    out = run_under(setting, "-c", "from tests.data.replay_fidelity.kernels import digests; import json; "
                                   "print(json.dumps(digests()))")
    import json

    assert _mismatches(json.loads(out)) == [], f"{setting}: {ARITHMETIC_SETTINGS[setting]}"


def test_the_envelope_fixture_reads_an_interior_edge():
    """The envelope part has teeth: its edge is a grid point strictly inside the grid, so a grid of other bits moves
    the edge, its error and its floor."""
    from dmipy_sim.math.portable import portable_geomspace
    from dmipy_sim.replay.bank import surface_envelope

    ell, ref = kernels.envelope_inputs()
    edge, err, floor = surface_envelope(ell, np.ones(kernels.N_WALKERS), rho2_over_D_hi=kernels.ENVELOPE_HI, reference=ref)
    grid = portable_geomspace(1.0, kernels.ENVELOPE_HI, 256)
    i = int(np.flatnonzero(grid == edge)[0])
    assert 0 < i < len(grid) - 1 and 0.0 < err <= 2.0 * floor
