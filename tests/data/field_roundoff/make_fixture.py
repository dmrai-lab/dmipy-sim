"""Build the field roundoff interoperability fixture with the normal pack writer.

Run with CPU JAX and a checkout that supports the field roundoff walk contract.
"""

from pathlib import Path
import sys

import jax
import numpy as np

from dmipy_sim import Compartments, Pool, walk
from dmipy_sim.geometry import PackedMyelinatedCylinders
from dmipy_sim.replay.bank import build_replay_pack


D = 2e-9
H = 1.25e-4


def cell():
    """A periodic cell with magnetic sheaths and water inside and outside them."""
    radii = np.array([2.0, 1.6, 2.0, 1.8]) * 1e-6
    ratios = np.array([0.7, 1.0, 0.7, 1.0])
    centres = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * 4.4e-6
    return PackedMyelinatedCylinders(radii * ratios, ratios, centres, 8.8e-6, N_max=4,
                                     compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D)))


def fixture_walk():
    """Walk a small field-bearing cell with binary64 accumulation."""
    spec = cell().spec
    from dmipy_replay import Envelope
    envelope = Envelope(name="fixture", band_hz=4000.0, G_max=0.08, B0_list=(3.0,),
                        chi_max=1e-7, rho2_max=0.0, max_refocusing_pulses=2)
    return walk(spec, 16, 4 * H, H, envelope=envelope, seed=3, require_gpu=False, K=4,
                K_c3=4, field_read_interval=H, accumulation_dtype="float64")


def fixture_pack(walked, path=None):
    """Assemble a pack with ordinary field channels and its derived certificate."""
    return build_replay_pack(walked, id="field-roundoff", license="CC0-1.0", citation="Field roundoff fixture",
                             K=4, susc_path_K=4, position_container=None, field_container=None,
                             device="numpy", out_path=path)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("field_roundoff.rpk")
    with jax.experimental.enable_x64():
        fixture_pack(fixture_walk(), str(path))
