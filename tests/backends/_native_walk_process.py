"""The process a native-backend walk runs in, for ``test_native_walk_no_jax_import``.

Run as ``python _native_walk_process.py native|reference``: ``native`` walks a field-reading packed myelinated cell on a
fake native backend (its own pilot, no JAX kernel) and prints whether JAX was imported; ``reference`` walks the same cell
on the JAX kernels. Imports only what a native node imports: no test helper, no JAX of its own."""
import hashlib
import json
import sys

import numpy as np

import dmipy_sim
from dmipy_replay import Envelope
from dmipy_sim import Compartments, Pool
from dmipy_sim.engine import backends, core
from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
from dmipy_sim.geometry import PackedMyelinatedCylinders
from dmipy_sim.replay.compression import certificate_settings

D = 2e-9
H = 1.25e-4
N = 64


def cell():
    radii = np.array([2.0, 1.6, 2.0, 1.8]) * 1e-6
    ratios = np.array([0.7, 1.0, 0.7, 1.0])
    centres = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * 4.4e-6
    return PackedMyelinatedCylinders(radii * ratios, ratios, centres, 8.8e-6, N_max=4,
                                     compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D)))


class Native(backends.Backend):
    """Walkers that move by a band keyed on their own stream, and a pilot of zeros; records its inputs' digest."""
    name = "native"
    capabilities = frozenset({backends.PACKED_MYELINATED, backends.FIELD_IN_WALK, backends.FIELD_PILOT})

    def __init__(self):
        self.digest = hashlib.sha256()

    def refuses(self, request):
        return None

    def _note(self, *arrays):
        for a in arrays:
            a = np.asarray(a)
            self.digest.update(f"{a.dtype}{a.shape}".encode() + np.ascontiguousarray(a).tobytes())

    def field_pilot(self, request, r0, keys, checks):
        self._note(r0, keys)
        n, w, c = len(r0), request.n_windows, len(request.field.channel_names)
        return dict(fs=np.zeros((n, request.n_blocks + 1, c), np.float32), qv_d=np.zeros((n, w, c), np.float64),
                    chk=np.zeros((n, w, 2, len(checks), c), np.float64))

    def walk_batch(self, request, r0, keys, *, out=None):
        self._note(r0, keys)
        n, K, W = len(r0), int(request.K), int(request.n_windows)
        r0 = np.asarray(r0, np.float32)
        C = np.zeros((n, W, K + 2, 3))
        C[:, :, 0] = r0[:, None]
        zero = np.zeros((n,), np.int32)
        work = (None, None, zero.copy())
        grid = request.field.basis if isinstance(request.field, backends.FieldSampling) else request.field
        n_ch = len(grid.channel_names)
        return backends.CoefficientBatch(
            C, None, None, None, None, zero.copy(), work, K, int(request.m), int(request.sub_steps), "fake64",
            qv_positions=np.zeros((n, W, 3)), qv_boundary=None, events=None, k0_residual=None,
            field_bands=np.zeros((n, W, n_ch, int(request.K_c3))), field_qv=np.zeros((n, W, n_ch)),
            field_qv_increments=np.zeros((n, W, n_ch)), projection_precision=None,
            dt_f=float(request.field_read_interval), n_windows=W, bounce_budget=int(cell().derived_bounce_budget(request.dt_sim)))   # the budget a native walk of the cell enforces


def _without_clock(value):
    """``value`` without the wall-clock readings (keys ending in ``seconds``), which no two runs share."""
    if isinstance(value, dict):
        return {k: _without_clock(v) for k, v in value.items() if not str(k).endswith("seconds")}
    if isinstance(value, (list, tuple)):
        return [_without_clock(v) for v in value]
    return value


def walk_digest(walked):
    """A digest of everything a walk holds as an array, and of its work record: what the walk returned, bit for bit."""
    h = hashlib.sha256()
    for name in sorted(vars(walked)):
        v = getattr(walked, name)
        if isinstance(v, np.ndarray):
            h.update(name.encode() + f"{v.dtype}{v.shape}".encode() + np.ascontiguousarray(v).tobytes())
    h.update(json.dumps(_without_clock(walked.work), sort_keys=True, default=str).encode())
    return h.hexdigest()


def main(mode):
    geometry = cell()
    envelope = Envelope(name="probe", band_hz=4000.0, G_max=0.08, B0_list=(3.0,), chi_max=1e-7, rho2_max=0.0,
                        max_refocusing_pulses=2)
    backend = Native() if mode == "native" else None
    walked = core._walk_geometry(N, D, geometry, 4 * H, H, K=4, K_c3=4, field_read_interval=H,
                                 field_basis=HollowCylinderField.of(geometry), backend=backend, walker_batch_size=N,
                                 require_gpu=False, envelope=certificate_settings(envelope), seed=5)
    print(json.dumps({"jax": "jax" in sys.modules, "jaxlib": "jaxlib" in sys.modules, "n": int(walked.position_coeffs.shape[0]),
                      "digest": backend.digest.hexdigest() if backend else None, "walk": walk_digest(walked),
                      "public": hasattr(dmipy_sim, "simulate") and hasattr(dmipy_sim, "walk")}))


if __name__ == "__main__":
    main(sys.argv[1])
