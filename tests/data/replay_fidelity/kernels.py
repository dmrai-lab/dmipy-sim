"""The contact certificate's kernels at a size where a CPU's arithmetic moves last bits, as digests.

Run from the simulator checkout: `python tests/data/replay_fidelity/kernels.py`. It prints one line per part,
`<sha256> <part>`, of the exact bits (``float.hex`` / the float64 bytes) of: the writer's contact reading
(`_surface_reading`) on 256 bands under every surface gate, the measured certificate (`_surface_fidelity`, every row) on a raw
subset of 513 block contacts, the contact envelope (`surface_envelope`'s edge, error and floor, and its grid), the
the field certificate on 256 modes, the fixed-order product (`ordered_matmul`) at K = 256, and `portable_log`.
The inputs are made from integers by single
correctly rounded operations, so every machine holds the same bits. The lines are recorded in `kernels.sha256`.
At these sizes a BLAS product (OpenBLAS's Prescott / Nehalem kernels) and `np.geomspace` (NumPy without AVX-512)
give other bits, which the checked-in walk (3 bands, 8 blocks) is too small to show for every product.
"""
import json
from hashlib import sha256

import numpy as np

N_WALKERS, K, N_BLOCKS, T, D = 512, 256, 512, 0.01, 2e-9
N_RAW = 256


def _ints(n, k, mult, add):
    i = np.arange(n * k, dtype=np.int64).reshape(n, k)
    return (((i * mult + add) % 2001) - 1000).astype(np.float64)


def synthetic_contact():
    """Endpoints of -1..-1000 nm of local time, 256 bands of up to 1 nm falling as 1 / (k + 1)."""
    bands = _ints(N_WALKERS, K, 7919, 13) * 1e-12 / (np.arange(K) + 1.0)
    endpoint = -(((np.arange(N_WALKERS, dtype=np.int64) * 104729) % 1000) + 1).astype(np.float64) * 1e-9
    return endpoint, bands


def raw_contact():
    """A raw subset's block contacts ``(N_RAW, N_BLOCKS + 1)``: 0..-1 nm per block."""
    return -((_ints(N_RAW, N_BLOCKS + 1, 6007, 3) + 1000.0) * 1e-12)


def envelope_inputs():
    """A window's per-block contact ``ell`` ``(N_WALKERS, N_BLOCKS + 1)``: a fall of 0.1..200 nm per block with a ripple
    of up to 2 pm that makes some walkers' cumulative contact rise, and a reference summed contact 1e-3 off it. Up to
    ``ENVELOPE_HI`` the gain of the rises outgrows the floor inside the grid (the edge is its 207th point of 256)."""
    fall = -((_ints(N_WALKERS, N_BLOCKS + 1, 4099, 7) + 1001.0) * 1e-10)
    ripple = _ints(N_WALKERS, N_BLOCKS + 1, 3001, 11) * 2e-12
    ell = np.add(fall, ripple)
    s = ell[:, 1:].sum(axis=1)
    ref = np.multiply(s, np.add(1.0, _ints(1, N_WALKERS, 7919, 1)[0] * 1e-6))
    return ell, ref


ENVELOPE_HI = 1.0e6


def field_parts():
    """Unrounded field readings, contraction and echo/gate statistics at the walk's scale."""
    from dmipy_replay.replay.field import CHANNEL_NAMES
    from dmipy_sim.replay.bank import (_certificate_field, _certificate_field_samples, _cpmg_gate, _echo_errors,
                                       _echo_times, _gate_battery, _ste_gate, field_channel_weights)

    n_ch = len(CHANNEL_NAMES)
    modes = _ints(N_RAW * n_ch, K, 7919, 13).reshape(N_RAW, n_ch, K)
    modes *= 1e-5 / (np.arange(K) + 1.0)
    pm = dict(channels=list(CHANNEL_NAMES), T=T)
    n_t = N_BLOCKS + 1
    edges = (T / N_BLOCKS) * np.arange(n_t)
    samples, names = _certificate_field_samples({"susc_path_dct": modes}, pm, n_t, N_RAW, edges)
    B0, chi_iso, chi_aniso = 7.0, 2e-7, -1e-7
    direction = [1, 2, -2]
    iso = _certificate_field(samples, direction, B0, chi_iso, 0.0, names=names)
    aniso = _certificate_field(samples, direction, B0, 0.0, chi_aniso, names=names)
    field = _certificate_field(samples, direction, B0, chi_iso, chi_aniso, names=names)
    raw = field * (1.0 + _ints(N_RAW, n_t, 4099, 7) * 1e-5)
    dt = np.diff(edges, prepend=0.0)
    w = 1.0 + _ints(1, N_RAW, 17, 5)[0] * 1e-4
    A, B = np.arange(0, N_RAW, 2), np.arange(1, N_RAW, 2)
    gates = [_cpmg_gate(n_t, 16), _ste_gate(n_t)]
    gre, se = _echo_times(N_BLOCKS, K)
    err, floor = _echo_errors(raw[:, 1:], field[:, 1:], dt[1:], gre, se, w)
    return dict(field_samples=samples, field_iso=iso, field_aniso=aniso, field_combined=field,
                field_echo_statistics=np.stack((err, floor)),
                field_gate_statistics=_gate_battery(raw, field, gates, w, A, B, dt),
                field_channel_weights=field_channel_weights(names, B0=B0, chi_iso=chi_iso, chi_aniso=chi_aniso))


def parts():
    from dmipy_sim.math.portable import ordered_matmul, portable_log
    from dmipy_sim.replay import compression as cx
    from dmipy_sim.replay.bank import _surface_fidelity, _surface_gates, _surface_reading, surface_envelope
    from dmipy_sim.math.portable import portable_geomspace

    hexes = lambda xs: [float(x).hex() for x in xs]
    raw_bytes = lambda a: sha256(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes()).hexdigest()
    endpoint, bands = synthetic_contact()
    h = T / N_BLOCKS
    arrays, meta = cx.encode_boundary_bands(np.zeros(N_WALKERS, np.float32), endpoint.astype(np.float32), bands, T=T,
                                            dtype=np.float64, container=None)
    gates = [None] + _surface_gates(N_BLOCKS + 1)
    out = {}
    out["surface_reading"] = [raw_bytes(_surface_reading(arrays, meta, 2.5e4, g, h)) for g in gates]
    rows = []                       # every row and its per-walker readings: the ungated row ties the
    # whole-window one in the maximum, and a mean over the walkers absorbs one walker's last bit
    fid = _surface_fidelity(raw_contact(), arrays, meta, {"rho2_list": [1e-5, 5e-5]}, h=h, D=D, trace=rows)
    out["surface_fidelity"] = hexes([fid["err"], fid["floor"]] + [r[k] for r in rows for k in ("err", "floor")])
    out["surface_fidelity_readings"] = [raw_bytes(r["raw_reading"]) for r in rows]
    ell, ref = envelope_inputs()
    out["surface_envelope"] = hexes(surface_envelope(ell, np.ones(N_WALKERS), rho2_over_D_hi=ENVELOPE_HI, reference=ref))
    out["surface_envelope_grid"] = raw_bytes(portable_geomspace(1.0, ENVELOPE_HI, 256))
    A = _ints(2048, K, 7919, 13) * 1e-9 / (np.arange(K) + 1.0)
    out["ordered_matmul"] = [raw_bytes(ordered_matmul(A, _ints(1, K, 5, 1)[0])),
                             raw_bytes(ordered_matmul(A, _ints(K, 3, 17, 2)))]
    out["portable_log"] = raw_bytes(portable_log(np.ldexp(np.arange(1, 4097, dtype=np.float64), -6)))
    out.update({name: raw_bytes(value) for name, value in field_parts().items()})
    return out


def digests(p=None):
    """``{part: sha256}`` of :func:`parts`."""
    p = parts() if p is None else p
    return {k: sha256(json.dumps(v).encode()).hexdigest() for k, v in p.items()}


def recorded(path):
    """``{part: sha256}`` from a ``kernels.sha256`` file."""
    return {line.split()[1]: line.split()[0] for line in path.read_text().splitlines() if line.strip()}


if __name__ == "__main__":
    for part, d in digests().items():
        print(d, part)
