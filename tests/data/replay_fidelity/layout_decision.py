"""The contact layout decision's numbers, as bytes: what every machine must compute alike.

Run from the simulator checkout: `python tests/data/replay_fidelity/layout_decision.py`. It prints the sha256 of
every number the contact layout decision compares, for two inputs: a synthetic contact of 64 bands (where a BLAS
product's kernel and NumPy's SIMD exp both move last bits) and the planned layout of the checked-in walk. The
digest is recorded in `layout_decision.sha256`.
"""
import json
from hashlib import sha256

import numpy as np

N_WALKERS, K, T, D = 512, 64, 0.01, 2e-9


def synthetic_contact():
    """A contact made from integers by single correctly rounded operations, so every machine holds the same bits:
    endpoints of -1..-1000 nm of local time, bands of up to 1 nm falling as 1 / (k + 1)."""
    i = np.arange(N_WALKERS * K, dtype=np.int64).reshape(N_WALKERS, K)
    bands = (((i * 7919 + 13) % 2001) - 1000).astype(np.float64) * 1e-12 / (np.arange(K) + 1.0)
    endpoint = -(((np.arange(N_WALKERS, dtype=np.int64) * 104729) % 1000) + 1).astype(np.float64) * 1e-9
    return endpoint, bands


def decision_records():
    from dmipy_sim.replay import compression as cx
    from dmipy_sim.replay.bank import _encode_contact, plan_contact_container
    from tests._envelope import walk_envelope
    from tests.data.replay_fidelity.make_fixture import load_walk

    endpoint, bands = synthetic_contact()
    trace = []                     # the floor 1e-7 makes the decision try six layouts (3 to 8 bits) before one holds
    _encode_contact(endpoint, bands, cx.BAND_CONTAINER, T=T, h=T / 128, D=D, env={"rho2_list": [1e-5, 5e-5]},
                    w=None, floor=1e-7, dtype=np.float32, trace=trace)
    walk = load_walk()
    layout = plan_contact_container(walk, n_walkers=4096, envelope=walk_envelope(of=walk.spec))
    return dict(synthetic=trace, planned=layout.to_meta())


def decision_digest(records):
    """sha256 of the records with every float written by its exact bits (``float.hex``)."""
    def exact(x):
        if isinstance(x, float):
            return x.hex()
        if isinstance(x, dict):
            return {k: exact(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [exact(v) for v in x]
        return x
    return sha256(json.dumps(exact(records), sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    print(decision_digest(decision_records()))
