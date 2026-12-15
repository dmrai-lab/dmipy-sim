r"""Record the fixed near/far coefficient and bound tables from the reference revision.

Run this script from a clean checkout of de3e12c1 in the CPU test environment
with the process restricted to one CPU::

    JAX_PLATFORMS=cpu JAX_ENABLE_X64=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 DMIPY_REPLAY_CPU_THREADS=1 \
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
    python /path/to/tests/data/fixed_near_far/make_fixture.py

The reference used JAX and jaxlib 0.10.2 and NumPy 2.4.6. The table builder
uses float64 regardless of the caller's JAX precision. The archive and its
SHA-256 are written beside this script.
"""

from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import numpy as np


REFERENCE = "de3e12c1ab16c964a47673abadd6912f9292911b"


def main():
    """Save quartile-layout tables for the 150- and 1,000-cylinder cells."""
    root, revision = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel", "HEAD"], text=True,
    ).splitlines()
    if revision != REFERENCE:
        raise SystemExit(f"Run from the reference checkout at {REFERENCE}.")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "dmipy_sim", "tests"],
                   cwd=root, check=True)
    sys.path.insert(0, root)

    from dmipy_sim.fields.salted import g_channel_layout
    from tests.test_hollow_cylinder_near_far import _field

    arrays = {}
    for n in (150, 1000):
        field = _field(n, "near_far")
        weights, _, sketch = g_channel_layout(field.outer_radii, [2**63], groups="quartile")
        tables = field.weighted_near_far(weights, sketch=sketch["columns"])
        arrays[f"coefficients_{n}"] = tables["coefficients"]
        arrays[f"bound_{n}"] = tables["bound"]

    path = Path(__file__).with_name("tables.npz")
    np.savez_compressed(path, **arrays)
    path.with_suffix(".sha256").write_text(
        f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n", encoding="ascii",
    )


if __name__ == "__main__":
    main()
