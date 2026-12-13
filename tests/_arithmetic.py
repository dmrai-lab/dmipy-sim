"""The CPU arithmetic a CI runner may differ in from the machine that recorded a digest, and a fresh interpreter run
under each setting: NumPy's SIMD dispatch (a CPU without AVX-512 or AVX2 takes other float64 kernels; NumPy reads
NPY_DISABLE_CPU_FEATURES at import only), OpenBLAS's kernel family and the thread counts."""
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARITHMETIC_SETTINGS = {
    "numpy-without-avx512": {"NPY_DISABLE_CPU_FEATURES": "AVX512_ICL X86_V4"},
    "numpy-without-avx2-or-avx512": {"NPY_DISABLE_CPU_FEATURES": "AVX512_ICL X86_V4 X86_V3"},
    "openblas-haswell": {"OPENBLAS_CORETYPE": "Haswell"},
    "openblas-prescott": {"OPENBLAS_CORETYPE": "Prescott"},
    "openblas-nehalem": {"OPENBLAS_CORETYPE": "Nehalem"},
    "openblas-skylakex": {"OPENBLAS_CORETYPE": "SkylakeX"},
    "one-thread": {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "DMIPY_REPLAY_CPU_THREADS": "1"},
    "four-threads": {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "DMIPY_REPLAY_CPU_THREADS": "4"},
}


def run_under(setting, *args):
    """Run ``python *args`` from the checkout's root under the arithmetic ``setting``; its stdout's last line."""
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    env.pop("OPENBLAS_CORETYPE", None)
    if setting == "openblas-skylakex":
        # A forced OpenBLAS kernel can execute instructions outside the host ISA.
        required = {"avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"}
        features = []
        if sys.platform == "linux" and platform.machine() == "x86_64":
            features = [line.partition(":")[2].split() for line in Path("/proc/cpuinfo").read_text().splitlines()
                        if line.startswith("flags")]
        if not features or not all(required.issubset(flags) for flags in features):
            import pytest

            pytest.skip("forcing OpenBLAS SkylakeX needs OS-enabled AVX-512 on the host")
    if setting != "default":
        env.update(ARITHMETIC_SETTINGS[setting])
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    done = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, f"{setting}: child exited with {done.returncode}\n{done.stderr[-4000:]}"
    return done.stdout.strip().splitlines()[-1]
