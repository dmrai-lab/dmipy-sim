"""A native-backend walk process imports no JAX.

The walk a native backend takes runs no JAX kernel, so the process that runs it must not load the library (a loaded
JAX starts runtime threads that idle beside a CUDA walk). Each check runs in a CLEAN subprocess, since only a fresh
interpreter can say what a walk imports: ``import dmipy_sim`` alone, then a walk of a field-reading packed myelinated
cell on a fake native backend (its own field pilot) seeded by the geometry's own placement. The JAX reference engine
is walked in the same way and does import JAX, so the two paths stay distinguishable."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROCESS = Path(__file__).with_name("_native_walk_process.py")

#: What the walk gives the native backend and returns, as hashed by the process, from the walk of the commit that
#: staged its starts and keys on JAX: the new staging is held to those bytes. (The inputs: the starts, the walkers'
#: keys and the pilot's; the whole walk: every array it holds and its work record without the clock.)
NATIVE_INPUTS_SHA256 = "e9b74428b0f44823965a81dcb116b85b516d98129b2d033e9635778e79bb53e9"
NATIVE_WALK_SHA256 = "0fd1ac693122a63b28f3348141df26309b2219339e8ee66c6efdbb8c6cab7a21"


def _run(args, **env):
    environ = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
               "JAX_PLATFORMS": "cpu", **env}
    done = subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT, env=environ, timeout=900)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def _process(mode, **env):
    return json.loads(_run([str(PROCESS), mode], **env).strip().splitlines()[-1])


def test_importing_dmipy_sim_loads_no_jax():
    out = _run(["-c", "import sys, dmipy_sim; print(int('jax' in sys.modules), int('jaxlib' in sys.modules))"])
    assert out.split() == ["0", "0"], "importing dmipy_sim loaded JAX"


@pytest.fixture(scope="module")
def native():
    return _process("native")


def test_a_native_walk_process_imports_no_jax(native):
    assert native["n"] == 64 and native["public"]
    assert not native["jax"], "a native-backend walk imported jax"
    assert not native["jaxlib"], "a native-backend walk imported jaxlib"


def test_the_native_walk_is_the_walk_the_jax_staging_gave(native):
    assert native["digest"] == NATIVE_INPUTS_SHA256
    assert native["walk"] == NATIVE_WALK_SHA256


def test_the_jax_reference_path_still_runs_and_imports_jax():
    ref = _process("reference")
    assert ref["n"] == 64 and ref["jax"] and ref["jaxlib"]


def test_a_process_whose_jax_keys_differ_from_the_numpy_ones_walks_on_jax_keys(native):
    """With JAX configured for the original (non-partitionable) counter layout, the NumPy derivation stands aside:
    the same walk runs on JAX's own keys (JAX is imported to derive them), so the walk is JAX's, whatever the layout."""
    other = _process("native", JAX_THREEFRY_PARTITIONABLE="0")
    assert other["n"] == 64 and other["jax"]
    assert other["digest"] != native["digest"]


def _module_level_jax_imports(path):
    """``(line, name)`` of every import of jax / jaxlib a module executes when it is imported (not inside a def)."""
    import ast

    found = []

    def visit(node, in_def):
        for child in ast.iter_child_nodes(node):
            inside = (in_def or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                      or (isinstance(child, ast.If) and getattr(child.test, "id", "") == "TYPE_CHECKING"))   # never run
            if not inside:
                names = ([a.name for a in child.names] if isinstance(child, ast.Import)
                         else [child.module or ""] if isinstance(child, ast.ImportFrom) and not child.level else [])
                found.extend((child.lineno, n) for n in names if n.split(".")[0] in ("jax", "jaxlib"))
            visit(child, inside)

    visit(ast.parse(path.read_text()), False)
    return found


def test_no_module_of_the_package_imports_jax_when_it_is_imported():
    """The static twin of the process test: a module takes ``jax`` / ``jnp`` from ``dmipy_sim._lazy_jax`` (or imports
    inside the function that needs them; an ``if TYPE_CHECKING`` block never runs), so naming the offender is what a
    failure of the process test needs."""
    offenders = {str(p.relative_to(ROOT)): hits for p in sorted((ROOT / "dmipy_sim").rglob("*.py"))
                 if (hits := _module_level_jax_imports(p))}
    assert not offenders, f"modules that import JAX when imported: {offenders}"
