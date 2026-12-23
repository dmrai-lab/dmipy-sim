"""``jax`` and ``jnp`` that import JAX on first use.

A walk a native backend takes runs no JAX kernel, so a process that only walks natively never needs the library in
memory (and never starts its runtime threads). Modules that used ``import jax`` / ``import jax.numpy as jnp`` at the
top take these two names instead: attribute access resolves the real module once and caches it, so the CPU / JAX
reference engine sees exactly the objects it saw before. Nothing here may be touched at import time of a module on
the native path (a decorator, a default argument or an annotation evaluated at definition would import JAX).
"""
import importlib
import threading
from typing import TYPE_CHECKING


class _LazyModule:
    """Stands for a module and imports it on the first attribute read."""

    def __init__(self, name, load):
        object.__setattr__(self, "_lazy_name", name)
        object.__setattr__(self, "_lazy_load", load)
        object.__setattr__(self, "_lazy_lock", threading.Lock())

    def _resolve(self):
        module = self.__dict__.get("_lazy_module")
        if module is None:
            with self._lazy_lock:
                module = self._lazy_load()
                object.__setattr__(self, "_lazy_module", module)
        return module

    def __getattr__(self, key):
        if key.startswith("__") and key.endswith("__"):
            raise AttributeError(key)
        return getattr(self._resolve(), key)

    def __dir__(self):
        return dir(self._resolve())

    def __repr__(self):
        return f"<lazy module {self._lazy_name!r}>"


if TYPE_CHECKING:           # the type checker reads the real modules; at run time they are the proxies below
    import jax
    import jax.numpy as jnp
else:
    # Each loader names its module as a literal: the package loads these two third-party modules and nothing else, which
    # the test selector's import graph reads (a computed name would read as a load of any package module).
    jax = _LazyModule("jax", lambda: importlib.import_module("jax"))
    jnp = _LazyModule("jax.numpy", lambda: importlib.import_module("jax.numpy"))


class lazy_program:
    """A module-level program (``jax.jit(jax.vmap(f))``) built on its first call, one shared object after that.

    ``build`` returns the jitted callable; until something calls the program, JAX is not imported."""

    def __init__(self, build):
        self._build = build
        self._program = None
        self._lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        program = self._program
        if program is None:
            with self._lock:
                if self._program is None:
                    self._program = self._build()
                program = self._program
        return program(*args, **kwargs)
