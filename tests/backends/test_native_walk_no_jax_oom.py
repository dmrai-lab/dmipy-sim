"""The native walk path and its out-of-memory halving.

A walk a native backend takes asks JAX for nothing it does not need: the step scale is host arithmetic, bitwise the
float32 JAX gave, and the platform probe that chooses the CPU reference's cylinder read is never reached. A batch a
backend reports out of memory (the structured signal, :class:`~dmipy_sim.engine.backends.BackendOutOfMemory`) is
halved, and the merge of the halves carries every column both produce, a field-reading walk's included."""
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dmipy_sim.engine import backends, core
from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
from dmipy_sim.replay.compression import certificate_settings
from tests._envelope import walk_envelope
from tests.backends.test_backend_hook import _Still, coefficient_batch
from tests.data.field_roundoff.make_fixture import H, cell

D = 2e-9
N = 4000                                   # the halving floor is 2000 walkers per half


class _Native(_Still):
    """A native backend of the closed-form field: walkers that move by a band keyed on their own stream, a pilot of zeros
    (the backend owns its pilot, so no JAX pilot kernel runs), and optionally a failure on a full batch."""
    name = "native"
    capabilities = frozenset({backends.PACKED_MYELINATED, backends.FIELD_IN_WALK, backends.FIELD_PILOT})

    def __init__(self, fail_with=None, fail_at=None):
        super().__init__()
        self.fail_with, self.fail_at, self.sizes = fail_with, fail_at, []

    def field_pilot(self, request, r0, keys, checks):
        n, w, c = len(r0), request.n_windows, len(request.field.channel_names)
        return dict(fs=np.zeros((n, request.n_blocks + 1, c), np.float32), qv_d=np.zeros((n, w, c), np.float64),
                    chk=np.zeros((n, w, 2, len(checks), c), np.float64))

    def walk_batch(self, request, r0, keys, *, out=None):
        self.sizes.append(len(r0))
        if self.fail_with is not None and len(r0) >= self.fail_at:
            raise self.fail_with
        bands = (np.asarray(keys, np.int64)[:, 1] % 97).astype(np.float64)[:, None, None, None] * 1e-9
        bands = np.broadcast_to(bands, (len(r0), int(request.n_windows), int(request.K), 3))
        return coefficient_batch(request, r0, bands=bands)


def _walk(backend, n=N):
    geometry = cell()
    envelope = walk_envelope(of=geometry, rho2_max=0.0)
    return core._walk_geometry(n, D, geometry, 4 * H, H, K=4, K_c3=4, field_read_interval=H,
                               field_basis=HollowCylinderField.of(geometry), backend=backend, walker_batch_size=n,
                               require_gpu=False, envelope=certificate_settings(envelope), seed=5)


def _arrays(walk):
    out = {}
    for name in sorted(vars(walk)):
        v = getattr(walk, name)
        if isinstance(v, np.ndarray):
            out[name] = v
    return out


# --- the step scale ---------------------------------------------------------------------------------------------

def test_the_step_scale_is_bitwise_the_float32_jax_computed():
    rng = np.random.default_rng(0)
    cases = [(float(10 ** rng.uniform(-10, -8)), float(10 ** rng.uniform(-8, -4))) for _ in range(20000)]
    cases += [(2e-9, 1e-4), (3e-9, 2.5e-6), (0.6e-9, 1.25e-4 / 7)]
    got = np.array([core._step_length_float32(d, t) for d, t in cases])
    ref = np.array([jnp.float32(jnp.sqrt(6.0 * d * t)) for d, t in cases[:2000]] +
                   [jnp.float32(jnp.sqrt(6.0 * d * t)) for d, t in cases[-3:]])
    assert got.dtype == np.float32
    np.testing.assert_array_equal(np.concatenate([got[:2000], got[-3:]]).view(np.uint32), ref.view(np.uint32))
    # the whole sample too, against the float32 square root of the float32 product
    prod = np.array([6.0 * d * t for d, t in cases], np.float32)
    np.testing.assert_array_equal(got.view(np.uint32), np.sqrt(prod).view(np.uint32))


# --- no JAX on the native path ----------------------------------------------------------------------------------

def _is_dtype(value):
    try:
        np.dtype(value)
    except TypeError:
        return False
    return True


class _Record:
    """A record-only stand-in for ``core.jax`` / ``core.jnp``: every function called through it is noted and run."""
    def __init__(self, module, name, calls):
        self._m, self._n, self._calls = module, name, calls

    def __getattr__(self, key):
        value = getattr(self._m, key)
        if isinstance(value, types.ModuleType):
            return _Record(value, f"{self._n}.{key}", self._calls)
        if callable(value) and not _is_dtype(value):
            def call(*a, **kw):
                self._calls.append(f"{self._n}.{key}")
                return value(*a, **kw)
            return call
        return value


#: the calls that stage the walk's starts, keys and zero state as device arrays before a native batch: none (they are
#: host arrays derived in NumPy, ``tests/backends/test_native_walk_no_jax_import.py``)
STAGING = set()


def test_a_native_walk_calls_no_jax_kernel_nor_probes_the_platform(monkeypatch):
    calls = []
    monkeypatch.setattr(core, "jax", _Record(jax, "jax", calls))
    monkeypatch.setattr(core, "jnp", _Record(jnp, "jnp", calls))
    walked = _walk(_Native(), n=64)
    assert walked.position_coeffs.shape[0] == 64
    assert "jax.default_backend" not in calls and "jnp.sqrt" not in calls
    assert set(calls) <= STAGING, f"the native path called JAX: {sorted(set(calls) - STAGING)}"


# --- the out-of-memory halving ----------------------------------------------------------------------------------

def test_the_structured_signal_is_a_type_or_an_attribute_never_a_message():
    class Duck(RuntimeError):
        out_of_memory = True

    assert backends.is_out_of_memory(backends.BackendOutOfMemory("x"))
    assert backends.is_out_of_memory(Duck("anything"))
    try:
        try:
            raise backends.BackendOutOfMemory("device")
        except backends.BackendOutOfMemory as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert backends.is_out_of_memory(outer)
    assert not backends.is_out_of_memory(RuntimeError("the CUDA walk (myelinated) failed with error 2"))


def test_an_out_of_memory_batch_of_a_field_reading_walk_halves_to_the_unsplit_walk():
    whole = _walk(_Native())
    be = _Native(fail_with=backends.BackendOutOfMemory("cudaErrorMemoryAllocation"), fail_at=N)
    split = _walk(be)
    assert N in be.sizes and N // 2 in be.sizes, be.sizes          # the full batch failed, its halves were walked
    a, b = _arrays(whole), _arrays(split)
    assert a.keys() == b.keys() and a
    for name in a:
        assert a[name].tobytes() == b[name].tobytes(), name


@pytest.mark.parametrize("message", [
    "the CUDA walk (myelinated) failed with error 2",
    "OOM in fixture name",
    "field is out of memory bounds",
    "RESOURCE_EXHAUSTED in diagnostic",
])
def test_a_failure_that_is_not_the_structured_signal_is_not_halved(message):
    error = ValueError(message)
    be = _Native(fail_with=error, fail_at=N)
    with pytest.raises(ValueError) as caught:
        _walk(be)
    assert caught.value is error
    assert N // 2 not in be.sizes


def test_the_merge_carries_every_column_and_refuses_a_column_one_half_lacks():
    lo = ({"a": np.ones((2, 3)), "ev_c": (np.zeros(2, np.int64), np.zeros(1)), "ev_max_c": 3, "extra": np.arange(2)},
          1, (np.array([1, 2]), None, np.array([3])), 4)
    hi = ({"a": np.zeros((1, 3)), "ev_c": (np.zeros(1, np.int64), np.zeros(0)), "ev_max_c": 5, "extra": np.arange(1)},
          2, (np.array([4]), None, np.array([1])), 5)
    got, bad, work, n_dev = core._merge_halves(lo, hi)
    assert got["a"].shape == (3, 3) and got["extra"].tolist() == [0, 1, 0]
    assert got["ev_max_c"] == 5 and got["ev_c"][0].shape == (3,) and got["ev_c"][1].shape == (1,)
    assert (bad, n_dev, int(work[0]), work[1], int(work[2])) == (3, 9, 7, None, 4)
    short = ({k: v for k, v in hi[0].items() if k != "extra"}, *hi[1:])
    with pytest.raises(ValueError, match=r"different columns: \['extra'\]"):
        core._merge_halves(lo, short)
    assert "extra" in core._merge_halves(lo, short, optional=("extra",))[0]
