"""The walk's key derivation in NumPy: JAX's threefry2x32 (partitionable) without importing JAX.

A walk a native backend takes needs the walkers' step keys, the placement's block keys and permutation, and the
placement seed -- every one a function of the walk's seed through ``jax.random.split`` / ``fold_in`` /
``random_bits`` / ``randint`` / ``permutation``. This module computes those words bit for bit as JAX does for its
default ``jax_threefry_partitionable`` mode (``tests/test_threefry_numpy.py`` holds it to the installed JAX over seeds,
indices and sizes), so the native path imports no JAX. :func:`available` says when it may be used: it refuses to
stand in for JAX where the process has JAX configured another way (the original, non-partitionable counter layout).
"""
import math
import os
import sys

import numpy as np

_ROT = (np.array([13, 15, 26, 6], np.uint32), np.array([17, 29, 16, 24], np.uint32))
_U32 = 0xFFFFFFFF
_FALSE = {"0", "false", "no", "off", ""}


def available():
    """True when JAX's keys are the partitionable threefry this module reproduces (no JAX is imported to ask)."""
    jax = sys.modules.get("jax")
    if jax is not None:
        try:
            return bool(jax.config.jax_threefry_partitionable) and str(jax.config.jax_default_prng_impl) == "threefry2x32"
        except AttributeError:
            return False
    env = os.environ
    if env.get("JAX_THREEFRY_PARTITIONABLE", "true").strip().lower() in _FALSE:
        return False
    return env.get("JAX_DEFAULT_PRNG_IMPL", "threefry2x32") == "threefry2x32"


def _rotl(x, d):
    d = np.uint32(d)
    return (x << d) | (x >> (np.uint32(32) - d))


def threefry2x32(k1, k2, x1, x2):
    """The Threefry-2x32 hash (20 rounds) of the counter pair ``(x1, x2)`` under the key ``(k1, k2)``: two uint32
    arrays of the counters' shape."""
    k1, k2 = np.uint32(k1), np.uint32(k2)
    x1, x2 = np.asarray(x1, np.uint32), np.asarray(x2, np.uint32)
    ks = (k1, k2, np.uint32(k1 ^ k2 ^ np.uint32(0x1BD11BDA)))
    with np.errstate(over="ignore"):
        a, b = x1 + ks[0], x2 + ks[1]
        for i in range(5):
            for r in _ROT[i % 2]:
                a = a + b
                b = _rotl(b, r)
                b = a ^ b
            a = a + ks[(i + 1) % 3]
            b = b + ks[(i + 2) % 3] + np.uint32(i + 1)
    return a, b


def seed_key(seed):
    """The raw key of an integer seed in ``[0, 2**64)``: ``(high, low)`` as ``uint32``, as :func:`dmipy_sim._random.seed_key`."""
    high, low = divmod(int(seed), 2**32)
    return np.array([high, low], np.uint32)


def _counts(n):
    """``jax._src.random.prng.iota_2x32_shape((n,))``: the high and low words of ``0 .. n - 1``."""
    idx = np.arange(int(n), dtype=np.uint64)
    return (idx >> np.uint64(32)).astype(np.uint32), (idx & np.uint64(_U32)).astype(np.uint32)


def split(key, num=2):
    """``jax.random.split(key, num)`` as a ``(num, 2)`` uint32 array."""
    hi, lo = _counts(num)
    b1, b2 = threefry2x32(key[0], key[1], hi, lo)
    return np.stack([b1, b2], axis=-1)


def fold_in(key, data):
    """``jax.random.fold_in(key, data)`` for a uint32 ``data``: a ``(2,)`` uint32 key."""
    b1, b2 = threefry2x32(key[0], key[1], np.zeros((), np.uint32), np.uint32(int(data) & _U32))
    return np.array([b1, b2], np.uint32)


def fold_in_many(key, data):
    """``fold_in(key, d)`` for every ``d`` of the uint32 array ``data``: ``(len(data), 2)``."""
    data = np.asarray(data, np.uint32)
    b1, b2 = threefry2x32(key[0], key[1], np.zeros(data.shape, np.uint32), data)
    return np.stack([b1, b2], axis=-1)


def random_bits32(key, n=None):
    """``jax.random.bits(key, shape, uint32)`` of shape ``(n,)`` (a scalar when ``n`` is None)."""
    if n is None:
        b1, b2 = threefry2x32(key[0], key[1], np.zeros((), np.uint32), np.zeros((), np.uint32))
    else:
        hi, lo = _counts(n)
        b1, b2 = threefry2x32(key[0], key[1], hi, lo)
    return b1 ^ b2


def randint_int32(key, minval, maxval):
    """``jax.random.randint(key, (), minval, maxval, dtype=int32)`` for ``0 <= minval < maxval`` as a Python int."""
    k1, k2 = split(key)
    higher, lower = random_bits32(k1), random_bits32(k2)
    span = np.uint32(maxval - minval)
    with np.errstate(over="ignore"):
        multiplier = np.uint32(2**16) % span
        multiplier = (multiplier * multiplier) % span
        offset = (higher % span) * multiplier + lower % span
        offset = offset % span
    return int(minval) + int(offset)


def permutation(key, n):
    """``jax.random.permutation(key, n)``: the shuffle by sorting on fresh 32-bit keys, as an ``int32`` array."""
    x = np.arange(int(n), dtype=np.int32)
    num_rounds = int(math.ceil(3 * math.log(max(1, n)) / math.log(_U32)))
    for _ in range(num_rounds):
        key, sub = split(key)
        order = np.argsort(random_bits32(sub, n), kind="stable")
        x = x[order]
    return x
