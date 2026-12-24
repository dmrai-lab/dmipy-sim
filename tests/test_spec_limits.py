"""A spec's ``limits`` block (:class:`~dmipy_replay.spec.substrate.Limits`) on the producer side: a walk built from a
spec that states limits takes that part of its envelope from them (:func:`dmipy_replay.replay.envelope.envelope_part_of`)
-- the field limit as the one maximum field strength with the pools' largest susceptibility, the relaxivity limit as
``rho2_max`` -- and an envelope given separately that differs in that part is refused by name, one that agrees
accepted. The limits are not part of the walk's identity: two specs that differ only in a limit give bit-identical
positions and the same identity digests, and the pack built from such a walk states an envelope that equals the
limits."""
import dataclasses

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_replay.spec.substrate import Limits, Sided, SpecError
from dmipy_sim.fields.raster_cache import _spec_identity as raster_spec_identity, field_raster_key
from dmipy_sim.replay.bank import _spec_identity as bank_spec_identity, build_replay_pack
from dmipy_sim.replay.compression import read_envelope
from dmipy_sim.spec.walk import _PoolCheckpoint, _envelope_with_spec_limits, walk
from tests._envelope import walk_envelope

D0 = 2e-9
CHI = 2e-7          # the magnetic spec's pools' largest |chi_iso| + |chi_aniso| (1e-7 + 1e-7)


def _plain_base():
    """The packed-cylinder cell's spec, its one wall made relaxing (2e-5 m/s on both sides); pools driven by the
    walk's ``diffusivity``."""
    base = d.PackedCylinders([2e-6], [[0.0, 0.0]], 8e-6).spec
    wall = dataclasses.replace(base.walls[0], surface_relaxivity=Sided(2e-5, 2e-5))
    return dataclasses.replace(base, walls=[wall])


def _plain_spec(rho2_limit):
    """The plain base with a relaxivity limit (``None``: no ``limits`` block)."""
    return dataclasses.replace(_plain_base(), limits=None if rho2_limit is None else Limits(
        max_surface_relaxivity_m_per_s=rho2_limit)).validate()


def _magnetic_base():
    """The myelinated-cell spec with its myelin pool's susceptibility stated (chi_iso = chi_aniso = -1e-7); pools
    carry their own diffusivities."""
    base = d.PackedMyelinatedCylinders([1.2e-6], [0.7], [[0.0, 0.0]], 8e-6,
                                       compartments=d.Compartments(extra=d.Pool(D=D0), intra=d.Pool(D=D0),
                                                                   myelin=d.Pool(D=0.0))).spec
    myelin = next(p for p in base.pools if p.name == "myelin")
    su = dataclasses.replace(myelin.susceptibility, chi_iso=-1e-7, chi_aniso=-1e-7)
    pools = [dataclasses.replace(p, susceptibility=su) if p.name == "myelin" else p for p in base.pools]
    return dataclasses.replace(base, pools=pools)


def _magnetic_spec(B0_limit):
    """The magnetic base with a field limit (``None``: no ``limits`` block)."""
    return dataclasses.replace(_magnetic_base(), limits=None if B0_limit is None else Limits(
        max_field_T=B0_limit)).validate()


def _walk_spec_of(kind, limit, envelope):
    """One small walk of the plain or magnetic spec with the given limit and envelope."""
    if kind == "plain":
        return walk(_plain_spec(limit), 32, 1e-3, envelope=envelope, diffusivity=D0, seed=5,
                    require_gpu=False, K=8)
    return walk(_magnetic_spec(limit), 8, 2.5e-4, envelope=envelope, seed=5, require_gpu=False, K=4, n_probe=500)


@pytest.fixture(scope="module")
def plain_walks():
    """Walks of two specs that differ only in the relaxivity limit (5e-5 vs 1e-4 m/s), each with an envelope that
    agrees in that part, and of the same physics with no block at all."""
    return (_walk_spec_of("plain", 5e-5, walk_envelope(rho2_max=5e-5)),
            _walk_spec_of("plain", 1e-4, walk_envelope(rho2_max=1e-4)),
            _walk_spec_of("plain", None, walk_envelope(rho2_max=1e-4)))


@pytest.fixture(scope="module")
def field_walk():
    """One walk of the magnetic spec with a field limit of 7 T. The envelope given states two field strengths whose
    largest agrees with the limit; the walk takes the spec's part -- the one maximum field strength -- from it."""
    given = walk_envelope(B0_max=7.0, chi_max=CHI).replace(B0_list=(3.0, 7.0))
    return _walk_spec_of("magnetic", 7.0, given)


# ------------------------------------------------------------------ the walk takes the limited part
def test_a_walk_takes_the_relaxivity_limit_from_the_spec(plain_walks):
    a, b, c = plain_walks
    assert a.envelope.rho2_max == 5e-5 and b.envelope.rho2_max == 1e-4     # taken from the specs' limits
    assert c.envelope.rho2_max == 1e-4                                     # no block: the given envelope stands


def test_a_walk_takes_the_field_limit_from_the_spec(field_walk):
    assert field_walk.envelope.B0_list == (7.0,)                           # the one maximum field strength, taken
    assert field_walk.envelope.chi_max == CHI                              # the pools' largest susceptibility
    assert field_walk.has_field


def test_a_pool_kept_under_one_field_limit_is_refused_under_another(tmp_path):
    """The walkers are the same; the field's read rule and band are not. A walk of several surfaces keeps its pools."""
    from dmipy_sim.engine.accumulate import FIELD_RULE_CHI
    from tests.test_bundle_raw_subset import H, K, N_PROBE, T_MAX, _spec

    spec, kept = _spec(tmp_path), str(tmp_path / "pools")

    def at(B0):
        return walk(spec, 12, T_max=T_MAX, block_h=H, K=K, seed=3, require_gpu=False, n_probe=N_PROBE,
                    envelope=walk_envelope(B0_max=B0, chi_max=FIELD_RULE_CHI), pool_checkpoint=kept)
    first = at(3.0)
    np.testing.assert_array_equal(at(3.0).position_coeffs, first.position_coeffs)      # the same walk reads them back
    with pytest.raises(SpecError, match=r"was walked under .*'limits': \[3.0.*not this walk's .*'limits': \[7.0"):
        at(7.0)


def test_an_envelope_that_says_nothing_of_the_limited_part_is_completed_from_the_spec():
    """A scanner's envelope says nothing of field and relaxivity: the spec states them, once."""
    silent = walk_envelope(rho2_max=None).replace(B0_list=(), chi_max=None)
    assert _envelope_with_spec_limits(_plain_spec(5e-5), silent).rho2_max == 5e-5
    done = _envelope_with_spec_limits(_magnetic_spec(7.0), silent)
    assert done.B0_list == (7.0,) and done.chi_max == CHI
    assert _envelope_with_spec_limits(_plain_spec(None), silent) is silent
    assert _walk_spec_of("plain", 5e-5, silent).envelope.rho2_max == 5e-5


def test_two_specs_differing_only_in_a_limit_give_bit_identical_positions(plain_walks):
    a, b, c = plain_walks
    for name in ("position_coeffs", "qv_positions", "boundary_endpoint", "compartment"):
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None) == (y is None), name
        if x is not None:
            np.testing.assert_array_equal(x, y, err_msg=name)
    np.testing.assert_array_equal(b.position_coeffs, c.position_coeffs)     # no block: same physics, same walkers


# ------------------------------------------------------------------ refused by name
@pytest.mark.parametrize("kind, limit, envelope, match", [
    ("plain", 5e-5, walk_envelope(rho2_max=1e-4), "must agree"),                 # differs in the relaxivity limit
    ("magnetic", 7.0, walk_envelope(B0_max=3.0, chi_max=CHI), "must agree"),     # differs in the field limit
    ("magnetic", 7.0, walk_envelope(B0_max=7.0, chi_max=1e-7), "must agree"),     # differs in the chi scale
],
    ids=["rho2-differs", "B0-differs", "chi-differs"])
def test_an_envelope_that_differs_in_the_limited_part_is_refused_by_name(kind, limit, envelope, match):
    with pytest.raises(SpecError, match=match):
        _walk_spec_of(kind, limit, envelope)


def test_an_envelope_that_agrees_to_rounding_is_accepted():
    """A pack header states ``rho2_over_D_max`` and reads it back times the walk's diffusivity, which is not
    bit-exact: the agreement is to rounding, not to the bit."""
    out = _envelope_with_spec_limits(_plain_spec(5e-5), walk_envelope(rho2_max=5e-5 * (1.0 + 1e-15)))
    assert out.rho2_max == pytest.approx(5e-5)


def test_a_pack_refuses_an_envelope_that_differs_in_the_limited_part(plain_walks):
    a, _, _ = plain_walks
    with pytest.raises(SpecError, match="must agree"):
        build_replay_pack(a, id="test/limits-bad", license="x", citation="x", K=8,
                          envelope=walk_envelope(rho2_max=1e-4))


# ------------------------------------------------------------------ the pack states the limits
def test_the_packs_stated_envelope_equals_the_limits(plain_walks, field_walk):
    a, _, _ = plain_walks
    pk = build_replay_pack(a, id="test/limits", license="x", citation="x", K=8)
    tissue = pk.meta["replay_envelope"]["tissue"]
    D = float(pk.meta["walk_params"]["diffusivity"])
    assert tissue["rho2_over_D_max"] * D == pytest.approx(5e-5)             # the relaxivity limit
    pkf = build_replay_pack(field_walk, id="test/field-limits", license="x", citation="x", K=4, susc_path_K=4)
    env = pkf.meta["replay_envelope"]
    assert env["acquisition"]["B0_list"] == [7.0]                           # the field limit
    assert env["tissue"]["chi_max"] == CHI                                  # the pools' largest susceptibility


def test_the_pack_read_back_agrees_with_the_limits(plain_walks):
    """The continuation path reads the pack's envelope from its header and walks on: the read-back envelope agrees
    with the spec's limits (to rounding) and is accepted."""
    a, _, _ = plain_walks
    pk = build_replay_pack(a, id="test/limits-read", license="x", citation="x", K=8)
    out = _envelope_with_spec_limits(_plain_spec(5e-5), read_envelope(pk))
    assert out.rho2_max == pytest.approx(5e-5)


# ------------------------------------------------------------------ identity
def test_two_specs_differing_only_in_a_limit_give_the_same_identity(tmp_path):
    """Every digest the producer makes from a spec is taken over the spec without its ``limits`` block: the field
    raster's key, the pool checkpoint's key and the pack-merge substrate identity."""
    for make, lo, hi in ((_plain_spec, 5e-5, 1e-4), (_magnetic_spec, 7.0, 3.0)):
        a, b = make(lo), make(hi)
        assert raster_spec_identity(a) == raster_spec_identity(b)
        assert bank_spec_identity(a.to_dict()) == bank_spec_identity(b.to_dict())
        assert field_raster_key(a, 1e-6) == field_raster_key(b, 1e-6)
    # and the identity still moves when the physics moves
    other = dataclasses.replace(_plain_base(), walls=[dataclasses.replace(
        _plain_base().walls[0], surface_relaxivity=Sided(3e-5, 3e-5))]).validate()
    assert raster_spec_identity(_plain_spec(5e-5)) != raster_spec_identity(other)
