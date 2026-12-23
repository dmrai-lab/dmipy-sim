"""Recorded bits: the hashes of fixed walks, one set per family of compiled CPU arithmetic, selected by the canary.

A compiled walk's float32 bits depend on the JAX build (:data:`RECORDED_WITH`) and on the arithmetic XLA's CPU backend
emits for the host, which differs between families of CPUs (an instruction-set cap does not remove the difference).
The recorded values are therefore kept per family in :data:`FAMILIES`, keyed by the family's canary: the hash of a
small fixed walk (:func:`canary`) through the same concentric wall kernel. The ``recorded_bits`` fixture
(:func:`recorded_values`) selects the reference walks. The frozen default fixed-step baseline uses
:data:`FIXED_STEP_DEFAULT` with the same canary.

The canary only SELECTS the family. A matching canary is not evidence that the recorded bits match: a compile setting
can leave the canary unchanged and still change the bits of a recorded walk. The recorded tests themselves are that
evidence.

Where the recorded tests run: wherever jax / jaxlib are :data:`RECORDED_WITH` and the canary names a recorded family.
In the pinned ``recorded-bits`` CI job (which sets :data:`RECORDED_BITS_ENV` to ``1``) another build is an error and a
canary of no recorded :data:`FAMILIES` entry is a failure that prints the canary. For a missing fixed-step baseline
the job supplies one computed by the pinned reference revision on the same runner. Local runs skip affected tests
when the build or reference is missing. ``tools/record_recorded_bits.py`` prints a host's entries for both mappings.

To record a runner, dispatch the Tests workflow on your branch with ``record=true``. A failed recorded-bits
test run also supplies the artifact. Download it and merge ``entry.json`` from the repository root::

    gh run download RUN_ID -n recorded-bits-CANARY
    python tools/merge_recorded_bits.py entry.json

Use the canary from the job summary in the artifact name. Check the printed SHA-256 against the job summary
and include it in the commit message for the updated entries. The artifact's ``recorded_at`` maps each member to
its full commit SHA. The merge writes that SHA, the artifact's ``cpu_model`` and its ``run_id`` beside each entry.
The ``record=true`` artifact also updates ``tests/data/weighted_field_baseline.json`` through the same merge, and the ``salted_hash_1_walk_baseline`` member (``tools/record_salted_hash_1.py``) likewise
updates ``tests/data/salted_hash_1_walk_baseline.json``.
"""
import hashlib
import os
from unittest.mock import patch

import numpy as np
import pytest

#: The JAX build the recorded bits were recorded with (jax, jaxlib): another build compiles the same walk to other
#: float32 bits (measured: jaxlib 0.12 differs from 0.10 on every float array).
RECORDED_WITH = ("0.10.2", "0.10.2")
#: The variable the pinned ``recorded-bits`` CI job sets to ``1``: there a build other than :data:`RECORDED_WITH` is an
#: error and a canary of no recorded family a failure; elsewhere both are skips.
RECORDED_BITS_ENV = "DMIPY_SIM_RECORDED_BITS"
#: JSON reference generated on the runner by the pinned simulator for an unrecorded fixed-step walk.
FIXED_STEP_BASELINE_ENV = "DMIPY_SIM_FIXED_STEP_BASELINE"

#: The recorded values per family, keyed by the family's canary (:func:`canary`): for each, the hashes of the
#: all-myelinated reference walks of ``tests/geometry/test_mixed_myelinated_plain_cell.py`` (``recorded_hashes``):
#: ``field`` and ``no_field`` per array of the walk, ``forward`` per output of the forward signal. The arrays that
#: carry the field (``field_coeffs``, ``qv_field``, ``qv_field_increments``) are the walk's with the cell's exactly
#: periodic field (:class:`~dmipy_sim.fields.hollow_cylinder.HollowCylinderField`).
FAMILIES = {
    # recorded at ef9f64d946303c0854dff2b6b2d2f717737e652a on Intel(R) Xeon(R) 6975P-C (Tests run 49812733485)
    "d0d7a6f831ecca7f9d94e401041709594f0f2ecf0cd90194cc97f1efb76590ea": {
        "field": {
            "position_coeffs": "3886a6f2918f49d9db8150cab5b0db35708e2004a6c523a077c02f522c99d22b",
            "boundary_endpoint": "a6468cc76b61593a891a20cdbb8a4122f4b8a7fb72cb56dcab8d481c255515d9",
            "boundary_bands": "483a79705963fd16b2e5bd44a523670193fc2c57c1de8b06e21d3c2beebf8635",
            "compartment": "94a6c8a51255a63f755262119e0751907ee258b1a45d5f6fd60bce2bf896cfef",
            "comp_events": "c80c27f359a2e1e78d9cc18697d56de853dbe5b236a4e097b891fd7319a5bb61",
            "bound_start": "d13d4a8b3b8add19b5970157f09d00c12cbda4fed4d74d8493156523f7069b66",
            "bound_events": "d85e665e87915a0547074574123091b10559d70c45a417a9d658aab4736c0b1f",
            "field_coeffs": "f4780a0a34e1ecb8edddacb47c576517fbd8f54cfb7d390fa993bda64907e0a0",
            "qv_positions": "01dc9bd13aa70c2848fa2f52d99302059f79419abfbc41c943fe86c26f3b53f0",
            "qv_boundary": "2a10f33414d66a537f794a962c6cd4eaa352d75ff9a7938c8bb0a7137e8333b9",
            "qv_field": "d740800d9fa9baa7de0e9defc633f115e73d3771c25fd4a45e79a70f4d4c09be",
            "qv_field_increments": "d0499d60cfb2419ba43e68a577ca8bdfef3ec4b7a95e27e2f33150f5c2b940e6"
        },
        "no_field": {
            "position_coeffs": "2e5fca48f9c1f003775cf741a47b3a37b89cb2382fdb834ea4c9d466bba2c3a9",
            "boundary_endpoint": "44bef2ce5439f01e63b5716e10c4f9b2c89cc5c4b928c9e26f21975166d0dc8b",
            "boundary_bands": "15d7ff33823cbea0ad3e5382e51c343b9573546695856daabad520f8e00054e6",
            "compartment": "94a6c8a51255a63f755262119e0751907ee258b1a45d5f6fd60bce2bf896cfef",
            "comp_events": "7ea15196b67da26fe05a79d221cec25db800801ea85e4a9d577af14cec143e6f",
            "qv_positions": "081ed72cdf2fae25c262654a2c9b172e9f3d5d9bb8be4341ed6d2c1d2849836c",
            "qv_boundary": "25802701c078b6cc96f6366a1101e6313d60c927bbff9af86ca01d2e3b002281"
        },
        "forward": [
            "bd76a93f00d43a0d0427a92dd1462aeafa0cf503abace23519d05dd7842777a9",
            "c411c50a8a9d328af16bb9757147c4000467fd76f7793a9ba63c08a40fe46ed0",
            "45d80fd89aaa416b48aa75c31b5a677af425783f6a89df7ee9c24892ea3195f3",
            "8eb40ffebb5d9d2c85cef70c3df5b61a2e4e1f22d9661bb99419e958518bacc8",
            "d74f0785f9b4e8d7cafade4125099db0551920906277888b20293a58be3ccef9"
        ]
    },
    # recorded at ef9f64d946303c0854dff2b6b2d2f717737e652a on AMD EPYC 9V45 96-Core Processor (Tests run 49813400967);
    # "forward" re-recorded on this family after the direct simulation was made to stop at the echo (the
    # grid's last sample is held over nothing): the signal, the 'full' compartment history (now one point
    # per sample -- the start plus the state after each played step) and the final log-weight changed by
    # one step; the initial labels and the final phase did not (the builder wave's readout sample carries
    # no gradient). field/no_field are unchanged. The d0d7a6f8 family's "forward" entry below still
    # predates that fix and needs re-recording on its host.
    "e74c68c7486e5194fea424efc88122e001a185a20b6925b53b1b9f79a1cef439": {
        "field": {
            "position_coeffs": "50414eae62de40d03fb55fa05f74c7afce290f7ffaec55234701f2376300f330",
            "boundary_endpoint": "a22f9c158be02a6e4ec7063f7637c052cfccee718de77cd3e950a22de0a83d49",
            "boundary_bands": "098c6c8e905a3a0b619897f98f923364273f9f823a7784116e10b99a5d71d523",
            "compartment": "94a6c8a51255a63f755262119e0751907ee258b1a45d5f6fd60bce2bf896cfef",
            "comp_events": "c80c27f359a2e1e78d9cc18697d56de853dbe5b236a4e097b891fd7319a5bb61",
            "bound_start": "d13d4a8b3b8add19b5970157f09d00c12cbda4fed4d74d8493156523f7069b66",
            "bound_events": "d85e665e87915a0547074574123091b10559d70c45a417a9d658aab4736c0b1f",
            "field_coeffs": "6ea138f39be1b9d53a6e9bb1067b08aed4441a1234bd84f5c9960a504ed8ba47",
            "qv_positions": "de399f6e9c861c167f17dab32dbf632fecd8bc964cfc4c2286ff121cd3fa55df",
            "qv_boundary": "0b5973718144555252a88ae97325eb9cbf3323b8455295366ef56147b023c434",
            "qv_field": "04eaa68d7e8b0e586999bdb0e9f64a8c4f1095df25969f9a68e0a3a413d621aa",
            "qv_field_increments": "27ec8fcca6b13b75c587a12d68887b8ea71049faa3abe28ad1f9d247361708d2"
        },
        "no_field": {
            "position_coeffs": "95df9377574fccd72ab08f03a1aafdb982058727d31d8e84bd3bfb6f38afff18",
            "boundary_endpoint": "e30075c774f5cdfc00c7026a1e1dde5e56d0621caf6e428b65c7b4de29266571",
            "boundary_bands": "355bb44d16026b0a5a8f447b343af9ddf358926fdabf00f3e550fcf8319c6257",
            "compartment": "94a6c8a51255a63f755262119e0751907ee258b1a45d5f6fd60bce2bf896cfef",
            "comp_events": "7ea15196b67da26fe05a79d221cec25db800801ea85e4a9d577af14cec143e6f",
            "qv_positions": "82f56ba77355742f2bb68b0a092f1ee1762fcc87f3b100327903053b20f08587",
            "qv_boundary": "4caf516cb3c64fb27cc5de493cb757f2eb4d89c43ac7eaf6aa7de44d3bf74be6"
        },
        "forward": [
            "89e771fee78bf2caded943d5bf3219be31816fb6fe6877652015639537f84a35",
            "c411c50a8a9d328af16bb9757147c4000467fd76f7793a9ba63c08a40fe46ed0",
            "08b46e51af5bda36301190731b603be023f0177f02d7f620969c76b910a60129",
            "9641486875a0cacf4d226e724fb9148993620796a8aedb3c1d570beabb4a5cf6",
            "7d943647b442068342534466ce4c5526b6ef1081908dc93df2908e3386503a1d"
        ]
    },
}


#: Full block and saved-array hashes of the default fixed-step field walk, keyed by canary.
#: Record these hashes from FIXED_STEP_BASE_REF in the recorded-bits workflow.
FIXED_STEP_DEFAULT = {
    # recorded at 2a9e4e2531e8cb9386b4d169067634d1206d9bf8 on Intel(R) Xeon(R) 6975P-C (Tests run 49812733485)
    "d0d7a6f831ecca7f9d94e401041709594f0f2ecf0cd90194cc97f1efb76590ea": {
        "boundary_bands": "9f1c92854a752cc5eb1d6ade32c6803d2fc55f25e8f5976ac8f2c36f4c0faea4",
        "boundary_endpoint": "8d51f2d21bf64e2570f49e4054ce2a85bd364c1322911018760e77209617e977",
        "field_coeffs": "2c0edd0fe846495e860e4020cc7e75a5d0ad3738a5ed7dad242063ab8a8708a6",
        "position_coeffs": "62606d281bfcb340685045c709f8cb0ef946ae3bfb1b6dba2a880dffaf4e8b56",
        "qv_boundary": "1ba01222b70e95d2e715d2f194142e8ab382602a3bd4e14eb4dee71a203939f9",
        "qv_field": "f37099f84bb2fe1e1c28f98aa95c4290fec1df17471322e1aa8dd7001da81a30",
        "qv_field_increments": "e1e60e4ff3aa8a773783c77c165fc701901294d6582d7e98d832549ef913dceb",
        "qv_positions": "da81205fa387adb6a2930d72cf763eda4bbb21e9ac2085dd2ec6536e9bd80989",
        "compartment": "4a59c1136395d4124da5604dfd60e7d6739bf17eb1d80a6d40f84fc839f5f00e",
        "block": "72241914f7c3a180d5be39c3d8e53878c85b18ad496ddeb4de137312eed08e67"
    },
    # recorded at 2a9e4e2531e8cb9386b4d169067634d1206d9bf8 on AMD EPYC 9V45 96-Core Processor (Tests run 49813400967)
    "e74c68c7486e5194fea424efc88122e001a185a20b6925b53b1b9f79a1cef439": {
        "boundary_bands": "c2b4e7f01cdad7545689f0327b9db2f20d0371a42e42b71f014ea13023f0bb5b",
        "boundary_endpoint": "4d964515c4cafd4572b3707244d4766651c80a071c4838260a195bec4cdeaef7",
        "field_coeffs": "07a604da4a8b21be11aab8416ace43ccc7c39a0da98214e31aec5694a75bb908",
        "position_coeffs": "d21a361471fd25ff07a33fca8c9be65361f122835d642f7989c569398d1fdce1",
        "qv_boundary": "aaabb75945ca9f3206caefd7225c05e1e901bb27b609b7b8f1e6744ecc24852b",
        "qv_field": "89d4178e08da50f40c1703de759bbfa734966c00b3a6432326a9e86c8bb35028",
        "qv_field_increments": "746227ed7cb1a59b68f54f12ee5076684fde152707354fc0e8eaaaaa2f27a7f2",
        "qv_positions": "266cdebff7a95b7fe0adcc84ba9ff13c2d564614ba2c560015112d8aa7942b57",
        "compartment": "4a59c1136395d4124da5604dfd60e7d6739bf17eb1d80a6d40f84fc839f5f00e",
        "block": "7d0b151ddce9b240c8a976057ac5f8c5ae5d33431e6372d93a94d0be12ca474c"
    },
}


def fixed_step_default_hashes(path, *, require_field_roundoff):
    """Hash the fixed-step walk's block and tensors with a pinned clock.

    Check versioned roundoff evidence separately from the numerical baseline.
    Historical walks that predate roundoff evidence can also supply hashes.
    """
    from safetensors.numpy import load_file
    from dmipy_sim import walk
    from dmipy_sim.engine.calibration import canonical
    from tests._envelope import walk_envelope
    from tests.test_spec_field_closed_form import _cell

    with patch("time.time", return_value=1000.0):
        spec = _cell().spec
        w = walk(spec, 24, T_max=5e-4, block_h=1.25e-4, envelope=walk_envelope(of=spec), seed=3,
                 require_gpu=False, K=4, K_c3=4, field_read_interval=1.25e-4)
    w.save(path)
    arrays = load_file(str(path))
    block = dict(w.block)
    if require_field_roundoff or "field_roundoff_version" in block:
        if "field_roundoff" not in arrays:
            raise ValueError("field_roundoff_missing: a versioned fixed-step walk requires field_roundoff")
        field_roundoff = arrays.pop("field_roundoff")
        assert field_roundoff.dtype == np.float64 and field_roundoff.shape == (24, 1, 2)
        assert np.isfinite(field_roundoff).all() and (field_roundoff > 0).any()
        assert block.pop("field_roundoff_version") == 2
    else:
        assert "field_roundoff" not in arrays
    hashes = {name: hashlib.sha256(array.tobytes()).hexdigest() for name, array in arrays.items()}
    hashes["block"] = hashlib.sha256(canonical(block).encode()).hexdigest()
    return hashes


def canary():
    """The canary: the sha256 of ``position_coeffs`` of a small fixed all-myelinated walk (16 walkers, 0.5 ms, four
    sheathed cylinders, permeable walls) through the concentric wall kernel, on the CPU. Its value names the family of
    compiled arithmetic this host belongs to; it says nothing about whether the recorded walks match."""
    from dmipy_sim.compartments import Compartments, Pool
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.geometry import PackedMyelinatedCylinders
    D, R = 2e-9, 2e-6
    g = np.array([0.7, 0.8, 0.7, 0.75])
    outer = np.array([R, 0.8 * R, R, 0.9 * R])
    centres = np.array([[0.0, 0.0], [2.2, 0.0], [0.0, 2.2], [2.2, 2.2]]) * R
    cell = PackedMyelinatedCylinders(outer * g, g, centres, 4.4 * R, N_max=4, kappa_inner=4e-5, kappa_outer=4e-5,
                                     compartments=Compartments(intra=Pool(D=D), myelin=Pool(D=0.0), extra=Pool(D=D)))
    w = _walk_geometry(16, D, cell, 5e-4, 5e-5, tiers="all", seed=3, require_gpu=False, K=4)
    return hashlib.sha256(np.ascontiguousarray(w.position_coeffs).tobytes()).hexdigest()


def in_recorded_bits_job():
    """True in the pinned ``recorded-bits`` CI job (:data:`RECORDED_BITS_ENV` set to ``1``)."""
    return os.environ.get(RECORDED_BITS_ENV) == "1"


def check_build(build, *, in_job):
    """Refuse a JAX build other than :data:`RECORDED_WITH`: an assertion error in the job, a skip elsewhere."""
    if build == RECORDED_WITH:
        return
    reason = f"recorded bits are bits of jax / jaxlib {RECORDED_WITH}; this is {build}"
    if in_job:
        raise AssertionError(f"the recorded-bits job runs jax / jaxlib {RECORDED_WITH}, this is {build}")
    pytest.skip(reason)


def family_of(canary_hash, *, in_job):
    """The recorded values of the family whose canary is ``canary_hash``, from :data:`FAMILIES`.

    A canary of no recorded family fails the test in the recorded-bits job (``in_job``) and skips it elsewhere, both
    naming the canary. The canary selects the family and nothing more: it is NOT evidence that this host's bits are the
    family's, since a compile setting can keep the canary and change a recorded walk; the recorded tests decide that."""
    if canary_hash in FAMILIES:
        return FAMILIES[canary_hash]
    reason = (f"this host's canary {canary_hash} names no recorded family (recorded: {sorted(FAMILIES)}); "
              f"tools/record_recorded_bits.py prints its values")
    if in_job:
        pytest.fail(f"unrecorded CPU family: {reason}", pytrace=False)
    pytest.skip(f"unrecorded CPU family: {reason}")


_CANARY = []


def recorded_canary():
    """This host's canary on the recorded build, evaluated once per process."""
    import jax
    import jaxlib
    in_job = in_recorded_bits_job()
    check_build((jax.__version__, jaxlib.__version__), in_job=in_job)
    if not _CANARY:
        _CANARY.append(canary())
    return _CANARY[0]


def recorded_values():
    """This host's family's recorded values, after checking the build and selecting its canary."""
    return family_of(recorded_canary(), in_job=in_recorded_bits_job())
