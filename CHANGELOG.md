# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project follows [Semantic Versioning](https://semver.org/).

## [3.0.2] - 2026-12-22

One correction, for finite RF pulses with a frequency offset (https://github.com/dmrai-lab/dmipy-sim/issues/1057),
released together with dmipy-replay 0.3.5.

The sign of `offset_hz` changes: code that compensated for the old sign must stop doing so.
A positive RF carrier now excites spins at a positive field offset, including in gradient-selected slices and
magnetization-transfer spectra. The simulator also restores the original frame at the end of each finite pulse.
Previously, the carrier phase left over from an offset pulse shifted the transverse signal and changed the action of
later pulses while transverse magnetization persisted, even when the next pulse had zero offset.

`axis_deg` gives the B1 phase at the start of the pulse. For a symmetric pulse of length `T` seconds with centre phase
`phase` in degrees, set `axis_deg = phase - 180*f*T`, where `f = offset_hz`. For a continuous carrier with phase
`phase_ref` at time `t_ref`, set `axis_deg = phase_ref + 360*f*(t_start - t_ref)` for each pulse.

The forward engines and replay share the carrier convention through `dmipy-replay>=0.3.5,<0.4`, including the
`torch` extra. With dmipy-sim 3.0.1 and the new reader, replay follows the corrected convention while forward
simulation still selects the opposite side and gives different complex signals for offset pulse trains.

## [3.0.1] - 2026-12-06

A compatibility release for dmipy-replay 0.3. dmipy-sim 3.0.0 accepted only dmipy-replay below 0.3, so it could not be installed beside the current reader. 3.0.1 requires `dmipy-replay>=0.3.1,<0.4` (the `torch` extra likewise): 0.3.1 is the first 0.3 reader whose b-target solve the tests rely on.

dmipy-replay 0.3 refuses to read a pack whose header states no per-voxel certificate (`columnar_fidelity_absent`) unless the reader is given `allow_uncertified=True`, and most packs dmipy-sim writes state none (a pack built from one walk, a walker's shard). 3.0.1 therefore:

- reads back with that opt-in the packs it has just built itself: the file `merge_packs(..., out_path=)` writes, the shards `consolidate` and `append` merge and certify, and a recorded walk's pack in the reference-pack protocol;
- adds `allow_uncertified=False` to `merge_packs`, for shards given as paths: a pack you supply stays refused by default, and you opt in for shards you built yourself;
- adds `dmipy_sim.replay.container.read_pack(path, *, allow_uncertified=False)`, which passes the keyword on only to a reader that takes it;
- shows `allow_uncertified=True` where a page loads a pack built from one walk: a published dataset card, the organisation page, the README and the replay guide; the example family builders' card snippets and the lab tools that read the packs they built or published opt in likewise.

The tests follow the 0.3 reader: a replay's occupancy per piece of the walk, the time view's moved envelope at a slower diffusivity, band refusal against the certificate-bound truncation term, and sequences played at the reader's built timings. The walk, the pack builder and the replay are unchanged.

## [3.0.0] - 2026-11-02

dmipy-sim is the Monte-Carlo replay engine of the dmipy ecosystem. It walks a declared tissue substrate once and keeps
the walk as an acquisition-independent replay pack. [dmipy-replay](https://github.com/dmrai-lab/dmipy-replay) turns the
pack into a signal or an image.

- **The walk.** `walk(spec, ..., envelope=)` walks a `SubstrateSpec` (CACTUS meshes, CATERPillar sphere unions, DiSCo
  strands, label volumes, packed and analytic geometries, triangle meshes) and returns a `CoefficientWalk`: per walker,
  the exact endpoints and the sine-band projections of its path, its wall contact, its pool events and its
  susceptibility field modes, accumulated while the walk runs. Wall physics (surface relaxivity, membrane permeability,
  magnetization transfer), per-pool T2 and T1, and susceptibility fields are part of the walk. `simulate` is the walk and
  the replay in one call.
- **The envelope is physical.** `envelope=` is required; there is no default scanner class. An `Envelope` states the
  temporal band, the per-axis `G_max`, and the field and tissue bounds the pack is certified for, and
  `envelope_of(scanner)` (dmipy-replay) gives a scanner class's envelope. The walk accumulates the band the envelope
  states, and the pack built from it carries the envelope.
- **Stated inputs.** A certified or physical quantity comes from a stated input or is refused by name; no value stands
  in for a missing one (dmipy-sim#882). A pack written by an older producer is refused by name: re-walk it.
- **The pack.** `build_replay_pack` quantises and certifies a walk as a `.rpk` replay pack
  ([replay-pack-spec](https://github.com/dmrai-lab/replay-pack-spec)). `save_pack` writes it; `truncate_pack`,
  `rewindow_pack`, `prefix_pack`, `extend_pack` and `merge_packs` make another pack from one or more; `publish` sends it
  to [SubstrateCommons](https://huggingface.co/SubstrateCommons) on the Hugging Face Hub. `walk_from_positions` turns
  another engine's positions into a C0-only pack.
- **The signal side lives in dmipy-replay.** dmipy-sim produces packs and has no `ReplayPack`: the pack reader, the
  replay, the pose replay, the replay phantoms, the acquisition object (`ScannerSequence`), the sequence builders, the
  scanner catalogue and the substrate specification are dmipy-replay's. dmipy-sim re-exports none of them, and a name
  that moved is refused by name with its new spelling: `dmipy_sim.pgse` raises an `AttributeError` that says
  `from dmipy_replay import pgse`. dmipy-sim keeps the Pulseq writer (`to_pulseq`).
- **The forms are dmipy-analytic's.** The physical constants (`GAMMA`, `MU0`), the matrix method (`MatrixPore`, the
  Neumann roots), the field forms of the hollow cylinder and of a current segment, and the two-pool magnetization-transfer
  forms are [dmipy-analytic](https://github.com/dmrai-lab/dmipy-analytic)'s, and dmipy-sim imports them. The moved names
  are refused by name with their new spelling (`dmipy_sim.GAMMA`, the magnetization-transfer forms of `engine.mt`, the field forms of
  `fields.hollow_cylinder` and `acquisition.coil`), and `dmipy_sim.math.matrix_method`, which moved whole, is gone:
  `from dmipy_sim.math import matrix_method` says where it went.
- **Names.** `dmipy_sim.Pool` is the physics of one pool of a geometry's `Compartments`; the pool of a substrate spec is
  dmipy-replay's `PoolSpec`. A sequence's b-value is `seq.b()` and its b-tensor `seq.btensor()`; `calc_b` and
  `calc_btensor` are refused by name.
- **Runs on** JAX, on CPU or CUDA 12. Python >= 3.10, NumPy >= 2.0, SciPy >= 1.11, JAX >= 0.6.2. The replay guide
  ([docs/replay-guide](docs/replay-guide/README.md)) is the manual for the replay side, and every code block on its
  pages runs in the test suite.
- **Pairs with** [dmipy-replay](https://github.com/dmrai-lab/dmipy-replay) `>=0.2,<0.3` and dmipy-analytic
  (`[special,jax]`) `>=3,<4`, and with dmipy-fit and dmipy-design `>=3,<4`.
- **Licence** AGPL-3.0-only or commercial ([LICENSING.md](LICENSING.md)).
