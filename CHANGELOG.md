# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project follows [Semantic Versioning](https://semver.org/).

## Unreleased (next major)

- **A walk whose water would start elsewhere than its substrate states is refused by name (`seeding_pools_unavailable`).** Single
  round pores know one way of starting. A cylinder or sphere with a layer round it started all its water in the core whatever
  `seeding.pools` said, one with water outside it started it inside, and a sheathed cylinder (`MyelinatedCylinder`) started
  all three waters where one was asked, all without a word; the walk's compartment labels told the truth. `walk`, `walk_cost` and
  the idealised route now refuse such a substrate and name both waters. Packed cells start the water they are asked for,
  as before: state the object as instances in a periodic box to start its other water.
- A backend can declare that it walks a packed periodic cell with one side length per axis (`backends.RECTANGULAR_CELL`: a
  hexagonal lattice stated as a rectangle, a box of three unequal sides). Until now such a cell was refused for every
  backend but the JAX kernels, whatever the backend could do; one that does not declare it is refused as before.
- **Two waters of different diffusivity that exchange through a wall keep their equilibrium.** On myelinated cylinders
  (`MyelinatedCylinder`, `PackedMyelinatedCylinders`) with a permeable wall and unequal D, water piled up on one side:
  a crossing walker finished its step at the length of the water it had left, and the two directions used different
  finite-step denominators. At 4e-4 m/s, 0.7 and 2.5 um^2/ms, the share inside a plain wall drifted by 0.020 in 8 ms; now
  it stays within 0.002. In 3.0.2 a sheath gained 2.3 % of its water in 4 ms; signals of such cells from 2.1.0 to 3.0.2 are
  affected, those with equal D or sealed walls are not. A permeable wall beside water that does not move (D = 0, as
  myelin water is unless stated) now reflects, with a warning; it used to let walkers in and keep them. Recorded trials, the 64-bit coin, permeability factors and object nodes are refused across such a wall.
- **A file whose waters move at different diffusivities is refused where the walk has one.** On packed cylinders and spheres
  and on the slab every walker steps at one length; a spec with 2.5 um^2/ms outside and 0.7 inside was walked at 0.7 on both
  sides without a word, with closed walls too (3.0.0 to 3.0.2), and a spec seeded outside alone was walked at the inside's
  value. Two different values among the pools walkers can reach are now refused with both named; one is walked as stated.
  Walk each closed pool by itself (`seeding.pools`). Myelinated cylinders step each pool at its own D and are not affected.
- **Walks inside curved tubes that overlap: a walker keeps the tube it started in.** In a pack of separate axons whose data overlap slightly, an interior walker took for its tube the one it was deepest in at the start of each step, so water passed between fibres the substrate states closed. The walker now carries the index of its tube (set once at its start; one tube drawn with equal chance from the walker's own key where several hold the start, no random number where one does) through every step, bounce and the tie rule, in the fixed-step, adaptive and forward (`simulate`) walks. Walks of tubes that do not overlap are unchanged to the bit. The walk states `work["tube_exits"]`, the interior walkers that end outside their own tube. A native backend and the forward vector-Bloch engine refuse overlapping tubes by name.
- Merging shards: censuses of one (voxel, pool) that disagree by more than their counting error are refused by name (`merge_censuses_disagree`) instead of averaged; a shard that held only a part of a voxel's pool used to be merged with no word.
- A walk built from a spec that states a `limits` block takes that part of its envelope from them: the field limit as the one maximum field strength with the pools' largest susceptibility, the relaxivity limit as `rho2_max`. An envelope that says nothing of that part is completed from the spec; one that states something else is refused by name; and the pack built from the walk states an envelope that equals the limits. The limits are not part of the walk's identity — two specs that differ only in a limit give the same walkers at the same seeds (the field-raster, pool-checkpoint and pack-merge identities all exclude the block).
- Idealised position walks accept an explicit step above the step-law limit with `step_above_law: true` and record the limit, factor, and limiting rule in the pack.
- **Starting positions that contradict a geometry's declared pool are refused by name, before the walk.**
  `simulate(..., geometry=mesh, r0=...)` with `Mesh(pool="intra")` walked starts lying outside the closed mesh
  without a word -- the signal was that of free water. Every driver routes explicit starts through one check
  (`dmipy_sim.geometry.initial_positions`): a start whose pool, read by the geometry's own inside test,
  contradicts the pool the geometry declares is refused with how many of how many, the first one's index and
  position, and the frame `r0` is read in. That frame is the geometry's own, which the `r0` docstrings now
  say (they said "lab frame"; `orientation=`/`R=` rotate the acquisition into the geometry's frame, never the
  starts). `pool="extra"` with starts inside is refused the same way. A start on the wall within the
  tolerance the walk itself uses -- a mesh's tie band, a packed cell's or curved strand's nudge -- is not a
  contradiction, so a walk continued from its own end is not refused by rounding. A geometry whose wall lets water
  through declares nothing to contradict: its walkers end on both sides, and a mixed start is the ordinary exchange
  experiment. Geometries that declare no
  single pool check nothing: the analytic closed shapes, a packed cell at `pool=None`, and the myelinated
  families that seed every pool -- where a mixed start (the Kärger initial condition) lives. A mesh whose
  surface is open and no periodic axis closes it declares nothing either; its seeding already refuses, and
  explicit starts remain the documented escape.
- Idealised pulse walks store losslessly coded positions at declared instants and displacement integrals over declared stretches, with optional sine bands. Ordinary and idealised packs report the estimated long-time diffusivity loss for exterior water in the measured narrow-neck regime.
- **A finer coin at permeable walls, on request.** `walk(coin_bits=64)` decides each crossing in double precision with a
  64-bit cut-off: the realised chance is within 3.34e-16 of the exact one, against a grid of 2⁻³² before. The default
  stays 32, bit for bit; the record states the width. It needs JAX's 64-bit floats and is refused by name without them.
- **The time-segment writer refuses a sequence that carries a pathway's own gate**, by name. Its files state a partition
  by the RF schedule, so the gate was dropped without a word and the rows were read under the schedule's gate.
- **A bounce budget of 0 in `packed_wall_kernel` now means 0.** It used to mean "size it from the cell"; leave `budget` out for
  that. Nothing in the package passed 0.
- **The direct simulation stops at the echo.** `simulate` and the Bloch and exchange engines played one time step
  too many, so relaxation and wall loss acted over `TE + dt`: a still spin with T2 20 ms read at 40 ms lost 2.0 % at a
  step of 0.4 ms and 0.1 % at 0.025 ms; the difference is now below 1e-5. A waveform whose gradient is not zero on its
  last sample had its b-value counted one step too long (by 8 % at 80 steps). With `return_positions="full"`, point `i`
  is now the position at sample `i`; it was one step later. A hard pulse on the last sample of the grid is refused by
  name. Reading a pack was already exact and gives the same bytes.
- **The mesh grid keeps only the rows that hold a wall.** The grid table stores one row per cell that
  holds a triangle plus one empty row, with an int32 index from grid cell to row. Candidate order and
  walks are byte-identical to the dense layout.
  A round body with 20 long thin branches in a big box (r 4 µm, L 50 µm, 1 µm cells: 1.1 M cells of
  which 5.7 k hold a wall) drops from a 0.25 GB dense table to 0.006 GB of occupied rows plus index,
  and builds under the default `max_grid_bytes`. `Mesh.memory_estimate` and `quality_report` report
  the new sizes. The budget checks the occupied rows, the index and the workspace estimated from
  the triangle-cell pairs. Meshes, curved-cylinder packs and
  strand fields store occupied rows in `_OCCUPIED_ROWS`. A backend that still expects a dense
  `_CELL` on these objects gets an attribute error and needs to be updated.
- **The mesh grid budget counts what is stored.** `Mesh(max_grid_bytes=...)` defaults to 2 GiB and refuses a
  grid whose table and bucketing workspace exceed it, before the table is allocated. The estimate now
  enumerates the triangle-cell pairs and prices the fullest cell's true count and the true number of cells
  that hold a triangle; before, it bounded the row width by the most triangles whose coordinate intervals
  overlap one point of an axis, which priced a round body with long thin branches in a big box orders of
  magnitude above the table it stores and refused cells that fit under the default limit. The refusal
  states the exact cell, pair and occupied-cell counts and the bytes of each part, and comes before the
  pairs are enumerated when the workspace alone, or the int32 cell index, cannot fit.
- **Packed cells refuse overlapping objects.** `PackedCylinders`, `PackedSpheres` and `PackedMyelinatedCylinders`,
  and a stored spec of any of them (`geometry_from_spec`, `walk`, the drivers, `packed_request`), now raise on a cell
  whose objects overlap; before, two cylinders overlapping by 3 µm built and walked without a word. The error names
  the first ten overlapping pairs and the count, each overlap in metres (periodic images included, and an object
  against its own image), and says what to change: move the centres apart, or build the cell with `pack_cylinders`,
  `pack_spheres`, `pack_myelinated_cylinders` or `packed_request`. Myelinated and plain cylinders are checked together
  at their outer walls. Touching objects and gaps of any positive size are still accepted. A gap, or an overlap, below
  `L × 2⁻²⁴` metres (what float32 coordinates resolve; the rounding of a contact) is read as contact and gives a
  warning, and `gap_report` states how many pairs and the narrowest. A packed cell must be periodic. Sphere unions and curved tubes still allow overlap. If you hold a cell that overlaps, re-pack it; its signals were not those of the stated
  substrate. The walk of a cell without overlap is unchanged.
- **A dataset page keeps its notes and is not overwritten in silence.** The manifest takes `notes`, short texts the
  card shows under "Notes" right after its opening paragraph; `publish(..., notes=[...])` adds them, a publish that
  states none keeps those there, and `remove_note` removes one. The manifest states the sha256 of the page as
  last written (`card_sha256`); before a publish replaces the README it compares the live page with that, and a page
  edited by hand is refused (`card_edited_by_hand`) with the
  differing lines, and the two ways on: put the text into `notes`, or pass the live page's sha256 as `replace_card`. A
  manifest without notes renders the same bytes as before.
- **The forward engine plays a sequence with preparation time.** A sequence built with `SequenceTiming(t_prep=...)`
  begins `t_prep` before its excitation and states its echo time from the centre of the excitation. The signal is read
  at the stated sample, and T2 acts from the excitation on. A sequence without preparation gives the same bytes as
  before.
- **`ReferenceFamily` is removed; `SubstratePublication` replaces it.** The code no longer treats a "family" as a
  special kind of substrate group. A substrate is an environment defined through the API and a pack comes out of it;
  `dmipy_sim.replay.reference.SubstratePublication` is a plain publication of the substrates it names, run through the
  same nine stages, and every bound a stage states derives from each substrate's own input. There is no alias and no
  shim: change the import and the constructor name, the arguments are the same. The brief moved to
  `docs/substrate-publication.md`, the protocol's tests to `tests/replay/test_substrate_publication.py`, and the
  organisation page's section, table column and publish record key (`families`) now say "publications".
- **Source records are versioned.** A new `records/source.json` carries `record_version: 2` and the publication's
  `name`; the key it replaces, `family`, is never written again. A record written before it (no `record_version`) is
  read as history by `reference.publication_name`, routed on `record_version`, and is never rewritten. A `records/`
  directory that belongs to another publication is refused by name.
- **The re-walk driver takes each substrate's own envelope.** `tools/family_rewalk.py` is now `tools/rewalk.py`. The
  refocusing depth (`max_refocus_pulses`) was one number fixed per group of substrates; it is now a key of each
  substrate's row (`envelope`), read by `Recipe.envelope_of(name)`, so two substrates that need different values get
  them. `family_envelope` is now `substrate_envelope`; the `FAMILIES` table and the `Family` class are gone (the
  generators of substrates are `SOURCES` and `Recipe`), and a plan states an envelope per substrate (`envelopes`).
- **Removed names, and what to call instead.** `replay.container.read_pack(path, allow_uncertified=...)`: dmipy-replay's
  `read_rpk` with the same arguments. `merge_packs(..., allow_uncertified=True)`: read each shard that states no
  certificate with `read_rpk(path, allow_uncertified=True)` and pass the packs. `engine.physics.crossing_sub_steps` and
  `permeable_sub_steps`: `resolve_sub_steps`. `derive_container(..., weight=w)`: state the phase weight
  itself, `phase=w**2 * K`. `DerivedContainer` takes no `weight`: a pack's builder derives the contact channel's.
- **A radius law names itself with `law`.** `packed_request(..., radius_law={"family": "gamma", ...})` is refused; write
  `{"law": "gamma", ...}`. The other keys are the same.

## [Unreleased]

- **An echo inside a pulse with a carrier offset is now stated in the scanner's frame.** The Bloch engines, with and
  without binding, stated it in the turning frame of the pulse, in every release up to 3.0.2. Two 60° pulses at 500 and
  1,000 Hz with an echo inside the second gave 0.08 − 0.65i in 3.0.2 where −0.26 + 0.61i is right. Echoes after the
  pulses keep their values.
- **A finite pulse of an odd number of time steps starts on its own step.** Its centre lies on half a step, and the
  rounding could start it one step late, depending on how the centre was written (`47.5 * dt` or `start + length / 2`).
  With steps of 20 µs and an offset of 500 Hz this moved a signal by 0.006.
- **A sequence that ends inside a pulse plays only what fits.** The rest of the pulse was pressed into the last step.
  The state is now the one a longer sequence has at that step. A pulse that begins after the end is refused.
- Disk densification uses the requested gap and a float32 rounding allowance to set contact distances. The seeded
  compression path reports the last relaxed stop on failure. For large inputs, sampling the same radii can
  refuse requests far above the observed jamming points before starting the full path.
- Dense equal disks form hexagonally ordered patches from about fraction 0.80. In a seeded packing of 2,000 equal
  disks, 32.6% had local `|psi6| > 0.9` at 0.80 (mean 0.693) and 61.9% at 0.85 (mean 0.845). Densified equal-disk
  snapshots at 0.80 and above record the mean local bond order as `realisation.mean_abs_psi6`.
- `packed_request` records `radius_law["law"]`. The `gamma` law floors radii, and `gamma_quantile` samples a truncated law or gives equal radii when `cv = 0`.
- **The closed-form cylinder field read takes a walker's compartment from its carried source label.** Earlier versions
  classified it from the float32 radius, so a read could flicker between regions for walkers within rounding distance
  of a wall.
- **A light check on pull requests; the full matrix once, on the merge commit.** `tools/select_tests.py` reads a pull
  request's change and selects either the test files the import graph reaches (one Python, job `light`) or, for anything
  it cannot place (a `conftest.py`, data or a fixture, configuration, a workflow, a deleted module, an unresolvable
  import, a selector error, a selection past its budget), the full matrix. The 16-job matrix runs on a push to
  `gate/**` (the merge queue's push of the exact merge commit), on `workflow_dispatch` and nightly on `main`; a push to
  `main` no longer runs it again. `tests-passed` is the one job that states a pull request's tests passed in either mode.
- **Subtractive dither for the host positions and field, and linked field channels (opt-in).**
  `build_replay_pack(host_dither=True)` stores the position bands and the field modes with subtractive dither at
  the same containers and bits (`dmipy_sim.replay.host_dither`): a splitmix64 stream per value at
  `((walker * n_ch + channel) * K + mode)`, its seed derived from the walk's seed with the labels `host_field` and
  `host_pos`, the step `max|c| / (2^(bits-1) - 3/2)` so nothing clips; recorded in `compression.dither` and
  `compression.channels.susc_field_basis.dither`. `link_field=True` stores `iso_P_{xx,yy,xy}` alone and declares
  `aniso_G_{xx,yy,xy} = -1/6` of them (`susc_field_basis.linked`) where a float check on the walk's coefficients holds
  to 0.05 of a step; a pair that does not hold is stored and recorded in `linked_refused`, and shards that differ
  are refused at merge. Both are off by default, and a pack is then the bytes the builder wrote before.
  A dithered or linked pack lists the features a reader must implement in its header's `requires`
  (`host_dither/1`, `linked_channels/1`: `host_dither.FEATURE_HOST_DITHER`, `FEATURE_LINKED_CHANNELS`), so a reader
  without them refuses it by name instead of reading it wrong; one window, the windows joined and the shards merged
  all carry the list, and a pack with neither adds no `requires`. `consolidate_shard_set` refuses a dithered or linked
  shard by name (it reorders rows, and the dither's runs are by walker).
- **A pool confined to a wall's surface: the CPU reference walk.** A pool may declare `"on_surface": {"wall": <name>,
  "instance": i}` and be seeded `uniform_by_area` (`dmipy_sim.spec.surface_pool.surface_pool_of`, reading a spec DICT:
  the substrate spec's dataclasses do not carry either key yet, and a `SubstrateSpec` is refused by name). Only a
  straight `cylinder` is accepted; any other kind is refused by name (`surface_pool_kind`), as are a missing wall or
  instance, a `water_fraction` (the pool holds no volume), a wall bounding the pool, a pool seeded with others or by
  another rule, an axis off the box axes and a reflecting axial boundary. `dmipy_sim.engine.surface_pool.walk_surface_pool`
  walks it through the engine's own accumulation chain (`moment_scan` / `ring_scan`): exact Gaussian steps in the arc
  length (unwrapped, periodic on `2 pi r`) and the axial coordinate, no wall and no step bias, the lab position's bridge
  bands, and the pool's own path basis `{1, cos 2 phi, sin 2 phi}` about the instance's centre read in the walk and
  accumulated onto cosine modes in the field channel's layout; a counter-based random stream per walker and step.
  `bank.quantise_surface_path` stores the basis with SUBTRACTIVE dither (a splitmix64 stream of the recorded seed and
  each value's walker / channel / mode index; error uniform on half a step either side, mean 0, variance `step^2 /
  12`), not round to nearest; `replay.surface_pack` builds the pack in memory with the walk-free certificate computed
  on the surface walk itself and reads it (`surface_signal`). Validated against the Bloch-Torrey equation on the circle
  with the field `A + B cos 2 (phi - phi_H)` and against the closed forms of the motion (`tests/test_surface_pool.py`).
  No `.rpk` is written and no GPU kernel exists for it yet.
- **The surface pool's path basis is `{cos n phi, sin n phi, n = 1 .. N_b}`, `N_b` declared by the pool.** A surface
  pool states `"path_basis": {"order": N_b}` (16 when it states none; anything but a positive integer refused by name,
  `surface_pool_basis`); its walk reads `2 N_b` channels named `cos{n}phi`, `sin{n}phi` in that order
  (`spec.surface_pool.basis_channels`) into the same `susc_path_dct` layout, dithered as before. The constant channel
  `1` of the previous basis is gone: `int gate A dt` is the same for every walker and the reader forms it exactly.
  `surface_signal` takes the field's Fourier coefficients on the circle (`A`, `a`, `b`, one set or one per instance;
  `field_coefficients` builds them from `(n, B_n, phi_n)` terms, several terms of one order adding) and refuses an
  order beyond `N_b` (`surface_basis_order`) or above the certified amplitude (`surface_basis_rate`); the certificate
  states `rate_max` per order and folds the orders' quadratic variation as the square of their summed roots.
- **A surface pool on every instance of its wall.** `"on_surface": {"wall": <name>, "instance": "all"}`
  (`spec.surface_pool.surface_instances_of`) puts one pool on every instance (one walk of many lamellae), seeded
  uniformly by area over their union (an instance in proportion to its radius). Each walker gathers its instance's
  radius and centre once at its start; `walk.stepping["instance"]` and the pack's `surface_instance` tensor say which.
  Along a periodic in-plane axis an instance may wrap (its centre must lie in the box). `tools/surface_pool_scale.py`
  is the CPU scale test (41,609 lamellae at 7.5 nm in a 3,146-fibre packed cell).
- **A walk draws a permeability node per (walker, object).** `_walk_geometry(object_nodes=ObjectNodes(factors,
  fractions, seed, walkers))` (and `walk(object_nodes=)` on a spec of one geometry; `dmipy_sim.engine.physics.ObjectNodes`)
  gives each walker under the mask `walkers` a node at every object, drawn near the probabilities `fractions` by a
  keyed hash of the seed, the walker's stable index `first_walker + w` and the object's index (splitmix64's finaliser,
  computed on uint32 pairs, exact with JAX's 64-bit mode off or on; the node an integer comparison against
  thresholds formed on the host). The walker meets that object's permeable wall at `factors[node]`, by the cell's
  factor rule: the walls of a `PackedCylinders` cell, the plain cylinders of a `PackedMyelinatedCylinders` cell (the
  sheathed walls as stated). The node never depends on a position, a step, the walk's keys or the batch or piece a
  walker is in; no draw is added and the trial record is unchanged; a walker outside the mask walks as without the
  keyword. The walk returns `CoefficientWalk.object_nodes` and states `work["object_nodes"]`; backends declare
  `backends.OBJECT_NODES`. Refused by name (`object_nodes_*`): a geometry that takes no permeability per walker, MT
  binding, a backend without the capability, malformed arrays or seed, and a walker under the mask whose
  `permeability_factor`, as given, is not exactly 1.0. The nodes are drawn with the realised masses (the thresholds'
  differences times `2^-53`, `ObjectNodes.realised_fractions`, stated in the record), not the float64 fractions; each
  walker's stable index is kept as `CoefficientWalk.object_node_index`, so the record recomputes every node after a
  `take` or a join.
- **A packed myelinated cell seeds its pools by area for any number of cylinders.** `PackedMyelinatedCylinders` rounded each pool's expected count to a whole number per placement block of 4,096 walkers and gave the remainder to the outside, so a pool below half a walker a block (every lumen of a cell of about 10^4 cylinders) held none and the outside took almost every start. The pool counts of a block are now one multinomial draw from the block's key and each start is uniform in its pool, so every walker's start is an independent draw of the area law over the seeded pools and each pool's expected count is its area share exactly; walker `i`'s start is still a function of the seed, `i` and the geometry alone. For a caller: the starts of every packed myelinated walk change, and so do the bits of its walks (the recorded-bits families are replaced by ones recorded with the new starts). No other geometry's seeding changes.
- **`walk` reads the field of a myelinated cylinder and of a packed myelinated cell in closed form** (behaviour
  change: a field-on `walk` of a `MyelinatedCylinder` or `PackedMyelinatedCylinders` spec gives different field
  modes). The spec route hands the walk `HollowCylinderField.of(geometry)`, read at the walker's position and, in a
  cell, over its lattice, where it handed a raster of the sheaths (`field_grid_of`) that smears each
  wall over a voxel and whose cell mean is zero. The walk equals `_walk_geometry(field_basis=HollowCylinderField.of(g))`
  to the bit; its pack's `susceptibility_grid` states the closed form (`source`) in place of a grid shape, and a
  backend that declares `FIELD_IN_WALK` and `PACKED_MYELINATED` walks a cell's closed form; an isolated myelinated
  cylinder is walked by the JAX kernels only. `continue_walk` reads the field pilot of a closed-form (or raster) pack at the
  pack's stated maximum field strength. `field_res=` is refused for these geometries (the closed form has
  no nodes), and `continue_walk` refuses a pack whose recorded field is a raster or another closed form; every other
  gridded source keeps its raster.
- **`pack_plan` takes a banded tier's ratio from the record's packs that have the planned pack's own chunk fill.** The
  packaged `codec_ratios.json` holds nine public packs, three of them with full chunks and six with less than one. A
  plan of at least one chunk reads the record's `full_chunks` packs, a plan of less than one chunk its
  `sub_chunk_packs`; a record with no pack of that basis gives the lane bound alone (provenance `proxy`), and the other
  basis is never read in its place. The ratio range is a spread measured on those packs (the field of three
  full-chunk packs spans 0.27 to 0.74) and no bound for another pack; the lane bound is the only bound, the range's
  upper end below one chunk. For a caller: a plan below one chunk against a record that has full-chunk packs reads
  `sub_chunk_packs`, and a plan of at least one chunk against a record of sub-chunk packs only becomes a proxy.
- **The `walk_cost` pilot times each shape as the minimum of three calls with the garbage collector held off.** A pilot
  shape's seconds were one timed call, so one stall (a full garbage collection, a scheduler pause) of 0.2 s in a timed
  2-block call turned a 1.18 s projection into 4.32 s. A shape is now one untimed call (it holds the compile), then
  `PILOT_TIMED_CALLS = 3` timed calls with the collector disabled and restored to the state it was found in; its seconds
  are their minimum, and the fit and the projection do not move under one stalled call. The collector is collected once
  before a pilot. Cost: a pilot shape makes 4 calls of the walk against 2 (the number of shapes is unchanged), the timed
  part triples (0.57 s to 1.71 s for a sphere of 1000 walkers and 8 blocks), the compile is unchanged, and one
  collection per pilot adds 0.1 to 0.2 s on a large heap.
- **A walk that records its membrane trials compiles in seconds on JAX 0.12 as on 0.10.** The record adds a step's log entries in a loop (`lax.scan`) where it unrolled one copy per entry of the bounce budget; on JAX 0.12 the CPU compiler took minutes on that unrolled program (about 150 s per walk program at a budget of 32, against about 2 s now). The record's values are unchanged to the bit.
- **`walk_cost` counts the membrane-trial record and costs it in the dtype the walk holds it in.** With
  `record_trials=` a stated capacity adds `trial_record.bytes_per_walker(slots, modes, itemsize)` to
  `WalkCost.bytes_per_walker` (and to the memory-limited batch and the profile), reported in the new field
  `trial_record_bytes_per_walker` (0 without a record, None where `slots=None` and a pilot sizes it). The item size is
  the accumulation dtype on the JAX kernels and the dtype a backend states, decided by one function that the walk and
  its cost both call; `walk_cost` now refuses a record the walk refuses (a non-spec `record_trials`, a backend without
  the capability, one that states no sum dtype), with the walk's messages.
- **Two tests no longer fail on a slowed or different hosted runner, and still fail on a wrong result.**
  `test_measure_projects_the_walk` compares the cost projection with a timed walk over up to three attempts (each its own
  pilot and its own two timed walks) and passes on the first ratio strictly within a factor 2; a projection wrong by its
  formula is wrong on every attempt and fails. `test_a_windows_record_is_its_own_bands` keeps the record, the start and
  the displacement bit-exact and holds the bands to `N eps32 scale_k sqrt(2 D T_window)`, derived from the walk, since
  two separately compiled programs may round their float32 sums differently; a step in the wrong window is 126
  times outside it for the walk tested (the test requires more than 50). Tests only.
- **A pack states ONE maximum field strength, and the field tier is certified at it.** `compression.certificate_settings`
  refuses an envelope whose `B0_list` holds more than one entry, naming the largest as the one to pass, and emits `B0_max`
  (a float, None when the envelope states none) instead of `B0_list`; `certified_envelope` refuses settings that carry the
  key `B0_list` and defaults `B0_max` to `FIELD_RULE_B0` only when the key is absent. `envelope_B0_list` is deleted,
  `envelope_B0_max` refuses a None by name, `acquisition_envelope` takes `B0_max=` in place of `B0_list=`, and the field
  band, the susceptibility-path fidelity and a prefix's re-projection error read the maximum alone. The header keeps its key
  `replay_envelope.acquisition.B0_list`, now one entry; a published header with several entries is read at its largest, and
  a re-encoding of it writes that one entry. A pack read from such a header is continued, appended to and re-certified at its largest entry (`compression.read_envelope`), and every pack derived from a parent's header (`compression.restate_one_maximum`: window, prefix, truncation, merge, append) states the one entry.
- **`pack_plan` returns the pre-walk plan of a pack per tier, and `compare_plans` compares it with a built pack's
  `plan_of_pack`.** `dmipy_sim/replay/plan.py` plans, before any walk, per tier that the stated rules switch on (positions,
  contact, field, occupancy, mt, weights, voxel, then a caller's providers) the band count and the bytes at the raw,
  bit-packed, coded and stored stages, schema `pack_plan/1`. Every figure is built by one function and carries one of
  three labels with its source: `derived` (value == lo == hi), `measured`, or `proxy` (value None with a range), so a
  later change replaces a proxy by changing the figure's constructor call and nothing else. The rules that exist are
  called, not re-typed: the band count is `dmipy_replay.replay.storage.mode_count`, a bit-packed row is
  `compression.packed_row_bytes`, and shared tensors are asked of `bank._is_shared_key`. Only a missing input is
  refused, by name. `pack_plan_problems` lists the faults of a plan itself; `tests/test_pack_plan.py` checks the plan of
  the two committed fixtures and of a built pack against their `plan_of_pack`, the refusals, the JSON round trip and
  planted faults. With a codec, a banded tier's `coded` and `stored` stages are the range from the measured ratio
  record `dmipy_sim/replay/codec_ratios.json` (the basis `full_chunks` or `sub_chunk_packs` of the requested
  `chunk_walkers`, named in the figure's source) widened at its upper end by the lane bound derived from the codec's
  own constants, or that bound alone as a proxy where the record holds no pack at that chunk size; `pack_plan` takes
  the record through the new `ratios` keyword and `tests/test_pack_plan_codec.py` holds the range to the stored bytes
  of every pack of the record.
- **A walk backend that records the membrane trials states the dtype of the record's sums, and the walk sizes, caps,
  states and checks the record with it.** A backend that declares `backends.TRIAL_RECORD` now also declares
  `Backend.trial_sum_dtype` (`"float32"` or `"float64"`, None for one that returns no record), read through
  `backends.trial_sum_dtype(backend, name)` before the walk starts: a declaring backend that states none, or another
  value, is refused by name before the run starts and receives no request. The record's stated
  `work["trial_slots"]["bytes_per_walker"]` and its cap (`trial_record.MAX_BYTES_PER_WALKER`, checked before any batch
  is walked, and, for a capacity grown by the pilot, before any batch at the grown capacity) are now those of the record the backend returns -- its declared item size,
  where before every backend was sized at the JAX accumulation's 4 bytes — and every batch's `S` is refused by name
  when it is of another dtype than declared. The JAX path is unchanged: its record stays in the walk's accumulation
  dtype in either mode.
- **A placement's seed is a typed `int32` draw, so a walker's start does not depend on JAX's 64-bit mode.** `dmipy_sim.geometry.base.placement_seed(key)` returns `int(jax.random.randint(key, (), 0, 2**30, dtype=jnp.int32))`, and the ten placement seed lines draw their NumPy generator with it instead of an untyped `randint`. With the 64-bit mode off the typed draw is the value the untyped draw has always given, so every walk made in that mode keeps its starts; with the mode on the starts change, which is the point of the change.
- **A backend's refusal check receives the slots of a recorded walk, and the field pilot on a backend asks to drop pool changes only of a walk no walker of which changes pool.** The request `_backend_refusal` hands `Backend.refuses` for a walk with `record_trials=` now carries `trial_slots` (the spec's slots, or the pilot's starting `min(PILOT_SLOTS, pairs)`) beside the spec, the edge steps, the radii and the overshoot bounds it carried; before, it carried none, so a backend that sizes its record by the request refused every recorded walk through `_walk_geometry`, with slots given or not. `field_pilot_on_backend` takes the required keyword `impermeable`, which the producer sets to `not res.crossing`: the resolution's statement that no walker changes pool. Before, the pilot read `kappa_over_D`, which is 0 for a packed myelinated cell whose plain walls are permeable, and asked a backend to drop the pool changes of a walk whose walkers cross. The pilot's request changes for that family only; every other walk's requests are unchanged.
- **`plan_of_pack` reads the exact bytes of a built pack per tier, and `packed_row_bytes` is the one definition of a
  bit-packed row's byte count.** `dmipy_sim/replay/plan.py` returns, from a pack file's header only, per tier of the
  writer's tier table its tensors and the raw, bit-packed and stored byte counts, each with its source: the stored
  count is the sum of the file's tensor byte ranges, the bit-packed count the closed form of the header's containers
  through `packed_row_bytes` (the function `pack_bits` itself writes with), the raw count the float container's
  coefficient bytes; `plan_problems` reports what a plan cannot account for. `dmipy_sim/replay/codec_ratios.json`
  records the measured stored-over-bit-packed ratio of the lossless codec per tier per pack; the record is written
  and checked by `tools/codec_ratio_record.py`.
- **The backend parity report pools only independent walks; parity reports are not comparable across this change
  (every rate case's seeds change).** Every rate case of `parity_report` now walks at seeds of its own,
  `case_seeds(seed, name, sweep + 1)` (the first four bytes of `sha256(f"{seed}/{name}/{i}")`, sign bit cleared):
  stream 0 draws the starts and is walked by the reference and the backend, streams `1 .. sweep` are the sweep.
  Before, every case walked `seed` and swept `seed + 1 ..`, so cases of one geometry family (the three `label_slab*`
  cases, which share sub-steps and starts) were one walk until a first crossing, and their hit-count `t` values entered
  the pooled Stouffer `Z` as if independent. A seed two `(case, stream)` pairs share is refused by name before any walk,
  and `sweep < 2` is refused. The spread a backend's hit and crossing counts are judged against, and the rate its rare
  counts are judged against, now read the sweep streams alone (`dof = sweep - 1`, `streams == sweep`), never the stream
  the backend walks; the record's `jax` still reports stream 0's count. Each rate record carries `seeds = {"walk",
  "sweep"}` and `starts_sha256`. `pooled_bias` takes `(case, t, dof, relative, walk_seed, engine_class)` entries,
  refuses two entries of one walk seed naming both cases, and adds `per_class` (`Z` and the case count per engine
  class, reported with no `ok`); the overall `Z` alone decides `ok`, so the false-failure rate is unchanged.
  `tools/parity_calibration.py` measures the pooled `Z` over report seeds on the CPU, under this rule or the old one.
  `parity_report(backend, cases={})` now returns an empty report: an empty mapping is a selection of no cases,
  where it ran the default cases before; `cases=None` (the default) still runs `parity_cases()`.
- **The default-permeability test requires each of its exemptions to remove a flag, and `kappa_membrane`'s `location` and `method` name Nedjati-Gilani et al. 2017.** `test_every_allowance_is_still_needed` now fails for an allowance whose removal adds no hit to the literal-number scan; the unused `biophysical_constants.py` allowance is deleted. The row's value, `value_from`, DOI and citation are unchanged.
- **A walk backend declares that it walks a permeability per walker, and each of its batches is handed its own
  rows.** `backends.PERMEABILITY_FACTOR` (`"permeability_factor"`, among `JAX_CAPABILITIES`) is the capability;
  `WalkRequest.permeability_factor` is the batch's `(n,)` float32 factors in `r0`'s row order (None: the stated
  permeability), and a declaring backend forms each trial's threshold by `Geometry.permeability_factor_rule()`. The
  producer hands every backend call its walkers' rows: the walk's batches, the events and trial-record pilots, and the
  field pilot's batches. `_walk_geometry(permeability_factor=)` refuses a backend that does not declare the capability by
  its name, and so does `capability_refusal` for a request carrying factors. The returned
  `CoefficientWalk.permeability_factor` and `work["permeability_factor"]` are those of the JAX walk.
- **`Substrate()` and `Substrate.canonical()` default to a membrane permeability of 1.447e-6 m/s, Nedjati-Gilani et
  al. 2017's in-vivo human white matter, instead of 1e-5 m/s, which no cited paper gave.** The value is the paper's own
  cylinder relation `kappa = R / (2 tau_i)` (Section 2.2) at the splenium's `alpha` = 1.65 um, a volume-weighted radius
  index, and `tau_i` = 0.57 s (Table 3, row CC-S, 3 T): the paper does not print the permeability, the constants table
  derives it under `intracellular_residence_time` and stores it there once. `kappa_membrane` now holds no number of its
  own but a `value_from` reference to that entry, which `get_constant` resolves into a copy when it is called (a
  source holding both a `value` and a `value_from` is refused), and the `Substrate` dataclass reads it through a
  `default_factory`, so `get_value('kappa_membrane')`, `canonical_white_matter()['kappa']`, `Substrate.canonical()` and
  `Substrate()` all read that one entry at call time. The row's credit to Nilsson et al. 2013 is gone; its citation is
  Nedjati-Gilani 2017. The default substrate therefore exchanges water about seven times more slowly (1e-5 / 1.447e-6
  = 6.9; the intra-axonal residence time `R / (2 kappa)` grows by the same factor). Code that wants the old behaviour
  passes `kappa=1e-5`.
- **A walk records its membrane trials in a bounded number of slots per walker, one per (object, band) pair met.** The
  record of `record_trials=` holds, per walker, one row per (object, time band) pair the walker met, in the order it
  first met them (`TrialRecord.obj`, `band`, `n`, `N`, `S` of shape `(n_walkers, width)`, and `rows`, the pairs each
  walker met), instead of one cell per pair of the cell: its memory is `bytes_per_walker(slots, modes, itemsize)`,
  independent of the cell's object count, and a cell of thousands of objects is recorded. The numbers are those of
  one cell per pair, exactly: `TrialRecord.to_dense()` gives that form for a small cell (refused by name above
  `MAX_DENSE_BYTES_PER_WALKER` bytes per walker), its `n` and `N` equal and its `S` the same bits. The slots are
  `TrialRecordSpec(slots=)`, or, when None, the largest count of a pilot of the walk's own walkers with the events
  buffer's margin (`SLOTS_MARGIN`, `pilot_capacity`), stated in `work["trial_slots"]`; a walker that meets more pairs
  than the slots refuses the walk by name with the count it reached and a suggested capacity, no trial dropped.
  `MAX_BYTES_PER_WALKER` caps the slots' bytes. `take`, `bands`, `same_layout`, `concatenate`, `to_arrays` and
  `from_arrays` work on the rows; `totals()` and `walker(w)` read them. A walk file holds the rows as `trial_row_*`
  and `trial_rows`; a file holding the cells (`trial_n`, `trial_N`, `trial_S`) is refused by name. A backend that
  declares `TRIAL_RECORD` is handed `WalkRequest.trial_slots` and returns `(key, n, N, S, count, exceed)` per slot.
- **The field of a periodic cell of many parallel hollow cylinders is read from the near cylinders exactly and from a
  per-cell series for all the others, with a derived remainder bound.** `HollowCylinderField(read="near_far")` lays a
  grid of cells about the mean outer diameter over the cell (the shared periodic planar bucketing,
  `geometry._grid.bucket_periodic_plane`, which the concentric wall search now also uses); per cell the near list is
  every cylinder whose outer wall is within `near_cells` cell sides of the cell, summed in closed form at its nearest
  image exactly as the exact read sums it (lumen and sheath included), and the rest is the Taylor series of one
  analytic function of `z = x + i y` about the cell's centre -- every far cylinder's periodic field (all images) plus
  every cylinder's lattice regular part -- with coefficients summed on the host in float64, read by Horner's rule.
  Outside its outer wall a cylinder's six non-local channels are `-(b^2 - a^2)/2` or `(b^2 - a^2)/12` times the real or
  imaginary part of `1/z^2` and its other six are zero (tested against the closed form). The remainder bound,
  computed per cell, is the geometric tail `sum_j |b_j^2 - a_j^2| tail(rho / d_j, order) / d_j^2` over every far
  singularity (the nearest image of every far cylinder, a closed-form bound for every other image), `rho` the cell's
  half-diagonal. The order is the smallest whose largest bound is at most `tolerance` (1e-6) of the exact field's rms
  in its largest channel, the near set widened by a cell when no order up to 24 meets it, refused by name beyond four
  cells. `read=None` reads near / far in a periodic cell of at least 512 cylinders and exactly otherwise; the record's
  `summation` is `"lattice_near_far"` with `series_order`, `near_cells`, `series_cells_per_side`, `series_list_length`,
  `series_tolerance`, `series_tolerance_abs`, `series_bound_max` and `series_table_bytes`, a record is rebuilt as it
  was read and `from_meta(read=)` refuses the other read by name; `remainder_bound(points)` states the bound per point
  and channel. `device_arrays` (the exact read's six arrays) is refused for a near / far field.
- **The wall search of a packed cell of myelinated and plain cylinders reads a grid.** In a periodic cell,
  `concentric_wall_kernel` finds the nearest cylinder, the `n_cand` candidates and the end-of-step owner from the list
  of the grid cell holding the walker (a table built once on the host through the shared cell grid, `geometry._grid`),
  so neither of a step's two wall searches reads every cylinder. Each list holds every cylinder whose wall distance at
  the cell's centre is at most `D + 2 (h + pad)` -- `D` the `n_cand`-th smallest there, `h` the cell's half-diagonal,
  `pad` a float32 pad of 16 eps32 L, so twice the half-diagonal plus twice the pad -- which by the argument in the
  kernel's docstring contains the `n_cand` nearest at any point of the cell; the grid's integers are the dense search's at every position, and a walk is the same bits under either. The kernel
  states which search ran (`wall.search`, `"grid"` or `"dense"`) and the grid's layout (`wall.grid_report`: cells per
  side, list length, bytes, the priced options); the grid runs when the cell is periodic, at least `n_cand` cylinders
  are real and the priced list length is below the number of real cylinders within 64 MB, the dense search otherwise.
  `concentric_wall_kernel(search=)` and `PackedMyelinatedCylinders.wall_search` force either; a grid that cannot be
  built is refused by name.
- **Each walker of a walk carries its own membrane permeability, stated by the caller.**
  `_walk_geometry(permeability_factor=)` (and `walk(permeability_factor=)` on a spec of one geometry) takes one float32
  factor `f_w` in `[0, 1]` per walker, in walker order, formed into the walker's permeability in float32 by its cell's
  rule: a `PackedMyelinatedCylinders` walker meets plain cylinder `k` at `float32(kappa_outer_k * f_w)` (m/s), divided
  by the diffusivity of the pool it leaves, and the sheathed walls at their stated values; a `PackedCylinders` walker
  reads `float32(float32(kappa / D) * f_w)` (1/m). Its trials are decided by the walk's own words and uniforms. `None`
  and an array of ones are the walk at the stated permeability, bit for bit. The walk returns the array as
  `CoefficientWalk.permeability_factor` and states the cell's rule, the array's length and dtype in
  `work["permeability_factor"]`; a walk file whose array disagrees with that record is refused on load. Every other
  geometry, a cell with nothing to scale, a schedule in time, MT binding, any backend that does not declare
  `PERMEABILITY_FACTOR` and a factor outside `[0, 1]` refuse it by name.
- **A walk accumulates the time integral of its displacement over declared time segments.** `_walk_geometry(segments=[(a, b), ...])`
  adds per walker and segment `int_a^b (x(t) - x(0)) dt`, the trapezoid of its positions at the walk's own step, as
  `CoefficientWalk.segment_rows` beside the unchanged bands, and `segment_rows` of the time-segment layout reads it as
  a source whose certificate carries no band truncation; off by default, refused by name off the block grid, across a
  storage window, empty, reversed or not increasing, and on any backend but the JAX kernels.
- **A backend may declare the packed myelinated class, a closed-form field read in the walk and the record of the
  membrane trials.** Three capability names beside `PERMEABILITY_TABLE`, `STORAGE_WINDOWS` and `MT_BINDING` in
  `engine.backends`, each in `JAX_CAPABILITIES`: `PACKED_MYELINATED` (a `PackedMyelinatedCylinders` walk is handed to the
  backend, which reads the cell through `PackedMyelinatedCylinders.cell_arrays()`, a read-only `MyelinatedCell` of the
  arrays and constants its wall kernel is built from), `FIELD_IN_WALK` (a closed-form basis such as a
  `HollowCylinderField` is handed as `WalkRequest.field`, its data public through `HollowCylinderField.device_arrays()`,
  and its modes come back as a raster's do) and `TRIAL_RECORD` (`record_trials=` hands the backend the spec and its
  resolution, `WalkRequest.trial_record`, `trial_steps`, `trial_radii`, `trial_u_max`, and takes back
  `CoefficientBatch.trial_record` per batch, joined into `CoefficientWalk.trial_record`). A capability decides only
  whether the existing refusal fires: a backend that does not declare it is refused by the same string as before, and
  the isolated `MyelinatedCylinder` stays a path of the JAX kernels alone. A declaring backend's missing or mis-shaped
  field modes or trial record are refused by name.
- **The realised acceptance of a membrane trial, exactly** (no change to any walk).
  `geometry._boundary.realised_acceptance(kappa_over_D, d_perp, dtype=numpy.float32)` returns the integer threshold
  `t` in `[0, 2^32]` of the plain walls' transmission trial: a 32-bit word `w` is granted if and only if `w < t`, so the
  trial's realised probability is exactly `t / 2^32`. It runs the kernel's own `transmit_probability` and the threshold
  `trial_granted` decides with (one definition, `_trial_threshold`), on float32 arguments or, under JAX's x64 mode, on
  float64 ones (refused by name without it). The `trial_granted` docstring states the derived distance from
  `x / (1 + x)`: `|r - p| < 2^-32 + eps p`, `eps = (3 u + u^2) / (1 - u)`, `u = 2^-24`, for float32 inputs each non-negative, zero
  or normal, and `kappa_over_D < 2^127`, and the behaviour outside that domain; it replaces the relative
  `2^-23`, which an input with a float32 `p` `1.46 x 2^-23` off the formula violates. `tools/realised_acceptance_bound.py`
  checks the bound over every float32 `x` of `[2^-34, 0.1124]` and `[2^-34, 2^26]` (records
  `docs/realised-acceptance-bound-{small,full}.json`); `tests/geometry/test_realised_acceptance.py` holds the
  function to the kernel's decisions on the edge table in both dtypes and on 100 000 random inputs.
- **Recorded bits per CPU family** (tests, CI). The recorded hashes of the all-myelinated reference walks are kept per
  family of compiled CPU arithmetic in `tests/recorded_bits.py` `FAMILIES`, keyed by the family's canary (the hash of a
  small fixed walk), and the `recorded_bits` fixture returns this host's family's values. The canary selects the family
  only; the recorded tests are the evidence. In the `recorded-bits` job (`DMIPY_SIM_RECORDED_BITS=1`) a canary of no
  recorded family fails naming it and another JAX build is an error; elsewhere both skip with that reason, and a host
  of a recorded family on the recorded build runs the tests. The job prints the runner's CPU model, flags, numpy's SIMD
  dispatch and canary on every run, and on a failure the runner's entry (`tools/record_recorded_bits.py`).
  `tools/recorded_bits_canary.py` is removed: `tests/recorded_bits.py` `canary` is the canary.
- **The field of a periodic cell of hollow cylinders is exactly periodic** (behaviour change: a walk of a
  `PackedMyelinatedCylinders` cell with `HollowCylinderField.of(cell)` reads a different field). Per sheath the field is
  the closed form at its nearest image plus every other image's tail through the regular part of the square lattice's
  Weierstrass function, `fields.hollow_cylinder.lattice_regular_part` (row-summed, DLMF 23.8.3): periodic exactly,
  harmonic outside the sources, the walls the closed form's. It replaces the closed form summed over six images per
  side, which jumped by up to 9e-4 of the field at the cell's faces and differed from its limit by up to 4.4e-4. The
  cell mean is not subtracted (as before) and is stated in closed form in the class docstring. `n_images` and
  `CELL_IMAGES` are removed; `device_read(dtype)` and `channels(points, dtype)` read in float32 (the walk's) or float64
  (the reference, under `jax_enable_x64`). The record states `summation` (`"lattice"` or `"none"`) and `lattice_rows`;
  a walk file whose field record names `n_images` for a cell is refused by name on load (re-walk it); an isolated
  cylinder's record reads as before. The constructor refuses non-finite input and a sheath whose outer radius reaches
  half the cell's side. The forward vector-Bloch provider `MyelinSusceptibility` keeps its own image sum.
- **A cell of myelinated and plain cylinders has an equilibrium bound fraction, per water domain** (behaviour
  change: the MT burn-in of such a cell stops by its equilibrium, and `equilibrate_binding='fast'` is accepted there).
  `engine.mt.equilibrium_domains(geometry, kappa_MT, dwell_time)` states, for a `PackedMyelinatedCylinders` cell whose
  sheaths are unseeded and sealed from every seeded pool, one record per water domain that holds seeded water
  (`pools`, `cylinders`, `volume`, `surface`, `surface_to_volume`, `weight`, `p_eq`; per unit length): the lumen of
  each myelinated cylinder (`S / V = 2 / a`), the lumen of each sealed plain cylinder (`2 / b`), and the exterior, the
  extra pool with the lumina of the open plain cylinders, whose surface holds the outer face of every sheath and
  sealed plain wall once and both faces of every open plain wall. Each domain is at `P = x / (1 + x)`,
  `x = kappa_MT dwell_time S / V`; its weight is its seeded area over the cell's. `equilibrium_bound_fraction` of the
  cell is the seeded-weight sum of the domains; a sheath that is seeded or reachable from a seeded pool through an
  open face has none (`EquilibriumDomains.reason`). The walk's `work["mt_equilibration"]` of such a cell carries
  `equilibrium_domains`, or `p_eq_reason` beside `p_eq: None`; every other geometry's record is unchanged.
  `'fast'` seeds each walker bound with its own start domain's `P` (by `classify_position` of its start) and refuses a
  cell without domains with the reason, and a walker that starts in a sheath. The cell's reach is one property,
  `PackedMyelinatedCylinders.reachable_pools`, which `placement_is_stationary` reads; its domains are
  `PackedMyelinatedCylinders.water_domains()`. `surface_to_volume` stays `None` for the cell.
- **A walk records its membrane trials at its plain walls** (`record_trials=`, off by default). `_walk_geometry` and
  `walk` take a `dmipy_sim.trial_record.TrialRecordSpec(modes=M, band_edges=...)` (seconds from 0 to `T_max`, at most
  64 bands, containing every storage-window boundary) and return `CoefficientWalk.trial_record`, a `TrialRecord`: per
  walker and per (object, time band) cell the trials `n` and the granted trials `N` (int32) and the sums `S_j = sum u
  T_j(2 u / u_max - 1)`, `j = 0 .. M - 1`, in the walk's accumulation dtype, `u = 2 d_perp / R` the trial's overshoot
  and `u_max = 2 LONGEST_STEP h / R` each object's bound (`h = sqrt(6 D dt)` at the larger diffusivity of the wall's
  two pools). Every encounter of a plain wall (`PackedCylinders`, `PackedSpheres`, the plain cylinders of
  `PackedMyelinatedCylinders`) is a trial, a sealed object's included; a trial belongs to its step and a step to the band
  whose left-open, right-closed interval `(edge_k, edge_k+1]` contains its end time (an end on an edge in the earlier
  band, so `window(i)` holds exactly its own steps); a step a bound walker discards
  records none. The record turns `count_walls` on (`sum n` over an all-plain cell is `work["n_hits"]`, `sum N` is
  `work["n_crossings"]`), draws nothing and rounds nothing, and enters none of the walk's arithmetic: one step of a wall kernel is the same
  bits with and without it, and the whole walk with and without it is the same bits on the recording build (another
  JAX build may compile the two programs to positions that differ in the last bits, which reflections can grow into
  another encounter: two valid walks of one law); a walk without it is the same program as before (the same optimised
  HLO, instruction for instruction). It is carried by `window`, `take`, `join_walks`, `save` / `load` and
  `nbytes`, and holds `n_objects * n_bands * (8 + M * itemsize)` bytes per walker. Refused by name: a geometry with no
  plain wall, a backend other than the JAX kernels, `equilibrate_binding='burnin'`, a field channel without a stated
  `K_c3` and `field_read_interval`, malformed edges, more than 65536 bytes per walker, and a walk with a trial beyond
  `u_max`. The wall kernels log the trials on `WallHit.trials` (`_boundary.TrialLog`) when the geometry's `log_trials`
  is set, which the walk does for its duration.
- **A plain wall's transmission trial is decided by a 32-bit word** (behaviour change: the walk's stream changes at
  the trials it decides). `packed_wall_kernel` (`PackedCylinders`, `PackedSpheres`) and the plain cylinders of
  `PackedMyelinatedCylinders` draw one `uint32` word per encounter (`jax.random.bits`, the word the float32 uniform of
  the same key was made of, so no other draw moves) and grant the crossing when the word is below `floor(p 2^32)`
  (`geometry._boundary.trial_granted`; always at `p >= 1`, never at `p <= 0`). The realised probability is
  `floor(p 2^32) / 2^32`, within `2^-32` of the float32 `p` and never above it, where the uniform realised
  `ceil(p 2^23) / 2^23`, above `p` by up to `2^-23` (at `p = 1e-4` a relative bias of `1.7e-4`, now `1.7e-6`). A
  decision differs from the old one only when its word lies between the two grids, with probability at most `2^-23`
  per trial and about `2^-24` on average: a walker of 4 570 trials (a 60 ms walk of a dense cell) changes path with
  probability about `2.7e-4`. A walk with no plain permeable wall is unchanged. Known cost of the correction: on a
  dense cell of six plain cylinders (64 walkers, 60 ms, CPU) the walk takes 6 % longer (71.3 s against 67.2 s, run
  without compilation, the median of three interleaved repeats); deriving the threshold from the float's bits in
  integers was slower (74.8 s). Known: the sheathed cylinder's one
  trial per step and the trials of the other permeable geometries (the analytic geometries, the mesh, the label
  volume) keep their float32 uniform.
- **A packed myelinated cell's spec states the pools it seeds, and a pool that holds no water is not seeded** (behaviour change). `PackedMyelinatedCylinders` seeds by default every pool whose `Pool.water_fraction` is not 0, by area among them (`seeded_pools`); its spec's `seeding.pools` lists exactly those pools, or the pools `seed_pools=` names, and `geometry_from_spec` reads that list literally, so a cell built from its spec places the same walkers in the same pools. A cell whose every pool holds water walks byte for byte as before. A default cell with a sheath (or another pool) of water fraction 0 no longer starts walkers in it: on the four-cylinder cell of the tests, 662 of 4000 walkers started in its dry sheaths and none does now, so its walks change; its spec's seeding list ([0, 1]) does not. `seed_pools=` naming a pool of water fraction 0 is refused by name; naming exactly the pools that hold water is the default (`seed_pools` is `None`). `UnstatedSeedingError` is removed: every seeding of the cell is stated by its spec, and the cell is walked through it (`geometry.spec`, `walk(cell)`, with the field). `Geometry.seeds_every_pool` is replaced by `Geometry.placement_is_stationary`, what the walk's start record reads: whether the placement's law is the walk's stationary law. For the packed myelinated cell it is True when every pool of positive area that is not seeded is sealed from every seeded pool (each face read per cylinder; a dry pool behind an open face fills like any other), so a cell whose unseeded sheaths are sealed records its start at spatial equilibrium and one with an unseeded sheath behind an open face does not; a cell that seeds every pool records it as before. Known limitation: within the seeded pools the placement is by area, not by area times water fraction as the specification's `uniform_by_volume` reads, for a pool whose water fraction lies between 0 and 1.
- **Myelinated and plain cylinders in one periodic cell.** `PackedMyelinatedCylinders` takes a g-ratio of 1 for a cylinder without a sheath: one wall at its radius between its lumen and the extra pool, with `kappa_outer` / `rho_outer`, a transmission trial at every encounter of a step as `PackedCylinders` makes (a myelinated cylinder keeps one trial per step, at the step's first encounter with any wall). A g-ratio outside (0, 1], a myelinated cylinder whose sheath has no thickness in float32 and an axolemma property given to a plain cylinder are refused by name. The field (`HollowCylinderField.of`, `field_grid_of`) is the myelinated cylinders' sheaths only; the spec writes a plain cylinder as one wall (`membrane`, lumen | extra) over its own instances and `geometry_from_spec` builds the cell back, myelinated cylinders first. `seed_pools=` names the pools the walkers start in. `simulate` on the cell takes `r0=` and a pinned `sub_steps`. A cell of myelinated cylinders only walks byte for byte as before.
- **The walk states the precision of its projection** (`block["projection_precision"]`): the dtype name of the product a ring's moments are projected with, read from `accumulate.projection_precision(dtype, K, m)` (the output of `ring_projection` itself), so a consumer reads the precision of the projection as data. `None` for a producer that states none (a backend that does not, a walk read from stored positions); a bundle walk joined from pools that differ states `"mixed"`. No array changes.
- **The walk's accumulation dtype is an argument** (`accumulation_dtype`, `"float32"` by default, or `"float64"`).
  `_walk_geometry`, `walk`, `simulate` (and `walk_cost`, `certify_bounce_budget`, `simulate_mt_trajectories` through
  their keywords) take it: the moments of each block, the ring projection against `block_table`, the level-2
  accumulator and every channel's quadratic variation are held in it, and `position_coeffs`, `qv_positions`, the
  contact and the field modes are returned in it. The walk itself (draws, steps, positions, walls) stays float32, so a
  float64 accumulation walks the same walkers as the float32 one and the difference of the two calls is the float32
  accumulation's rounding; `tools/accumulation_dtype.py` measures it. The float32 default returns the same bytes as
  before. `"float64"` needs JAX's x64 mode on in the calling process and is refused by name when it is off, on a
  backend other than the JAX kernels, on the adaptive walk and on the fused oracle; any other value is refused by name.
  `block["precision"]` is the dtype of the accumulators the walk returned; the module constant
  `accumulate.PRECISION`, which the arithmetic never read, is removed (`accumulate.ACCUMULATION` became
  `accumulate.accumulation_record(dtype)`). `block_table(xp=jax.numpy)` takes the table's `dtype`, required.
- **The MT walk records a pool label, and a backend may walk MT binding** (dmrai-lab/dmrai#72). The `"mt"` kind of
  `_walk_geometry` (`simulate_mt_trajectories`) carries, beside the position a walker is seen at, the compartment of
  the position it resumes from and the `_pool2` label of the seen position: the near face's pool while it is bound on
  the near face of an encounter it crossed, the resume position's otherwise. So every recorded time has the pool of
  the recorded position, bound, at the release and free; a permeable MT walk records the label's changes as C1 events
  (`comp_events`) and every MT walk its start labels (`compartment`). The MT walk's work record is its own (it read the
  seen position, so it reported 0 hits, crossings and exhausted steps), and a walker held through its dwell counts no
  encounter of the move it discards. `WalkRequest` gains `kappa_MT_over_D` and `dwell_time`; a backend that declares
  `backends.MT_BINDING` walks the `"mt"` kind, is handed each walker's dwell at the start (`walk_batch(dwell0=)`) and
  returns `bound_events`; the JAX burn-in is refused for a backend (`equilibrate_binding='fast'` or `'off'`).
- **A walk states whether it starts at spatial equilibrium, and the step law's term for a start that does not**
  (#930). `physics.TRANSIENT_COEFFICIENT` = 0.3: a read at time `t` after walkers were placed out of spatial
  equilibrium carries up to `0.3 h^2 / (D t)` beyond the law's other terms, on the exchange across a membrane and on
  each face's bound pool (`physics.transient_error`). It is the non-smooth-data error of a first-order step: the law's
  wall and membrane terms hold each mode's rate to first order in that rate, and a start out of equilibrium puts weight
  on the fast modes, whose contributions sum to `O(dt / t)`. It is computed on the walk's exact chains from a one-sided
  start:
  - the exchanged fraction, at most `0.084 h^2 / (D t)` over `kappa l / D` from 0.05 to 50;
  - the far face's bound pool, `0.17` to `0.24 h^2 / (D t)` at `kappa h / D = 0.045`, the same at two binding
    reactivities.

  A face's local time read on its own is first order out of equilibrium (about `0.5 h` times the density's normal
  gradient over the density), which the transmission rule and the crossing share take out of the exchange and the
  pools. A walk records its start as `work["start"]`, from `physics.start_record`:
  - at equilibrium on a geometry with no permeable wall, or when its placement is uniform over every pool
    (`Geometry.seeds_every_pool`: packed cells seeded over the cell, the packed myelinated cell);
  - out of it when a permeable wall separates a seeded pool from an empty one;
  - not established for starts it was handed.

  A start that is not at equilibrium on a walk with a permeable wall is said at the walk (a `UserWarning` stating the
  term). `CoefficientWalk.start_error(t)` gives a read's term and flag, and a pack carries the record in
  `provenance.walk.start`. `MT_COEFFICIENT` stays 0.06: the per-face excess #926 measured from a one-sided start is
  this start term, together with the share's remainder, which is absent from a uniform start. The step is not changed.
- **Each face's MT bound pool is second order in the step** (#926): a walker that binds at an encounter it crossed
  binds on the near face or the far face, half each (`geometry._boundary.NEAR_FACE_SHARE`), where it bound on the far
  face (the face it ends on) every time. The crossing and the bind share the encounter's local time, the near face's
  before the crossing and the far face's after it, so given both the bind falls on either face with probability 1/2 to
  first order. A walker bound on the near face is seen at its step's start, on that face's side, so a bound walker's
  recorded position tells its face; it resumes from its step's end as before, and the face has a draw of its own, so
  the walk itself -- every free walker, the total bound pool, the exchange -- is unchanged to the bit. On the walk's
  exact chain against `BlochTorrey1D` from free walkers on one side of the membrane: each face's bound fraction was
  first order (4.7e-3 too much on the far face at `kappa h / D = 0.5`, `h = 0.09 R`, `t = 0.1 R^2/D`, halving with `h`)
  and is now second order (1e-5, falling by three to four with `h`); at `kappa h / D` of 5 and 50 each face carries
  half the total's error. A test holds each face's bound fraction and bound signal to the continuum's. A walker the
  burn-in leaves bound on the near face of a crossing is seen where it resumes until released (the burn-in ends at
  equilibrium, where as many are seen across either way). The packed myelinated walk and the forward vector-Bloch
  oracle are unchanged. An MT walk across a permeable wall records different positions (and so bands) for the walkers
  bound on a near face, and nothing else.
- **The MT burn-in stops at the bound pool's equilibrium** (#925): its plateau test (the occupancy changing by under 1 %
  between two chunks of one dwell) ended while the bound fraction was still climbing (0.088 against 0.091 at `0.3
  R^2/D` on the permeable slab), so an MT walk started out of equilibrium. Where the geometry gives the equilibrium,
  `P_eq = x / (1 + x)`, `x = kappa_MT tau S / V` with the geometry's own `S` and `V` (`mt.equilibrium_bound_fraction`:
  sealed sphere and cylinder, permeable slab, packed cylinders and spheres seeded over the cell, sealed pool by pool),
  the burn-in runs at least five relaxation times (the larger of the dwell and the pore's `1 / (D pore_rate)`) and stops
  with the ensemble's bound fraction within `0.01 P_eq` plus two standard errors; elsewhere it stops when the two halves
  of a window of eight dwells differ by under 1 % plus two standard errors of their difference. The criterion and where
  it stopped are `work["mt_equilibration"]`; one that does not hold within its cap warns. Walks without MT and walks
  with `equilibrate_binding` `'fast'` or `'off'` are unchanged; MT walks start nearer their equilibrium.
- **MT binding is second order in the step** (#921): a walker binds at an encounter with the binding clock's
  probability `1 - exp(-kappa_MT l / D)` (was `min(1, kappa_MT l / D)`), and the bind's dwell has the mean `tau
  exp(kappa_MT l / (2 D))` (`geometry._boundary.dwell_scale`): a released walker resumes the unspent half of the
  encounter it bound in and may rebind there, and those geminate rebinds join the dwell. The walker is still held, and
  released, at its step's end -- of the release positions compared (the step's end, the face, the face plus a
  reflected step, a uniform point of the step) it is the only one whose bound fraction is second order, and moving it
  cannot restore the rebinding bursts without unbalancing the bound fraction. On the walk's exact chain against
  `BlochTorrey1D` with bound pools: the bound pool's signal was first order (late signal -0.011 at `kappa_MT h/D =
  0.2`, `h = 0.09 R`, halving with `h`, the same at every permeability) and is now second order (+0.001, quartering),
  with the bound fraction and the exchange second order as before. The step law gains the binding's term,
  `physics.MT_COEFFICIENT = 0.06` (the bound pool's binding reactivity and dwell within `MT_COEFFICIENT (kappa_MT h / D
  + h / l)^2`; `binding_error`, `binding_step`, `binding_length`), applied with the binding rule when a walk binds; it
  asks nothing at qMT reactivities. The packed myelinated walk and the forward vector-Bloch oracle take the same law
  and dwell; their release step, held to its end, is second order (measured on the chain). MT walks are not
  bit-identical to before.
- **The MT walk binds at every permeable wall it can walk** (#909): geometries that carry the walker's side (packed
  cylinders and spheres, with a permeability per object, the side following the granted crossing), a permeability
  over time (the burn-in that equilibrates the bound pool reads the first interval), and the forward vector-Bloch
  oracle (a permeability constant in time, as its walk without binding takes it). Against `BlochTorrey1D` with binding
  on the slab (constant, over time, and the forward oracle) and, for the packed cylinder, against the isolated
  `Cylinder`. A Mesh with a permeable wall and a schedule in the forward oracle are still refused by name. Impermeable
  MT walks and the forward oracle are unchanged to the bit.
- **The MT dwell is counted continuously** (#918), not in whole steps: the encounter falls uniformly in its step, the
  dwell left at the step's end is the draw less the time from the encounter to the end, and a walker released inside a
  step walks the rest of it (the packed myelinated walk and the forward vector-Bloch oracle take the encounter's
  fraction of the step the same way, the Bloch spin evolving at the bound share of each sub-step). The bound time read
  at the block ends was too long by about `2 dt / tau` of itself (a late signal 0.018 low at a 17-step dwell, 5 se on
  30 000 walkers); it is unbiased now. MT walks are no longer bit-identical to before: an impermeable sphere's bound
  fraction moves by -1.4 % at a 33-step dwell, -1.5 % at 17, 0 % at 67 (inside the standard error, 1 %).
- **The MT walk binds at permeable walls, cross first** (#909): at each encounter that touches a permeable wall the
  crossing is decided by the transmission rule, then the walker, on the face it ends on, binds with the probability of
  the encounter's local time (crossed or reflected), freezes at the step's end and is released to the same face after
  its dwell. A permeability constant in time on a geometry that carries no side is walked, against
  `BlochTorrey1D(binding_reactivity=...)` within the standard error; a permeability over time, packed cylinders and a
  Mesh are still refused by name. Impermeable MT walks are unchanged to the bit.
- **The boundary local time counts every encounter that touches a wall**, a transmitted one as well as a reflected one,
  each by its own `2 d_perp` (a reflection also by its nudge's push): surface relaxivity on a permeable wall follows the
  continuum (a permeable slab at `kappa* = 0.5` against `BlochTorrey1D` with membrane relaxivity, where counting
  reflections only was ~5 % low). Impermeable walks are unchanged to the bit. A walk states the rule
  (`work["local_time_rule"]`, a pack's `provenance.walk.local_time_rule`: `every_touching_encounter`).
- **`walk` walks a permeable spec of one geometry**, with and without a `WalkContext`: a packed cell or an analytic
  pore whose walls carry a permeability per object and over time (`permeability_table`) is walked as its geometry is,
  bit for bit, on the JAX kernels and on a backend that declares it walks a permeability table. A walker keeps the
  pool it was seeded in as its label, a crossing is an event of its occupancy and no walker is excluded for it; every
  walk states the rule its pools followed (`work["pool_rule"]`, a pack's `provenance.walk.pool_rule`). A permeable
  multi-surface bundle, whose pools are walked one by one with no exchange, is refused by name.
- **FEXI is the acquisition layer's** (`dmipy_replay.fexi`, `fexi_protocol`, `fexi_bvalues`): the vector-Bloch
  constructor `engine.pulse_sequence.fexi` and `fexi_b_detect` are removed and refused by name; the one filter-exchange
  sequence is read by both engines -- the vector-Bloch oracle plays its pulses and its declared crushers, the walk
  contracts its effective gradient at the stimulated echo's amplitude -- and both hold the free-diffusion closed form
  (`tests/test_fexi.py`). `examples/validation/fexi_axr.py` walks the protocol on permeable packed cylinders across a
  permeability sweep, fits it with dmipy-fit's AXR analysis against the barrier-limited two-site prediction, and
  replays one walk from its written pack (`examples/validation/fexi_axr_findings.md`).

### Breaking

- **A finite pulse that begins before the sequence is refused.** A pulse is stated by its centre `t_s` and its length
  `duration_s`, so one centred earlier than half its length (for example a 2 ms excitation centred at `t = 0`) begins
  before `t = 0`. The forward engines started it at step 0 and played all of it, where dmipy-replay's reader pressed
  its first half into `t = 0` and ended it at half its length; the two gave different states. Both now refuse it by
  name, `rf_pulse_starts_before_sequence`, and the message states the earliest valid centre, `duration_s / 2`. Nothing is shifted or clipped. A hard pulse (`duration_s = 0`) at `t = 0` and a pulse that begins
  exactly at 0 play as before. To keep what the forward engine played, move the pulse's centre to half its length, and what
  follows it by the same time, so that the echo stays an echo.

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
