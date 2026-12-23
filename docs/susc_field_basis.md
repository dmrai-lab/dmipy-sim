# The field channel: `susc_field_basis`

Susceptibility as a compressible tier: the walk accumulates the field it reads at its own position as cosine modes at a
read interval, and the pack stores them under `compression.channels.susc_field_basis` (tensors `susc_path_dct`,
`susc_path_scale`; replay-pack-spec `RPK.md` 6.4.1, 9.5.5, `CODEC_REGISTRY.md`).

## The problem it solves

A replay pack compresses positions because the gradient phase is **linear** in position:
`φ_G = γ∫G·r dt`, `G` is smooth, so by Parseval only the low temporal modes of `r` matter — that is what
`compile_scheme` exploits, and why `K ≪` the number of block ends is exact for gradients.

Susceptibility breaks that, because `φ_χ = γ∫s(t)·ΔB(r(t))dt` puts a **nonlinear** map `r → ΔB` between
the stored quantity and the observable. Truncating `r`'s spectrum perturbs `ΔB` unpredictably. Measured on
a real axon (1601 instants): the susceptibility residual is `1.7e-1` at K=256 and `6.7e-2` at K=1024 against a
Monte-Carlo floor of `2.6e-2`, collapsing to `2.2e-4` only when the position transform is **lossless**.
Evaluating the field from stored positions forces `K` to the full length of the walk, ~720 MB packs, and a
Monte-Carlo floor 6–14× weaker than the canonical cylinder/sphere/plane reference set — for which `ε = 1e-3`
is affordable precisely *because* its positions compress.

## The insight

The nonlinearity lives **only** in `r → ΔB`. Everything downstream is linear: the time integral, the
sequence gate `s(t)`, the `Q(H)` direction contraction, and the `χ` scaling. So evaluate the nonlinearity
once, **in the walk**, at the walker's own position — then compress the **linear** representation.

Concretely: the walk reads the field basis at its position every `field_read_interval` seconds, `b_c(t) =
basis_c(r(t))`, and accumulates the **cosine modes** of the trapezoid of the reads, `c_k = ∫ e_k b_c dt` with
`e_0 = 1/√T`, `e_k = √(2/T) cos(πkt/T)` over the storage window `T`. The pack stores those modes instead of
`r(t)` well enough to re-evaluate the field. The same Parseval argument then applies verbatim, just to the
right quantity. Nothing is stored along the walk: the accumulator holds `K_c3` modes per channel whatever
the number of reads.

Why truncation is then affordable is **not** that `b(t)` is smooth — it is not. Measured on a real axon,
truncating the stored channels to K=512 still leaves ~60% of the peak field unreproduced, and K=32 leaves
~90%: a walker crosses ~1 µm field structure between consecutive reads, so `b_c(t)` is broadband, and its
cosine spectrum decays slowly.

What *is* narrowband is the **observable**. The phase only ever sees `b(t)` integrated against the
sequence gate, `∫s(t)·b(t)dt`, and `s(t)` is a slow square wave — one sign flip for a spin echo, `n_p` for
a CPMG train. By Parseval that inner product depends only on the first ~`2·n_p` modes of `b`, so the
field content truncation destroys is content no realisable gate can integrate. The consequence is that
**K is a declared capability, not a fidelity setting** (see *Choosing K*), and that field-space error is
the wrong metric to certify against — the gate-integrated signal is the right one.

## How the walk reads the field

The read interval is derived from what the walk measures, not from an assumed gradient (replay-pack-spec
`RPK.md` 9.5.5). Between two reads the walker moves `sqrt(2 D dt_f)`, and the trapezoid of the two reads misses
the path's deviation from the chord; over a walk that adds to the field phase an independent term whose variance
is set by the field the walker actually crossed, the quadratic variation of the read series:

```
QV_c   = sum_i (b_{c,i+1} - b_{c,i})^2          ~ 2 D int |grad b_c(x(t))|^2 dt    (per channel, measured)
v_read = (gamma B0 chi)^2 dt_f^2 (sum_c sqrt(kappa_c QV_c))^2                       kappa_c = 1/12 (the trapezoid)
fidelity.terms.field_read = v_read / 2
```

The walk accumulates `QV_c` beside the trapezoid (one multiply-add per read, `CoefficientWalk.qv_field_increments`)
and the pack writes its walkers' mean as `walk_params.qv.field_increments`. Before the walk, a pilot of
`PILOT_WALKERS` walkers reads every step: per pool it measures `QV_c` and the rule
(`engine.accumulate.field_read_rule`) gives the coarsest interval holding the term `v_read / 2` at or below
`FIELD_READ_FLOOR = 1e-3` (the criterion of every other term; `v_read` itself is never compared with the floor's
square) at the envelope's `B0` and the spec's `χ` (`B0 = 7 T`, `χ = 1.06e-6` when neither states one); the walk reads
at the finest pool's interval, every `n` steps and at every block end, a block's last interval the shorter one and its
trapezoid weighted by its own length (`field_read_of_pilot`, `read_intervals`). The same pilot measures the
trapezoid's constant per channel on a ladder of coarser reads (the trapezoid of every `d`-th read and the block end
against that of every read, `measured_read_constants`); a channel whose constant exceeds `1/12` (the chord's
curvature across a sheath) is charged at the measured one, at the rung at or above the walk's read; and the field
band per pool (`bank.derive_field_band_per_pool`, the widest). The pilot is walked by the JAX kernels whatever the
walk's backend. A myelinated cylinder is read in closed form (`fields.hollow_cylinder.HollowCylinderField`, exact
at the walker's position; a periodic cell's over every image of the lattice, exactly periodic); a raster's trilinear read smears the sheath's jump over a voxel, which a walker near a
wall reads as a gradient (its QV and its constants say so). When the floor would ask for less than the
physics step, **the read is the step** (a read along the chord between two steps carries the same bridge
deviation), and the pack's envelope states the `B0·χ` product under which the term stays below the floor
(`field_read.read_limit_B0_chi_T`): the read's own limit, not the certified field scale. The certificate charges
the term at the envelope's ONE certified `B0·χ`, its one maximum field strength (`B0_list`, one entry) times its `chi_max` (the substrate's
magnetic pools' `|chi_iso| + |chi_aniso|` unless the envelope states it), which the pack records in
`replay_envelope.acquisition.B0_list` and `replay_envelope.tissue.chi_max`. `CoefficientWalk.block["field_read"]` records the rule, the interval, the reads per block, every
pool's measured `QV` and interval, and the constants; a bundle walked pool by pool reads each pool at its own
interval and states the coarsest, and the certificate charges the term there on every pool's read series.

A gridded basis (`FieldGrid`, from `fields.susceptibility_field.field_grid_of`) and the closed form of hollow
cylinders (`HollowCylinderField`) are read by `_walk_geometry(field_basis=)`; a strand basis (`StrandFieldBasis`) by
the adaptive producer, at the end of every `n_read`-th round. `walk` builds and passes the basis whenever a pool of
the spec is a field source: the closed form for a `MyelinatedCylinder` and a `PackedMyelinatedCylinders` cell
(`HollowCylinderField.of`), the spec's raster for every other gridded source; there is no switch and no deferral.

## The channel

```
susc_path_dct       (N_w, n_ch, K) int8 | int16    cosine modes c_k of b_c(t), per walker
susc_path_scale     (n_ch, K) float32              per-(channel, mode) scale of the integer container
                    (walkers LEADING so a prefix read is one contiguous byte range -- see Precision tiers)
```
The pack's container stores `susc_path_dct_b<i>[u<bits>]` per mode range instead (the same ranges and the same
bit layout as the band containers of `compression`; the single-depth tensor above is the form of one native range
and is read, never derived). The channel metadata, `compression.channels.susc_field_basis`:
```
{ "channel": "susc_field_basis", "K": 32, "T": 0.1, "n_ch": 6,
  "channels": ["iso_local", "iso_P_xx", "iso_P_yy", "iso_P_xy", "iso_P_xz", "iso_P_yz"],
  "trace_residual": 0.0,        # a diagnostic of the source's trace identity, see Trace identity
  "bits": null, "dtype": "bands", "container": [{"modes": [0, 8], "bits": 9}, {"modes": [8, 32], "bits": 7}],
  "max_refocus_pulses": 16, "sampling": "accumulated_in_walk",
  "read_interval": 1.0e-4, "band": {...the pilot's record...}, "read": {...the walk's read record...} }
```
There is no `n_t` and no `dt`: the modes are a function on the window `[0, T]`, read at whatever instants a
consumer names. The channels are **geometry only** — `B0` direction, `B0` magnitude, `χ_iso` and `χ_aniso` all
remain replay knobs, applied by the same `Q(H)` contraction (`bank.susc_path_field`).

`compression.channels.susceptibility_grid` records only the field's source: a raster's placement (origin, voxel
size, shape, periodicity), or a closed form's record (`source`, `HollowCylinderField.meta`: the cylinders, the cell
and its summation), with `arrays_in_pack: false` and `replay_route: "path"`: no grid is in the pack, and every
consumer reads the path.

**The integer container is sufficient** (certified, not assumed), and it is derived, not chosen from two depths.
The depth of a mode range is `bits_k = ceil(log2(a_k / step)) + 1`, clipped to 3..16, with `a_k` the mode's
maximum over the walkers *after the channels are contracted into the field `dB`* at the envelope's largest `B0` and
the worst field direction (`bank.field_channel_weights`) and `step` common to the modes
(`bank.DerivedFieldContainer`): a unit-modulus gate weighs the modes by `g_k` with `sum_k g_k^2 <= T`, so one step
costs at most `gamma^2 T step^2 / 12` of phase variance whatever the gate, and
`compression.derive_container(..., phase=gamma^2 T)` holds that to the pack's quantisation budget at its floor
(the same `eps` rule as the positions'). The field is nearly white above its mean, so the depths of the modes sit
within a few bits of one another and the floor, not the band, carries the bytes. The pack derives the container
from the modes the walk accumulated (`build_replay_pack(field_container="derived")`, an explicit container of ranges
or `None` for float otherwise); the pilot derives one on its own scales for the rung it reads
(`band.container`).

The pack's `fidelity.err_quantisation` covers the field: the realised steps of `susc_path_scale`, contracted at
the worst direction and weighted by the battery's gates (`bank.field_quantisation`), give a phase noise that adds in
variance to the positions'; `err_quantisation_field` is the field's term alone. `err_susc_path` is the pilot's
error of the band alone (`band.err_truncation`, the modes held in float) plus that term.

**Trace identity: 13 components, 12 carried.** The dipole kernel is traceless, so the six `iso_P` components satisfy
`P_xx + P_yy + P_zz = 3·iso_local` exactly in the continuum and for every source geometry, and the identity is
linear, so it holds in mode space. `iso_P_zz` is therefore never a channel: the field bases emit, the walk
accumulates and the pack stores `iso_local`, `iso_P (xx, yy, xy, xz, yz)` and `aniso_G (6)` (RPK.md 5.3), and the
reader forms `iso_P_zz = 3 iso_local - iso_P_xx - iso_P_yy` inside the contraction
(`fields.hollow_cylinder.field_terms`, `iso_P6`). A pack that lists `iso_P_zz` is refused by name. A source whose
numerics break the identity (a k-space window applied to `iso_P` and not to `iso_local`: 7.1e-02 relative at
`kspace_lowpass=0.5`) states the residual it measured as `trace_residual`
(`FieldGrid.trace_residual`), a diagnostic only: the field the pack carries is the twelve. A component that is zero
in every walker (the z-components of a straight cylinder along z, the `aniso_G` block of a source without an
anisotropic part) is not stored either; it is named in `zero_components` and a reader returns zeros.

### Consuming it

*Scalar phase* — the gate enters by Parseval, exactly parallel to `compile_scheme`:
```
g = cosine_projection(gate, dt_gate, T, K)         # the gate's modes, once per acquisition (compression)
Psi = γ · Σ_k g_k c_k                              # bank.path_field_integral: (N_w, n_ch)
φ_χ = Σ_c Q_c(H)·χ_c · Psi[:, c]                   # bank.susc_path_field
```
*Vector-Bloch* (the primary path) — read the modes at the instants the route steps on and hand the field to
the existing per-step interface:
```
b, names = susc_path_decode(arrays, meta, n_t=n)   # (N_w, n_ch, n): the modes read at n instants of [0, T]
dB = χ_iso·(b[:,0] − Q(H)·iso_P6(b[:,:6])) + χ_aniso·(Q(H)·b[:,6:12])     # (N_w, n); iso_P_zz = 3 b[:,0] − b[:,1] − b[:,2]
replay_bloch(..., extra_phase_per_step = γ·dt·dB)
```

## Choosing K, and declaring it

K must resolve the **fastest RF modulation** in the sequences the pack is meant to serve: a CPMG train is
a comb filter that passes field fluctuations near its echo spacing, so the requirement scales with the
number of refocusing pulses (roughly `K ≳ 2×n_pulses`). Everything else — orientation, b-value, the
diffusion×susceptibility cross-term — is far less demanding.

Measured on `winther/G6/axon06` (1601 instants, MC floor 9.4e-3), error of the **vector-Bloch** signal against
the full-resolution field:

| case | K=16 | **K=32** | K=64 |
|---|---|---|---|
| spin echo, b=0, worst over θ∈{0,30,45,60,90} | 4.1e-4 | **1.1e-4** | 9.4e-5 |
| b=1e9 ⊥, spin echo (cross-term) | 2.3e-4 | **3.4e-4** | 1.6e-4 |
| b=3e9 ⊥, spin echo (cross-term) | 3.2e-4 | **3.8e-4** | 1.3e-4 |
| b=1e9 ⊥, **CPMG 16 echoes** | 2.4e-2 ✗ | **1.5e-3** | 4.5e-4 |

K=32 is ≥25× below the MC floor for single-refocus and gradient-on cases, 6× below it for a 16-echo train;
K=16 fails CPMG-16 outright.

**The band is fixed before the walk.** `bank.derive_field_band` walks a pilot of `PILOT_WALKERS` = 1024
walkers that keeps its block means (`raw_subset`), tries the rungs of `SUSC_PATH_LADDER` (16, 32, 64, …) in
ascending band, and takes the first `K_c3` whose codec error — the
truncated modes, held in the container derived for the rung's own scales, contracted for each field strength and direction of the envelope's battery
and decoded on the block grid — is within its floor on **the query domain the envelope promises**
(`bank._echo_times`, `bank._echo_errors`): a gradient echo and a spin echo (its 180 at `TE/2`) read at every echo
time the position band resolves, every `T / K` on the block grid and the window's end, each held to twice the
production walk's standard error at that acquisition (the pilot's `se` times `sqrt(n_pilot / n_walkers)`; an
explicit `target_floor` replaces it), and the CPMG train the rung serves and a stimulated echo over the window, held
to the split-half floor of the pilot's own series. An early echo, whose signal is nearly certain because few walkers
have dephased yet, holds the band to the error it leaves there: a band that smears a late jump of the field (a
membrane crossing) over the window fails it, where the window's own echoes accept it (a two-mode band of a permeable
slab of 4 um, two modes keep 16 % of a 20 ms spin echo's dephasing). The record names the domain (`domain`: the echo times, the gates
and settings read per rung) and, per rung, its worst acquisition (`worst`: the error over its floor). The cost is
rungs x gates x settings evaluations of a cumulative sum over the pilot: measured on an 8000-walker slab's pilot
(1024 walkers, 785 blocks), 3 rungs x 395 gates x 2 settings in 0.84 s. A refocusing depth the envelope declares
(`max_refocus_pulses`) puts a floor of `2×` that depth under the ladder; the position band is the point past
which the tier costs more than the walk it rides on, and the record says when the ladder went beyond it. The
production walk accumulates `K_c3` modes and nothing is re-derived on its reads afterwards; a fill's shards
take the certifying pack's `K_c3`. The pack declares its capability, alongside the acquisition envelope it
already declares:
```
replay_envelope.field_modes           = K_c3
replay_envelope.max_refocusing_pulses = K_c3 / 2     # beyond this, re-walk with a larger band
replay_envelope.field_read            = the read's term and the B0·χ it holds under
```
A pack stores `susc_path_K` modes, a prefix of the walk's `K_c3` (never more).

## What it costs

A walker's field channel is `n_ch × K` integers: 6 × 32 at 8 bit is 192 B, at 16 bit 384 B. Positions cost
`3 (K + 2)` coefficients at the position container's depth, and the field tier no longer has a claim on that
band: positions fall back to `K ≪` the number of block ends, which is all the gradient tier ever needed
(Parseval-exact), where a field evaluated from stored positions forced them lossless.

Measured at 1601 instants on a Winther axon, by sweeping the position band against the floor the
52,000-walker ensemble has (6.34e-3, extrapolated from a 6,000-walker subsample and consistent with this
family's measured 9.4e-3 at 31,000):

| K_pos | position-codec err | err / floor(52k) |
|---|---|---|
| 8 | 7.08e-03 | 1.12 |
| 16 | 1.60e-03 | 0.25 |
| **32** | **2.55e-04** | **0.04** |

A band whose codec error exceeds the statistical floor makes the compression the dominant error source, an
acceptable trade for an ordinary pack and the wrong one for a reference dataset, whose whole claim is that
replay is indistinguishable from the walk; K_pos = 32 puts the codec 25× below the floor.

**The cross-term survives the position truncation**, which is the thing to check before accepting any of
this: the reported physics is diffusion × susceptibility, so it would be no good to compress positions if
that decorrelated the two phases. It does not, because the codec is *walker-preserving*: walker `w`'s
gradient phase and its field history carry the same index, so `exp(i(φ_G + φ_χ))` is formed per walker
before any ensemble average and their correlation is exact by construction. Position truncation perturbs
`φ_G` alone, by the amount the gradient tier already certifies against the MC floor — it cannot leak into
`φ_χ`, which does not depend on the stored positions at all.

## The C2 (surface / boundary-local-time) tier belongs in the budget

Easy to forget, because an impermeable membrane has no *exchange* tier — but the intra-axonal walkers
strike the myelin inner wall constantly (measured contact density 12.1% of steps at 1601 instants), so the
**surface tier is real**: rho2 is a replay knob, not zero by construction. It is also the channel an
analytic MT tier is derived from (contact statistics / S:V at the myelin surface). A walk records it with
`tiers="all"` (the default).

The contact is stored in the same bridge form as the positions: the cumulative local time's two exact
endpoints (`blt_start`, `blt_endpoint`) and its `K` bands (`blt_bridge_dst`, or the integer container
`blt_b<i>[u<bits>]` with `blt_band_scale`; `build_replay_pack(blt_temporal_K=, blt_container=)`). Its cost
does not scale with the length of the walk: measured at K=32 in float16, 66 B/walker, with an ensemble error
of 6e-6 .. 7e-6 (K=64: 130 B, 2e-6 .. 2e-5) against a split-half floor of 1.9e-2 — 2 to 5 thousand times the
truncation error.

### Per-walker budget

| component | 8-bit field | 16-bit field |
|---|---|---|
| positions, K=64 (float32) | 768 B | 768 B |
| `susc_path_dct`, 6×32 | 192 B | 384 B |
| C2 bands, K=32 float16 | 66 B | 66 B |
| compartment (`comp_static`) + weights | ~5 B | ~5 B |

The compartment channel is one `int8` per walker (`comp_static`) when no walker changes pool. A walk whose
walkers cross walls writes the events of every change (`comp_events_offsets` / `_t` / `_label`, RPK.md 9.5.7)
instead, ragged per walker and priced by the number of events.

## Precision tiers: one artefact, pull only what your accuracy needs

A 2--5 GB download per axon is unusable for anything but reference work, and it is also unnecessary. The
Monte-Carlo floor scales as `1/sqrt(N)`, and **walkers are the row dimension of every per-walker tensor**,
so a consumer who wants a coarser floor simply reads *fewer rows*. `safetensors` supports exactly this:
`safe_open(...).get_slice(name)[0:N]` reads only those bytes (measured: 1 000 rows = 19.2 MB in 0.002 s,
10 000 rows = 192 MB in 0.024 s, linear in N), and because the header carries per-tensor byte offsets a
remote client can range-GET a prefix instead of the file.

Anchored on a measured floor of `9.4e-3` at 31 000 walkers (`n(eps) = 31000*(9.4e-3/eps)^2`) and a budget of
840 B per walker:

| tier | floor eps | walkers | bytes per axon |
|---|---|---|---|
| **browse / teaching** | 0.03 | ~3,044 | **~2 MB** |
| **working** | 0.01 | ~27,392 | **~22 MB** |
| high | 0.003 | ~304,351 | ~244 MB |
| reference | 0.0017 | ~947,806 | ~759 MB |
| canonical parity | 0.001 | ~2,739,160 | ~2.14 GB |

Three things must hold for a prefix read to be *valid*:

1. **Walkers must be stored SHUFFLED.** A walk that seeds pool by pool (all intra, then all myelin) has a
   prefix of one pool and *zero* of the other. Walkers are exchangeable, so `walk` joins the pools'
   walks under one permutation of every walker-indexed array (`spec.walk._join_pool_walks`), after which a
   prefix is an unbiased subsample (N=1 000 -> 1.2e-4, N=10 000 -> 5.4e-5 against the full-pack value).
   `build_replay_pack` records `compression.precision_tiers` with `walkers_shuffled`, which also carries
   `bytes_per_walker`, `floor_at_full_n` and the per-eps walker counts so a consumer computes the prefix
   length rather than guessing it. **The builder cannot detect the property:** a pack whose walkers are not
   declared shuffled gets `usable: false` and an explicit note instead of tiers that quietly invite a biased
   read, and `merge_packs` declares the shards' concatenation unshuffled.
2. **Walkers must be the leading axis** of every per-walker tensor, so a prefix is one contiguous byte
   range: `pos_x` is `(N_w, K+2, 3)`-leading already, and `susc_path_dct` is therefore specified as
   `(N_w, n_ch, K)` -- *not* `(n_ch, N_w, K)`, which would make a walker prefix a strided scatter. The
   events columns are the exception: their rows are events, not walkers, so they are read whole and
   counted as fixed overhead (`precision_tiers.not_prefix_sliceable`).
3. **The tier map must be declared**, not left to the reader to guess, derived from the pack's own floor, so
   `eps(N) = floor_measured * sqrt(N_full / N)`.

The field basis is a function of the embedded spec (the closed form of a myelinated cylinder or cell,
`HollowCylinderField.of`; the raster `spec.walk.field_grid_of_spec`; the strand basis from the spec's strands), so
the pack carries no field grid: only the channel, whose modes were read from it.

## Fidelity gate

The channel is certified the way every other tier is: the stored (truncated, quantised) modes decoded
against the walk's own reads, on the query domain the band is derived on (a gradient echo and a spin echo at
every echo time the band resolves, each against twice its standard error) and over a CPMG train at the declared
depth and a stimulated echo, under the envelope's field strengths and directions. `err_susc_path` is the largest
error on that domain, `floor_susc_path` the largest floor, and `susc_path_worst` the acquisition whose error is
the largest fraction of its own floor.

* The default certificate (`fidelity="derived"`) carries the **pilot's** measurement of the pair it chose
  (`err_susc_path`, `floor_susc_path`, `susc_path_measured_on: "pilot"`) and the read's term
  (`fidelity.terms.field_read`), with the quadrature of the field's block accumulation under
  `fidelity.terms.quadrature.field`.
* `fidelity="measured"` re-measures it on the walk's raw subset (`raw_subset=n`): the scalar gates
  (`_susc_path_fidelity`) and the vector-Bloch path (`_susc_path_bloch_fidelity`), recorded as
  `err_susc_path` / `err_susc_bloch` with `susc_path_measured_on: "raw_subset"`.

`fidelity.terms.field_roundoff` records the ordinary field's integrated
roundoff bound in field units times seconds. Its `per_voxel` mapping uses
decimal C-order starting voxel labels of the pack's own certificate grid. Each
row gives the walker count `n_walkers`, the spin-weight sum `weight_sum`, the
weighted walker means `iso_mean` and `aniso_mean`, and the walker maxima
`iso_max` and `aniso_max`. The means are taken under the same per-walker spin
weights the replay's signal is the mean under (the pack's float32
`spin_weights`; the top-level `weights` says `spin_weights`, or `uniform` when
the pack has none, where the weighted and unweighted means coincide). The bound
on a weighted mean of per-walker errors is the weighted mean of their bounds;
the mean is enclosed from above. The replay's relaxation weights are applied
at replay time and are not in the mean; the maximum bounds any weighting. When
a merge replaces the shards' weights by the union's, the pooled mean is the
maximum and `weights` is `union_renormalised`. The top-level `n_walkers` is the
shard's census. A whole-cell pack has one voxel, label `0`, holding every
walker (including starts outside an open face), whatever labels the walk was
partitioned by; a gridded pack's labels are the C-order voxels of its grid and
a walk whose `start_voxel` labels are not those is refused. The JAX bound covers
the sum of the actual trapezoid increments at the walk's accumulation
precision. A backend with a spatial field-read bound supplies its integrated
evidence. The term uses physical units and is stored alongside the signal-error
terms.

A weighted column (a weighted-field walk) is scaled and summed per source and
is charged its own weight casts and products, and compact isotropic outputs are
twice the per-channel bound, so its bound is not implied by the ordinary one.
A backend that supplies per-column bounds has them stored in the same layout
under `per_voxel[v]["columns"][c]`, over the walkers that read column `c`,
under the same weights.

The in-process JAX producer computes each weighted column's bound too, with the
ordinary bound's arithmetic applied to the column's own terms. The walk
accumulates, beside each column, the trapezoid `A` of the absolute terms of its
read, `sum_i |w_i| |f_i|` under the effective (salted) weights, so that the sum of
the column's absolute increments is at most `A`. The column's bound per window
is then `A` times `gamma(N + 4)` at the accumulation precision (the accumulation),
plus `r / (1 - r)` (the float32 cast of the column's weights, `r` their largest
relative cast error), plus `u_32` (the one rounding of each weight times field
product), plus `gamma_32(adds)` (the float32 sum over the sources, one add per
source less one, and the lattice tail's). Windows add. `A` is enclosed from above
for its own rounding. A column the walk takes from the ordinary field's projection
(a unit column, a sketch column) is charged this and also twice the ordinary
isotropic bound, since both compact components are isotropic channels.
Both compact components are reported as `iso_*` and `aniso_*` in that order.

A path that cannot compute a column's bound states why rather than leaving the
column out: `per_voxel[v]["columns"][c]` is `{"absent": reason}` for every column
the voxel's walkers read (the near/far hybrid read of the JAX producer; the reason
is also `CoefficientWalk.field_roundoff_absent`). A reader that certifies a weighted
read calls `weighted_column_term` and is refused by name,
`field_roundoff_column_missing`, where the term is needed and is absent or not
held; a pack whose column record is neither a bound nor an absent record with a
reason is refused on write.

A field-bearing walk with `walk_params.block.field_roundoff_version` equal to
1 requires the term. The producer refuses an incomplete certificate with
`field_roundoff_missing`. Earlier packs without the walk contract version
retain their original certificate.

## Limitations

- The path channel is **tied to its walk**. Arbitrary spatial questions (re-seeding, sampling the field at
  new positions) need the field basis, which the embedded spec regenerates.
- K is a **declared capability**, not a universal constant. A pack built for 16-echo trains is not valid
  for a 64-echo train; the envelope says so, and a larger band means a re-walk.
- A pack's field strength is bounded by its envelope: a replay at a `B0` above the one entry of `B0_list`, or at a
  `B0·χ` above the certified one, is refused. Where the read is the step, `field_read.read_limit_B0_chi_T` is the
  largest `B0·χ` the field-read term stays below the read rule's floor under; above it, up to the certified scale,
  the term is charged in the certificate.
- Anisotropic (`aniso_G`) channels were not exercised in the measurements above — the packs measured were
  built isotropic (matching their source study). Enabling them raises `n_ch` 6 → 12 and needs the same
  K-sweep before being trusted.
- MT with emergent binding evolves a bound pool sequentially; it uses the same read `b(t)`, but its own
  mode requirement has not been measured separately.

## Weighted outside-field channels

For a fixed-step CPU walk of connected packed-cylinder water, pass
`field_weights` as a signed floating-point matrix. Its rows follow the
closed-form basis's sheath source order and its columns define the channel
weights. Use `dmipy_sim.fields.weighted.indicator_weights` to build an indicator
matrix from source labels. Set `field_source_read="exact"` when the cell would
otherwise choose the near/far field read. The connected water consists of
extra water and open plain lumens. The outer walls of the sheaths are closed.

Pass either `field_mask` in the input walker order or
`field_voxel_thresholds` for stratified starts. Each threshold is an integer
from 0 through 2⁶⁴. The selector hashes the ASCII bytes `b"g-subset/1|"`
followed by the two little-endian uint32 walker-key words, in order. It reads
the first eight SHA-256 digest bytes as a big-endian uint64 and selects the
row when the integer is strictly below its C-order start voxel's threshold.
Explicit draws are concatenated by pool name. Each path is walked once.

Pass `field_partition` as the column indices of an indicator or signed
partition. Each source row must have exactly one unit-magnitude entry in
those columns. An indicator partition is checked using the sum of its
accumulated columns. A signed partition uses a transient unsigned
accumulator. The float check allows 2⁻¹² of the largest magnitude in either
compact result per walker and window. The absolute bound applies to each
mode and accommodates cancellation in individual modes.

The walk stores native weighted modes in shape
`(selected, windows, columns, 2, modes)` with real and imaginary components.
The two corresponding components of the ordinary field give an all-ones
column bit for bit. The other host components follow from the linear
outside-field map. Before encoding, the writer compares all 12 mapped
components to an independent host-shape accumulation for up to the first
four selected rows in each window, using the same 2⁻¹² relative-to-peak bound
per walker, window and weight column.

The pack records the SHA-256 of the two little-endian uint64 matrix dimensions
followed by C-order little-endian float64 weights. Each window uses the ordinary
field's integer mode ranges, with steps derived over the selected rows and
subtractive dither keyed by the original walker index. Code `0` marks a
coefficient whose magnitude exceeds the plan's admitted maximum or whose
rounded, dithered integer exceeds the range at its bit depth. For each
`weighted_field_codes` or `weighted_field_g<i>_codes` tensor, the writer stores
`<codes tensor name>_escape_index` as int64 with shape `(E, 4)` and
`<codes tensor name>_escape_value` as float64 with shape `(E,)`, under the
same window prefix as the codes. Each escape key is
`[row, column, component, mode]` in lexicographic order, with row relative to
that code tensor, component 0 for real and 1 for imaginary, and an absolute
mode index. The window record for a single selection or the window's group
record for a grouped selection carries `"escapes": E`. The two tensors are
present even when empty. An older record without `escapes` has no escape
tensors. Escaped coefficients decode exactly. The half-step rounding bound
and variance step²/12 under the uniform dither model apply to nonzero codes.
The sparse row-index tensor locates the selected rows within the
ordinary tensors. At write and decode, the producer's weighted codec can check
a caller's re-derived matrix digest and verify signed analytic neighbour sums
at caller-supplied sealed-lumen positions.
