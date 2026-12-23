"""Dense periodic packings of disks and spheres: one compression path, snapshotted at packing fractions.

Random sequential addition (:mod:`.packing`) saturates near 0.55 for disks and 0.38 for spheres (Feder 1980,
Cooper 1988). Beyond that, a packing is made by compression: the soft-particle protocol of Xu, Blawzdziewicz &
O'Hern (Phys. Rev. E 71, 061306, 2005), as Desmond & Weeks (Phys. Rev. E 80, 051305, 2009) state it -- particles
placed at random at a packing fraction far below jamming, "all disk diameters are slowly expanded subject to the
fixed size ratio" by a step in packing fraction, and after each step any overlap is removed by minimising the
harmonic overlap energy ``V = 1/2 sum (sigma_ij - r_ij)^2`` over the overlapping pairs until it is zero. Below the
jamming point a zero-energy state exists and the minimiser reaches it; at the jamming point it does not (O'Hern,
Silbert, Liu & Nagel, Phys. Rev. E 68, 011306, 2003). The minimiser is FIRE (Bitzek, Koskinen, Gaehler, Moseler &
Gumbsch, Phys. Rev. Lett. 97, 170201, 2006), with that paper's parameters and the time steps of :data:`FIRE`.

A path here is one such run:

- **the start** is a random-sequential-addition packing (largest first, :func:`.packing.pack_cylinders` /
  :func:`.packing.pack_spheres`) at :data:`DENSIFY_START`;
- **the trunk** compresses it in steps of :data:`DENSIFY_STEP` in packing fraction, the stops
  ``DENSIFY_START + k DENSIFY_STEP``: each step shrinks the periodic cell affinely with the radii fixed (the
  protocol's expansion at a fixed size ratio, up to the global scale) and relaxes the overlaps;
- **a snapshot** at a packing fraction on a stop is the trunk's state there; one between two stops is the state
  of the stop below compressed to it and relaxed, a branch the trunk does not continue from.

So a snapshot depends on the radii, the seed and the gap alone, never on which other snapshots were asked for, and
every snapshot of a path holds the same objects (index ``i`` is one object, its radius never changes), each a
small compression of the one before.

Offsetting each disk by half the required clear gap converts the gap requirement to ordinary non-overlap.
The harmonic contact adds a float32 rounding allowance and a relaxation tolerance. Each returned snapshot
is checked with periodic_min_gap.
The former 0.75 multiplier came from adding a half-gap to the pair contact distance and accepting
residual overlap up to 0.45 of the gap, leaving a 0.05 gap margin. The disk path now scales the margin
with the precision of the cell coordinates.

Disk jamming depends on the realised radii and the seeded path. The historical 0.82 cap was a runtime
margin below 0.838 measured for 1,000 bidisperse disks of diameter ratio 1.4. The published 0.842 is a
large-system peak for that mixture (O'Hern et al., Phys. Rev. Lett. 88, 075507, 2002). Finite systems
have a distribution of thresholds, dependent on the packing protocol. For large inputs, coarse FIRE
paths on small samples of the same radii screen requests far above the sampled jamming points. The
full seeded path decides requests near those points. Measured over eight radius laws (equal; Gamma
with CV 0.2, 0.5, 0.65 and 1.0; a 50:50 two-size mixture with diameter ratio 1.4; log-normal with CV
0.5; and 5% of disks at four times the small radius), six seeds each at 256 disks, two seeds at
1,000 disks for the five laws with the smallest distances, and a second gap of 1e-8 m beside 1e-9 m
for two laws, all at a mean radius of 1e-6 m, none of the 70 full paths reached the lowest density
the screen refuses for the same radii and gap. The smallest distance was 0.008, for equal disks at
256 disks with seed 5: the path's last relaxed stop 0.887 against a refusal at 0.895.

Equal disks form hexagonally ordered patches. For 2,000 disks of radius 1e-6 m with seed 0 and a gap of 1e-9 m,
order was already visible at fraction 0.80 (32.6% had local `|psi6| > 0.9`, mean 0.693) and stronger at 0.85
(61.9%, mean 0.845). The local statistic averages the sixth angular harmonic of neighbours within 1.15 disk
diameters under periodic minimum-image distances.

The neighbour list is a Verlet list (pairs within their contact distance plus ``_SKIN`` mean radii, from
:class:`scipy.spatial.cKDTree`), rebuilt when the affine compression and the largest displacement since the build
could bring an unlisted pair into contact. Every global sum of the minimiser is sequential
(``np.add.accumulate``), the pair list is sorted, and the forces are summed per object in pair order
(``np.bincount``), so a path is a deterministic function of its inputs.
"""
import numpy as np

from .packing import pack_cylinders, pack_spheres, periodic_min_gap

#: The packing fraction a path starts at: a random-sequential-addition packing, far below RSA's own saturation.
DENSIFY_START = 0.05
#: The step of a path in packing fraction between two stops of its trunk: Desmond & Weeks (2009)'s starting
#: expansion step, ``delta phi = 1e-3``.
DENSIFY_STEP = 1e-3
#: Sphere runtime cap in the fraction of the contact radii. Its margin is below the measured monodisperse
#: jamming fraction of 0.636 on this path and the large-system peak of 0.639 (O'Hern et al.,
#: Phys. Rev. E 68, 011306, 2003, Eq. 5).
DENSIFY_LIMIT = {3: 0.62}

#: FIRE's parameters (Bitzek et al. 2006: ``N_min = 5``, ``f_inc = 1.1``, ``f_dec = 0.5``, ``alpha_start = 0.1``,
#: ``f_alpha = 0.99``), its one adjustable parameter, the largest time step ``dt_max``, and the first time step
#: ``dt_start``, both in units of ``sqrt(m / k)`` for unit mass and unit overlap stiffness. Measured on 3,000
#: objects (Gamma CV 0.45, to 0.8 for disks and 0.6 for spheres): ``dt_max`` 0.5 was the fastest of
#: 0.25 / 0.5 / 1.0, and starting at it 42-48 % fewer than starting at a tenth of it.
FIRE = {"n_min": 5, "f_inc": 1.1, "f_dec": 0.5, "alpha_start": 0.1, "f_alpha": 0.99, "dt_max": 0.5,
        "dt_start": 0.5}
#: For spheres, how far past the stated gap the minimiser pushes (in units of the gap), and how much of it every accepted
#: relaxation keeps: every clear gap of a snapshot is at least ``(1 + _GAP_HOLD) g``.
_GAP_PAD = 0.5
_GAP_HOLD = 0.05
#: The Verlet list's skin, in mean radii.
_SKIN = 0.3
#: The smallest gap a path holds, in units of the largest cell side it snapshots: eight times the float32 rounding
#: ``L 2^-24`` of a coordinate, against the few such roundings a gap's float32 evaluation in the walk's wall kernel
#: accumulates (two centres, the minimum-image wrap, two radii).
FLOAT32_GAP = 2.0 ** -21
#: FIRE iterations one relaxation may take before the path is declared jammed.
MAX_RELAX_ITERATIONS = 100_000
#: A relaxation whose largest net force has fallen below this fraction of its largest overlap is force-balanced
#: with the overlap still there: jammed.
_JAM_FORCE = 1e-9
_DISK_SAMPLE_SIZE = 48
_DISK_SAMPLE_SEEDS = (0, 1, 2)
#: Screening uses a coarser compression grid and tolerates residual overlaps up to 1% of the mean radius.
_DISK_SAMPLE_STEP = 0.02
_DISK_SAMPLE_TOLERANCE = 0.01
#: The largest range of sample failures for equal, floored Gamma and truncated Gamma radii at 256 and 512 disks.
#: The margin is half that range plus five full-path stops.
_DISK_SAMPLE_SPREAD = 0.04
_DISK_JAM_MARGIN = _DISK_SAMPLE_SPREAD / 2.0 + 5 * DENSIFY_STEP


class Jammed(RuntimeError):
    """FIRE failed to meet the overlap tolerance at a packing fraction on the seeded path."""

    def __init__(self, fraction, iterations, overlap, reason, last_stop):
        self.fraction, self.iterations, self.overlap = float(fraction), int(iterations), float(overlap)
        self.last_stop = last_stop
        nearest = (f"; nearest relaxed path stop {last_stop:.4f}" if last_stop is not None
                   else "; no path stop relaxed")
        super().__init__(f"the compression jammed at packing fraction {fraction:.4f}: {reason} after {iterations} "
                         f"FIRE iterations, the largest overlap {overlap:.3e} mean radii{nearest}")


def _sequential_sum(x):
    """The sum of ``x`` in index order: independent of how NumPy blocks a reduction on this CPU."""
    return float(np.add.accumulate(x.ravel())[-1]) if x.size else 0.0


def _norm2(a):
    """The squared Euclidean norm of every row of ``a`` (``(n, 2)`` or ``(n, 3)``), component by component."""
    out = a[:, 0] * a[:, 0] + a[:, 1] * a[:, 1]
    if a.shape[1] == 3:
        out += a[:, 2] * a[:, 2]
    return out


def cell_volume_factor(dim):
    """Measure of a unit disk (dim 2) or unit sphere (dim 3)."""
    return np.pi if dim == 2 else 4.0 * np.pi / 3.0


class _Path:
    """The state of one compression path, in units of the mean radius: positions ``x`` in ``[-L/2, L/2)`` (unwrapped
    between list builds), the cell side ``L``, the Verlet list."""

    def __init__(self, rho, x, L, contact_gap, tolerance):
        self.rho, self.x, self.L = rho, x, float(L)
        self.n, self.dim = x.shape
        self.pad = contact_gap
        self.tol = tolerance
        self.sigma_max = 2.0 * float(rho.max()) + self.pad
        self.iterations = 0
        self._build()

    def copy(self):
        other = object.__new__(_Path)
        other.__dict__.update(self.__dict__)
        other.x = self.x.copy()
        return other

    def _build(self):
        from scipy.spatial import cKDTree
        L = self.L
        self.x = self.x - L * np.floor(self.x / L + 0.5)
        tree = cKDTree(self.x + L / 2.0, boxsize=L)
        pairs = tree.query_pairs(self.sigma_max + _SKIN, output_type="ndarray")
        if len(pairs):
            pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
            i, j = pairs[:, 0], pairs[:, 1]
            dq = self.x[i] - self.x[j]
            dq -= L * np.round(dq / L)
            d = np.sqrt(_norm2(dq))
            keep = d < self.rho[i] + self.rho[j] + self.pad + _SKIN
            i, j = i[keep], j[keep]
        else:
            i = j = np.zeros(0, np.int64)
        self.i, self.j = i, j
        self.sigma = self.rho[i] + self.rho[j] + self.pad
        self.s_build, self.L_build = self.x / L, L

    def _list_holds(self):
        """No pair outside the list can be in contact: ``(sigma_max + skin) L / L_build - 2 max displacement``
        still exceeds ``sigma_max`` (the affine compression and the moves since the build both close gaps)."""
        moved = (self.x / self.L - self.s_build) * self.L
        disp = float(np.sqrt(np.max(_norm2(moved))))
        return (self.sigma_max + _SKIN) * self.L / self.L_build - 2.0 * disp >= self.sigma_max

    def compress(self, L_new):
        """Shrink the cell affinely to side ``L_new``."""
        self.x = self.x * (float(L_new) / self.L)
        self.L = float(L_new)

    def _overlaps(self):
        L = self.L
        dq = self.x[self.i] - self.x[self.j]
        dq -= L * np.round(dq / L)
        d = np.sqrt(_norm2(dq))
        return dq, d, self.sigma - d

    def relax(self, fraction, last_stop):
        """Relax until every overlap is at most ``tol``, or raise :class:`Jammed` with the last relaxed stop."""
        p = FIRE
        v = np.zeros_like(self.x)
        dt, alpha, n_pos = p["dt_start"], p["alpha_start"], 0
        for it in range(MAX_RELAX_ITERATIONS + 1):
            if not self._list_holds():
                self._build()
            dq, d, ov = self._overlaps()
            hit = ov > 0.0
            worst = float(ov[hit].max()) if hit.any() else 0.0
            if worst <= self.tol:
                self.iterations += it
                return it
            if it == MAX_RELAX_ITERATIONS:
                raise Jammed(fraction, it, worst, "the overlap tolerance was not reached", last_stop)
            w = (ov[hit] / d[hit])[:, None] * dq[hit]          # the force on i from j, k = 1 on the overlap
            ih, jh = self.i[hit], self.j[hit]
            F = np.empty_like(self.x)
            for a in range(self.dim):
                F[:, a] = np.bincount(ih, w[:, a], self.n) - np.bincount(jh, w[:, a], self.n)
            f2 = F * F
            if it and float(np.sqrt(np.max(_norm2(F)))) < _JAM_FORCE * worst:
                raise Jammed(fraction, it, worst, "the forces balanced with the overlap still there", last_stop)
            power = _sequential_sum(F * v)
            if power > 0.0:
                f_norm = np.sqrt(_sequential_sum(f2))
                v_norm = np.sqrt(_sequential_sum(v * v))
                v = (1.0 - alpha) * v + (alpha * v_norm / f_norm) * F
                if n_pos > p["n_min"]:
                    dt = min(dt * p["f_inc"], p["dt_max"])
                    alpha *= p["f_alpha"]
                n_pos += 1
            else:
                v[:] = 0.0
                dt *= p["f_dec"]
                alpha, n_pos = p["alpha_start"], 0
            v = v + dt * F
            self.x = self.x + dt * v
        raise AssertionError("unreachable")

    def centers(self):
        L = self.L
        return self.x - L * np.floor(self.x / L + 0.5)


def _stop_index(fraction):
    """The trunk's last stop at or below ``fraction``, and whether ``fraction`` is that stop."""
    k = int(np.floor((fraction - DENSIFY_START) / DENSIFY_STEP + 1e-9))
    on = abs(DENSIFY_START + k * DENSIFY_STEP - fraction) <= 1e-12
    return k, on


def _start(radii, dim, rbar, seed, max_attempts):
    rho = radii / rbar
    pack = pack_cylinders if dim == 2 else pack_spheres
    x, L, _ = pack(rho, target_vf=DENSIFY_START, seed=seed, max_attempts=max_attempts)
    return rho, x, L


def gap_margins(radii, dim, min_gap):
    """Extra pair gap at FIRE contact and at acceptance, respectively, in metres.

    For disks, the accepted gap reserves one float32 rounding allowance for the widest path cell. The
    harmonic contact reserves a second allowance, so FIRE can accept residual overlaps up to one allowance.
    For spheres, both margins are proportional to the requested gap.
    """
    if dim == 2:
        start_side = np.sqrt(np.pi * np.sum(np.asarray(radii, np.float64) ** 2) / DENSIFY_START)
        rounding = FLOAT32_GAP * float(start_side)
        return 2.0 * rounding, rounding
    return _GAP_PAD * min_gap, _GAP_HOLD * min_gap


def contact_fraction(radii, fraction, dim, min_gap):
    """Fraction occupied by the FIRE contact radii at the stated physical packing fraction."""
    r = np.asarray(radii, np.float64)
    padding, _ = gap_margins(r, dim, float(min_gap))
    return float(fraction * np.sum((r + 0.5 * (float(min_gap) + padding)) ** dim) / np.sum(r ** dim))


def _disk_fraction_bound(radii, gap):
    """Upper bound from offset disk area and each disk's clearance from its own periodic images."""
    area = np.pi * np.sum(radii ** 2)
    offset = radii + gap / 2.0
    # Thue's bound for congruent disks applies to the square cell tiled periodically. A mixture
    # can exceed it, up to the entire area.
    density = np.pi / np.sqrt(12.0) if np.all(radii == radii[0]) else 1.0
    return min(density * area / (np.pi * np.sum(offset ** 2)), area / (2.0 * offset.max()) ** 2)


def mean_disk_bond_order(centers, radius, side):
    """Mean local `|psi6|` for equal disks with centres, radius and square cell side in metres.

    Neighbours have minimum-image distance at most 1.15 disk diameters. Each disk contributes the magnitude
    of the mean sixth angular harmonic of its bonds, or zero when it has no neighbours.
    """
    from scipy.spatial import cKDTree

    centers = np.asarray(centers, np.float64)
    tree = cKDTree(np.mod(centers + side / 2.0, side), boxsize=side)
    i, j = tree.query_pairs(1.15 * (2.0 * radius), output_type="ndarray").T
    bonds = centers[i] - centers[j]
    bonds -= side * np.round(bonds / side)
    harmonic = np.exp(6j * np.arctan2(bonds[:, 1], bonds[:, 0]))
    order = np.zeros(len(centers), np.complex128)
    # Reversing a bond adds pi to its angle and leaves the sixth harmonic unchanged.
    np.add.at(order, i, harmonic)
    np.add.at(order, j, harmonic)
    counts = np.bincount(i, minlength=len(centers)) + np.bincount(j, minlength=len(centers))
    np.divide(order, counts, out=order, where=counts > 0)
    return float(np.mean(np.abs(order)))


def _screen_disk_jamming(radii, fraction, min_gap, max_attempts):
    """Refuse a disk fraction above every sampled path's failed stop by the screening margin."""
    if len(radii) < 4 * _DISK_SAMPLE_SIZE:
        return
    target = fraction - _DISK_JAM_MARGIN
    if target < DENSIFY_START:
        return
    failed_stops = []
    for sample_seed in _DISK_SAMPLE_SEEDS:
        rng = np.random.default_rng(sample_seed)
        sample = radii[rng.choice(len(radii), _DISK_SAMPLE_SIZE, replace=False)]
        jam = _trunk_jam(sample, 2, sample_seed, min_gap, max_attempts, through=target)
        if jam is None:
            return
        failed_stops.append(jam.fraction)
    latest = max(failed_stops)
    if latest - min(failed_stops) > _DISK_SAMPLE_SPREAD + 1e-12:
        return
    raise ValueError(f"disk packing fraction {fraction:.4f} exceeds the highest sampled jamming fraction "
                     f"{latest:.4f} by at least the {_DISK_JAM_MARGIN:.3f} screening margin "
                     f"({len(failed_stops)} samples of {_DISK_SAMPLE_SIZE} disks); lower the fraction or min_gap")


def densify_packing(radii, fractions, dim, *, seed, min_gap, max_attempts=100_000):
    """The snapshots of ONE compression path of ``radii`` (metres) in a periodic cell of dimension ``dim``
    (2: disks, the cross-sections of parallel cylinders; 3: spheres) at each packing fraction of ``fractions``.

    Returns a list, in the order of ``fractions``, of ``(centers, L)``: centres ``(N, dim)`` in ``[-L/2, L/2)``
    (metres; object ``i`` is ``radii[i]`` in every snapshot) and the cell side ``L`` (metres) at which
    ``sum(c_d r^dim) / L^dim`` is that fraction. Every clear gap, periodic images included, is at least
    ``min_gap`` (metres). ``seed`` draws the random-sequential-addition start (``max_attempts`` trials per object
    there). The method is the module's: see its docstring.

    Refusals cover fractions below DENSIFY_START, above the disk area and periodic-image bounds,
    or above the sphere contact-fraction cap DENSIFY_LIMIT. For equal disks the area bound uses Thue's
    density pi / sqrt(12). A gap below FLOAT32_GAP times the side of the sparsest snapshot is refused.
    For large disk packings, a fraction well above all sampled jamming points is refused with the sample
    maximum and the screening margin. This screen estimates the reach of the compression protocol.
    A relaxation that jams raises Jammed, naming the failed fraction and the last relaxed trunk stop.
    """
    radii = np.asarray(radii, np.float64).ravel()
    dim = int(dim)
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 (disks) or 3 (spheres), got {dim}")
    if len(radii) == 0 or not np.all(np.isfinite(radii) & (radii > 0.0)):
        raise ValueError("radii must be finite and positive, at least one")
    g = float(min_gap)
    if not np.isfinite(g) or not g > 0.0:
        raise ValueError(f"min_gap must be positive and finite (metres), got {min_gap!r}")
    fractions = [float(f) for f in fractions]
    if not fractions or not np.all(np.isfinite(fractions)):
        raise ValueError("fractions must name at least one finite packing fraction")
    if min(fractions) < DENSIFY_START - 1e-12:
        raise ValueError(f"packing fraction {min(fractions):.4f} is below the densification path's start "
                         f"DENSIFY_START = {DENSIFY_START}")
    padding, hold = gap_margins(radii, dim, g)
    highest = max(fractions)
    if dim == 2:
        disk_bound = _disk_fraction_bound(radii, g + hold)
        if highest > disk_bound:
            raise ValueError(f"packing fraction {highest:.6g} exceeds the disk packing upper bound "
                             f"{disk_bound:.6g} for min_gap {g:.6g} m including the rounding allowance")
    else:
        reach = contact_fraction(radii, highest, dim, g)
        limit = DENSIFY_LIMIT[dim]
        if reach > limit:
            nearest = highest * limit / reach
            raise ValueError(f"packing fraction {highest:.4f} ({reach:.4f} in the contact radii) exceeds "
                             f"DENSIFY_LIMIT = {limit} for spheres; nearest fraction allowed by the cap {nearest:.6g}")
    widest = (cell_volume_factor(dim) * float(np.sum(radii ** dim)) / min(fractions)) ** (1.0 / dim)
    if g < FLOAT32_GAP * widest:
        raise ValueError(f"min_gap {g:.3e} m is below FLOAT32_GAP x the cell side {widest:.3e} m of the sparsest "
                         f"snapshot ({FLOAT32_GAP * widest:.3e} m): the walk's float32 centres would not hold it")
    if dim == 2:
        _screen_disk_jamming(radii, highest, g, max_attempts)
    rbar = float(np.mean(radii))
    rho, x, L0 = _start(radii, dim, rbar, seed, max_attempts)
    vol = cell_volume_factor(dim) * float(np.sum(rho ** dim))
    side = lambda f: (vol / f) ** (1.0 / dim)
    trunk = _Path(rho, x, L0, (g + padding) / rbar, (padding - hold) / rbar)
    last_stop = None
    order = sorted(range(len(fractions)), key=lambda q: fractions[q])
    out = [None] * len(fractions)
    k_done = -1
    for q in order:
        f = fractions[q]
        k, on = _stop_index(f)
        while k_done < k:
            k_done += 1
            phi = DENSIFY_START + k_done * DENSIFY_STEP
            trunk.compress(side(phi))
            trunk.relax(phi, last_stop)
            last_stop = phi
        state = trunk
        if not on:
            state = trunk.copy()
            state.compress(side(f))
            state.relax(f, last_stop)
        centers = state.centers() * rbar
        L = state.L * rbar
        gap = periodic_min_gap(centers, radii, L)
        if gap < g:
            raise AssertionError(f"a densified snapshot at {f:.4f} has a gap {gap:.3e} m below min_gap {g:.3e} m")
        out[q] = (centers, L)
    return out


def jamming_fraction(radii, dim, *, seed, min_gap, max_attempts=100_000):
    """The last relaxed trunk stop before FIRE fails, expressed in the physical radii's packing fraction.

    The next stop, one :data:`DENSIFY_STEP` higher, is the observed failure threshold for this path.
    """
    jam = _trunk_jam(np.asarray(radii, np.float64).ravel(), int(dim), seed, float(min_gap),
                     max_attempts, through=None)
    assert jam is not None
    return jam.last_stop if jam.last_stop is not None else DENSIFY_START - DENSIFY_STEP


def _trunk_jam(radii, dim, seed, min_gap, max_attempts, *, through):
    """Return the trunk's first failed relaxation, or None when a sample through the given fraction gives no jam.

    An unbounded trunk uses the full grid and gap tolerance. Bounded samples use the screening grid and overlap
    tolerance in units of mean radius.
    """
    rbar = float(np.mean(radii))
    try:
        rho, x, L0 = _start(radii, dim, rbar, seed, max_attempts)
    except RuntimeError:
        if through is None:
            raise
        # A sample without a sparse start supplies no jamming observation.
        return None
    vol = cell_volume_factor(dim) * float(np.sum(rho ** dim))
    padding, hold = gap_margins(radii, dim, min_gap)
    tolerance = (padding - hold) / rbar
    step = DENSIFY_STEP
    if through is not None:
        step = _DISK_SAMPLE_STEP
        tolerance = max(tolerance, _DISK_SAMPLE_TOLERANCE)
    path = _Path(rho, x, L0, (min_gap + padding) / rbar, tolerance)
    k = 0
    last_stop = None
    while True:
        phi = DENSIFY_START + k * step
        if through is not None and phi > through + 1e-12:
            return None
        path.compress((vol / phi) ** (1.0 / dim))
        try:
            path.relax(phi, last_stop)
            last_stop = phi
        except Jammed as jam:
            return jam
        k += 1
