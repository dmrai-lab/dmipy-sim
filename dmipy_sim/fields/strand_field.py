"""The susceptibility field basis of a strand substrate (sheathed swept polylines: DiSCo, the EPFL strand lists)
evaluated at points, without a grid: every segment within a cutoff of the point contributes its exact field as a
finite segment of the sheathed cylinder seen from outside the sheath -- the dipole kernel integrated in closed form
along the segment (:func:`~dmipy_analytic.fields.segment_basis`), which is the Wharton-Bowtell outside
formula for an infinite line, the point dipole of the segment's moment far away, and sums along a straight strand
to the line however it is cut -- and the contributions are summed; within a strand's outer tube and one outer
radius beyond it, that strand's own term is its nearest segment's infinite cylinder instead
(``NEAREST_GATE_RADII``: the swept tube's own lumen and sheath), whose interior formulas are the only local terms
(the sheath indicator ``iso_local``, the material term ``P / 2`` of ``M_P``: a membership, not a field; a segment
seen from within its own radius, beyond an end or across a joint, is continued at its surface), so the field is
continuous everywhere beyond the gate and the trace identity ``tr M_P = 3 iso_local`` holds everywhere (a pack
stores 12 channels). A
pack's path channel samples this along each walker's path exactly as it samples a
:class:`~dmipy_sim.fields.susceptibility_field.FieldGrid`; the two are one protocol (``channels(points)``).

Why not the grid: DiSCo's 1 mm^3 at 0.2 um is 1.25e11 voxels; the superposition costs the strands within the
cutoff per point (~120 at 25 um in the densest DiSCo region). Why the superposition is the right field for a
finite, reflecting domain: the k-space route is periodic, and its images cost 6.5 % of the lumen field on a 6 um
box (1.4 % at 12 um), while the truncated superposition converges with the cutoff (measured on DiSCo: 2.5 % of
the isotropic and 0.8 % of the anisotropic channels' rms at 25 um against 100 um; 1.7 % / 0.5 % at 50 um) --
:meth:`StrandFieldBasis.cutoff_error` is that number for the substrate at hand, the certificate a producer
doubles the cutoff against. Why every segment's exact field and not each strand's nearest segment:
the nearest segment's cylinder jumps at every joint's bisector plane (on DiSCo, 18 jumps per 100 um along a line,
the largest the far field's whole rms), which no far grid can read and which the sum of segment fields has not
(each segment's term is continuous in the point). Why the exact segment field and not the infinite cylinder's
scaled by the line-dipole integral: that scaling keeps the two-dimensional angular pattern at every distance,
where the field of a segment one or two lengths away is the three-dimensional dipole of its moment -- a factor
two across, zero along the axis. On DiSCo's tangle, the scaled infinite-cylinder approximation's far part
has a 50 % discrepancy against an independent k-space sum of the tract. What the sum costs at a joint, against the rasterised k-space field
(the two arms' half-cylinders overlap inside the bend and leave a wedge outside it, where the swept tube is
round): a 54-degree joint, the sharpest on DiSCo, reproduces the field to 9 % of the component's maximum in the
lumen and the sheath at the joint, 3.6 % outside within three radii, 0.6 % beyond; a 20-degree joint (DiSCo's
median) to 5.0 / 3.6 / 0.8 / 0.7 %. Overlapping strands (DiSCo admits residual overlap) are summed where the
rasterised mask takes their union: a second-order difference confined to the overlap volume.

Every channel is relative to the domain mean of the bare superposition, computed in closed form from the strands'
lengths inside the domain (the Lorentz reference the k-space route imposes by zeroing k = 0; a uniform offset a
magnitude signal cannot see).

The susceptibility convention is shared with dmipy-analytic:
``chi = chi_I * I + chi_A * (n n^T - I/3)``, with radial unit director ``n``.
Here ``chi_I = chi_iso = tr(chi)/3`` is the mean susceptibility and
``chi_A = chi_aniso = chi_radial - chi_tangential`` is the eigenvalue difference
(also named ``delta_chi_a``). Both use the same susceptibility reference.
Wharton & Bowtell (2012), Table 1 and Fig. 3C, use
``chi = chi_I * I + diag(chi_A_WB, -chi_A_WB/2, -chi_A_WB/2)`` in the radial frame.
Thus ``chi_A = (3/2) * chi_A_WB``, while ``chi_I`` is identical: W&B's
``chi_A_WB = -0.1 ppm`` corresponds to this package's
``chi_aniso = -0.15e-6`` (``-0.15 ppm``).
Reference: https://pmc.ncbi.nlm.nih.gov/articles/PMC3494918/ (Table 1 and Fig. 3C).
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..geometry._grid import NEIGHBOUR_OFFSETS, bucket_occupied_by_bbox, gather
from dmipy_sim._lazy_jax import jax, jnp

from dmipy_analytic.fields import annulus_mean_log
from dmipy_analytic.jax.fields import hollow_cylinder_basis, segment_basis
from dmipy_replay.replay.field import contract, CHANNEL_NAMES
from ..engine.tables import jit_with_tables
from ..run import Run


def _length_inside(A, AB, lo, hi):
    """The length of each segment ``A + t AB, t in [0, 1]`` that lies inside the box (Liang-Barsky clipping)."""
    t0 = np.zeros(len(A)); t1 = np.ones(len(A))
    for k in range(3):
        d = AB[:, k]
        with np.errstate(divide="ignore", invalid="ignore"):
            ta = (lo[k] - A[:, k]) / d; tb = (hi[k] - A[:, k]) / d
        tmin = np.where(d > 0, ta, tb); tmax = np.where(d > 0, tb, ta)
        par = d == 0
        t0 = np.where(par, np.where((A[:, k] >= lo[k]) & (A[:, k] <= hi[k]), t0, 1.0), np.maximum(t0, tmin))
        t1 = np.where(par, np.where((A[:, k] >= lo[k]) & (A[:, k] <= hi[k]), t1, 0.0), np.minimum(t1, tmax))
    return np.maximum(t1 - t0, 0.0) * np.linalg.norm(AB, axis=1)


class _WithoutTrace:
    """A far grid stored with all thirteen channels (``iso_P_zz`` at index 3: the grids built before the pack carried
    twelve), read as the twelve the engine carries: ``iso_P_zz`` is dropped as the file is read, slab by slab, and the
    file stays as it is (RPK.md 5.3: ``iso_P_zz = 3 iso_local - iso_P_xx - iso_P_yy`` is never stored)."""

    def __init__(self, a):
        self._a = a
        self.shape = tuple(a.shape[:-1]) + (12,); self.dtype = a.dtype; self.ndim = a.ndim

    def __getitem__(self, idx):
        return np.delete(np.asarray(self._a[idx]), 3, axis=-1)

    def __array__(self, dtype=None, copy=None):
        out = np.empty(self.shape, self.dtype if dtype is None else dtype)
        for i in range(self.shape[0]):
            out[i] = self[i]
        return out


@dataclass(frozen=True)
class FarGrid:
    """The far part of a strand substrate's field on a coarse grid: the superposition over every segment within the
    build cutoff, each segment's contribution weighted by the switch ``S(d)`` that rises from 0 at ``near_m - blend_m``
    to 1 at ``near_m`` with the distance ``d`` to it -- smooth on the grid's scale by construction, so an
    interpolation reads it -- and the complement ``1 - S`` is what the closed form sums over the few segments within
    ``near_m`` of a point. This is the particle-particle particle-mesh split (P3M: Hockney & Eastwood, Computer
    Simulation Using Particles, 1988, ch. 8; the smooth switch is Ewald's 1921 splitting of a long-range sum into a
    short-range direct part and a smooth mesh part, with a smoothstep in place of the Gaussian): a dipole line's
    1/r^2 tail cannot be cut, and summing every segment at every walker sample cannot be paid, so the near part is
    summed exactly and the far part, which the switch has made smooth, is tabulated once -- once per substrate,
    since the strands never move, unlike an N-body code's mesh (issue #217). ``values`` ``(nx, ny, nz, 12)`` on the
    nodes ``origin + (i, j, k) * spacing_m``; ``cutoff_m`` the superposition cutoff the grid summed to. On disk a
    ``.npy`` of the values with a ``.json`` of the rest beside it; :meth:`load` maps the values from the file, so
    the host holds no copy of a grid that lives on the device (DiSCo's is 1.7 GB)."""
    origin_m: tuple
    spacing_m: float
    values: np.ndarray
    near_m: float
    blend_m: float
    cutoff_m: float

    @property
    def shape(self):
        return tuple(int(n) for n in self.values.shape[:3])

    @cached_property
    def sha256(self):
        h = hashlib.sha256()
        for i in range(self.values.shape[0]):                       # a memory-mapped grid is read once, slab by slab
            h.update(np.ascontiguousarray(self.values[i]).tobytes())
        return h.hexdigest()

    @property
    def meta(self):
        return dict(spacing_m=float(self.spacing_m), near_m=float(self.near_m), blend_m=float(self.blend_m),
                    cutoff_m=float(self.cutoff_m), origin_m=[float(x) for x in self.origin_m], shape=list(self.shape),
                    dtype=str(np.dtype(self.values.dtype)), sha256=self.sha256)

    @staticmethod
    def _paths(path):
        path = str(path)
        if not path.endswith(".npy"):
            raise ValueError("a far grid is a .npy of its values with a .json beside it")
        return path, path[:-4] + ".json"

    def save(self, path):
        """The grid: ``path`` (``.npy``, the values) and its ``.json`` beside it (origin, spacing, switch, cutoff)."""
        npy, meta = self._paths(path)
        np.save(npy, np.ascontiguousarray(np.asarray(self.values)))
        json.dump(dict(origin_m=[float(x) for x in self.origin_m], spacing_m=float(self.spacing_m), near_m=float(self.near_m),
                       blend_m=float(self.blend_m), cutoff_m=float(self.cutoff_m)), open(meta, "w"), indent=1)

    @classmethod
    def load(cls, path):
        """The grid from ``path`` (``.npy``), its values memory-mapped: the file backs them, the host keeps no copy."""
        npy, meta = cls._paths(path)
        m = json.load(open(meta))
        v = np.load(npy, mmap_mode="r")
        if v.shape[-1] == 13:                                       # a grid stored with iso_P_zz: read without it
            v = _WithoutTrace(v)
        elif v.shape[-1] != 12:
            raise ValueError(f"a far grid carries 12 channels (or 13 with iso_P_zz, which is dropped on reading); {npy} has {v.shape[-1]}")
        return cls(tuple(float(x) for x in m["origin_m"]), float(m["spacing_m"]), v, float(m["near_m"]),
                   float(m["blend_m"]), float(m["cutoff_m"]))


class StrandFieldRecord:
    """The record of a :class:`StrandFieldBasis` a walk sampled along its path: its ``meta`` (the cutoff, the
    certificate, the far grid's meta, the channel names), no evaluation. What a walk file carries and what a pack
    of a walk that has its field samples needs; a walk without samples needs the basis itself, rebuilt from the
    spec."""

    def __init__(self, meta):
        self.meta = dict(meta)
        self.channel_names = tuple(self.meta.get("channels") or CHANNEL_NAMES)

    def channels(self, points, *, chunk=None):
        raise ValueError("a StrandFieldRecord is the record of a basis a walk sampled: it evaluates nothing; rebuild the "
                         "basis from the spec (walk builds it) to sample the field at new points")


class StrandFieldBasis:
    """The field basis of sheathed strands, evaluated at points.

    ``centerlines``: a list of ``(P_i, 3)`` polylines (metres); ``inner_radii`` / ``outer_radii``: per strand
    (metres), the axolemma and the sheath's outer surface; ``cutoff_m``: segments farther than this from a point
    are not summed; ``domain``: ``(lo, hi)`` of the walked box, over which the mean is taken (defaults to the
    strands' bounding box); ``segments_max``: the most segments a point may have within the cutoff (the closed
    form is evaluated for that many nearest candidates per point; a point with more is refused with the count, so
    the cutoff or this bound is raised knowingly).
    """

    def __init__(self, centerlines, inner_radii, outer_radii, *, cutoff_m, domain=None, certificate=None, segments_max=4096,
                 far=None):
        self.centerlines = [np.asarray(c, np.float64) for c in centerlines]
        self.inner_radii = np.asarray(inner_radii, np.float64).reshape(-1)
        self.outer_radii = np.asarray(outer_radii, np.float64).reshape(-1)
        if not (len(self.centerlines) == len(self.inner_radii) == len(self.outer_radii)):
            raise ValueError("centerlines, inner_radii and outer_radii must have one entry per strand")
        if np.any(self.outer_radii <= self.inner_radii):
            raise ValueError("every outer radius must exceed its inner radius")
        if any(c.ndim != 2 or c.shape[0] < 2 or c.shape[1] != 3 for c in self.centerlines):
            raise ValueError("every centerline must be (P >= 2, 3)")
        self.cutoff_m = float(cutoff_m)
        self.segments_max = int(segments_max)
        self.certificate = None if certificate is None else dict(certificate)
        if not self.cutoff_m > 0:
            raise ValueError("cutoff_m must be positive")
        self.far = far
        if far is not None:
            if not isinstance(far, FarGrid):
                raise TypeError("far must be a FarGrid (StrandFieldBasis.build_far_grid, or FarGrid.load)")
            if not (0 < far.blend_m < far.near_m <= self.cutoff_m):
                raise ValueError("a far grid's switch needs 0 < blend_m < near_m <= cutoff_m")
        # the radius the closed form is summed within: the switch's reach with a far grid, the cutoff without
        self.gather_radius_m = float(far.near_m) if far is not None else self.cutoff_m
        A, AB, sid = [], [], []
        for k, c in enumerate(self.centerlines):
            A.append(c[:-1]); AB.append(c[1:] - c[:-1]); sid.append(np.full(len(c) - 1, k))
        A = np.vstack(A); AB = np.vstack(AB); sid = np.concatenate(sid)
        self.n_strands = len(self.centerlines); self.n_segments = int(A.shape[0])
        self.domain = (tuple(np.minimum(A, A + AB).min(0) - self.outer_radii.max()), tuple(np.maximum(A, A + AB).max(0) + self.outer_radii.max())) \
            if domain is None else (tuple(np.asarray(domain[0], float)), tuple(np.asarray(domain[1], float)))
        self._A = jnp.asarray(A, jnp.float32); self._AB = jnp.asarray(AB, jnp.float32)
        self._AB2 = jnp.asarray(np.maximum((AB ** 2).sum(1), 1e-30), jnp.float32)
        self._sid = jnp.asarray(sid, jnp.int32)
        self._a = jnp.asarray(self.inner_radii[sid], jnp.float32); self._b = jnp.asarray(self.outer_radii[sid], jnp.float32)
        # the segment grid: cells of the cutoff, each segment in the cells its own box meets, so a point's 27-cell
        # neighbourhood holds every segment within the cutoff of it (a closer segment cannot be two cells away)
        lo = np.minimum(A, A + AB); hi = np.maximum(A, A + AB)
        cs = 1.01 * self.gather_radius_m                         # a hair wider than the reach: float32 cell edges
        self._gmin = lo.min(0) - cs
        dims = np.maximum(1, np.ceil((hi.max(0) + cs - self._gmin) / cs).astype(int))
        loc = np.clip(np.floor((lo - self._gmin) / cs).astype(int), 0, dims - 1)
        hic = np.clip(np.floor((hi - self._gmin) / cs).astype(int), 0, dims - 1)
        cell, ROW, self._cap, _, _ = bucket_occupied_by_bbox(loc, hic, dims, None)
        self._OCCUPIED_ROWS = jnp.asarray(cell, jnp.int32)
        self._ROW = jnp.asarray(ROW, jnp.int32)
        self._dims = tuple(int(x) for x in dims)
        self._dims_arr = jnp.asarray(self._dims, jnp.int32); self._GMIN = jnp.asarray(self._gmin, jnp.float32)
        self._CS = jnp.float32(cs)
        self._OFF = jnp.asarray(NEIGHBOUR_OFFSETS)
        self._mean = self._domain_mean()
        self._batch = None
        #: the device tables every jitted program reads, passed as arguments at every call (never captured: a
        #: program per shape that embedded them held a copy each on the host and in the runtime; the 1.7 GB far
        #: grid as a captured constant made a walk with the grid slower than one without)
        self.TABLES = ("_A", "_AB", "_AB2", "_a", "_b", "_sid", "_OCCUPIED_ROWS", "_ROW") + (("_FAR",) if far is not None else ())
        if far is not None:                                      # the far grid on the device as STORED (float16 halves the
            self._FAR = jnp.asarray(np.asarray(far.values))      # traffic of the 64-tap read)
            self._FAR_O = jnp.asarray(np.asarray(far.origin_m, np.float32)); self._FAR_H = jnp.float32(far.spacing_m)
            self._FAR_N = jnp.asarray(np.asarray(far.shape, np.int32))
        logging.getLogger("dmipy_sim").info("StrandFieldBasis: %d strands, %d segments, cutoff %.1f um, grid %s, up to %d segments per cell "
                                            "(%d candidates per point), closed form on the nearest %d",
                                            self.n_strands, self.n_segments, self.cutoff_m * 1e6, self._dims, self._cap,
                                            27 * self._cap, min(self.segments_max + 1, 27 * self._cap))

    # ------------------------------------------------------------------ the mean over the domain (closed form)
    def _domain_mean(self):
        """The 12 channels averaged over the domain: per strand, its length inside the domain times the uniform
        parts of its lumen and sheath fields (the cos 2 alpha terms average to zero around every strand)."""
        lo, hi = np.asarray(self.domain[0]), np.asarray(self.domain[1])
        V = float(np.prod(hi - lo))
        mean = np.zeros(12)
        for c, a, b in zip(self.centerlines, self.inner_radii, self.outer_radii):
            seg = c[1:] - c[:-1]; L = np.linalg.norm(seg, axis=1)
            w = _length_inside(c[:-1], seg, lo, hi)                                    # per segment, the length in the box
            keep = w > 0
            if not keep.any():
                continue
            u = seg[keep] / L[keep][:, None]; w = w[keep]
            UU = np.einsum("k,ki,kj->ij", w, u, u); Pt = np.eye(3) * w.sum() - UU              # length-weighted
            sym6 = lambda M: np.array([M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[0, 2], M[1, 2]])
            sym5 = lambda M: np.array([M[0, 0], M[1, 1], M[0, 1], M[0, 2], M[1, 2]])
            f_l = np.pi * a ** 2 / V; f_s = np.pi * (b ** 2 - a ** 2) / V
            mean[0] += f_s * w.sum() / 3.0
            mean[1:6] += f_s * 0.5 * sym5(Pt)
            mean[6:12] += f_l * 0.5 * np.log(b / a) * sym6(Pt) + f_s * ((0.5 * annulus_mean_log(a, b) - 5.0 / 18.0) * sym6(Pt) - sym6(UU) / 9.0)
        return mean

    @property
    def mean(self):
        """The 12-channel domain mean that :meth:`channels` subtracts."""
        return self._mean.copy()

    channel_names = CHANNEL_NAMES

    @property
    def meta(self):
        """What a pack records about this field source (JSON-ready)."""
        return dict(kind="strand_superposition", cutoff_m=self.cutoff_m, segments_max=self.segments_max, n_strands=self.n_strands,
                    n_segments=self.n_segments, domain=[list(map(float, self.domain[0])), list(map(float, self.domain[1]))],
                    channels=list(CHANNEL_NAMES), mean_subtracted=True, certificate=self.certificate,
                    far_grid=(None if self.far is None else self.far.meta))

    # ------------------------------------------------------------------ evaluation
    def within_device(self, *, radius_m=None, k=None):
        """The jitted, vmapped ``p -> (segments (k,), keep (k,), n_within)``: for a point, the segments within
        ``radius_m`` of it (the cutoff by default; a walk gathers with a margin and reuses the list over several
        read intervals, masking by the true distance when it evaluates) -- global segment indices, the nearest ``k``
        of them by distance (``segments_max + 1`` by default) with ``keep`` marking the real entries, and how many
        segments were within the radius (more than ``k``: the list is short). The radius must not exceed the grid's
        reach (the cutoff the grid was built for, plus a cell). What a walk gathers and evaluates the field against
        at every round (:mod:`dmipy_sim.engine.adaptive`)."""
        radius = float(self.gather_radius_m if radius_m is None else radius_m)
        if radius > 2.0 * self.gather_radius_m:
            raise ValueError(f"radius_m={radius * 1e6:.0f} um is beyond what the {self.gather_radius_m * 1e6:.0f} um grid gathers (a cell)")
        k_max = int(min(self.segments_max + 1 if k is None else int(k), 27 * self._cap))
        cache = getattr(self, "_within_batches", None)
        if cache is None:
            cache = self._within_batches = {}
        f = cache.get((radius, k_max))
        if f is None:
            OFF, GMIN, CS, dims_arr = self._OFF, self._GMIN, self._CS, self._dims_arr
            cutoff = jnp.float32(radius)

            def one(p):
                A, AB, AB2, ROWS, ROW = self._A, self._AB, self._AB2, self._OCCUPIED_ROWS, self._ROW  # read at the trace: arguments
                cand, valid = gather(ROWS, ROW, OFF, GMIN, CS, dims_arr, p)
                raw = jnp.where(valid, cand, -1)
                # a segment crossing several of the 27 cells is gathered once per cell: keep one copy (the padding,
                # -1, sorts first and is never valid, so a real segment is never taken for its duplicate)
                order = jnp.argsort(raw); rs = raw[order]
                dup = jnp.zeros_like(valid).at[order[1:]].set(rs[1:] == rs[:-1])
                As = A[cand]; ABs = AB[cand]
                t = jnp.clip(((p[None, :] - As) * ABs).sum(1) / AB2[cand], 0.0, 1.0)
                d = jnp.linalg.norm(p[None, :] - (As + t[:, None] * ABs), axis=1)
                near = valid & ~dup & (d < cutoff)
                _, pick = jax.lax.top_k(jnp.where(near, -d, -jnp.inf), k_max)
                return cand[pick], near[pick], near.sum()
            f = cache[(radius, k_max)] = jit_with_tables(self, self.TABLES, jax.vmap(one))
        return f

    def _switch(self, d):
        """The far switch ``S(d)`` of the split: 0 within ``near_m - blend_m`` of a strand, 1 beyond ``near_m``, a cubic
        smoothstep between (jnp)."""
        x = jnp.clip((d - jnp.float32(self.far.near_m - self.far.blend_m)) / jnp.float32(self.far.blend_m), 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def _far_at(self, p):
        """Tricubic (Catmull-Rom) read of the far grid at ``p`` (jnp, one point): the far part carries the 1/r^2
        tails of the strands beyond the switch, whose curvature a trilinear read resolves only at a spacing far below
        the switch radius; the cubic's error falls as the fourth power of spacing over radius. Border nodes repeat."""
        g = (p - self._FAR_O) / self._FAR_H
        i0 = jnp.floor(g).astype(jnp.int32)
        f = g - i0.astype(jnp.float32)

        def cr(t):                                   # Catmull-Rom weights for the nodes i0-1, i0, i0+1, i0+2
            t2 = t * t; t3 = t2 * t
            return jnp.stack([-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2])
        wx, wy, wz = cr(f[0]), cr(f[1]), cr(f[2])
        ix = jnp.clip(i0[0] + jnp.arange(-1, 3), 0, self._FAR_N[0] - 1)
        iy = jnp.clip(i0[1] + jnp.arange(-1, 3), 0, self._FAR_N[1] - 1)
        iz = jnp.clip(i0[2] + jnp.arange(-1, 3), 0, self._FAR_N[2] - 1)
        cube = self._FAR[ix[:, None, None], iy[None, :, None], iz[None, None, :]].astype(jnp.float32)   # (4, 4, 4, 12)
        return jnp.einsum("a,b,c,abcd->d", wx, wy, wz, cube)

    def _segment(self, p, seg):
        """The segments ``seg`` ``(k,)`` at ``p``: each its exact field as a finite segment of the cylinder seen from
        outside the sheath (:func:`segment_basis`: the dipole kernel integrated along it, continued at the surface
        within the sheath's radius), its infinite cylinder's whole basis (the interior formulas inside: what the
        nearest segment carries within the gate), and the distance from ``p`` to it (to the capsule, what the
        cutoff and the switch measure): ``(K (k, 12), C_inf (k, 12), d (k,))``."""
        A, AB, AB2, ra, rb = self._A, self._AB, self._AB2, self._a, self._b
        As = A[seg]; ABs = AB[seg]
        L = jnp.sqrt(AB2[seg]); u = ABs / L[:, None]
        q = p[None, :] - As
        zA = (q * u).sum(1)                                        # the point's axial coordinate from the segment's start
        rv = q - zA[:, None] * u
        t = jnp.clip(zA / L, 0.0, 1.0)
        d = jnp.linalg.norm(q - t[:, None] * ABs, axis=1)
        K = segment_basis(rv, u, -zA, L - zA, ra[seg], rb[seg])   # the ends at -zA and L - zA from the foot
        return K, hollow_cylinder_basis(rv, u, ra[seg], rb[seg]), d

    def _segment_far(self, p, seg):
        """The segments ``seg`` at ``p`` for the far part: the exact segment field alone and the distance."""
        K, _, d = self._segment(p, seg)
        return K, d

    def _channels_kernel(self, weight, *, gate=True):
        """``(p, segments, keep) -> (12,)`` summing the kept segments within the gather radius with ``weight(d)``
        (``d`` the distance to the segment): the whole field, the near part ``1 - S``, or the far part ``S``. Every
        segment's term is its exact field (:meth:`_segment`); with ``gate``, the nearest strand's own terms are replaced
        by its nearest segment's whole cylinder within the gate (``NEAREST_GATE_RADII``; at a tie, the lower segment
        index), the only local terms there are (membership, not a field: ``tr M_P = 3 iso_local`` holds, ``iso_P_zz`` being formed from it); the far
        part carries no local term (the gate ends before the switch starts)."""
        reach = jnp.float32(self.gather_radius_m); n_seg = self.n_segments
        g_w = jnp.float32(self.NEAREST_GATE_RADII); tie = jnp.float32(1e-6 * self.gather_radius_m)   # float32 rounding

        def one(p, seg, keep):
            if not gate:                                                            # the far part: the segment fields alone
                K, d = self._segment_far(p, seg)
                return (K * ((keep & (d < reach)) * weight(d))[:, None]).sum(0)
            sid = self._sid; rb = self._b                                           # read at the trace: arguments
            K, C, d = self._segment(p, seg)
            within = keep & (d < reach)
            out = (K * (within * weight(d))[:, None]).sum(0)
            dm = jnp.where(within, d, jnp.inf); d1 = dm.min()
            s1 = jnp.where(within & (d <= d1 + tie), seg, n_seg).min(); i1 = jnp.argmax(seg == s1)
            own = within & (sid[seg] == sid[s1])
            x = jnp.clip((d1 - rb[s1]) / (g_w * rb[s1]), 0.0, 1.0); g = x * x * (3.0 - 2.0 * x)
            g = jnp.where(jnp.isfinite(d1), g, 1.0)                                 # nothing within reach: no gate
            return out + (1.0 - g) * (C[i1] - (K * own[:, None]).sum(0))
        return one

    def channels_at_device(self):
        """The jitted, vmapped ``(p, segments, keep) -> (12,)``: the bare channels at ``p`` from the given segments
        (each its exact segment field, the radial vector taken at ``p``), summed
        over the kept ones within the gather radius of ``p`` (a list gathered with a margin is masked here); with a far
        grid, the near part ``(1 - S)`` of those plus the grid's far part at ``p``. No mean is subtracted here."""
        f = getattr(self, "_channels_at_batch", None)
        if f is None:
            if self.far is None:
                f = self._channels_at_batch = jit_with_tables(self, self.TABLES, jax.vmap(self._channels_kernel(lambda d: 1.0)))
            else:
                near = self._channels_kernel(lambda d: 1.0 - self._switch(d)); far_at = self._far_at
                f = self._channels_at_batch = jit_with_tables(self, self.TABLES, jax.vmap(lambda p, seg, keep: near(p, seg, keep) + far_at(p)))
        return f

    def far_channels_at_device(self, near_m, blend_m):
        """The jitted, vmapped far part ``S``-weighted superposition at a point, from a basis WITHOUT a far grid (the
        full cutoff gathered): what :meth:`build_far_grid` tabulates."""
        if self.far is not None:
            raise ValueError("the far part is built from the plain superposition: a basis without a far grid")
        n0, b0 = jnp.float32(near_m - blend_m), jnp.float32(blend_m)

        def S(d):
            x = jnp.clip((d - n0) / b0, 0.0, 1.0)
            return x * x * (3.0 - 2.0 * x)
        return jit_with_tables(self, self.TABLES, jax.vmap(self._channels_kernel(S, gate=False)))

    #: within a strand's outer tube and this many outer radii beyond it, the strand's field is its nearest segment's
    #: infinite cylinder alone (the swept tube's own lumen and sheath: a sum of segment fields at a joint classifies
    #: a sheath point by the other segment's cylinder too, and smeared the sheath's own term by 13 % of itself on a
    #: 20-degree joint); the sum of segment fields takes over across the gate (a cubic smoothstep), so that
    #: beyond it -- where the far grid reads -- the field is continuous. Measured against the k-space route on a
    #: 20-degree joint: 5.0 % of the component's maximum in the lumen, 3.6 % in the sheath, 0.8 % within three radii
    #: outside, 0.7 % beyond (the nearest segment alone everywhere: 4.8 / 3.5 / 1.4 / 0.9; a 54-degree joint: 8.9 /
    #: 8.4 / 3.6 / 0.6 against 9.0 / 9.3 / 4.6 / 1.4)
    NEAREST_GATE_RADII = 1.0
    #: segments per block of the all-segments far kernel: the block's terms are what a chunk of points holds at once
    FAR_BLOCK = 4096

    def build_far_grid(self, spacing_m, near_m, *, blend_m=None, dtype=np.float16, chunk=None, all_strands=False):
        """The :class:`FarGrid` of this substrate at ``spacing_m`` over the domain: the ``S``-weighted superposition
        (``near_m``, ``blend_m`` default ``2 spacing_m``) at every node, summed to this basis's cutoff. The switch
        must start beyond the nearest-segment gate of the largest sheath plus two cells (refused otherwise: the
        sheath surface and the nearest segment's jump at a joint are discontinuities no grid reads); beyond it the
        far part is the finite-line sum's 1/r^2 tails, continuous, and the tricubic read is good to a percent at a
        spacing of a third of the switch's start. ``all_strands`` sums every strand at every node (no
        cutoff: the exact far part, so the truncation certificate is moot; ``chunk x FAR_BLOCK`` terms of device
        memory at a time). A one-off per substrate (DiSCo at 2.5 um: 64M nodes; hours on a GH200)."""
        with Run("build_far_grid", params=dict(spacing_m=float(spacing_m), near_m=float(near_m), blend_m=blend_m, all_strands=bool(all_strands),
                                            n_strands=self.n_strands, n_segments=self.n_segments)) as run:
            if self.far is not None:
                raise ValueError("build the far grid from the plain superposition (a basis without a far grid)")
            h = float(spacing_m); near = float(near_m); blend = float(2.0 * h if blend_m is None else blend_m)
            if not (0 < blend < near <= self.cutoff_m):
                raise ValueError("need 0 < blend_m < near_m <= cutoff_m")
            r_min = (1.0 + self.NEAREST_GATE_RADII) * float(self.outer_radii.max()) + 2.0 * h
            if near - blend < r_min:
                raise ValueError(f"the switch starts at {(near - blend) * 1e6:.1f} um; it must start beyond the largest sheath's nearest-segment "
                                 f"gate plus two cells ({r_min * 1e6:.1f} um), or the far part carries discontinuities no grid reads")
            lo, hi = np.asarray(self.domain[0], float), np.asarray(self.domain[1], float)
            n = np.maximum(2, np.ceil((hi - lo) / h - 1e-6).astype(int) + 1)      # the nodes cover the domain (a divisible extent exactly)
            origin = lo
            ijk = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
            P = (origin[None, :] + ijk * h).astype(np.float32)
            out = np.empty((P.shape[0], 12), np.float32)
            log = logging.getLogger("dmipy_sim")
            if all_strands:                                          # every strand, no cutoff: the exact far part
                at_all = self.far_channels_all_device(near, blend)
                chunk = int(chunk or 1024)
                log.info("StrandFieldBasis.build_far_grid: %d nodes at %.2f um (near %.1f um, blend %.1f um), every strand, chunks of %d",
                         P.shape[0], h * 1e6, near * 1e6, blend * 1e6, chunk)
                for i, _e in run.batches(P.shape[0], chunk, unit="nodes"):
                    Pc = P[i:i + chunk]; m = Pc.shape[0]
                    if m < chunk:
                        Pc = np.concatenate([Pc, np.repeat(Pc[-1:], chunk - m, axis=0)])
                    out[i:i + m] = np.asarray(at_all(jnp.asarray(Pc)))[:m]
                cutoff = float(np.linalg.norm(hi - lo))                 # what it summed to: the whole domain
            else:
                within = self.within_device(); at = self.far_channels_at_device(near, blend)
                if chunk is None:
                    k_max = min(self.segments_max + 1, 27 * self._cap)
                    chunk = max(64, int(2e9 // max(27 * self._cap * 48 + k_max * 9 * 4 * 24, 1)))
                log.info("StrandFieldBasis.build_far_grid: %d nodes at %.2f um (near %.1f um, blend %.1f um) in chunks of %d",
                         P.shape[0], h * 1e6, near * 1e6, blend * 1e6, chunk)
                for i, _e in run.batches(P.shape[0], chunk, unit="nodes"):
                    Pc = P[i:i + chunk]; m = Pc.shape[0]
                    if m < chunk:
                        Pc = np.concatenate([Pc, np.repeat(Pc[-1:], chunk - m, axis=0)])
                    Pd = jnp.asarray(Pc)
                    seg, keep, cnt = within(Pd)
                    if int(np.asarray(cnt)[:m].max()) > self.segments_max:
                        raise ValueError(f"a node has more than segments_max={self.segments_max} segments within the cutoff")
                    out[i:i + m] = np.asarray(at(Pd, seg, keep))[:m]
                cutoff = self.cutoff_m
            values = out.reshape(tuple(n) + (12,)).astype(dtype)
            return FarGrid(tuple(float(x) for x in origin), h, values, near, blend, cutoff)

    def far_channels_all_device(self, near_m, blend_m):
        """The jitted far part at a chunk of points summed over EVERY segment (no cutoff, no gather): ``(chunk, 3)
        -> (chunk, 12)``, the segments taken in blocks of ``FAR_BLOCK`` so the device holds ``chunk x FAR_BLOCK``
        terms at a time; what the exact far grid is built with."""
        n_seg = self.n_segments; blk = int(self.FAR_BLOCK); n_blk = -(-n_seg // blk)
        idx = np.arange(n_blk * blk); msk = idx < n_seg; idx = np.where(msk, idx, 0)
        IDX = jnp.asarray(idx.reshape(n_blk, blk), jnp.int32); MSK = jnp.asarray(msk.reshape(n_blk, blk), jnp.float32)
        n0, b0 = jnp.float32(near_m - blend_m), jnp.float32(blend_m)

        def one(p):
            def block(args):
                seg, m = args
                K, d = self._segment_far(p, seg)                                      # the exact segment fields: no local term
                x = jnp.clip((d - n0) / b0, 0.0, 1.0); S = x * x * (3.0 - 2.0 * x)
                return (K * (S * m)[:, None]).sum(0)
            return jax.lax.map(block, (IDX, MSK)).sum(0)
        return jit_with_tables(self, self.TABLES, jax.vmap(one))

    def with_far(self, far):
        """The same strands read through ``far`` (a :class:`FarGrid` built for this substrate at this cutoff): the
        closed form within ``far.near_m`` of a point, the grid beyond."""
        if abs(float(far.cutoff_m) - self.cutoff_m) > 1e-12 * self.cutoff_m:
            raise ValueError(f"the far grid was built to a {far.cutoff_m * 1e6:.0f} um cutoff, this basis has {self.cutoff_m * 1e6:.0f} um")
        return StrandFieldBasis(self.centerlines, self.inner_radii, self.outer_radii, cutoff_m=self.cutoff_m, domain=self.domain,
                                certificate=self.certificate, segments_max=self.segments_max, far=far)

    def _build(self):
        within = self.within_device(); at = self.channels_at_device()

        def batch(P):                                            # not jitted as a whole: the far grid stays an argument
            seg, keep, n = within(P)
            return at(P, seg, keep), n
        return batch

    def channels(self, points, *, chunk=None):
        """``(n, 12)`` channels at ``points`` ``(n, 3)`` (metres), domain mean subtracted."""
        P = np.asarray(points, np.float32).reshape(-1, 3)
        if self._batch is None:
            self._batch = self._build()
        if chunk is None:                                       # ~2 GB of device arrays per chunk: the candidates'
            k_max = min(self.segments_max + 1, 27 * self._cap)  # distances and the closed form
            chunk = max(64, int(2e9 // max(27 * self._cap * 48 + k_max * 9 * 4 * 24, 1)))
        out = np.empty((P.shape[0], 12), np.float64)
        logging.getLogger("dmipy_sim").debug("StrandFieldBasis.channels: %d points in chunks of %d", P.shape[0], chunk)
        for i in range(0, P.shape[0], chunk):
            Pc = P[i:i + chunk]; m = Pc.shape[0]
            if m < chunk:                                        # one static shape per basis: the tail is padded
                Pc = np.concatenate([Pc, np.repeat(Pc[-1:], chunk - m, axis=0)])
            c, n = self._batch(jnp.asarray(Pc))
            n = np.asarray(n)[:m]
            if (n > self.segments_max).any():
                raise ValueError(f"{int((n > self.segments_max).sum())} point(s) have more than segments_max={self.segments_max} "
                                 f"segments within the {self.cutoff_m * 1e6:.0f} um cutoff; raise segments_max= (or lower the cutoff)")
            out[i:i + m] = np.asarray(c, np.float64)[:m]
        return out - self._mean[None, :]

    def field(self, points, b0_dir, *, B0, chi_iso=0.0, chi_aniso=0.0):
        """``dB`` (Tesla) at ``points`` for one configuration."""
        return contract(self.channels(points), b0_dir, B0=B0, chi_iso=chi_iso, chi_aniso=chi_aniso)

    def with_cutoff(self, cutoff_m, *, certificate=None):
        """The same strands at another cutoff (``certificate`` records how that cutoff was chosen)."""
        return StrandFieldBasis(self.centerlines, self.inner_radii, self.outer_radii, cutoff_m=cutoff_m, domain=self.domain,
                                certificate=certificate, segments_max=self.segments_max,
                                far=(self.far if (self.far is not None and abs(float(cutoff_m) - self.cutoff_m) < 1e-12 * self.cutoff_m) else None))

    def cutoff_error(self, points):
        """The relative rms change of the channels at ``points`` when the cutoff doubles, per group:
        ``{"iso": ..., "aniso": ...}`` -- what the truncation costs on this substrate at these points. A producer
        doubles the cutoff until it is under its tolerance."""
        c1 = self.channels(points); c2 = self.with_cutoff(2.0 * self.cutoff_m).channels(points)
        d = (c1 - c2) - (c1 - c2).mean(0); r = c2 - c2.mean(0)
        rel = lambda sl: float(np.sqrt((d[:, sl] ** 2).sum() / max((r[:, sl] ** 2).sum(), 1e-300)))
        return {"iso": rel(slice(0, 6)), "aniso": rel(slice(6, 12))}
