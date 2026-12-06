"""The field of a closed-form source split into source groups: a group map (one label in ``[0, G)`` per source
cylinder, in the field's source order) and the read that returns, at one position, each group's share of the field
the walk's own read returns in total.

The total field at a point is a sum over sources (:class:`~dmipy_sim.fields.hollow_cylinder.HollowCylinderField`:
per source its closed form at its nearest image plus the lattice tail of its other images), so a partition of the
sources partitions the field: ``F(r) = sum_g F_g(r)`` exactly in real arithmetic, and in floating point to the
rounding of two different summation orders. A walk given a :class:`FieldGroups` (``_walk_geometry(field_groups=)``)
reads both at every read instant and accumulates the groups' trapezoids onto the same cosine modes as the total, in
the same kernel pass; the total's own read and accumulation are the program without a map, untouched.

Only the exact read of a :class:`HollowCylinderField` is split here: the near / far read sums the far cylinders into
one series per cell, which would need one series per group (refused by name), and a raster (``FieldGrid``) has no
sources left to split (refused by name)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FieldGroups:
    """A group map: ``labels`` ``(n_sources,)`` int, one label in ``[0, G)`` per source of the field basis, in its
    source order (a :class:`HollowCylinderField` of a packed cell: its sheathed cylinders in the cell's object order;
    a plain cylinder is no source and carries no label); ``G`` the number of groups (a group may be empty)."""
    labels: np.ndarray
    G: int

    def __post_init__(self):
        lab = np.asarray(self.labels)
        if lab.ndim != 1 or lab.size == 0 or not np.issubdtype(lab.dtype, np.integer):
            raise ValueError(f"FieldGroups.labels is a non-empty 1-D integer array (one label per source), got "
                             f"{lab.dtype} of shape {lab.shape}")
        G = int(self.G)
        if G < 1 or G != self.G:
            raise ValueError(f"FieldGroups.G is a positive integer, got {self.G!r}")
        if lab.min() < 0 or lab.max() >= G:
            raise ValueError(f"FieldGroups: every label is in [0, {G}); got [{int(lab.min())}, {int(lab.max())}]")
        lab = np.ascontiguousarray(lab, np.int32)
        lab.flags.writeable = False
        object.__setattr__(self, "labels", lab)
        object.__setattr__(self, "G", G)

    @property
    def sha256(self):
        """The map's binding digest: sha256 of ``G`` as little-endian int32 then the labels as little-endian int32."""
        from hashlib import sha256
        return sha256(np.int32(self.G).astype("<i4").tobytes() + self.labels.astype("<i4").tobytes()).hexdigest()

    @property
    def record(self):
        """What a walk records about the map (JSON-ready)."""
        return dict(G=int(self.G), n_sources=int(self.labels.size), sha256=self.sha256,
                    counts=np.bincount(self.labels, minlength=self.G).tolist())

    def check_basis(self, field_basis):
        """Refuse by name a basis this map cannot split: not a :class:`HollowCylinderField`, its near / far read, or
        a source count other than the map's."""
        from .hollow_cylinder import HollowCylinderField
        if not isinstance(field_basis, HollowCylinderField):
            raise ValueError(f"field_groups: the field is split per source group only for a closed-form "
                             f"HollowCylinderField, whose sources the read sums; a {type(field_basis).__name__} has no "
                             f"sources left to split")
        if field_basis.read != "exact":
            raise ValueError("field_groups: the near / far read sums the far cylinders into one series per cell; a split "
                             "needs one series per group, which this revision does not build. Read the field with "
                             "read='exact'")
        n = int(field_basis.centers.shape[0])
        if self.labels.size != n:
            raise ValueError(f"field_groups: the map has {self.labels.size} labels and the field {n} source cylinders; "
                             f"one label per source, in the field's source order")


def group_device_read(field_basis, groups, dtype=None):
    """``(arrays, read, key)`` like :meth:`HollowCylinderField.device_read`, the read returning ``(G, 12)``: each
    group's share of the exact read at one position (traceable, elementwise; the groups summed by a mask, no matmul
    touches a position). The total of these is the exact read's value to the rounding of the summation order."""
    import jax
    import jax.numpy as jnp
    from dmipy_analytic.jax.fields import hollow_cylinder_basis
    from .hollow_cylinder import lattice_regular_part
    groups.check_basis(field_basis)
    dtype = jnp.dtype(jnp.float32 if dtype is None else dtype)
    f = field_basis
    w = f.outer_radii ** 2 - f.inner_radii ** 2
    periodic = f.L is not None
    onehot = groups.labels[None, :] == np.arange(groups.G)[:, None]                 # (G, N) bool
    arrays = (jnp.asarray(f.centers, dtype), jnp.asarray(f.inner_radii, dtype), jnp.asarray(f.outer_radii, dtype),
              jnp.asarray(-0.5 * w, dtype), jnp.asarray(w / 12.0, dtype), jnp.asarray(f.L if periodic else 0.0, dtype),
              jnp.asarray(onehot))

    def read(arrays, r):
        c, a, b, tP, tA, L, oh = arrays
        r = jnp.asarray(r).astype(c.dtype)
        d = r[:2][None, :] - c
        if periodic:
            d = ((d + 0.5 * L) % L) - 0.5 * L                              # (N, 2): each source's nearest image
        rho_vec = jnp.concatenate([d, jnp.zeros_like(d[:, :1])], axis=-1)
        u = jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], c.dtype), rho_vec.shape)
        per = hollow_cylinder_basis(rho_vec, u, a, b)                      # (N, 12): each source's closed form
        if periodic:
            W = lattice_regular_part(jax.lax.complex(d[:, 0], d[:, 1]), L)
            pr, pi_, ar, ai = tP * W.real, tP * W.imag, tA * W.real, tA * W.imag
            z0 = jnp.zeros_like(pr)
            per = per + jnp.stack([z0, pr, -pr, -pi_, z0, z0, ar, -ar, z0, -ai, z0, z0], axis=-1)
        return jnp.sum(jnp.where(oh[:, :, None], per[None, :, :], jnp.zeros((), c.dtype)), axis=1)   # (G, 12)
    key = ("hollow_cylinder groups", f.centers.shape[0], f.summation, dtype.name, int(groups.G), groups.sha256)
    return arrays, read, key
