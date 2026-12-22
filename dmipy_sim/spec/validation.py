"""Producer constraints on substrate specs."""

import numpy as np
from dmipy_replay.spec.substrate import SpecError, SubstrateSpec, Wall


def validate(spec: SubstrateSpec) -> SubstrateSpec:
    """Validate a substrate spec and return it, refusing mixed lumen pool spellings and overlapping packed objects."""
    spec.validate()
    names = {p.name for p in spec.pools}
    split = names.intersection(("intra_sealed", "intra_exchanging"))
    if "intra" in names and split:
        raise SpecError(f"pool 'intra' cannot be combined with split lumen pools {sorted(split)!r}")
    _refuse_overlapping_objects(spec)
    return spec


def _refuse_overlapping_objects(spec: SubstrateSpec) -> None:
    """Refuse, by name, a spec whose stated packed objects overlap, wherever the cell enters through a spec.

    Objects sharing a surface kind and an outside pool are checked together.
    The sheath and bare membrane tables of a mixed cell both bound the extra
    pool, while an axolemma bounds the sheath pool. Sphere unions have their
    own surface kind. Sub-resolution gaps are reported when the geometry is built.
    """
    from ..geometry.packing import check_packed_gaps
    walls = [w for w in spec.walls
             if w.surface.instances and w.surface.kind in ("cylinder", "sphere")]
    if not walls:
        return
    L = float(spec.domain.box_max[0] - spec.domain.box_min[0])
    groups: dict[tuple[str, int | None], list[Wall]] = {}
    for w in walls:
        groups.setdefault((w.surface.kind, w.outside_pool), []).append(w)
    for (kind, _outside), ws in groups.items():
        centers = np.concatenate([np.asarray(w.surface.instances["centers"], float) for w in ws])
        radii = np.concatenate([np.asarray(w.surface.instances["radii"], float).ravel() for w in ws])
        if kind == "cylinder":
            centers = centers[:, :2]    # the cross-section plane, as the packed constructors read it
        names = [f"wall {w.name!r} object {i}" for w in ws for i in range(len(w.surface.instances["radii"]))]
        try:
            check_packed_gaps(f"spec {spec.id!r}", centers, radii, L, names=names)
        except ValueError as e:
            raise SpecError(str(e)) from e
