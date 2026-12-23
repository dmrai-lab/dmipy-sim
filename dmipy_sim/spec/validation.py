"""Producer constraints on substrate specs."""

import numpy as np
from dmipy_replay.spec.substrate import Domain, SpecError, SubstrateSpec, Wall


def validate(spec: SubstrateSpec) -> SubstrateSpec:
    """Validate a substrate spec and return it, refusing mixed lumen pool spellings and overlapping packed objects."""
    spec.validate()
    names = {p.name for p in spec.pools}
    split = names.intersection(("intra_sealed", "intra_exchanging"))
    if "intra" in names and split:
        raise SpecError(f"pool 'intra' cannot be combined with split lumen pools {sorted(split)!r}")
    _refuse_overlapping_objects(spec)
    return spec


def check_packing_fraction(declared: float, actual: float) -> None:
    """Refuse a declared dimensionless fraction different from the packed objects' measure."""
    if not np.isclose(declared, actual, rtol=1e-12, atol=0.0):
        raise SpecError(f"packing_fraction {declared:.16g} disagrees with the objects' fraction {actual:.16g}")


def packed_periods(domain: Domain, kind: str) -> np.ndarray:
    """Side lengths in metres of a centred packed domain, with the cylinder axis open."""
    boundary = ["periodic", "periodic", "open"] if kind == "cylinder" else ["periodic"] * 3
    if list(domain.boundary) != boundary:
        raise SpecError(f"packed {kind} domain.boundary must be {boundary!r}")
    dim = 2 if kind == "cylinder" else 3
    lo = np.asarray(domain.box_min[:dim], float)
    hi = np.asarray(domain.box_max[:dim], float)
    if np.any(lo != -hi):
        raise SpecError(f"packed {kind} domain.box_min and domain.box_max must centre the periodic axes at zero")
    return hi - lo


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
    groups: dict[tuple[str, int | None], list[Wall]] = {}
    for w in walls:
        groups.setdefault((w.surface.kind, w.outside_pool), []).append(w)
    for (kind, _outside), ws in groups.items():
        centers = np.concatenate([np.asarray(w.surface.instances["centers"], float) for w in ws])
        radii = np.concatenate([np.asarray(w.surface.instances["radii"], float).ravel() for w in ws])
        if kind == "cylinder":
            centers = centers[:, :2]    # the cross-section plane, as the packed constructors read it
        names = [f"wall {w.name!r} object {i}" for w in ws for i in range(len(w.surface.instances["radii"]))]
        periods = packed_periods(spec.domain, kind)
        try:
            check_packed_gaps(f"spec {spec.id!r}", centers, radii, periods, names=names,
                              hint="Move the centres of the named objects apart or shrink their radii in the spec, "
                                   "or regenerate the cell with packed_request.")
        except ValueError as e:
            raise SpecError(str(e)) from e
        request = spec.request
        generator = request.get("generator") if request is not None else None
        if generator and generator.get("name") == "dmipy_sim.spec.producers.stated_pack":
            declared = request["packing_fraction"]
            if declared is not None:
                dim = len(periods)
                measure = np.pi * np.sum(radii ** 2) if dim == 2 else (4.0 / 3.0) * np.pi * np.sum(radii ** 3)
                check_packing_fraction(float(declared), float(measure / np.prod(periods)))
