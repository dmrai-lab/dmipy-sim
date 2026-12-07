"""Producer constraints on substrate specs."""

from dmipy_replay.spec.substrate import SpecError


def validate(spec):
    """Validate a substrate spec and return it, refusing mixed lumen pool spellings."""
    spec.validate()
    names = {p.name for p in spec.pools}
    split = names.intersection(("intra_sealed", "intra_exchanging"))
    if "intra" in names and split:
        raise SpecError(f"pool 'intra' cannot be combined with split lumen pools {sorted(split)!r}")
    return spec
