"""Print the weighted-field test baseline on the recording JAX build and CPU."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", required=True, help="emit the baseline as JSON on stdout")
    parser.parse_args()

    import jax
    import jaxlib
    from tests.recorded_bits import RECORDED_WITH, canary

    build = (jax.__version__, jaxlib.__version__)
    if build != RECORDED_WITH:
        parser.exit(2, f"jax / jaxlib {build!r} do not match RECORDED_WITH {RECORDED_WITH!r}\n")
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        parser.exit(2, "JAX_PLATFORMS must be 'cpu' to record the weighted field baseline\n")

    from tests.replay.test_weighted_field import (
        VOXEL_CERTIFICATE_KEYS,
        array_digests,
        half_threshold_rows,
        make_pack,
        ordinary,
        threshold_inputs,
    )
    from tools.merge_recorded_bits import render_weighted_field_baseline

    runner_canary = canary()
    walk, env = ordinary()
    observed = array_digests(walk, make_pack(walk, env))
    baseline = {
        "canary": runner_canary,
        "digests": {key: digest for key, digest in observed.items() if key not in VOXEL_CERTIFICATE_KEYS},
        "half_threshold_rows": half_threshold_rows(*threshold_inputs()),
        "jax": list(build),
    }
    sys.stdout.write(render_weighted_field_baseline(baseline))


if __name__ == "__main__":
    main()
