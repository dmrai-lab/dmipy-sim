"""Print the salted-hash/1 walk baseline on the recording JAX build and CPU."""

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
        parser.exit(2, "JAX_PLATFORMS must be 'cpu' to record the salted-hash/1 walk baseline\n")

    # The test's own computation, not a copy of it.
    from tests.fields.test_salted_field import salted_hash_1_digests
    from tools.merge_recorded_bits import render_salted_hash_1_baseline

    baseline = {"canary": canary(), "digests": salted_hash_1_digests(), "jax": list(build)}
    sys.stdout.write(render_salted_hash_1_baseline(baseline))


if __name__ == "__main__":
    main()
