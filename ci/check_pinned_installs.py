"""Verify installed Git commits from PEP 610 distribution metadata."""

from importlib import metadata
import json
import re
import sys


def installed_commit(name):
    """Return the recorded Git commit, if the installed distribution has one."""
    try:
        direct_url = metadata.distribution(name).read_text("direct_url.json")
        vcs_info = json.loads(direct_url)["vcs_info"] if direct_url is not None else {}
        if vcs_info.get("vcs") == "git":
            return vcs_info.get("commit_id")
    except (metadata.PackageNotFoundError, OSError, UnicodeError, ValueError,
            KeyError, TypeError, AttributeError):
        return None
    return None


def main(pairs):
    """Check all NAME=COMMIT arguments and report each mismatch."""
    if not pairs:
        print("usage: check_pinned_installs.py NAME=COMMIT [NAME=COMMIT ...]", file=sys.stderr)
        return 2
    failed = False
    for pair in pairs:
        name, _, expected = pair.partition("=")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name) or not re.fullmatch(r"[a-fA-F0-9]{40}", expected):
            print(f"pinned_install_mismatch: {name!r}: expected a distribution name and full Git SHA", file=sys.stderr)
            failed = True
            continue
        actual = installed_commit(name)
        if not isinstance(actual, str) or actual.lower() != expected.lower():
            print(f"pinned_install_mismatch: {name}: expected {expected}, installed Git commit "
                  f"{actual if isinstance(actual, str) else 'unavailable'}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
