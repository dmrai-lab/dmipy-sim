"""Build and verify reusable wheels from exact Git commits.

Build takes NAME=HTTPS_GIT_URL@COMMIT arguments. Install and verify take
NAME=COMMIT arguments. With --resolve, install resolves optional extras via
the package index. Otherwise install only uses the verified local wheels.
"""

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit


MANIFEST = "manifest.json"
FETCH_ATTEMPTS = 3
NAME = r"[a-z0-9]+(?:-[a-z0-9]+)*"
SHA = r"[a-f0-9]{40}"
PACKAGE = re.compile(rf"({NAME})(\[[a-z0-9_-]+(?:,[a-z0-9_-]+)*\])?")
MISSING_REF = re.compile(
    r"not our ref|(?:could not|couldn't) find remote ref|unadvertised object|no such ref",
    re.IGNORECASE,
)
TRANSIENT = re.compile(
    r"returned error: (?:403|408|429|5[0-9]{2})\b|"
    r"could not resolve (?:host|proxy)|failed to connect|connection (?:timed out|reset|refused|closed)|"
    r"operation timed out|network is unreachable|unexpected disconnect|early eof|"
    r"remote end hung up unexpectedly|SSL (?:connect|read) error|"
    r"HTTP/2 stream .* was not closed cleanly",
    re.IGNORECASE,
)


def fetch(name: str, url: str, commit: str, checkout: Path) -> None:
    """Fetch the pinned commit with at most three attempts and check it out."""
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        try:
            result = subprocess.run(
                ["git", "-C", str(checkout), "fetch", "--no-tags", "--depth=1", url, commit],
                capture_output=True, text=True, timeout=90, env=env,
            )
        except subprocess.TimeoutExpired:
            detail = "Git fetch operation timed out"
        else:
            if result.returncode == 0:
                break
            detail = result.stderr.strip()
        if MISSING_REF.search(detail):
            raise ValueError(f"{name}: pinned commit {commit} does not exist: {detail}")
        if not TRANSIENT.search(detail):
            raise ValueError(f"{name}: Git fetch failed for {commit}: {detail}")
        print(f"{name}: Git fetch attempt {attempt}/{FETCH_ATTEMPTS} failed for {commit}: {detail}",
              file=sys.stderr, flush=True)
        if attempt == FETCH_ATTEMPTS:
            raise ValueError(f"the pinned packages could not be fetched: {name} at {commit}")
        time.sleep(2 ** attempt)
    subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise ValueError(f"{name}: fetched {actual}, expected {commit}")


def digest(wheel: Path) -> str:
    """Return the SHA-256 of a wheel archive."""
    sha256 = hashlib.sha256()
    with wheel.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha256.update(chunk)
    return sha256.hexdigest()


def wheel_name_matches(filename: str, name: str) -> bool:
    """Accept an in-directory, platform-independent wheel for this distribution."""
    return filename.startswith(name.replace("-", "_") + "-") and bool(
        re.fullmatch(r"[a-zA-Z0-9_.+-]+-none-any\.whl", filename)
    )


def build(directory: Path, sources: dict[str, tuple[str, str]]) -> None:
    """Build the wheel bundle and write its manifest after all builds succeed."""
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"wheel output directory is not empty: {directory}")
    entries = {}
    with tempfile.TemporaryDirectory(prefix="pinned-packages-") as work:
        for name, (url, commit) in sources.items():
            checkout = Path(work) / name
            fetch(name, url, commit, checkout)
            output = Path(work) / f"{name}-wheels"
            subprocess.run(
                [sys.executable, "-m", "pip", "--disable-pip-version-check", "wheel",
                 "--no-cache-dir", "--no-index", "--no-deps", "--no-build-isolation",
                 "--wheel-dir", str(output), str(checkout)],
                check=True,
            )
            wheels = list(output.glob("*.whl"))
            if len(wheels) != 1 or not wheel_name_matches(wheels[0].name, name):
                raise ValueError(f"{name}: expected one platform-independent wheel at {commit}")
            wheel = wheels[0]
            entries[name] = {"commit": commit, "wheel": wheel.name, "sha256": digest(wheel)}
            shutil.move(wheel, directory / wheel.name)
    (directory / MANIFEST).write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def checked_wheels(directory: Path, pins: dict[str, str]) -> dict[str, tuple[Path, str]]:
    """Return local archive paths and digests for a bundle matching every pin."""
    entries = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or entries.keys() != pins.keys():
        raise ValueError("manifest distributions differ from the requested pins")
    wheels = {}
    for name, commit in pins.items():
        entry = entries[name]
        if entry["commit"] != commit:
            raise ValueError(f"{name}: manifest commit {entry['commit']!r}, expected {commit}")
        filename = entry["wheel"]
        if not wheel_name_matches(filename, name):
            raise ValueError(f"{name}: unexpected wheel filename {filename!r}")
        wheel = directory / filename
        sha256 = digest(wheel)
        if sha256 != entry["sha256"]:
            raise ValueError(f"{name}: wheel SHA-256 mismatch for {filename}")
        wheels[name] = (wheel, sha256)
    return wheels


def verify(wheels: dict[str, tuple[Path, str]], pins: dict[str, str]) -> None:
    """Check that pip recorded the verified wheel archive for each installation."""
    for name, (wheel, sha256) in wheels.items():
        try:
            direct_url = metadata.distribution(name).read_text("direct_url.json")
            origin = json.loads(direct_url) if direct_url is not None else {}
            matches = (origin["url"] == wheel.as_uri()
                       and origin["archive_info"]["hashes"]["sha256"] == sha256)
        except (metadata.PackageNotFoundError, OSError, ValueError, KeyError, TypeError):
            matches = False
        if not matches:
            raise ValueError(f"{name}: installed archive does not match {wheel.name} at {pins[name]}")
        print(f"{name}: verified commit {pins[name]}, wheel SHA-256 {sha256}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run the builder, installer or verifier and name any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "install", "verify"))
    parser.add_argument("--resolve", action="store_true", help="resolve dependencies at install time")
    parser.add_argument("directory", type=Path)
    parser.add_argument("packages", nargs="+")
    args = parser.parse_intermixed_args(argv)
    if args.resolve and args.command != "install":
        parser.error("--resolve is only available for install")
    try:
        pins = {}
        sources = {}
        extras = {}
        for package in args.packages:
            label, _, value = package.partition("=")
            package_match = PACKAGE.fullmatch(label)
            if package_match is None:
                raise ValueError(f"invalid distribution specification: {label!r}")
            name, extra = package_match.groups()
            if name in pins or (extra and not args.resolve):
                raise ValueError(f"{name}: duplicate distribution or extras without --resolve")
            if args.command == "build":
                url, _, value = value.rpartition("@")
                origin = urlsplit(url)
                if origin.scheme != "https" or not origin.hostname or origin.username is not None:
                    raise ValueError(f"{name}: expected an HTTPS Git URL")
                sources[name] = (url, value)
            if not re.fullmatch(SHA, value):
                raise ValueError(f"{name}: expected a full Git commit SHA")
            pins[name] = value
            extras[name] = label
        directory = args.directory.resolve()
        if args.command == "build":
            build(directory, sources)
        else:
            wheels = checked_wheels(directory, pins)
            if args.command == "install":
                options = [] if args.resolve else ["--no-deps", "--no-index", "--force-reinstall"]
                subprocess.run(
                    [sys.executable, "-m", "pip", "--disable-pip-version-check", "install", *options,
                     *(f"{extras[name]} @ {wheel.as_uri()}#sha256={sha256}"
                       for name, (wheel, sha256) in wheels.items())],
                    check=True,
                )
            else:
                verify(wheels, pins)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        failure = "pinned_wheel_build_failed" if args.command == "build" else "pinned_install_mismatch"
        print(f"{failure}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
