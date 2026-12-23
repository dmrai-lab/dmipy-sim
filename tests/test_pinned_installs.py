"""Offline checks for fetching, building and verifying pinned wheels."""

import hashlib
from importlib import metadata
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
PIN_CHECK = ROOT / "ci" / "check_pinned_installs.py"
NAME = "wheel-probe"
COMMIT = "a" * 40
SECOND_NAME = "second-probe"
SECOND_COMMIT = "b" * 40
REMOTE = "https://example.invalid"
REFUSED = "fatal: unable to access repository: The requested URL returned error: 403"
MISSING = f"fatal: remote error: upload-pack: not our ref {COMMIT}"


@pytest.fixture
def wheel_tool(monkeypatch, tmp_path):
    script = runpy.run_path(str(PIN_CHECK))
    run = subprocess.run
    attempts = []
    replies = iter(())
    delays = []
    bundle = tmp_path / "bundle"

    def run_with_git_stub(command, **kwargs):
        if command[0] != "git":
            return run(command, **kwargs)
        if "fetch" in command:
            attempts.append(command[-1])
            error = next(replies)
            return subprocess.CompletedProcess(command, bool(error), "", error)
        if "checkout" in command:
            # Supply a real buildable source tree for the stubbed Git checkout.
            checkout = Path(command[2])
            checkout.mkdir()
            module = checkout.name.replace("-", "_")
            (checkout / "setup.py").write_text(
                "from setuptools import setup\n"
                f"setup(name={checkout.name!r}, version='1.0', py_modules=[{module!r}])\n"
            )
            (checkout / f"{module}.py").write_text("value = 1\n")
        return subprocess.CompletedProcess(command, 0)

    def simulate(errors):
        nonlocal replies
        replies = iter(errors)

    def git_head(command, *, text):
        assert text and command[0] == "git" and command[-2:] == ["rev-parse", "HEAD"]
        return attempts[-1] + "\n"

    monkeypatch.setattr(subprocess, "run", run_with_git_stub)
    monkeypatch.setattr(script["fetch"].__globals__["time"], "sleep", delays.append)
    monkeypatch.setattr(subprocess, "check_output", git_head)
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_TARGET", str(tmp_path / "installed"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return script["main"], bundle, simulate, attempts, delays


def build(main, bundle, *, both=False):
    sources = [f"{NAME}={REMOTE}/{NAME}.git@{COMMIT}"]
    if both:
        sources.append(f"{SECOND_NAME}={REMOTE}/{SECOND_NAME}.git@{SECOND_COMMIT}")
    return main(["build", str(bundle), *sources])


def test_transient_refusal_then_wheels_install_and_verify(wheel_tool, tmp_path, monkeypatch, capsys):
    main, bundle, simulate, attempts, delays = wheel_tool
    simulate([REFUSED, "", ""])
    assert build(main, bundle, both=True) == 0
    assert attempts == [COMMIT, COMMIT, SECOND_COMMIT]
    assert delays == [2]
    assert len(list(bundle.glob("*.whl"))) == 2

    target = tmp_path / "installed"
    monkeypatch.setenv("PIP_TARGET", str(target))
    monkeypatch.syspath_prepend(str(target))
    pins = [str(bundle), f"{NAME}={COMMIT}", f"{SECOND_NAME}={SECOND_COMMIT}"]
    assert main(["install", *pins]) == 0
    assert main(["verify", *pins]) == 0
    assert f"{NAME}: verified commit {COMMIT}" in capsys.readouterr().out


def test_three_transient_refusals_stop_the_builder(wheel_tool, capsys):
    main, bundle, simulate, attempts, delays = wheel_tool
    simulate([REFUSED] * 4)
    assert build(main, bundle) == 1
    assert attempts == [COMMIT] * 3
    assert delays == [2, 4]
    assert "the pinned packages could not be fetched" in capsys.readouterr().err
    assert not list(bundle.iterdir())


@pytest.mark.parametrize("error", [MISSING, "fatal: invalid refspec"])
def test_permanent_git_failure_is_never_retried(wheel_tool, capsys, error):
    main, bundle, simulate, attempts, delays = wheel_tool
    simulate([error, REFUSED])
    assert build(main, bundle) == 1
    assert attempts == [COMMIT]
    assert delays == []
    stderr = capsys.readouterr().err
    assert NAME in stderr and COMMIT in stderr
    if error == MISSING:
        assert "does not exist" in stderr
    assert not list(bundle.iterdir())


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    directory = tmp_path / "bundle"
    directory.mkdir()
    wheel = directory / "wheel_probe-1.0-py3-none-any.whl"
    content = b"wheel archive bytes"
    wheel.write_bytes(content)
    (directory / "manifest.json").write_text(json.dumps({
        NAME: {"commit": COMMIT, "wheel": wheel.name, "sha256": hashlib.sha256(content).hexdigest()},
    }))

    def unexpected_install(*args, **kwargs):
        pytest.fail("pip ran before the manifest and wheel were verified")

    monkeypatch.setattr(subprocess, "run", unexpected_install)
    return runpy.run_path(str(PIN_CHECK))["main"], directory


def test_manifest_with_another_commit_is_refused(bundle, capsys):
    main, directory = bundle
    assert main(["install", str(directory), f"{NAME}={SECOND_COMMIT}"]) == 1
    assert f"{NAME}: manifest commit {COMMIT!r}, expected {SECOND_COMMIT}" in capsys.readouterr().err


def test_changed_wheel_bytes_are_refused(bundle, capsys):
    main, directory = bundle
    wheel, = directory.glob("*.whl")
    wheel.write_bytes(b"changed")
    assert main(["install", str(directory), f"{NAME}={COMMIT}"]) == 1
    assert "wheel SHA-256 mismatch" in capsys.readouterr().err


def test_latest_resolves_extras_from_the_verified_local_wheel(bundle, monkeypatch):
    main, directory = bundle
    commands = []

    def install(command, *, check):
        assert check
        commands.append(command)

    monkeypatch.setattr(subprocess, "run", install)
    assert main(["install", "--resolve", str(directory), f"{NAME}[special,jax]={COMMIT}"]) == 0
    command, = commands
    assert "--no-deps" not in command and "--no-index" not in command
    wheel, = directory.glob("*.whl")
    assert command[-1].startswith(f"{NAME}[special,jax] @ {wheel.as_uri()}#sha256=")


@pytest.mark.parametrize(
    ("origin", "expected_status"),
    [("pinned", 0), ("index", 1), ("malformed", 1), ("other_path", 1), ("other_digest", 1)],
)
def test_installed_git_commit_is_required(bundle, tmp_path, monkeypatch, capsys, origin, expected_status):
    main, directory = bundle
    entry = json.loads((directory / "manifest.json").read_text())[NAME]
    info = tmp_path / "wheel_probe-1.0.dist-info"
    info.mkdir()
    direct_url = info / "direct_url.json"
    if origin == "malformed":
        direct_url.write_text("{")
    elif origin != "index":
        source = directory if origin != "other_path" else tmp_path
        direct_url.write_text(json.dumps({
            "url": (source / entry["wheel"]).as_uri(),
            "archive_info": {"hashes": {"sha256": entry["sha256"] if origin != "other_digest" else "0" * 64}},
        }))
    def distribution(requested_name):
        assert requested_name == NAME
        return metadata.Distribution.at(info)

    monkeypatch.setattr(metadata, "distribution", distribution)
    assert main(["verify", str(directory), f"{NAME}={COMMIT}"]) == expected_status
    stderr = capsys.readouterr().err
    if expected_status:
        assert f"pinned_install_mismatch: {NAME}: installed archive does not match" in stderr
    else:
        assert stderr == ""
