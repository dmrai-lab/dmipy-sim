"""Tests for the installed-commit check."""

from importlib import metadata
import json
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
PIN_CHECK = ROOT / "ci" / "check_pinned_installs.py"


@pytest.mark.parametrize(
    ("origin", "expected_status"),
    [("pinned", 0), ("other_commit", 1), ("index", 1), ("malformed", 1)],
)
def test_installed_git_commit_is_required(origin, expected_status, tmp_path, monkeypatch, capsys):
    name = "example-dependency"
    commit = "a" * 40
    info = tmp_path / "example_dependency-1.0.dist-info"
    info.mkdir()
    direct_url = info / "direct_url.json"
    if origin == "malformed":
        direct_url.write_text("{")
    elif origin != "index":
        direct_url.write_text(json.dumps({
            "url": "https://example.invalid/dependency.git",
            "vcs_info": {
                "vcs": "git",
                "requested_revision": commit,
                "commit_id": commit if origin == "pinned" else "b" * 40,
            },
        }))

    def distribution(requested_name):
        assert requested_name == name
        return metadata.Distribution.at(info)

    monkeypatch.setattr(metadata, "distribution", distribution)
    check = runpy.run_path(str(PIN_CHECK))["main"]
    assert check([f"{name}={commit}"]) == expected_status
    stderr = capsys.readouterr().err
    if expected_status:
        assert f"pinned_install_mismatch: {name}:" in stderr
    else:
        assert stderr == ""
