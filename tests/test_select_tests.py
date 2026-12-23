"""``tools/select_tests.py``: the light check on a pull request selects tests by the import graph and is fail-SAFE.

A synthetic repository (``dmipy_sim`` and ``tests`` only) carries each case, so the cases do not move when the real
package does; the last tests read the real tree (every file parses, every first-party import resolves, the package's
hub is a full-matrix change).
"""
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sel():
    spec = importlib.util.spec_from_file_location("select_tests", ROOT / "tools" / "select_tests.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["select_tests"] = module
    spec.loader.exec_module(module)
    return module


FILES = {
    "dmipy_sim/__init__.py": "",
    "dmipy_sim/a.py": "from dmipy_sim import b\n",
    "dmipy_sim/b.py": "X = 1\n",
    "dmipy_sim/c.py": "Y = 2\n",
    "dmipy_sim/d.py": "from .c import Y\n",
    "dmipy_sim/loader.py": "import importlib\n\ndef load(name):\n    return importlib.import_module(name)\n",
    "tests/__init__.py": "",
    "tests/conftest.py": "",
    "tests/helpers.py": "from dmipy_sim import c\n",
    "tests/test_a.py": "from dmipy_sim.a import b\n\ndef test_a():\n    pass\n",
    "tests/test_c.py": "from tests.helpers import c\n\ndef test_c():\n    pass\n",
    "tests/test_d.py": "import dmipy_sim.d\n",
    "tests/test_sub.py": "CMD = ['python', '-m', 'dmipy_sim.b']\n",
    "tests/test_scan.py": "from pathlib import Path\n\ndef test_scan():\n    list(Path('.').rglob('*.py'))\n",
    "tests/test_loader.py": "from dmipy_sim import loader\n",
    "tests/data/fixture.json": "{}\n",
    "tests/data/make_fixture.py": "import dmipy_sim.c\n",
    "CHANGELOG.md": "# changes\n",
    "README.md": "# readme\n",
    "pyproject.toml": "[project]\n",
    ".github/workflows/tests.yml": "name: Tests\n",
    "tools/rewalk.py": "pass\n",
}


@pytest.fixture
def repo(tmp_path):
    for rel, text in FILES.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return tmp_path


def pick(sel, repo, *changed, budget=10 ** 9):
    return sel.select([(s, p) for s, p in (c if isinstance(c, tuple) else ("M", c) for c in changed)], root=repo, budget=budget)


SENTINELS = {"tests/test_scan.py"}
WILDCARD = {"tests/test_loader.py"}      # imports a module that loads by a computed name: it depends on every module


def test_a_module_change_selects_its_direct_and_transitive_importers(sel, repo):
    got = pick(sel, repo, "dmipy_sim/b.py")
    assert got["mode"] == "light"
    # test_a imports b through a; test_sub names it in a string; test_scan is a sentinel; test_loader the wildcard
    assert set(got["paths"]) == {"tests/test_a.py", "tests/test_sub.py"} | SENTINELS | WILDCARD


def test_a_leaf_module_selects_only_what_reaches_it(sel, repo):
    got = pick(sel, repo, "dmipy_sim/c.py")
    assert got["mode"] == "light"
    assert set(got["paths"]) == {"tests/test_c.py", "tests/test_d.py"} | SENTINELS | WILDCARD   # through helpers and through d
    assert "tests/test_a.py" not in got["paths"]


def test_a_test_file_selects_itself_and_a_test_helper_its_importers(sel, repo):
    assert set(pick(sel, repo, "tests/test_a.py")["paths"]) == {"tests/test_a.py"} | SENTINELS
    assert set(pick(sel, repo, "tests/helpers.py")["paths"]) == {"tests/test_c.py"} | SENTINELS


@pytest.mark.parametrize("path", ["tests/conftest.py", "tests/data/fixture.json", "tests/data/make_fixture.py", "pyproject.toml",
                                  ".github/workflows/tests.yml", "tools/rewalk.py", "dmipy_sim/kernel.cpp", "dmipy_sim/table.json",
                                  "something/else.py", "tests/conftest_other.json"])
def test_a_change_outside_the_importable_modules_selects_the_full_matrix(sel, repo, path):
    got = pick(sel, repo, path)
    assert got["mode"] == "full" and got["paths"] == [] and got["reasons"]


def test_a_conftest_beside_a_module_change_still_selects_everything(sel, repo):
    (repo / "tests/geometry").mkdir()
    (repo / "tests/geometry/conftest.py").write_text("")
    assert pick(sel, repo, "dmipy_sim/c.py", "tests/geometry/conftest.py")["mode"] == "full"
    assert pick(sel, repo, "dmipy_sim/c.py", "tests/conftest.py")["mode"] == "full"


def test_one_unknown_path_among_known_ones_selects_the_full_matrix(sel, repo):
    assert pick(sel, repo, "dmipy_sim/c.py", "tests/test_a.py", "pyproject.toml")["mode"] == "full"


def test_a_deleted_module_selects_full_and_a_deleted_test_does_not(sel, repo):
    assert pick(sel, repo, ("D", "dmipy_sim/c.py"))["mode"] == "full"
    got = pick(sel, repo, ("D", "tests/test_a.py"))
    assert got["mode"] == "light" and "tests/test_a.py" not in got["paths"] and "removed" in got["reasons"][0]


def test_a_renamed_module_is_a_deletion_and_an_addition(sel, repo):
    (repo / "dmipy_sim/c2.py").write_text("Y = 2\n")
    assert pick(sel, repo, ("D", "dmipy_sim/c.py"), ("A", "dmipy_sim/c2.py"))["mode"] == "full"


def test_an_unresolvable_first_party_import_in_the_closure_selects_full(sel, repo):
    (repo / "tests/test_d.py").write_text("import dmipy_sim.d\nimport dmipy_sim.gone\n")
    got = pick(sel, repo, "dmipy_sim/c.py")                      # test_d is in c's closure
    assert got["mode"] == "full" and "dmipy_sim.gone" in got["reasons"][0]
    assert pick(sel, repo, "dmipy_sim/b.py")["mode"] == "light"  # the broken file is not in b's closure
    (repo / "tests/test_d.py").write_text("import dmipy_sim.d\nfrom ..outside import x\n")
    assert pick(sel, repo, "dmipy_sim/c.py")["mode"] == "full"   # a relative import above the root


def test_a_file_that_does_not_parse_selects_full(sel, repo):
    (repo / "dmipy_sim/c.py").write_text("def broken(:\n")
    got = pick(sel, repo, "dmipy_sim/c.py")
    assert got["mode"] == "full" and "does not parse" in got["reasons"][0]


def test_a_module_that_imports_by_a_computed_name_depends_on_every_module(sel, repo):
    got = pick(sel, repo, "dmipy_sim/c.py")
    assert "tests/test_loader.py" in got["paths"]
    (repo / "dmipy_sim/loader.py").write_text("import importlib\n\ndef load():\n    return importlib.import_module('dmipy_sim.b')\n")
    assert "tests/test_loader.py" in pick(sel, repo, "dmipy_sim/b.py")["paths"]     # a literal name is an ordinary edge


def test_a_dotted_name_in_a_string_is_an_edge(sel, repo):
    assert "tests/test_sub.py" in pick(sel, repo, "dmipy_sim/b.py")["paths"]
    assert "tests/test_sub.py" not in pick(sel, repo, "dmipy_sim/c.py")["paths"]


def test_sentinels_always_run_in_the_light_mode(sel, repo):
    assert SENTINELS <= set(pick(sel, repo, "dmipy_sim/c.py")["paths"])
    assert SENTINELS <= set(pick(sel, repo, "tests/test_a.py")["paths"])


def test_a_document_nobody_names_selects_only_the_sentinels_and_a_named_one_its_namers(sel, repo):
    got = pick(sel, repo, "CHANGELOG.md")
    assert got["mode"] == "light" and set(got["paths"]) == SENTINELS
    (repo / "tests/test_a.py").write_text("from pathlib import Path\nTEXT = Path('README.md').read_text()\n")
    assert "tests/test_a.py" in pick(sel, repo, "README.md")["paths"]
    assert "tests/test_a.py" not in pick(sel, repo, "CHANGELOG.md")["paths"]


def test_the_strict_reading_makes_every_document_a_full_matrix_change(sel, repo, monkeypatch):
    monkeypatch.setattr(sel, "DOC_SUFFIXES", ())
    assert pick(sel, repo, "CHANGELOG.md")["mode"] == "full"


def test_a_selection_beyond_the_budget_selects_full(sel, repo):
    got = pick(sel, repo, "dmipy_sim/c.py", budget=1)
    assert got["mode"] == "full" and "budget" in got["reasons"][0] and got["paths"] == []


def test_no_changed_files_select_full(sel, repo):
    assert pick(sel, repo)["mode"] == "full"


def test_an_error_inside_the_selector_selects_full(sel, repo, monkeypatch):
    def boom(self, root):
        raise RuntimeError("graph exploded")
    monkeypatch.setattr(sel.Graph, "__init__", boom)
    got = pick(sel, repo, "dmipy_sim/c.py")
    assert got["mode"] == "full" and "selector error: RuntimeError: graph exploded" in got["reasons"][0]


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout


def test_changed_between_reads_a_rename_as_a_deletion_and_an_addition(sel, repo):
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")
    git(repo, "mv", "dmipy_sim/c.py", "dmipy_sim/c3.py")
    (repo / "dmipy_sim/b.py").write_text("X = 2\n")
    git(repo, "commit", "-q", "-am", "head")
    assert sorted(sel.changed_between("HEAD~1", "HEAD", repo)) == [("A", "dmipy_sim/c3.py"), ("D", "dmipy_sim/c.py"), ("M", "dmipy_sim/b.py")]
    assert sel.select(sel.changed_between("HEAD~1", "HEAD", repo), root=repo)["mode"] == "full"


def test_main_writes_the_github_outputs_and_fails_safe_without_a_change(sel, repo, tmp_path, monkeypatch):
    monkeypatch.setattr(sel, "ROOT", repo)
    out = tmp_path / "gh-output"
    assert sel.main(["--changed", "dmipy_sim/c.py", "--github-output", str(out)]) == 0   # ROOT is rebound only for select's default
    text = out.read_text()
    assert text.startswith("mode=") and "paths<<SELECT_TESTS_EOF" in text
    out2 = tmp_path / "gh-output2"
    assert sel.main(["--github-output", str(out2)]) == 0
    assert out2.read_text().startswith("mode=full\n")                                     # nothing known: the full matrix


# ---- the real tree

def test_every_python_file_of_the_real_tree_parses_and_resolves(sel):
    graph = sel.Graph(ROOT)
    assert graph.files and not graph.broken
    assert graph.unresolved == {}, "a first-party import the graph cannot resolve makes every change that reaches it a full-matrix change"


def test_a_leaf_module_of_the_real_package_is_light_and_the_package_hub_is_full(sel):
    leaf = sel.select([("M", "dmipy_sim/viz/pedagogy.py")], root=ROOT)
    assert leaf["mode"] == "light" and "tests/test_api_surface.py" in leaf["paths"]
    hub = sel.select([("M", "dmipy_sim/__init__.py")], root=ROOT)     # every test imports the package: nothing is spared
    assert hub["mode"] == "full"


# ---- the workflow that runs it (read as text: the CI environment has no YAML parser)

WORKFLOW = (ROOT / ".github/workflows/tests.yml").read_text()


def job_block(name):
    """The text of one top-level job of the workflow (from its header to the next job's)."""
    start = WORKFLOW.index(f"\n  {name}:\n") + 1
    following = [m.start() for m in re.finditer(r"^  [a-z][a-z-]*:\n", WORKFLOW[start + 1:], re.M)]
    return WORKFLOW[start:start + 1 + following[0]] if following else WORKFLOW[start:]


def test_the_selector_and_the_workflow_agree_on_the_outputs():
    for name in ("mode", "paths"):
        assert f"steps.select.outputs.{name}" in WORKFLOW
    assert "tools/select_tests.py" in job_block("select") and "printf 'mode=full" in job_block("select")


def test_the_matrix_runs_on_the_merge_commit_the_queue_pushes_and_not_on_a_push_to_main():
    triggers = WORKFLOW[WORKFLOW.index("\non:\n"):WORKFLOW.index("\nconcurrency:")]
    assert "push:\n    branches: [ 'gate/**' ]" in triggers
    assert "main" not in triggers.split("pull_request:")[0], "a push to main must not run the matrix again"
    assert "pull_request:" in triggers and "workflow_dispatch" in triggers and "schedule:" in triggers


def test_the_matrix_and_recorded_bits_run_for_every_event_but_a_light_pull_request():
    condition = (
        "if: ${{ !cancelled() && needs.pinned-wheels.result == 'success' "
        "&& (github.event_name != 'pull_request' || needs.select.outputs.mode != 'light') }}"
    )
    for name in ("test", "recorded-bits"):
        block = job_block(name)
        assert "needs: [select, pinned-wheels]" in block and condition in block, name
    light = job_block("light")
    assert "github.event_name == 'pull_request' && needs.select.outputs.mode == 'light'" in light


def test_the_selected_paths_reach_pytest_through_the_environment_not_the_script_text():
    light = job_block("light")
    assert "SELECTED_PATHS: ${{ needs.select.outputs.paths }}" in light
    assert "needs.select.outputs.paths }}" not in light.split("run: |", 1)[-1].replace("SELECTED_PATHS: ${{ needs.select.outputs.paths }}", "")


def test_tests_passed_states_either_mode_and_depends_on_every_job_of_the_tests():
    block = job_block("tests-passed")
    assert "needs: [select, pinned-wheels, light, test, recorded-bits]" in block and "if: ${{ !cancelled() }}" in block
    assert "actions/checkout" in block                      # a verifier ties the job to the tree from its checkout
    assert '"$MODE" = light' in block and '"$TEST" = skipped' in block and '"$TEST" = success' in block


def test_all_cpu_consumers_download_the_same_run_wheels():
    builder = job_block("pinned-wheels")
    assert "    if:" not in builder and "    needs:" not in builder
    assert "check_pinned_installs.py build" in builder
    assert "actions/upload-artifact@" in builder and "name: pinned-wheels" in builder
    for name in ("light", "test", "recorded-bits", "latest"):
        block = job_block(name)
        assert "actions/download-artifact@" in block and "name: pinned-wheels" in block
        assert "run-id:" not in block and "github-token:" not in block
        assert "check_pinned_installs.py install" in block
        assert "check_pinned_installs.py verify" in block


@pytest.mark.parametrize(("wheels", "expected"), [("success", 0), ("failure", 1), ("skipped", 1)])
def test_tests_passed_requires_a_successful_wheel_build(wheels, expected):
    block = job_block("tests-passed")
    script = block.partition("        run: |\n")[2]
    assert 'WHEELS: ${{ needs.pinned-wheels.result }}' in block
    result = subprocess.run(
        ["bash", "-c", script],
        env={"WHEELS": wheels, "SELECT": "success", "MODE": "light", "LIGHT": "success",
             "TEST": "skipped", "BITS": "skipped"},
        check=False,
    )
    assert result.returncode == expected
