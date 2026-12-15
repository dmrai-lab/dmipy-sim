"""The Markdown rule of the light check, guarded: a test that reads a Markdown file must NAME it.

``tools/select_tests.py`` selects, for a changed ``*.md``, the Python files whose text names the document (its path or
its file name) and the sentinels (files that read the tree: ``glob`` and friends). A test that reads a document it does
not name -- ``f"{page}.md"``, ``stem + ".md"``, ``with_suffix(".md")``, ``endswith(".md")`` -- is invisible to that rule
and would stay green while the document it reads is broken. Such a test must either name the file, or be a sentinel
(it then runs on every pull request).

Why static and not a runtime hook that records the ``.md`` files opened during the suite: the light check runs a
SELECTED subset, so a runtime check inside the suite would see only the files that happened to be selected -- the very
set the rule is meant to make complete -- and could not fail on the change that breaks it. This guard is itself a
sentinel (it globs the test tree), so it runs on every pull request, on the whole tree, in a second.

What counts as a computed Markdown name (an offence unless the file is a sentinel):

* a string ending in ``.md`` that is not a whole file name: a bare ``".md"`` or a pattern (``"*.md"``, ``"docs/*.md"``);
* an f-string whose ``.md`` follows a substituted value with no literal path separator between them (``f"{page}.md"``;
  ``f"{root}/README.md"`` names ``README.md``) and ``<expression> + ".md"`` /
  ``"%s.md" % x`` / ``"{}.md".format(x)``.

A URL is no read of the tree. A whole literal file name (``"README.md"``, ``"docs/x.md"``) names its file and is fine. The sentinel test is the
selector's own (``SENTINEL_MARKERS``, dynamic loading), so the two cannot drift.
"""
import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WHOLE_NAME = re.compile(r"^[\w.\-/]*[\w\-]\.md$")     # a file name or path with a stem: names its file
ENDS_MD = re.compile(r"\.md$")


def _selector():
    spec = importlib.util.spec_from_file_location("select_tests_guard", ROOT / "tools" / "select_tests.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["select_tests_guard"] = module
    spec.loader.exec_module(module)
    return module


def _docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def computed_md_names(source):
    """``[(line, why)]``: the places in ``source`` that build a Markdown file name no text search can find."""
    tree = ast.parse(source)
    docs = _docstring_nodes(tree)
    found = []
    fstring_parts = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            parts = node.values
            for i, part in enumerate(parts):
                if isinstance(part, ast.Constant):
                    fstring_parts.add(id(part))
                    if isinstance(part.value, str) and ENDS_MD.search(part.value) and i > 0 \
                            and "/" not in part.value and isinstance(parts[i - 1], ast.FormattedValue):
                        found.append((node.lineno, "an f-string builds a name ending in .md from a value"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs \
                and id(node) not in fstring_parts:
            text = node.value
            if ENDS_MD.search(text) and "\n" not in text and " " not in text and "://" not in text \
                    and not WHOLE_NAME.match(text):
                found.append((node.lineno, f"{text!r} is a suffix or a pattern, not the name of a file"))
            elif ENDS_MD.search(text) and WHOLE_NAME.match(text) and "%" in text:
                found.append((node.lineno, f"{text!r} is a format of a name"))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) \
                and isinstance(node.right, ast.Constant) and isinstance(node.right.value, str) \
                and ENDS_MD.search(node.right.value) and not isinstance(node.left, ast.Constant):
            found.append((node.lineno, "a name is built as <expression> + a string ending in .md"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format" \
                and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str) \
                and ENDS_MD.search(node.func.value.value):
            found.append((node.lineno, "a name is built by str.format and ends in .md"))
    return sorted(set(found))


def offences(files, sentinel_pattern):
    """``{path: [(line, why)]}`` for the files that build a Markdown name and are not sentinels."""
    out = {}
    for rel, source in files.items():
        names = computed_md_names(source)
        if names and not sentinel_pattern.search(source):
            out[rel] = names
    return out


def _tests():
    return {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted((ROOT / "tests").rglob("*.py"))
            if not p.relative_to(ROOT).as_posix().startswith(("tests/data/", "tests/fixtures/"))}


def test_every_test_that_reads_a_markdown_file_names_it():
    bad = offences(_tests(), _selector().SENTINEL_MARKERS)
    assert not bad, (
        "a test builds a Markdown file name that the light check cannot find in its text, so a change to that file would "
        "not select it. Name the file literally, or read the tree with glob / rglob so the test is a sentinel:\n"
        + "\n".join(f"  {rel}:{line}: {why}" for rel, found in bad.items() for line, why in found))


SENTINEL = re.compile(r"rglob|glob\.glob|\.glob\(")


@pytest.mark.parametrize("source", [
    "from pathlib import Path\ndef test_x():\n    page = 'intro'\n    Path('docs').joinpath(f'{page}.md').read_text()\n",
    "def test_x(name):\n    open('docs/' + name + '.md').read()\n",
    "def test_x(p):\n    p.with_suffix('.md').read_text()\n",
    "def test_x(name):\n    open('docs/{}.md'.format(name)).read()\n",
    "def test_x(name):\n    open('docs/%s.md' % name).read()\n",
])
def test_plant_a_test_reading_markdown_unnamed_is_red(source):
    """The plant: each spelling of a computed Markdown name, in a test that is no sentinel, is an offence."""
    assert offences({"tests/test_plant.py": source}, SENTINEL)


@pytest.mark.parametrize("source", [
    "from pathlib import Path\ndef test_x():\n    Path('README.md').read_text()\n",
    "def test_x():\n    open('docs/replay-guide/README.md').read()\n",
    "from pathlib import Path\nPAGES = sorted(Path('docs').rglob('*.md'))\n",        # a sentinel: always selected
    '"""The report builds docs/step-law.md."""\ndef test_x(tmp_path):\n    (tmp_path / "step-law.md").write_text("x")\n',
    "def test_x(tmp_path):\n    assert 'RPK.md 9.5' in 'RPK.md 9.5'\n",
])
def test_named_or_sentinel_readers_are_fine(source):
    assert not offences({"tests/test_ok.py": source}, SENTINEL)


def test_a_substituted_directory_with_a_literal_name_is_named():
    assert not offences({"tests/test_ok.py": "def test_x(root):\n    open(f'{root}/README.md').read()\n"}, SENTINEL)
