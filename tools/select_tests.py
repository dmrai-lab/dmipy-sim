#!/usr/bin/env python3
"""Select the tests a pull request's change can affect, by the import graph, or select the FULL matrix.

    python tools/select_tests.py --base REV [--head REV] [--github-output FILE] [--json]
    python tools/select_tests.py --changed PATH [--changed PATH ...]

The answer is one of two modes:

``light``  the change is only importable Python (a module of ``dmipy_sim`` or a Python file under ``tests/``) that
           the graph resolves completely: the tests to run are the test files of the reverse closure of the change
           (every file that imports a changed file, directly or through any chain), plus the SENTINELS (below);
``full``   anything else. The rule is fail-SAFE: a mode is ``light`` only when every changed path is positively
           understood. A change to a ``conftest.py``, to data or a fixture (``tests/data``, ``tests/fixtures``), to
           ``pyproject.toml`` or any configuration, to a workflow, to a C / C++ source, to a script under ``tools/``
           or ``examples/``, to documentation (``tests/test_replay_guide.py`` runs it), to a file the graph cannot
           place, a deleted or renamed module, a first-party import the graph cannot resolve (in a changed file or
           in anything that depends on one; a plain ``.md`` document is the one exception, selecting the files that name
           it), a file that does not parse, an estimate beyond the light budget, or
           any error inside this script, selects the full matrix.

The graph. A file depends on every first-party module it imports, anywhere in its text (inside a function, a
``try``, an ``if TYPE_CHECKING`` block: over-approximation is the safe side), on the ``__init__`` of each package
above that module (importing ``a.b.c`` runs ``a``, ``a.b``), on the module a ``from a.b import x`` names when ``x`` is a
submodule, and on every module or file whose dotted name or repository path appears as a string constant (a test that
runs ``python -m dmipy_sim.run`` in a subprocess depends on it though it never imports it).

Sentinels. A test that looks at the tree instead of importing from it (walks the sources, parses them, globs the
files, loads a module by a computed name or by path) depends on files no import shows: it always runs in the light
mode. A module of the package that imports by a computed name depends on every module (a wildcard edge), so a change
anywhere selects its importers.

Standard library only: the selecting job installs nothing.
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "dmipy_sim"
#: plain documentation (``*.md`` outside ``tests/`` and ``.github/``) is read by a test only when a Python file names it;
#: such a change selects the files that name the file (and what depends on them) and, as everything that reads the tree
#: instead of naming files, the sentinels. ``()`` makes every document a full-matrix change (the strict reading).
DOC_SUFFIXES = (".md",)
#: the first-party top-level names; an import of one of them that resolves to no file is unresolvable
FIRST_PARTY = (PACKAGE, "tests")
#: estimated serial seconds above which one light job is no faster than the matrix (``tools/ci_groups.SECONDS``
#: weighs a file by its tests over 5 s and ``DEFAULT`` for the rest: a lower bound, so this is a floor on the cost)
LIGHT_BUDGET_SECONDS = 1200
#: text that marks a test as reading the tree rather than importing from it
SENTINEL_MARKERS = re.compile(
    r"rglob|os\.walk|walk_packages|iter_modules|getsource|ast\.parse|\.glob\(|glob\.glob|ls-files|git\s+grep")
#: calls that load code by a name or path computed at run time
DYNAMIC_CALLS = {"import_module", "__import__", "spec_from_file_location", "run_path", "run_module", "load_module",
                 "find_spec"}
DOTTED = re.compile(r"\b((?:%s)(?:\.[A-Za-z_]\w*)+)" % "|".join(FIRST_PARTY))


class Unselectable(Exception):
    """The change is not one the graph may judge: the full matrix runs. The message is the reason."""


def module_name(rel):
    """The dotted module of a repository-relative ``.py`` path (``a/b/__init__.py`` is ``a.b``)."""
    parts = list(Path(rel).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def is_test_file(rel):
    return rel.startswith("tests/") and Path(rel).name.startswith("test_") and rel.endswith(".py")


def is_document(rel):
    return rel.endswith(DOC_SUFFIXES) and not rel.startswith(("tests/", ".github/"))


def importable(rel):
    """A Python file the graph places: the package, or a helper / test under ``tests/`` that is not data or a fixture."""
    if not rel.endswith(".py"):
        return False
    if rel.startswith(PACKAGE + "/"):
        return True
    return rel.startswith("tests/") and not rel.startswith(("tests/data/", "tests/fixtures/"))


class Graph:
    """Files of ``dmipy_sim/`` and ``tests/`` and what each depends on."""

    def __init__(self, root):
        self.root = Path(root)
        # every Python file of the two trees is a node (a script under tests/data imports the package too); only
        # `importable` ones may be CHANGED in the light mode
        self.files = sorted(p.relative_to(self.root).as_posix() for top in (PACKAGE, "tests")
                            for p in (self.root / top).rglob("*.py"))
        self.by_module = {module_name(f): f for f in self.files}
        self.deps = {}           # file -> set of files it depends on
        self.unresolved = {}     # file -> [first-party names that resolve to no file]
        self.broken = {}         # file -> why it does not parse
        self.dynamic = set()     # files that load code by a computed name
        self.sentinel = set()    # test files that read the tree
        self.text = {}           # file -> its source text (a document is looked for in it by name)
        for f in self.files:
            self._scan(f)
        wildcard = [f for f in self.dynamic if f.startswith(PACKAGE + "/")]
        for f in wildcard:       # a package module importing by a computed name may reach any module
            self.deps[f] |= {m for m in self.files if m.startswith(PACKAGE + "/")} - {f}
        self.importers = {f: set() for f in self.files}
        for f, deps in self.deps.items():
            for d in deps:
                self.importers[d].add(f)

    def _module_files(self, name):
        """The file of ``name`` and of every package above it that exists (importing ``a.b.c`` runs ``a`` and ``a.b``)."""
        parts = name.split(".")
        return {self.by_module[".".join(parts[:i])] for i in range(1, len(parts) + 1) if ".".join(parts[:i]) in self.by_module}

    def _resolve(self, name, found, unresolved):
        """Add the files an import of ``name`` loads; record it when it is first-party and resolves to no file."""
        if name.split(".")[0] not in FIRST_PARTY:
            return
        if name not in self.by_module and not (self.root / name.replace(".", "/")).is_dir():
            unresolved.append(name)      # neither a module nor a (namespace) package directory
            return
        found |= self._module_files(name)

    def _scan(self, rel):
        text = self.text[rel] = (self.root / rel).read_text()
        try:
            tree = ast.parse(text, filename=rel)
        except (SyntaxError, ValueError) as error:
            self.broken[rel] = f"does not parse ({error})"
            self.deps[rel] = set()
            return
        package = module_name(rel).split(".")
        if not rel.endswith("__init__.py"):
            package = package[:-1]
        found, unresolved = set(), []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self._resolve(alias.name, found, unresolved)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    keep = len(package) - (node.level - 1)
                    if keep < 1:
                        unresolved.append("." * node.level + (node.module or ""))
                        continue
                    base = ".".join(package[:keep] + ([node.module] if node.module else []))
                else:
                    base = node.module or ""
                if not base:
                    continue
                self._resolve(base, found, unresolved)
                if base.split(".")[0] in FIRST_PARTY:
                    for alias in node.names:                     # `from a.b import c`: c may be a submodule
                        if f"{base}.{alias.name}" in self.by_module:
                            found |= self._module_files(f"{base}.{alias.name}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for name in DOTTED.findall(node.value):          # a dotted name in a string: the longest module prefix
                    parts = name.split(".")
                    for i in range(len(parts), 0, -1):
                        if ".".join(parts[:i]) in self.by_module:
                            found |= self._module_files(".".join(parts[:i]))
                            break
                if node.value in self.files:                     # a repository path in a string
                    found.add(node.value)
            elif isinstance(node, ast.Call):
                called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                if called in DYNAMIC_CALLS:
                    literal = (node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str))
                    if called in ("spec_from_file_location", "run_path") or not literal:
                        self.dynamic.add(rel)
        found.discard(rel)
        self.deps[rel] = found
        if unresolved:
            self.unresolved[rel] = sorted(set(unresolved))
        if is_test_file(rel) and (SENTINEL_MARKERS.search(text) or rel in self.dynamic):
            self.sentinel.add(rel)

    def naming(self, document):
        """The files whose text names ``document`` (its repository path or its file name)."""
        name = Path(document).name
        return {f for f, text in self.text.items() if document in text or name in text}

    def closure(self, changed):
        """``changed`` and every file that imports one of them, through any chain."""
        seen, stack = set(changed), list(changed)
        while stack:
            for importer in self.importers[stack.pop()]:
                if importer not in seen:
                    seen.add(importer)
                    stack.append(importer)
        return seen


def seconds_of(tests):
    """The estimate of ``tools/ci_groups.py`` for these test files (paths under ``tests/``)."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import ci_groups
        return sum(ci_groups.SECONDS.get(t.removeprefix("tests/"), ci_groups.DEFAULT) for t in tests)
    finally:
        sys.path.pop(0)


def select(changed, root=ROOT, budget=LIGHT_BUDGET_SECONDS):
    """``{"mode", "reasons", "paths", "estimated_seconds", "changed"}`` for ``changed``, a list of
    ``(status, path)`` of ``git diff --name-status`` (status ``M``, ``A``, ``D``, ``R``...; a rename lists both paths as
    ``D`` and ``A``). Raises nothing a caller must handle: any error is the full matrix."""
    changed = [(s[0], p) for s, p in changed]
    out = dict(mode="full", reasons=[], paths=[], estimated_seconds=None, changed=[p for _, p in changed])
    try:
        return _select(changed, Path(root), budget, out)
    except Unselectable as why:
        out["reasons"] = [str(why)]
    except Exception as error:   # lab: fallback-ok the selector never fails open: a crash is the full matrix
        out["reasons"] = [f"selector error: {type(error).__name__}: {error}"]
    out.update(mode="full", paths=[], estimated_seconds=None)
    return out


def _select(changed, root, budget, out):
    if not changed:
        raise Unselectable("no changed files were read: nothing is known about the change")
    graph = Graph(root)
    seeds, removed_tests = set(), []
    for status, path in changed:
        if Path(path).name == "conftest.py":
            raise Unselectable(f"{path}: a conftest changes every test's fixtures and collection")
        if is_document(path):
            seeds |= graph.naming(path)          # a deleted or renamed document is named the same way
            continue
        if not importable(path):
            raise Unselectable(f"{path}: not an importable module of {PACKAGE} or tests (configuration, data, a fixture, "
                               f"a workflow, a script, a document or a source in another language)")
        if status == "D":
            if is_test_file(path):
                removed_tests.append(path)
                continue
            raise Unselectable(f"{path}: a deleted or renamed module (what imported it is not in the tree to ask)")
        if path not in graph.by_module.values():
            raise Unselectable(f"{path}: the graph does not place this file")
        seeds.add(path)
    closure = graph.closure(seeds)
    for f in sorted(closure):
        if f in graph.broken:
            raise Unselectable(f"{f}: {graph.broken[f]}")
        if f in graph.unresolved:
            raise Unselectable(f"{f}: imports {', '.join(graph.unresolved[f])}, which the graph cannot resolve")
    tests = sorted({f for f in closure if is_test_file(f)} | graph.sentinel)
    out.update(mode="light", paths=tests, estimated_seconds=seconds_of(tests))
    out["reasons"] = [f"{len(seeds)} changed file(s), {len(closure)} in the reverse closure, {len(tests)} test file(s) "
                      f"({len(graph.sentinel)} sentinels)" + (f"; {len(removed_tests)} test file(s) removed" if removed_tests else "")]
    if out["estimated_seconds"] > budget:
        out["reasons"] = [f"the light selection ({len(tests)} test files, about {out['estimated_seconds']} s serial) exceeds "
                          f"the {budget} s light budget: the matrix is faster"]
        out.update(mode="full", paths=[], estimated_seconds=None)
    return out


def changed_between(base, head, root=ROOT):
    """``git diff --name-status -M`` between two revisions as ``[(status, path)]``; a rename or copy is its old path
    deleted and its new path added."""
    raw = subprocess.run(["git", "-C", str(root), "diff", "--name-status", "-M", "-z", base, head],
                         check=True, capture_output=True, text=True).stdout.split("\0")
    out, i = [], 0
    while i < len(raw) and raw[i]:
        status = raw[i][0]
        if status in "RC":
            out += [("D", raw[i + 1]), ("A", raw[i + 2])]
            i += 3
        else:
            out.append((status, raw[i + 1]))
            i += 2
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", help="the revision the change is measured from (the PR's merge commit's first parent)")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--changed", action="append", default=[], help="a changed path (status M); instead of --base")
    ap.add_argument("--github-output", help="append mode= and paths= (a multi-line value) to this file")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.changed:
            changed = [("M", p) for p in args.changed]
        elif args.base:
            changed = changed_between(args.base, args.head)
        else:
            raise Unselectable("neither --base nor --changed: nothing is known about the change")
        result = select(changed)
    except Exception as error:   # lab: fallback-ok the selector never fails open: a crash is the full matrix
        result = dict(mode="full", reasons=[f"selector error: {type(error).__name__}: {error}"], paths=[],
                      estimated_seconds=None, changed=[])
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        print(f"mode: {result['mode']}")
        for reason in result["reasons"]:
            print(f"  {reason}")
        for path in result["paths"]:
            print(f"  {path}")
    if args.github_output:
        with open(args.github_output, "a") as out:
            out.write(f"mode={result['mode']}\n")
            out.write("paths<<SELECT_TESTS_EOF\n" + "\n".join(result["paths"]) + "\nSELECT_TESTS_EOF\n")
            out.write("reason<<SELECT_TESTS_EOF\n" + "\n".join(result["reasons"]) + "\nSELECT_TESTS_EOF\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
