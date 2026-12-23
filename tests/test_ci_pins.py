"""Refuse unpinned inputs to workflows and environment builders."""
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
COMMIT = r"[0-9a-f]{40}"
DIGEST = r"[0-9a-f]{64}"
EXACT = re.compile(r"[\w.-]+(?:\[[\w.,-]+\])?\s*==\s*[\w.+!-]+")
USES = re.compile(r"(?:^|\s)uses:\s*['\"]?([^\s'\",}]+)")
VCS = re.compile(r"git\+[^\s'\";,]+")
PIP = re.compile(r"\bpip(?:3)?\s+(?:install|wheel)\s+")
REQUIREMENTS = re.compile(r"(?:^|\s)(?:-r\s+|--requirement[=\s]+|-c\s+|--constraint[=\s]+)([^\s'\";]+)")
BUILDERS = ("ci/**/*.sh", "tools/**/*.sh", "tools/**/*.py")


def inputs(path):
    """Yield the start line and text of each shell command or workflow entry."""
    statement = ""
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not statement:
            start = number
            if not line or line.startswith("#"):
                continue
        if line.endswith("\\"):
            statement += line[:-1].rstrip() + " "
        else:
            yield start, statement + line
            statement = ""
    if statement:
        yield start, statement.rstrip()


def git_refs_are_pinned(statement, source):
    for url in VCS.findall(statement):
        ref = url.rsplit("@", 1)[-1].partition("#")[0]
        if re.fullmatch(COMMIT, ref):
            continue
        variable = re.fullmatch(r"\$\{([A-Z][A-Z_0-9]*)\}", ref)
        if variable and re.search(rf"(?m)^  {variable[1]}:\s*{COMMIT}\s*$", source):
            continue
        return False
    return True


def workflow_problem(statement, source):
    for action in USES.findall(statement):
        if action.startswith("./"):
            path = ROOT / action
            if path.resolve().is_relative_to(ROOT) and path.exists():
                continue
            return "local action must exist inside the tree"
        if action.startswith("docker://"):
            if re.search(rf"@sha256:{DIGEST}$", action):
                continue
        elif re.fullmatch(rf"[^@]+@{COMMIT}", action):
            continue
        return "action or reusable workflow needs a commit SHA"
    if not git_refs_are_pinned(statement, source):
        return "VCS requirement needs a commit SHA from a tree pin"
    if re.match(r"^(?:-\s*)?ref:\s*['\"]?(?:main|master|dev|latest)\b", statement):
        return "checkout uses a moving ref"
    if statement.startswith("FROM ") and not re.search(rf"@sha256:{DIGEST}\b", statement):
        return "base image needs a digest"
    if ".apt_install(" in statement or re.search(r"\bapt(?:-get)?\s+install\b", statement):
        return "OS packages need a snapshot and versions"
    if re.search(r"\b(?:curl|wget)\s", statement):
        return "download needs a tree digest and verification"
    if ".pip_install(" in statement:
        return "builder must install third-party packages from a tree lock"
    install = PIP.search(statement)
    if not install:
        return None
    filenames = REQUIREMENTS.findall(statement[install.end():])
    if filenames:
        for name in filenames:
            path = ROOT / name
            if (not path.resolve().is_relative_to(ROOT) or not path.is_file()
                    or not path.name.endswith((".lock", "constraints.txt"))):
                return "requirements or constraints must name a tree pin file"
        if "--require-hashes" not in statement:
            return "third-party install must enforce lock hashes"
    if "--require-hashes" in statement and filenames:
        args = statement[install.end():].partition(" #")[0].strip()
        if re.fullmatch(r"(?:--quiet )?(?:--no-deps )?--require-hashes(?: -r ci/locks/[\w.-]+\.lock)+", args):
            return None
        return "install adds arguments outside the tree lock"
    # VCS, local projects and verified wheels have no index dependencies at this step.
    if "--no-deps" in statement and (
        VCS.search(statement)
        or re.search(r"(?:\s|['\"])\.(?:/|\[|\s|$|['\"])", statement)
    ) and "--no-build-isolation" in statement:
        return None
    return "install must use a tree lock or a verified local source"


def requirement_problem(statement, hashed):
    if statement in ("--index-url https://pypi.org/simple", "--only-binary=:all:", "--only-binary :all:"):
        return None
    if statement.startswith("--extra-index-url "):
        if statement == "--extra-index-url https://download.pytorch.org/whl/cpu":
            return None
        return "unexpected package index"
    if not hashed and VCS.search(statement) and git_refs_are_pinned(statement, ""):
        return None
    if not (version := EXACT.match(statement)):
        return "requirement needs an exact version"
    rest = statement[version.end():].strip()
    if rest and not rest.startswith((";", "--hash=")):
        return "requirement needs a single exact version"
    if hashed and not re.search(rf"\s--hash=sha256:{DIGEST}\b", statement):
        return "locked requirement needs a SHA-256 hash"
    return None


def inspect(sites, probe):
    allowed = Counter()
    for line in (ROOT / "ci/pin-exceptions.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            path, statement, reason = line.split("\t")
            assert reason.strip(), f"{path}: missing exception reason"
            allowed[path, statement] += 1
    errors = []
    checked = {path.relative_to(ROOT).as_posix() for path in sites}
    for path in sorted(sites):
        relative = path.relative_to(ROOT).as_posix()
        source = path.read_text()
        for number, statement in inputs(path):
            if problem := probe(path, statement, source):
                if allowed[relative, statement]:
                    allowed[relative, statement] -= 1
                else:
                    errors.append(f"{relative}:{number}: {problem}: {statement}")
    errors.extend(f"{path}: stale exception: {statement}" for (path, statement), count in allowed.items()
                  if count and path in checked)
    return errors


def test_ci_inputs_are_pinned():
    workflows = set((ROOT / ".github/workflows").glob("*.y*ml"))
    builders = {path for pattern in BUILDERS for path in ROOT.glob(pattern) if path.is_file()}
    errors = inspect(workflows | builders, lambda _, statement, source: workflow_problem(statement, source))
    assert not errors, "\n".join(errors)


def test_requirement_files_are_locked():
    files = set((ROOT / "ci").rglob("*.lock")) | set((ROOT / "ci").rglob("constraints*.txt"))
    for directory in (ROOT, ROOT / "ci", ROOT / "docker", ROOT / "scripts"):
        files.update(directory.glob("requirements*.txt"))
    scripts = ROOT / "scripts"
    if scripts.is_dir():
        files.update(scripts.rglob("requirements*.txt"))
    locks = sorted(path for path in files if path.suffix == ".lock")
    assert locks, "CI locks are missing"
    for path in locks:
        options = path.read_text().splitlines()
        assert any(line in ("--only-binary=:all:", "--only-binary :all:") for line in options), (
            f"{path.relative_to(ROOT)}: locked installs must use wheels"
        )
    errors = inspect(files, lambda path, statement, _: requirement_problem(statement, path.suffix == ".lock"))
    assert not errors, "\n".join(errors)


def test_pinned_packages_have_no_workflow_vcs_install():
    for name in ("tests", "gpu-tier", "publish"):
        workflow = (ROOT / ".github" / "workflows" / f"{name}.yml").read_text()
        assert "git+https" not in workflow, name
    gpu_tool = (ROOT / "tools/gpu_tier.py").read_text()
    assert "git+https" not in gpu_tool


if __name__ == "__main__":
    test_ci_inputs_are_pinned()
    test_requirement_files_are_locked()
    test_pinned_packages_have_no_workflow_vcs_install()
