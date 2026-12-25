"""``docs/abilities.md`` is what ``tools/ability_table.py`` writes: the table is asked of the code, so a shape added to
or removed from the code's lists, a refusal reworded, or an ability switched on or off for one shape changes a cell,
and this test names the cells that changed. Regenerate with ``python tools/ability_table.py``."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _cells(text):
    """{(shape, ability): cell} of the table in ``text``."""
    rows = [[c.strip() for c in line.strip().strip("|").split(" | ")] for line in text.splitlines() if line.startswith("| ")]
    head, body = rows[0], rows[1:]
    return {(r[0], a): c for r in body for a, c in zip(head[1:], r[1:])}


def test_abilities_file_is_what_the_script_writes():
    spec = importlib.util.spec_from_file_location("ability_table", ROOT / "tools" / "ability_table.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    made, kept = tool.render(), (ROOT / "docs" / "abilities.md").read_text()
    if made == kept:
        return
    a, b = _cells(kept), _cells(made)
    changed = [f"{k[0]} / {k[1]}: file {a.get(k, '(absent)')!r} -> code {b.get(k, '(absent)')!r}"
               for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    raise AssertionError("docs/abilities.md is not what tools/ability_table.py writes; changed cells:\n  "
                         + "\n  ".join(changed or ["(none: the text around the table changed)"])
                         + "\nrun: python tools/ability_table.py")
