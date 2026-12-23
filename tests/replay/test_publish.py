"""Publishing a pack (dmipy_sim.replay.publish) against the fake hub: the file, its manifest row and the rendered card
go up in one commit; a second publish replaces the row; a pack without its contract is refused; the sha256 the hub holds
is checked on publish and on ``ReplayPack.load("hf://...")``; a local load is untouched."""
from tests._envelope import stated
import dmipy_replay.replay.hub as _r_hub
import json
import os
import shutil

import numpy as np
import pytest

import dmipy_sim as d
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.replay.hub import FakeHub
from dmipy_replay.replay.hub import sha256_of
from dmipy_replay import ReplayPack
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_sim.replay import publish as pub
from dmipy_sim.replay.container import save_pack

ENV = dict(bvals=[0.0, 1e9], dirs=[[1, 0, 0]], ogse_periods=[2], shortd_b=1e9, shortd_deltas_frac=[0.05],
           theta_deg=[0], delta_frac=0.2, Delta_frac=0.5, rho2_list=[1e-5])
REPO = "owner/packs"


def _pack(id="test/cyl", **kw):
    walk = _walk_geometry(200, 2e-9, d.Cylinder(2e-6, (0, 0, 1)), 4e-3, 5e-4, seed=0, require_gpu=False, K=4)
    return build_replay_pack(walk, id=id, K=4, **stated(ENV, G_max=1.0, of=walk), **{"license": "CC-BY-4.0", "citation": "a test pack", **kw})


@pytest.fixture(scope="module")
def pack():
    return _pack()


@pytest.fixture
def hub(tmp_path):
    return FakeHub(str(tmp_path / "hub"))


def _manifest(hub):
    return json.load(open(os.path.join(hub.root, "manifest.json")))


def _serve_from(hub, monkeypatch):
    """dmipy-replay's Hub client reading the fake hub's directory at the revision ``rev0``, into a cache of its own, so
    ``ReplayPack.load("hf://...")`` runs without the network; returns the cache directory."""
    import urllib.error
    from dmipy_replay.replay import hub as rhub
    cache = os.path.join(hub.root, "..", "replay-cache")
    monkeypatch.setenv("DMIPY_REPLAY_CACHE", cache)
    monkeypatch.setattr(rhub, "revision_of", lambda repo, revision="main": "rev0")

    def fake_open(url, **_kw):                                  # the network alone: the reader's own download runs
        repo, rel = url.split("/datasets/", 1)[1].split("/resolve/rev0/", 1)
        assert repo == REPO
        src = os.path.join(hub.root, urllib.parse.unquote(rel))
        if not os.path.isfile(src):
            raise urllib.error.HTTPError(url, 404, f"{rel} is not in {repo}", None, None)
        return open(src, "rb")
    import urllib.parse
    monkeypatch.setattr(rhub, "_open", fake_open)
    return cache


def test_publish_puts_the_file_the_manifest_row_and_the_card_up_in_one_commit(pack, hub):
    uri = pub.publish(pack, REPO, hub=hub)
    assert uri == f"hf://{REPO}/packs/test-cyl.rpk"
    assert hub.exists("packs/test-cyl.rpk") and hub.exists("manifest.json") and hub.exists("README.md")
    assert len(hub.log) == 1 and set(hub.log[0]["adds"]) == {"packs/test-cyl.rpk", "manifest.json", "README.md"}
    man = _manifest(hub)
    assert man["schema"] == "substratecommons/1" and len(man["packs"]) == 1
    row = man["packs"][0]
    assert row["id"] == "test/cyl" and row["path"] == "packs/test-cyl.rpk"
    assert row["sha256"] == sha256_of(os.path.join(hub.root, "packs/test-cyl.rpk"))
    assert row["bytes"] == os.path.getsize(os.path.join(hub.root, "packs/test-cyl.rpk"))
    assert row["n_walkers"] == 200 and row["K"] == 4 and row["method"] == "bridge_dst"
    assert row["T_max"] == pytest.approx(4e-3) and row["block"] == dict(h=pytest.approx(5e-4), m=3) and "dt_traj" not in row
    assert row["channels"][0] == "positions" and "boundary_local_time" in row["channels"]
    assert row["floor_max"] == pack.fidelity["floor_max"] and row["err_max"] == pack.fidelity["err_max"]
    assert row["within_2x_floor"] is True and row["license"] == "CC-BY-4.0" and row["citation"] == "a test pack"
    assert row["substrate"] == "analytic/cylinder" and len(row["built_commit"]) == 40
    # built_commit (the pack's own sealed provenance) and published_commit (this publish() call's own commit,
    # read fresh -- dmipy-sim#499) are two different facts, never one unlabelled "commit"; run straight through
    # in one worktree they name the same commit
    assert len(row["published_commit"]) == 40 and row["published_commit"] == row["built_commit"]
    assert row["windows"]["n"] == 1                                      # every pack declares its table (RPK.md 4.3)
    assert man["substrate"]["id"] == "analytic/cylinder" and [p["name"] for p in man["substrate"]["pools"]] == ["extra", "intra"]
    readme = open(os.path.join(hub.root, "README.md")).read()
    assert readme.startswith("---\nlicense: cc-by-4.0\npretty_name: packs\n---\n")
    assert "`analytic/cylinder`" in readme and "| intra | — | 1 |" in readme
    assert "| `test/cyl` | 4 ms | 200 | 4 | positions, boundary_local_time, compartment |" in readme
    assert f"| {row['built_commit'][:8]} | `packs/test-cyl.rpk` |" in readme   # built == published: one hash shown
    assert pack.source is None                               # the temporary file it was written to is not its source


def test_the_manifest_names_the_built_and_the_published_commit_distinctly(pack, hub, monkeypatch):
    """The manifest row and the card state the SAME built commit, and each names the publishing commit AS SUCH
    (dmipy-sim#499): a card and a manifest that once drifted both read ``commit`` with nothing to say which of
    the two facts -- the commit that built the pack, or the commit publishing it -- either one was."""
    built = pack.meta["provenance"].get("code", {}).get("commit")
    if not built:
        pytest.skip("the running code is not a git checkout, so the walk's provenance carries no built commit")
    monkeypatch.setattr(pub, "code_commit", lambda **kw: "9" * 40)       # the publish, on a DIFFERENT commit
    uri = pub.publish(pack, REPO, hub=hub)
    row = _manifest(hub)["packs"][0]
    assert row["built_commit"] == built                                   # the pack's own sealed provenance
    assert row["built_commit"] != row["published_commit"]
    assert row["published_commit"] == "9" * 40
    readme = open(os.path.join(hub.root, "README.md")).read()
    assert f"built {row['built_commit'][:8]}" in readme and f"published {row['published_commit'][:8]}" in readme
    assert uri == f"hf://{REPO}/packs/test-cyl.rpk"


def test_a_file_publishes_the_same_as_the_object_and_the_method_is_the_function(pack, hub, tmp_path):
    save_pack(pack, str(tmp_path / "cyl.rpk"))
    assert pub.publish(str(tmp_path / "cyl.rpk"), REPO, hub=hub, path="mine/cyl.rpk", message="the pack") == f"hf://{REPO}/mine/cyl.rpk"
    assert hub.log[0]["message"] == "the pack"
    assert pub.publish(pack, REPO, hub=hub) == f"hf://{REPO}/packs/test-cyl.rpk"
    rows = _manifest(hub)["packs"]
    assert [r["path"] for r in rows] == ["mine/cyl.rpk", "packs/test-cyl.rpk"] and rows[0]["sha256"] == rows[1]["sha256"]


def test_publishing_twice_replaces_the_row(pack, hub):
    pub.publish(pack, REPO, hub=hub)
    pub.publish(pack, REPO, hub=hub)
    man = _manifest(hub)
    assert len(man["packs"]) == 1 and len(hub.log) == 2
    assert open(os.path.join(hub.root, "README.md")).read().count("`test/cyl`") == 1
    other = _pack(id="test/other")
    pub.publish(other, REPO, hub=hub)
    assert [r["id"] for r in _manifest(hub)["packs"]] == ["test/cyl", "test/other"]
    assert _manifest(hub)["substrate"]["id"] == "analytic/cylinder"


def test_two_publishers_keep_both_rows(pack, hub, tmp_path):
    """Two publishers read the manifest, add their row and write it back. The commit declares the head it was
    prepared against; when the other publisher's commit has moved the head, the hub refuses it (412) and the
    publish is prepared again from the new manifest, so neither row is lost (the canonical pores lost nine)."""
    from dmipy_sim.replay.hub import StaleParent
    other = tmp_path / "other.rpk"
    save_pack(pack, str(other))
    interleaved = []
    real_commit = hub._commit

    def racing(adds, deletes, message, expect, parent=None):
        if not interleaved:                                    # the other publisher lands between our read and our write
            interleaved.append(True)
            pub.publish(str(other), "owner/set", path="packs/other.rpk", hub=hub, message="other")
        return real_commit(adds, deletes, message, expect, parent)

    hub._commit = racing
    pub.publish(pack, "owner/set", path="packs/mine.rpk", hub=hub, message="mine")
    rows = {r["path"] for r in json.load(open(hub.get(pub.MANIFEST)))["packs"]}
    assert rows == {"packs/other.rpk", "packs/mine.rpk"}
    assert [c["message"] for c in hub.log] == ["other", "mine"]          # the refused attempt is not a commit
    # and a stale parent is refused at once, never retried with a backoff
    hub._commit = real_commit
    with pytest.raises(StaleParent):
        hub.commit({"x": b"1"}, [], "stale", parent="fake-0")


def test_a_pack_without_its_contract_is_refused(hub, tmp_path):
    p = _pack(id="test/nolic")
    del p.meta["license"]
    with pytest.raises(ValueError, match="no license"):
        pub.publish(p, REPO, hub=hub)
    p.meta["license"] = "CC-BY-4.0"; p.meta["fidelity"] = {}; p.meta["citation"] = ""
    with pytest.raises(ValueError, match="no citation, fidelity"):
        pub.publish(p, REPO, hub=hub)
    p.meta["id"] = None; save_pack(p, str(tmp_path / "noid.rpk"))
    with pytest.raises(ValueError, match="no id"):
        pub.publish(str(tmp_path / "noid.rpk"), REPO, hub=hub)
    assert not hub.log and not hub.exists("manifest.json")


def test_windows_are_carried_into_the_row_and_the_card(pack, hub):
    p = ReplayPack(pack.arrays, pack.meta)
    p.meta["walk_params"] = dict(pack.meta["walk_params"], windows=dict(n=4, T=1e-3, seeds=[1, 2, 3, 4]))
    pub.publish(p, REPO, hub=hub)
    row = _manifest(hub)["packs"][0]
    assert row["windows"] == dict(n=4, T=1e-3, seeds=[1, 2, 3, 4])
    assert "| 4 ms (4 × 1 ms) |" in open(os.path.join(hub.root, "README.md")).read()


class _CorruptingHub(FakeHub):
    """A hub that flips a byte of every ``.rpk`` it stores: what the verification after the commit must catch."""

    def _commit(self, adds, deletes, message, expect, parent=None):
        super()._commit(adds, deletes, message, expect, parent)
        for r in adds:
            if r.endswith(".rpk"):
                b = bytearray(open(self._p(r), "rb").read()); b[-1] ^= 0xFF; open(self._p(r), "wb").write(b)


def test_publish_verifies_what_the_hub_holds(pack, tmp_path):
    hub = _CorruptingHub(str(tmp_path / "bad"))
    with pytest.raises(RuntimeError, match="the hub holds sha256"):
        pub.publish(pack, REPO, hub=hub)


def test_load_from_the_hub_checks_the_manifest_sha256(pack, hub, monkeypatch):
    uri = pub.publish(pack, REPO, hub=hub)
    cache = _serve_from(hub, monkeypatch)
    same = ReplayPack.load(uri)
    assert same.n_walkers == pack.n_walkers and same.id == "test/cyl" and same.digest == pack.digest
    stored = os.path.join(hub.root, "packs/test-cyl.rpk")
    b = bytearray(open(stored, "rb").read()); b[-1] ^= 0xFF; open(stored, "wb").write(b)
    shutil.rmtree(cache)                                          # a cache holds a commit's files: the read is afresh
    with pytest.raises(ValueError, match="sha256"):
        ReplayPack.load(uri)


def test_load_from_a_hub_without_a_manifest_and_of_a_non_pack(pack, hub, monkeypatch):
    pub.publish(pack, REPO, hub=hub)
    os.remove(os.path.join(hub.root, "manifest.json"))
    _serve_from(hub, monkeypatch)
    assert ReplayPack.load(f"hf://{REPO}/packs/test-cyl.rpk").n_walkers == 200
    with pytest.raises(ValueError, match="a pack is a .rpk file"):
        ReplayPack.load(f"hf://{REPO}/README.md")


def test_parse_uri():
    assert _r_hub.parse_uri("hf://owner/name/packs/x.rpk") == ("owner/name", "packs/x.rpk")
    assert _r_hub.parse_uri("hf://owner/name/a/b/c.rpk") == ("owner/name", "a/b/c.rpk")
    assert _r_hub.is_hub_uri("hf://o/n/x.rpk") and not _r_hub.is_hub_uri("/o/n/x.rpk") and not _r_hub.is_hub_uri(None)
    for bad in ("owner/name/x.rpk", "hf://owner/name", "hf://owner//x.rpk", "hf://owner"):
        with pytest.raises(ValueError):
            _r_hub.parse_uri(bad)


def test_a_local_load_never_touches_the_hub(pack, tmp_path, monkeypatch):
    from dmipy_replay.replay import hub as rhub
    for name in ("_download", "_get"):
        monkeypatch.setattr(rhub, name, lambda *a, **k: pytest.fail("the hub was asked for a local file"))
    p = tmp_path / "cyl.rpk"
    save_pack(pack, str(p))
    assert ReplayPack.load(str(p)).digest == pack.digest and ReplayPack.load(p).source == str(p)


def test_the_cli_prints_the_uri(pack, hub, tmp_path, capsys, monkeypatch):
    save_pack(pack, str(tmp_path / "cyl.rpk"))
    monkeypatch.setattr(pub, "_publish_file", lambda local, meta, repo, **kw: pub.uri_of(repo, kw["path"] or "packs/x.rpk"))
    pub.main([str(tmp_path / "cyl.rpk"), "--repo", REPO, "--path", "packs/y.rpk"])
    assert capsys.readouterr().out.strip() == f"hf://{REPO}/packs/y.rpk"


def test_a_phantom_substrate_cites_a_published_pack_by_its_uri(monkeypatch):
    """A PackSubstrate given an hf:// URI loads the pack through ReplayPack.load, so a phantom cites published packs."""
    from dmipy_replay.phantom import PackSubstrate
    from dmipy_replay import ReplayPack
    seen = {}
    fake = ReplayPack({"pos_x": np.zeros((2, 4), np.float32)}, {"id": "o/p", "walk_params": {"block": {"h": 5e-4, "m": 0, "n_blocks": 2}, "windows": {"n": 1, "T": 1e-3, "walks": []}}})
    monkeypatch.setattr("dmipy_replay.replay.replay.ReplayPack.load",            # the class PackSubstrate loads
                        classmethod(lambda cls, uri, **kwargs: seen.setdefault("uri", uri) and fake))
    sub = PackSubstrate("hf://SubstrateCommons/gm-spheres/packs/100ms_K48.rpk", m0=1.0)
    assert sub.uri.startswith("hf://") and sub.name == "100ms_K48"
    assert sub.pack is fake and seen["uri"] == "hf://SubstrateCommons/gm-spheres/packs/100ms_K48.rpk"


def test_pack_license_rides_the_row_and_the_card():
    """A pack with terms of its own carries them in the row and the card: the Hub tags come from the SPDX expression
    (a commercial option is `other`), the source's `license` stays beside it, and a pack without terms is as before."""
    from dmipy_sim.replay import publish as P
    meta = dict(id="x/y", license="CC-BY-4.0", citation="c", walk_params={}, compression={}, fidelity={},
                pack_license="CC-BY-NC-SA-4.0 OR LicenseRef-Commercial", pack_license_url="https://example.org/LICENSING.md")
    row = P.manifest_row(meta, "packs/y.rpk", "0" * 64, 10)
    assert row["pack_license"] == "CC-BY-NC-SA-4.0 OR LicenseRef-Commercial" and row["license"] == "CC-BY-4.0"
    card = P.render_readme({"packs": [row]}, "o/n")
    assert "  - cc-by-nc-sa-4.0" in card and "  - other" in card and "## Licence" in card and "cc-by-4.0" in card
    plain = P.manifest_row(dict(meta, pack_license=None), "packs/y.rpk", "0" * 64, 10)
    assert "pack_license" not in plain and P.render_readme({"packs": [plain]}, "o/n").startswith("---\nlicense: cc-by-4.0")
    assert P._hub_license_tags("MIT") == ["mit"]


# ------------------------------- the card's notes and the hand-edited page -------------------------------
def _readme(hub):
    return open(os.path.join(hub.root, "README.md")).read()


def test_a_manifest_without_notes_renders_the_same_bytes_and_notes_only_add_their_block(pack, hub):
    pub.publish(pack, REPO, hub=hub)
    man = _manifest(hub)
    plain = pub.render_readme(man, REPO)
    assert "notes" not in man and plain == _readme(hub) and "## Notes" not in plain
    assert pub.render_readme({**man, "notes": []}, REPO) == plain
    with_notes = pub.render_readme({**man, "notes": ["first", "second"]}, REPO)
    assert with_notes.replace("## Notes\n\n* first\n* second\n\n", "", 1) == plain
    assert with_notes.index("## Notes") < with_notes.index("## Substrate")           # right after the opening paragraph
    assert with_notes.index("rendered from the manifest") < with_notes.index("## Notes")


def test_notes_survive_a_second_publish_and_are_removed_only_by_the_explicit_call(pack, hub):
    pub.publish(pack, REPO, hub=hub, notes=["The accuracy statement does not cover the contact tier."])
    assert "* The accuracy statement does not cover the contact tier." in _readme(hub)
    pub.publish(_pack(id="test/other"), REPO, hub=hub)                                # states none: keeps those there
    assert _manifest(hub)["notes"] == ["The accuracy statement does not cover the contact tier."]
    assert "* The accuracy statement does not cover the contact tier." in _readme(hub)
    pub.publish(pack, REPO, hub=hub, notes=["Kept as a record.", "The accuracy statement does not cover the contact tier."])
    assert _manifest(hub)["notes"] == ["The accuracy statement does not cover the contact tier.", "Kept as a record."]
    pub.remove_note(REPO, 0, hub=hub)
    assert _manifest(hub)["notes"] == ["Kept as a record."] and "contact tier" not in _readme(hub)
    pub.remove_note(REPO, "Kept as a record.", hub=hub)
    assert "notes" not in _manifest(hub) and "## Notes" not in _readme(hub)
    with pytest.raises(ValueError, match="not one of"):
        pub.remove_note(REPO, "never there", hub=hub)


def test_a_card_edited_by_hand_is_refused_and_nothing_is_written(pack, hub):
    pub.publish(pack, REPO, hub=hub)
    path = os.path.join(hub.root, "README.md")
    with open(path, "a") as f:
        f.write("\nThis dataset is kept as a record.\n")
    before = {f: open(os.path.join(hub.root, f), "rb").read() for f in hub.files()}
    n_commits = len(hub.log)
    with pytest.raises(pub.CardEditedByHand, match="card_edited_by_hand") as e:
        pub.publish(_pack(id="test/other"), REPO, hub=hub, notes=["x"])
    assert "+This dataset is kept as a record." in str(e.value) and "`notes`" in str(e.value)
    assert sha256_of(path) in str(e.value)
    assert len(hub.log) == n_commits and {f: open(os.path.join(hub.root, f), "rb").read() for f in hub.files()} == before
    with pytest.raises(pub.CardEditedByHand):                                  # another page's sha256 is not the live one's
        pub.publish(pack, REPO, hub=hub, replace_card="0" * 64)
    assert len(hub.log) == n_commits


def test_the_live_pages_sha256_replaces_an_edited_card(pack, hub):
    pub.publish(pack, REPO, hub=hub)
    path = os.path.join(hub.root, "README.md")
    with open(path, "a") as f:
        f.write("\nhand-written\n")
    pub.publish(pack, REPO, hub=hub, replace_card=sha256_of(path))
    assert "hand-written" not in _readme(hub) and _readme(hub) == pub.render_readme(_manifest(hub), REPO)


def test_the_first_publish_of_a_dataset_with_no_page_is_not_concerned(pack, hub):
    assert not hub.exists("README.md")
    pub.publish(pack, REPO, hub=hub)
    assert hub.exists("README.md")


def test_a_changed_template_is_no_edit_and_a_hand_written_line_still_is(pack, hub, monkeypatch):
    pub.publish(pack, REPO, hub=hub)
    path = os.path.join(hub.root, "README.md")
    assert _manifest(hub)["card_sha256"] == sha256_of(path)
    render = pub.render_readme
    monkeypatch.setattr(pub, "render_readme", lambda manifest, repo: render(manifest, repo) + "\nA new closing line.\n")
    pub.publish(_pack(id="test/other"), REPO, hub=hub)
    assert "A new closing line." in _readme(hub) and _manifest(hub)["card_sha256"] == sha256_of(path)
    with open(path, "a") as f:
        f.write("\nhand-written\n")
    with pytest.raises(pub.CardEditedByHand, match="was edited by hand;"):
        pub.publish(pack, REPO, hub=hub)


def test_a_manifest_that_states_no_page_is_compared_with_todays_rendering(pack, hub):
    pub.publish(pack, REPO, hub=hub)
    manifest = _manifest(hub)
    del manifest["card_sha256"]
    with open(os.path.join(hub.root, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    pub.publish(pack, REPO, hub=hub)                                            # the page is what today renders
    with open(os.path.join(hub.root, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    with open(os.path.join(hub.root, "README.md"), "a") as f:
        f.write("\nan older closing line\n")
    with pytest.raises(pub.CardEditedByHand, match="edited by hand or written by an older version"):
        pub.publish(pack, REPO, hub=hub)


@pytest.mark.parametrize("note", ["two\nlines", ""])
def test_a_note_is_one_line(pack, hub, note):
    with pytest.raises(ValueError, match="a note is one line"):
        pub.publish(pack, REPO, hub=hub, notes=[note])
    assert not hub.exists("manifest.json")
