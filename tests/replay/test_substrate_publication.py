"""The reference-pack protocol (dmipy_sim.replay.reference, dmipy-sim#482) and its card stage (#480), on a
synthetic publication: a sphere large enough that its diffusion is free, whose reference quantity is therefore the
closed form ``exp(-b D)``.

Everything here is deterministic and runs on the CPU: one 300-walker walk, one pack, one pilot. What it covers
is the protocol's REFUSALS -- the whole point of the module -- the order rule, the record's write-once
behaviour, the grade rule, the gate's freedom from typed tolerances, and the card's executed snippet.
"""
import inspect
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

import dmipy_sim as d

import dmipy_replay as dr
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.replay import reference as R
from dmipy_replay import Envelope

REAL_CODE_COMMIT = R.code_commit        # the module fixture patches R.code_commit; its own test needs the real one

D0 = 2e-9
R_SPHERE = 2e-4            # 200 um: sqrt(2 D T) is 4 um over the window, so the diffusion is free to < 1e-4
T_WIN = 4e-3
K_BANDS = 8
N_WALK = 300
B = 1e8
DELTA = 8e-4
BIGDELTA = 2.4e-3
BATTERY = dict(bvals=[0.0, B], dirs=[[1, 0, 0]], ogse_periods=[2], shortd_b=B, shortd_deltas_frac=[0.05],
               delta_frac=0.2, Delta_frac=0.5)
#: the test's own envelope: 2 T/m per axis (its ideal lobes), a band wider than the 8 bands it stores, no contact
ENVELOPE = Envelope(name="test", band_hz=1e9, G_max=2.0, B0_list=(), chi_max=None, rho2_max=None, max_refocusing_pulses=None)
LICENCE_TEXT = "SYNTHETIC LICENCE\n\n" + ("This is the verbatim text of a licence that does not exist. " * 12)
GRID = dict(kind="none", solver="exp(-b D), the closed form of free diffusion")


def _seq():
    return dr.pgse([[1, 0, 0]], DELTA, BIGDELTA, bvalues=[B], n_t=64, slew_rate=np.inf)


def waveforms():
    return (("pgse", _seq()),)


def _spec():
    return d.Sphere(radius=R_SPHERE).spec


def _spec_off():
    """A second free sphere, declared against a direct number that is 5 % off: the pack the gate must fail."""
    return d.Sphere(radius=0.75 * R_SPHERE).spec


def _walk(spec, n, *, T, K, seed, sub_steps=None):
    from dmipy_sim.spec import geometry_from_spec
    return _walk_geometry(int(n), D0, geometry_from_spec(spec), T_max=T, K=K, seed=int(seed), tiers="all",
                                   require_gpu=False, sub_steps=sub_steps)


def _per_walker(pack):
    """The per-walker contribution to the ensemble mean: ``ew * E`` over ``sum(w)`` (replay's own reduction)."""
    w, ew, E = pack.walker_signals(_seq())
    return np.asarray(ew)[:, None] * np.asarray(E) / np.asarray(w).sum()


def _reproduce(pack, quantity, grid):
    """The replayed signal and the ANALYTIC standard error of its ensemble mean."""
    c = _per_walker(pack)[:, -1] * len(np.asarray(pack.walker_signals(_seq())[0]))
    value = float(abs(c.mean()))
    return dict(value=value, se=float(np.std(c.real, ddof=1) / np.sqrt(len(c)) / value),
                se_kind="analytic_mean", solver=grid["solver"],
                se_derivation="sd of the per-walker signal over sqrt(N), the standard error of the mean")


def _served(pack):
    # estimator="naive": the check compares the signal the pack serves with the decoded per-walker channel within
    # the codec's own error, so both sides must be the SAME estimator. The reader's default replay is now an orbit
    # average on a pack whose substrate declares a symmetry (these spheres declare full), which differs from the
    # plain walker mean by the estimator's own statistics (~1e-2 here), not by a codec error; the naive read is
    # the decoded channel itself.
    a = float(np.asarray(pack.replay(_seq(), estimator="naive")).ravel()[-1])
    return abs(a - float(abs(_per_walker(pack)[:, -1].sum())))


def _snippet(uri):
    return (f"import numpy as np\n"
            f"import dmipy_replay as dr\n"
            f"pk = dr.ReplayPack.load({uri!r})\n"
            f"seq = dr.pgse([[1, 0, 0]], {DELTA!r}, {BIGDELTA!r}, bvalues=[{B!r}], n_t=64, slew_rate=np.inf)\n"
            f"print('S = %.5f' % float(np.asarray(pk.replay(seq)).ravel()[-1]))\n")


def _bad_snippet(uri):
    return "raise SystemExit('this snippet does not work')\n"


# --------------------------------------------------------------- the declaration
def _sources(tmp_path, *, licence_text=LICENCE_TEXT, host_record="synthetic v1", missing=False):
    p = tmp_path / "grain.raw"
    p.write_bytes(b"\x00\x01" * 64)
    return [R.Source(key="synthetic", url="https://example.invalid/record", host_record=host_record,
                     licence_id="SYNTHETIC-1.0", licence_url="https://example.invalid/licence",
                     licence_text=licence_text,
                     files=(R.SourceFile(path=str(tmp_path / ("absent.raw" if missing else "grain.raw")),
                                         cite_as="grain.raw", role="the synthetic input"),))]


def _quantity(direct_value, direct_se, *, grid=GRID, verbatim="S(b) = exp(-b D)", se_kind="analytic_mean",
              substrate="sphere", published=None):
    return R.ReferenceQuantity(
        substrate=substrate, name="signal_at_b",
        published=published or R.Published(value=float(np.exp(-B * D0)), unit="-", uncertainty=0.0,
                                           uncertainty_is="exact: it is a closed form",
                                           printed_in="the closed form of free diffusion", locator="exp(-b D)",
                                           verbatim=verbatim),
        direct=R.Direct(value=direct_value, unit="-", se=direct_se, se_kind=se_kind,
                        se_derivation="the closed form evaluated exactly, with the standard error the same "
                                      "walker count would give a Monte-Carlo estimate of it",
                        n_walkers=N_WALK, grid=grid, solver=grid["solver"],
                        source="the closed form; tests/replay/test_substrate_publication.py asserts it"))


def _reference(direct_value=None, direct_se=0.05, **kw):
    exact = float(np.exp(-B * D0))
    q = kw.pop("quantities", None) or (_quantity(direct_value or exact, direct_se),
                                       _quantity(1.25 * exact, 0.002, substrate="sphere-off"))
    base = dict(doi="10.1103/PhysRevE.80.036307", title="Pore-network extraction from "
                                                        "micro-computerized-tomography images",
                published_kind="analytic",
                sample="free diffusion in an unbounded medium", sample_relation="the same material",
                quantities=q,
                parameters=(R.FreeParameter(name="D", value=D0, unit="m^2/s", whose="ours",
                                            where="this test", how="chosen"),),
                description="a synthetic publication", source_note="none", licence_note="synthetic")
    base.update(kw)
    return R.Reference(**base)


def _design(**kw):
    base = dict(window_s=T_WIN, K=K_BANDS, envelope=ENVELOPE, battery=BATTERY,
                waveforms=waveforms,
                # the split-half floor of 300 walkers is a draw per pack, 0.06 and 0.12 on the two spheres at their
                # own seeds: the target sits above both, so the tier holds as designed on either
                tiers=(R.Tier(name="positions", floor_key="floor_max", err_key="err_max", target_floor=0.2),),
                memory_budget_bytes=200_000_000_000, pilot_n=N_WALK, safety=1.4,
                tolerance=R.Tolerance(terms=("quantity.direct.se", "quantity.replay_se",
                                             "quantity.published.uncertainty")),
                systematics=())
    base.update(kw)
    return R.Design(**base)


NO_REFERENCE = object()


def _publication(tmp_path, *, sources=None, reference=NO_REFERENCE, design=None, build=None, publication=None,
            resolver=None):
    build = build or R.Build(specs={"sphere": _spec, "sphere-off": _spec_off},
                             pack_id={"sphere": "synthetic/sphere", "sphere-off": "synthetic/sphere-off"},
                             reproduce=_reproduce, served_vs_channel=_served, served_tier="positions",
                             walk=_walk)
    publication = publication or R.Publication(repo="owner/synthetic", licence="CC-BY-4.0",
                                               citation="a test publication", snippet=_snippet,
                                               snippet_substrate="sphere", dry=True)
    return R.SubstratePublication("synthetic", str(tmp_path), sources=sources or _sources(tmp_path),
                             reference=_reference() if reference is NO_REFERENCE else reference,
                             design=design or _design(), build=build, publication=publication,
                             resolver=resolver or _resolver)


def _resolver(doi, **kw):
    return dict(doi=doi, title="Pore-network extraction from micro-computerized-tomography images",
                type="journal-article", container="Physical Review E", resolved="2026-01-01T00:00:00Z")


# --------------------------------------------------------------- the happy path, once
@pytest.fixture(scope="module")
def ran(tmp_path_factory, monkeypatch_module):
    """The whole pipeline on the synthetic publication, with the direct number taken from the closed form."""
    tmp = tmp_path_factory.mktemp("synthetic")
    fam = _publication(tmp)
    monkeypatch_module.setattr(R, "code_commit", lambda **kw: "0" * 40)
    rec = fam.run()
    return fam, rec


@pytest.fixture(scope="module")
def monkeypatch_module():
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    yield mp
    mp.undo()


def test_every_stage_writes_its_record(ran):
    fam, rec = ran
    assert sorted(rec) == sorted(R.STAGES)
    for s in R.STAGES:
        assert os.path.exists(fam.records.path(s)), s
        assert rec[s]["stage"] == s
    # `sphere` reproduces its declared direct number; `sphere-off` is declared against one 25 % away, so the
    # gate fails THAT pack and only that pack -- the per-pack verdict is what the publish stage reads
    assert not rec["gate"]["passed"]
    assert rec["gate"]["per_substrate"]["sphere"]["passed"]
    assert not rec["gate"]["per_substrate"]["sphere-off"]["passed"]
    assert rec["gate"]["per_substrate"]["sphere-off"]["failures"] == ["sphere-off/reproduces-signal_at_b"]
    assert rec["spec"]["substrates"]["sphere"]["round_trips"]
    w = rec["walk"]["substrates"]["sphere"]
    assert w["K"] == K_BANDS and w["windows"] == dict(n=1, T=T_WIN) and w["block"]["rule"] == "derived"
    assert w["block"]["n_blocks"] * w["block"]["h"] == pytest.approx(T_WIN) and len(w["qv"]["positions"]) == 3
    assert rec["design"]["block"] == rec["design"]["pilot"]["block"] == w["block"]
    assert rec["pack"]["substrates"]["sphere"]["pack"]["block"]["h"] == pytest.approx(w["block"]["h"])
    assert rec["design"]["pilot"]["on_real_window"]
    assert rec["design"]["derived"]["n_walkers"] > 0
    # no record names a local file by its absolute path, this machine's hostname, or a user name
    for f in rec["source"]["sources"].values() if isinstance(rec["source"].get("sources"), dict) else []:
        for row in f.get("files", []):
            assert "read_from" not in row
    import socket
    hostname = socket.gethostname()
    for s in R.STAGES:
        blob = json.dumps(rec[s])
        assert str(fam.dir) not in blob
        if hostname and len(hostname) > 2:
            assert hostname not in blob


@pytest.mark.parametrize("stage", ["source", "reference", "spec", "design", "walk", "pack", "gate", "card"])
def test_a_stage_on_unchanged_inputs_returns_the_record_it_wrote(ran, stage, monkeypatch):
    """Without a measurement, too: the design stage's pilot samples memory, so its record is not a
    deterministic function of its inputs and a re-run that measured again could never return it. Each stage
    asks for its record BEFORE it measures."""
    fam, rec = ran
    before = (fam.records.digest(stage), os.path.getmtime(fam.records.path(stage)))
    if stage in ("design", "walk", "pack", "card"):
        def refuse(*a, **k):
            raise AssertionError(f"the {stage} stage measured again on unchanged inputs")
        monkeypatch.setattr(R, "_PeakRSS", refuse)
        monkeypatch.setattr(R, "_run_snippet", refuse)
        monkeypatch.setattr(R, "_walk_from_pack", refuse)
    again = fam.stage(stage)
    assert again == rec[stage]
    assert (fam.records.digest(stage), os.path.getmtime(fam.records.path(stage))) == before


def test_every_record_seals_itself(ran):
    fam, rec = ran
    for stage in R.STAGES:
        body = {k: v for k, v in rec[stage].items() if k != "body_sha256"}
        assert rec[stage]["body_sha256"] == R._sha256_bytes(R._canonical(body)), stage


def test_an_edited_record_is_not_a_measurement(ran):
    """Every record seals itself with the digest of its own body, so an edited one is refused rather than
    handed to the next stage as a measurement."""
    fam, rec = ran
    held = open(fam.records.path("pack")).read()
    gate = open(fam.records.path("gate")).read()
    try:
        forged = json.loads(held)
        forged["substrates"]["sphere"]["reproduced"]["signal_at_b"]["value"] *= 2.2
        with open(fam.records.path("pack"), "w") as fh:
            json.dump(forged, fh, indent=1, sort_keys=True)
        os.remove(fam.records.path("gate"))
        with pytest.raises(R.ReferenceRefusal, match="does not match its own body_sha256"):
            fam.stage("pack")
    finally:
        for path, body in ((fam.records.path("pack"), held), (fam.records.path("gate"), gate)):
            with open(path, "w") as fh:
                fh.write(body)


def test_a_stage_whose_inputs_changed_is_refused(ran, tmp_path):
    fam, _ = ran
    other = _publication(fam.dir, sources=_sources(tmp_path, host_record="synthetic v2"))
    with pytest.raises(R.ReferenceRefusal, match="was written for other inputs"):
        other.stage("source")


def test_a_record_changed_after_its_successor_read_it_is_refused(ran):
    fam, _ = ran
    body = open(fam.records.path("source")).read()
    try:
        with open(fam.records.path("source"), "a") as fh:
            fh.write("\n")
        with pytest.raises(R.ReferenceRefusal, match="has changed since the reference stage read it"):
            fam.stage("spec")
    finally:
        with open(fam.records.path("source"), "w") as fh:
            fh.write(body)


def test_the_gate_names_what_it_checked(ran):
    _, rec = ran
    names = {c["check"] for c in rec["gate"]["checks"]}
    assert "source/synthetic/licence" in names
    assert "source/synthetic/digests" in names
    assert "reference/doi" in names
    assert "sphere/served-equals-decoded" in names
    assert "sphere/reproduces-signal_at_b" in names
    assert "sphere/pgse-in-band" in names
    assert "sphere/spec-round-trips" in names
    assert rec["gate"]["per_substrate"]["sphere"]["passed"]


def test_the_card_runs_its_snippet_and_states_the_grade(ran):
    fam, rec = ran
    card = open(os.path.join(fam.dir, "README.md")).read()
    assert rec["card"]["snippet"]["stdout"].startswith("S = ")
    assert rec["card"]["snippet"]["seconds"] <= R.SNIPPET_CEILING_S
    assert rec["card"]["grade"] == "analytic"
    assert "**The comparison does not hold.**" in card
    assert "**Grade analytic.**" in card
    assert rec["card"]["snippet"]["stdout"] in card
    assert "previews/sphere.png" in card
    assert os.path.exists(os.path.join(fam.dir, "previews", "sphere.png"))
    assert "| `synthetic/sphere` |" in card


def test_publish_records_what_it_would_upload(ran):
    _, rec = ran
    p = rec["publish"]
    assert p["dry"] and p["withheld"] == ["sphere-off"]
    assert [u["substrate"] for u in p["uploaded"]] == ["sphere"]
    assert p["manifest_verdicts"]["packs/synthetic-sphere.rpk"]["gate"] == "pass"
    off = p["manifest_verdicts"]["packs/synthetic-sphere-off.rpk"]
    assert off["gate"] == "fail" and off["withheld"] and off["gate_failures"]
    assert "records/gate.json" in p["files"] and "README.md" in p["files"]
    assert "records/source.json" in p["files"] and "previews/sphere.png" in p["files"]
    assert "records/publish.json" not in p["files"]              # a record cannot publish itself
    # when this ran, never who or on what machine: no hostname, no user name, no absolute path
    import socket
    assert "actor" not in p and "host" not in p and "user" not in p and p["at"]
    blob = json.dumps(p)
    hostname = socket.gethostname()
    if hostname and len(hostname) > 2:
        assert hostname not in blob
    assert os.environ.get("USER", "\x00no-such-user\x00") not in blob


# --------------------------------------------------------------- the order rule
@pytest.mark.parametrize("stage", ["reference", "spec", "design", "walk", "pack", "gate", "card", "publish"])
def test_no_stage_runs_before_the_one_before_it(tmp_path, stage):
    fam = _publication(tmp_path)
    with pytest.raises(R.ReferenceRefusal, match="is missing; run the .* stage first"):
        fam.stage(stage)


def test_a_name_that_is_not_a_stage_is_refused(tmp_path):
    with pytest.raises(R.ReferenceRefusal, match="is not a stage"):
        _publication(tmp_path).stage("finalize")


# --------------------------------------------------------------- the source stage's refusals
def test_a_licence_title_is_not_a_licence_text(tmp_path):
    fam = _publication(tmp_path, sources=_sources(tmp_path, licence_text="CC BY 4.0"))
    with pytest.raises(R.ReferenceRefusal, match="a licence TITLE is not a licence text"):
        fam.stage("source")


def test_a_source_without_a_host_record_is_refused(tmp_path):
    fam = _publication(tmp_path, sources=_sources(tmp_path, host_record=""))
    with pytest.raises(R.ReferenceRefusal, match="no host_record"):
        fam.stage("source")


def test_a_file_that_cannot_be_digested_is_refused(tmp_path):
    fam = _publication(tmp_path, sources=_sources(tmp_path, missing=True))
    with pytest.raises(R.ReferenceRefusal, match="without a digest per file is refused"):
        fam.stage("source")


# --------------------------------------------------------------- the reference stage's refusals
def _upto_source(tmp_path, **kw):
    os.makedirs(tmp_path, exist_ok=True)
    fam = _publication(tmp_path, **kw)
    fam.stage("source")
    return fam


def test_a_reference_without_a_doi_is_refused(tmp_path):
    fam = _upto_source(tmp_path, reference=_reference(doi=""))
    with pytest.raises(R.ReferenceRefusal, match="no DOI"):
        fam.stage("reference")


def test_a_doi_whose_title_does_not_match_is_refused(tmp_path):
    fam = _upto_source(tmp_path, reference=_reference(title="Something else entirely"))
    with pytest.raises(R.ReferenceRefusal, match="do not describe one work"):
        fam.stage("reference")


def test_a_doi_that_does_not_resolve_is_refused(tmp_path):
    def dead(doi, **kw):
        raise R.ReferenceRefusal(f"reference: the DOI {doi!r} did not resolve through Crossref")
    fam = _upto_source(tmp_path, resolver=dead)
    with pytest.raises(R.ReferenceRefusal, match="did not resolve through Crossref"):
        fam.stage("reference")


def test_a_free_parameter_with_no_owner_is_refused(tmp_path):
    ref = _reference(parameters=(R.FreeParameter(name="D", value=D0, unit="m^2/s", whose="assumed",
                                                 where="x", how="y"),))
    fam = _upto_source(tmp_path, reference=ref)
    with pytest.raises(R.ReferenceRefusal, match="every free parameter is one of"):
        fam.stage("reference")


def test_a_reference_number_without_a_verbatim_quote_is_refused(tmp_path):
    ref = _reference(quantities=(_quantity(0.5, 0.05, verbatim="  "),))
    fam = _upto_source(tmp_path, reference=ref)
    with pytest.raises(R.ReferenceRefusal, match="quotes nothing from"):
        fam.stage("reference")


def test_a_resampled_error_bar_is_not_a_standard_error(tmp_path):
    ref = _reference(quantities=(_quantity(0.5, 0.05, se_kind="fold_spread"),))
    fam = _upto_source(tmp_path, reference=ref)
    with pytest.raises(R.ReferenceRefusal, match="never a fold spread or a split half"):
        fam.stage("reference")


def test_a_number_from_a_document_needs_that_documents_identifier(tmp_path):
    """The verified DOI was the 2009 paper; the number is printed in the thesis, whose identifier was an hdl
    handle in prose, never resolved or title-compared. A thesis HAS a DOI -- Talabi's is the DataCite
    10.25560/4261 -- so the document the number comes from is resolved too."""
    pub = R.Published(value=0.5, unit="-", uncertainty=0.0, uncertainty_is="none stated",
                      printed_in="Somebody (2008), A thesis", locator="Table 1", verbatim="a row")
    fam = _upto_source(tmp_path, reference=_reference(published_kind="number",
                                                      quantities=(_quantity(0.5, 0.05, published=pub),)))
    with pytest.raises(R.ReferenceRefusal, match="cites no identifier for it"):
        fam.stage("reference")


def test_a_documents_identifier_must_describe_that_document(tmp_path):
    pub = R.Published(value=0.5, unit="-", uncertainty=0.0, uncertainty_is="none stated",
                      printed_in="Somebody (2008), Quite another thesis", locator="Table 1", verbatim="a row",
                      document="10.0/x")
    fam = _upto_source(tmp_path, reference=_reference(published_kind="number",
                                                      quantities=(_quantity(0.5, 0.05, published=pub),)))
    with pytest.raises(R.ReferenceRefusal, match="do not describe one thing"):
        fam.stage("reference")


def test_released_data_is_a_reference_kind_and_needs_its_digest(tmp_path):
    """parity-fixtures, winther-g6-axons and disco-replay reproduce released DATA -- a signal, per-axon signals,
    a volume. The vocabulary could not say so, and the "verbatim line" rule would have made them invent one."""
    bare = R.Published(value=0.5, unit="-", uncertainty=0.0, uncertainty_is="none stated",
                       printed_in="their released DWI", locator="the b = 0 rows")
    fam = _upto_source(tmp_path / "bare", reference=_reference(published_kind="data",
                                                              quantities=(_quantity(0.5, 0.05, published=bare),)))
    with pytest.raises(R.ReferenceRefusal, match="records the data's URL and its sha256"):
        fam.stage("reference")
    good = R.Published(value=0.5, unit="-", uncertainty=0.0, uncertainty_is="none stated",
                       printed_in="their released DWI", locator="the b = 0 rows",
                       data_url="https://example.invalid/dwi.bfloat", data_sha256="ab" * 32)
    fam2 = _upto_source(tmp_path / "good", reference=_reference(published_kind="data",
                                                               quantities=(_quantity(0.5, 0.05, published=good),)))
    rec = fam2.stage("reference")
    assert R.grade_of(rec) == "A"                      # released data on the released geometry is an A
    assert "the released data itself" in R.grade_reason(rec)


def test_a_direct_measurement_without_a_grid_is_refused(tmp_path):
    q = _quantity(0.5, 0.05)
    q = R.ReferenceQuantity(substrate=q.substrate, name=q.name, published=q.published,
                            direct=R.Direct(value=0.5, unit="-", se=0.05, se_kind="analytic_mean",
                                            se_derivation="x", n_walkers=N_WALK, grid={}, solver="x",
                                            source="y"))
    fam = _upto_source(tmp_path, reference=_reference(quantities=(q,)))
    with pytest.raises(R.ReferenceRefusal, match="states no se derivation, grid or solver"):
        fam.stage("reference")


def test_a_quantity_about_no_substrate_of_the_publication_is_refused(tmp_path):
    q = _quantity(0.5, 0.05)
    q = R.ReferenceQuantity(substrate="granite", name=q.name, published=q.published, direct=q.direct)
    fam = _upto_source(tmp_path, reference=_reference(quantities=(q,)))
    with pytest.raises(R.ReferenceRefusal, match="not one of this publication's substrates"):
        fam.stage("reference")


def test_a_publication_with_no_reference_records_none_and_may_publish(tmp_path):
    fam = _upto_source(tmp_path, reference=None)
    rec = fam.stage("reference")
    assert rec["absent"]
    assert R.grade_of(rec) == "none"


# --------------------------------------------------------------- the spec stage's refusals
def test_a_spec_citing_a_digest_no_source_holds_is_refused(tmp_path, monkeypatch):
    fam = _upto_source(tmp_path)
    fam.stage("reference")
    def forged():
        spec = _spec()
        from dataclasses import replace
        from dmipy_replay.spec.substrate import Surface, Wall
        w = spec.walls[0]
        return replace(spec, walls=[replace(w, surface=Surface(**{**w.surface.__dict__, "file": "x.ply",
                                                                 "format": "ply", "sha256": "ab" * 32}))])
    fam.build.specs["sphere"] = forged
    with pytest.raises(R.ReferenceRefusal, match="the source record does not hold"):
        fam.stage("spec")


# --------------------------------------------------------------- the design's envelope and the budget
def _upto_spec(tmp_path, **kw):
    fam = _publication(tmp_path, **kw)
    for st in ("source", "reference", "spec"):
        fam.stage(st)
    return fam


def test_a_waveform_declared_twice_is_refused(tmp_path):
    """`waveforms()` used to de-duplicate silently, which hid that a publication's `delta_frac` and its
    `shortd_deltas_frac` named the same delta twice."""
    fam = _upto_spec(tmp_path, design=_design(waveforms=lambda: (("pgse", _seq()), ("pgse", _seq()))))
    with pytest.raises(R.ReferenceRefusal, match="is declared twice"):
        fam.stage("design")


def test_a_waveform_beyond_the_envelope_the_pack_is_built_to_is_refused(tmp_path):
    """`design.envelope` and `design.waveforms` were two 'declared envelopes' nothing tied together."""
    hot = dr.pgse([[1, 0, 0]], DELTA, BIGDELTA, bvalues=[10 * B], n_t=64, slew_rate=np.inf)
    fam = _upto_spec(tmp_path, design=_design(waveforms=lambda: (("pgse-hot", hot),)))
    with pytest.raises(R.ReferenceRefusal, match="the envelope the pack is BUILT to certifies"):
        fam.stage("design")


def test_the_walk_is_held_to_its_MEASURED_peak(tmp_path, monkeypatch):
    """Before the walk the budget is the design's own cap, so that check can only fire on a record the
    derivation did not write; after it, the walk's sampled peak is a measurement the projection can under-read,
    and the budget is a hard cap on THAT."""
    fam = _upto_spec(tmp_path)
    fam.stage("design")
    huge = int(fam.records.read("design")["memory_budget_bytes"]) * 4

    class _Big:
        peak = huge

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(R, "_PeakRSS", lambda *a, **k: _Big())
    with pytest.raises(R.ReferenceRefusal, match="the measurement, not the projection"):
        fam.stage("walk")


def test_a_design_without_a_walk_is_refused(tmp_path):
    """The pilot walks, so a publication whose packs already exist still declares how to walk: the pilot is what
    makes the walker count measured."""
    one = _reference(quantities=(_quantity(float(np.exp(-B * D0)), 0.05),))
    fam = _upto_spec(tmp_path, reference=one,
                     build=R.Build(specs={"sphere": _spec}, pack_id={"sphere": "synthetic/sphere"},
                                   reproduce=_reproduce, served_vs_channel=_served, served_tier="positions",
                                   walk=None,
                                   recorded={"sphere": R.RecordedWalk(pack_path="x.rpk", sub_steps=1,
                                                                      illegal_crossings=0, evidence="a log")}))
    with pytest.raises(R.ReferenceRefusal, match="build.walk is required"):
        fam.stage("design")


def test_a_publication_with_neither_a_walk_nor_a_recorded_one_is_refused(tmp_path):
    with pytest.raises(R.ReferenceRefusal, match="declares neither a walk nor a recorded walk"):
        _publication(tmp_path, build=R.Build(specs={"sphere": _spec}, pack_id={"sphere": "s"}, reproduce=_reproduce,
                                        served_vs_channel=_served, served_tier="positions"))


def test_a_tier_the_pack_does_not_certify_is_refused(tmp_path):
    """"Not applicable" is not a certificate: a declared tier reads a field the pack's own fidelity carries."""
    fam = _upto_spec(tmp_path, design=_design(tiers=(R.Tier(name="field", floor_key="floor_field",
                                                            err_key="err_field", target_floor=0.1),)))
    with pytest.raises(R.ReferenceRefusal, match="a declared tier is certified, never 'not applicable'"):
        fam.stage("design")


def test_a_served_tier_the_design_does_not_declare_is_refused(tmp_path, monkeypatch):
    build = R.Build(specs={"sphere": _spec}, pack_id={"sphere": "synthetic/sphere"}, reproduce=_reproduce,
                    served_vs_channel=_served, served_tier="contact", walk=_walk)
    fam = _upto_spec(tmp_path, build=build,
                     reference=_reference(quantities=(_quantity(float(np.exp(-B * D0)), 0.05),)))
    fam.stage("design")
    fam.stage("walk")
    with pytest.raises(R.ReferenceRefusal, match="the served-vs-decoded check is declared against the tier"):
        fam.stage("pack")


def test_a_recorded_walk_without_the_engines_counters_is_refused(tmp_path):
    """A walk record carries the counters the engine reported and the log they were reported in."""
    import dataclasses
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.container import save_pack
    plain = _publication(tmp_path, reference=_reference(quantities=(_quantity(float(np.exp(-B * D0)), 0.05),)))
    for st in ("source", "reference", "spec", "design", "walk"):
        plain.stage(st)
    real = os.path.join(plain.dir, "packs", "real.rpk")
    os.makedirs(os.path.dirname(real), exist_ok=True)
    from dmipy_sim.coefficient_walk import CoefficientWalk
    walk = CoefficientWalk.load(os.path.join(plain.dir, plain.records.read("walk")["substrates"]["sphere"]["walk_path"]))
    save_pack(build_replay_pack(walk, id="synthetic/sphere", K=8, envelope=ENVELOPE, battery=BATTERY, license="CC-BY-4.0",
                                citation="a test pack", position_container="derived", blt_container="derived",
                                verbose=False), real)
    (tmp_path / "bare").mkdir(exist_ok=True)
    fam = _publication(tmp_path / "bare",
                  reference=_reference(quantities=(_quantity(float(np.exp(-B * D0)), 0.05),)),
                  build=dataclasses.replace(
                      R.Build(specs={"sphere": _spec}, pack_id={"sphere": "synthetic/sphere"},
                              reproduce=_reproduce, served_vs_channel=_served, served_tier="positions",
                              walk=_walk),
                      recorded={"sphere": R.RecordedWalk(pack_path=real, sub_steps=1, illegal_crossings=None,
                                                         evidence="")}))
    for st in ("source", "reference", "spec", "design"):
        fam.stage(st)
    with pytest.raises(R.ReferenceRefusal, match="names the log the engine's counters were reported in"):
        fam.stage("walk")
    # with the counters declared, a pack too short-lived to have left a run record is refused on that
    import dataclasses
    fam2 = R.SubstratePublication("synthetic", str(tmp_path / "bare"), sources=fam.sources, reference=fam.reference,
                             design=fam.design, publication=fam.publication, resolver=_resolver,
                             build=dataclasses.replace(fam.build, recorded={
                                 "sphere": R.RecordedWalk(pack_path=real, sub_steps=1, illegal_crossings=0,
                                                          evidence="a log")}))
    with pytest.raises(R.ReferenceRefusal, match="carries no recorded resident peak for its walk"):
        fam2.stage("walk")


def test_a_spec_that_does_not_round_trip_is_refused(tmp_path, monkeypatch):
    fam = _publication(tmp_path)
    fam.stage("source")
    fam.stage("reference")
    from dmipy_sim import spec as spec_pkg
    real = spec_pkg.spec_of

    def lossy(geom):
        from dataclasses import replace
        back = real(geom)
        return replace(back, domain=replace(back.domain, boundary=["open", "open", "reflect"]))

    monkeypatch.setattr("dmipy_sim.spec.spec_of", lossy)
    with pytest.raises(R.ReferenceRefusal, match="a spec the engine cannot rebuild"):
        fam.stage("spec")


def test_code_commit_refuses_a_dirty_or_unpushed_tree(monkeypatch):
    """A manifest row that names a commit nobody can fetch is not provenance."""
    import subprocess as sp
    calls = {}

    def fake(args, **kw):
        key = tuple(args[3:])
        calls.setdefault("seen", []).append(key)
        out = {("rev-parse", "HEAD"): "f" * 40,
               ("status", "--porcelain"): calls.get("dirty", ""),
               ("branch", "-r", "--contains", "f" * 40): calls.get("remote", "  origin/main")}[key]
        return sp.CompletedProcess(args, 0, out, "")

    monkeypatch.setattr(R.subprocess, "run", fake)
    assert REAL_CODE_COMMIT() == "f" * 40
    calls["dirty"] = " M dmipy_sim/replay/reference.py"
    with pytest.raises(R.ReferenceRefusal, match="is dirty"):
        REAL_CODE_COMMIT()
    calls["dirty"], calls["remote"] = "", ""
    with pytest.raises(R.ReferenceRefusal, match="is on no remote branch"):
        REAL_CODE_COMMIT()
    assert REAL_CODE_COMMIT(require_clean=False) == "f" * 40


# --------------------------------------------------------------- the tolerance
def test_a_tolerance_term_that_is_a_literal_is_refused():
    with pytest.raises(R.ReferenceRefusal, match="is a literal"):
        R.tolerance_of(dict(terms=[0.005], combine="quadrature"), {})


def test_a_coverage_factor_is_not_a_tolerance_term():
    with pytest.raises(R.ReferenceRefusal, match="no coverage factor"):
        R.tolerance_of(dict(terms=["design.coverage_factor"], combine="quadrature"),
                       dict(design=dict(coverage_factor=2.0)))


def test_a_fold_spread_is_not_a_tolerance_term():
    with pytest.raises(R.ReferenceRefusal, match="no coverage factor and no resampled error bar"):
        R.tolerance_of(dict(terms=["quantity.fold_spread"], combine="quadrature"),
                       dict(quantity=dict(fold_spread=0.01)))


def test_a_term_that_does_not_resolve_is_refused():
    with pytest.raises(R.ReferenceRefusal, match="does not resolve"):
        R.tolerance_of(dict(terms=["quantity.direct.se"], combine="quadrature"), dict(quantity={}))


def test_no_terms_is_not_a_gate():
    with pytest.raises(R.ReferenceRefusal, match="a gate with no budget is not a gate"):
        R.tolerance_of(dict(terms=[], combine="quadrature"), {})


def test_terms_are_combined_in_quadrature_and_nothing_else():
    ctx = dict(a=dict(x=0.003), b=dict(y=0.004))
    terms, tol = R.tolerance_of(dict(terms=["a.x", "b.y"], combine="quadrature"), ctx)
    assert terms == {"a.x": 0.003, "b.y": 0.004}
    assert tol == pytest.approx(0.005)
    with pytest.raises(R.ReferenceRefusal, match="combined in quadrature"):
        R.tolerance_of(dict(terms=["a.x"], combine="sum"), ctx)


# --------------------------------------------------------------- the pass band
def test_a_one_sigma_criterion_is_not_a_criterion():
    """MEASURED: over four comparisons a one-standard-error rule fails a CORRECT publication 78 % of the time. The
    band is derived from the comparison count and a DECLARED false-failure rate, before the gate runs."""
    band = R.pass_band(4, 42631, false_failure_rate=0.01)
    assert band["k"] == pytest.approx(3.0235, abs=1e-3)
    assert band["one_sigma_false_failure_rate"] > 0.75
    assert R.pass_band(1, 42631, false_failure_rate=0.01)["k"] < band["k"]     # fewer comparisons, tighter band
    assert R.pass_band(4, 42631, false_failure_rate=0.05)["k"] < band["k"]     # a looser rate, tighter band


def test_the_pass_band_is_the_one_multiplicity_quantile_in_the_repo():
    """`cross_engine_parity.multiplicity_thresholds` reads the same quantile, so the two cannot drift."""
    from examples.validation.cross_engine_parity import multiplicity_thresholds
    for m, nu in ((360, 99999), (100, 99999)):
        assert multiplicity_thresholds(m, nu)["k_family_wise"] == R.pass_band(m, nu, false_failure_rate=0.5)["k"]


@pytest.mark.parametrize("args,kw,match", [
    ((0, 10), dict(false_failure_rate=0.01), "must be positive"),
    ((4, 0), dict(false_failure_rate=0.01), "must be positive"),
    ((4, 10), dict(false_failure_rate=0.0), "not a probability"),
    ((4, 10), dict(false_failure_rate=1.0), "not a probability"),
])
def test_the_pass_band_refuses_what_is_not_a_band(args, kw, match):
    with pytest.raises(R.ReferenceRefusal, match=match):
        R.pass_band(*args, **kw)


def test_the_gate_reads_its_band_from_the_design_record(ran):
    fam, rec = ran
    band = rec["design"]["pass_band"]
    assert band["n_comparisons"] == 2 * len(rec["reference"]["quantities"])
    assert band["dof"] == rec["design"]["derived"]["n_walkers"] - 1
    assert band["false_failure_rate"] == 0.01
    c = next(c for c in rec["gate"]["checks"] if c["check"] == "sphere/reproduces-signal_at_b")
    assert c["k"] == band["k"]
    assert c["tolerance"] == pytest.approx(band["k"] * c["standard_uncertainty"])
    assert c["sigma"] == pytest.approx(c["relative"] / c["standard_uncertainty"])


def test_the_gate_contains_no_typed_tolerance():
    """Every threshold the gate applies comes from a record. A float literal in its body would be one that
    does not, which is how a pack 2.2x off its reference passed (#482)."""
    src = inspect.getsource(R._gate_checks)
    body = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
    assert not re.findall(r"\d+\.\d|\d+[eE][-+]?\d", body), re.findall(r"\d+\.\d|\d+[eE][-+]?\d", body)


# --------------------------------------------------------------- the gate's verdicts
def test_the_gate_fails_a_reproduction_outside_the_tolerance(ran):
    fam, rec = ran
    pk = json.loads(json.dumps(rec["pack"]))
    q = pk["substrates"]["sphere"]["reproduced"]["signal_at_b"]
    q["value"] = q["value"] * 2.2
    checks = R._gate_checks(dict(rec, pack=pk))
    bad = [c for c in checks if c["check"] == "sphere/reproduces-signal_at_b"]
    assert bad and not bad[0]["passed"] and bad[0]["relative"] > bad[0]["tolerance"]
    passed, failures, per = R.gate_verdict(checks)
    assert not passed and not per["sphere"]["passed"]


def test_the_gate_fails_a_reproduction_on_another_grid(ran):
    fam, rec = ran
    pk = json.loads(json.dumps(rec["pack"]))
    pk["substrates"]["sphere"]["reproduced"]["signal_at_b"]["grid"] = dict(kind="coarser")
    checks = R._gate_checks(dict(rec, pack=pk))
    bad = [c for c in checks if c["check"].endswith("-on-the-recorded-grid")]
    assert bad and not bad[0]["passed"]


def test_the_gate_fails_a_waveform_out_of_band(ran):
    fam, rec = ran
    pk = json.loads(json.dumps(rec["pack"]))
    pk["substrates"]["sphere"]["waveforms"][0].update(in_band=False)
    checks = R._gate_checks(dict(rec, pack=pk))
    assert not [c for c in checks if c["check"] == "sphere/pgse-in-band"][0]["passed"]


def test_the_gate_fails_a_dropped_waveform(ran):
    fam, rec = ran
    pk = json.loads(json.dumps(rec["pack"]))
    pk["substrates"]["sphere"]["waveforms"] = []
    checks = R._gate_checks(dict(rec, pack=pk))
    assert not [c for c in checks if c["check"].endswith("envelope-is-the-declared-one")][0]["passed"]


def test_the_gate_fails_served_beyond_the_codec(ran):
    fam, rec = ran
    pk = json.loads(json.dumps(rec["pack"]))
    sub = pk["substrates"]["sphere"]
    sub["served_vs_channel"] = sub["served_vs_channel_bound"] * 10 + 1e-9
    checks = R._gate_checks(dict(rec, pack=pk))
    assert not [c for c in checks if c["check"].endswith("served-equals-decoded")][0]["passed"]


def test_a_tier_the_design_promised_must_hold(ran):
    """`trade` excused EVERY tier, so the design's own prediction could be falsified unseen: F42A's contact
    floor came out 0.00589 where the pilot's 1/sqrt(N) scaling predicted 0.00488, under a trade note naming
    contact as the tier that holds."""
    fam, rec = ran
    pk = json.loads(json.dumps(rec["pack"]))
    des = json.loads(json.dumps(rec["design"]))
    des["derived"]["tiers_that_hold"] = ["positions"]
    des["trade"] = "the budget allows fewer walkers than the floor asks"
    pk["substrates"]["sphere"]["tiers"]["positions"]["meets_target"] = False
    c = [c for c in R._gate_checks(dict(rec, pack=pk, design=des))
         if c["check"] == "sphere/tier-positions-holds-as-designed"]
    assert c and not c[0]["passed"] and "falsified" in c[0]["detail"]
    des["derived"]["tiers_that_hold"] = []               # the design never promised it: the trade excuses it
    c = [c for c in R._gate_checks(dict(rec, pack=pk, design=des))
         if c["check"] == "sphere/tier-positions-target-or-trade"]
    assert c and c[0]["passed"]


def test_a_tier_below_target_needs_the_design_records_trade(ran):
    fam, rec = ran
    pk = json.loads(json.dumps(rec["pack"]))
    pk["substrates"]["sphere"]["tiers"]["positions"]["meets_target"] = False
    des = json.loads(json.dumps(rec["design"]))
    des["derived"]["tiers_that_hold"] = []
    des["trade"] = None
    assert not [c for c in R._gate_checks(dict(rec, pack=pk, design=des))
                if c["check"].endswith("tier-positions-target-or-trade")][0]["passed"]
    des["trade"] = "the budget allows fewer walkers than the floor asks"
    assert [c for c in R._gate_checks(dict(rec, pack=pk, design=des))
            if c["check"].endswith("tier-positions-target-or-trade")][0]["passed"]


def test_the_gate_compares_us_with_them_and_not_only_with_ourselves(ran):
    """A `reproduces-` check compares two routes of one engine; the publication exists to reproduce a PUBLISHED
    number, and the gate must say how far it is. `ling-sand-packs` sat 17.7 % from its measurement under a card
    saying every check passed."""
    fam, rec = ran
    names = {c["check"] for c in rec["gate"]["checks"]}
    assert "sphere/published-signal_at_b" in names
    c = next(c for c in rec["gate"]["checks"] if c["check"] == "sphere/published-signal_at_b")
    published = next(q for q in rec["reference"]["quantities"] if q["substrate"] == "sphere")["published"]
    got = rec["pack"]["substrates"]["sphere"]["reproduced"]["signal_at_b"]["value"]
    assert c["relative"] == pytest.approx(abs(got - published["value"]) / abs(published["value"]))
    assert c["uncertainty_stated"] is False              # the closed form states none, so it cannot fail


def test_a_published_disagreement_reaches_paragraph_one_even_when_it_cannot_fail(ran):
    """A publication with no stated uncertainty cannot be failed against; the disagreement is recorded as a
    number and the card's first paragraph states it, which is the whole of the Ling lesson."""
    fam, rec = ran
    gate = json.loads(json.dumps(rec["gate"]))
    c = next(c for c in gate["checks"] if c["check"] == "sphere/published-signal_at_b")
    c.update(relative=c["tolerance"] * 10 + 1.0, uncertainty_stated=False, passed=True)
    bad = R._disagreements(gate)
    assert [x["check"] for x in bad if x["check"].startswith("sphere/published-")] == \
        ["sphere/published-signal_at_b"]
    card = R._render_card("synthetic", "owner/synthetic", fam.read_all("pack"), gate,
                          fam.records.read("card")["previews"], "print(1)", dict(stdout="1", seconds=0.1),
                          "packs/x.rpk")
    opening = card.split("## The packs")[0]
    assert "`sphere`: " in opening and "cannot be failed on and is recorded instead" in opening
    only_published = json.loads(json.dumps(gate))
    for x in only_published["checks"]:                      # with nothing FAILING, the wording is the milder one
        x["passed"] = True if "/reproduces-" in x["check"] else x["passed"]
    only_published["failures"] = []
    card2 = R._render_card("synthetic", "owner/synthetic", fam.read_all("pack"), only_published,
                           fam.records.read("card")["previews"], "print(1)", dict(stdout="1", seconds=0.1),
                           "packs/x.rpk")
    assert "disagree with the published number" in card2.split("## The packs")[0]


def test_a_published_value_with_a_stated_uncertainty_can_fail(ran):
    fam, rec = ran
    pk = json.loads(json.dumps(rec["pack"]))
    ref = json.loads(json.dumps(rec["reference"]))
    for q in ref["quantities"]:
        q["published"]["uncertainty"] = 1e-4                         # they state one, tightly
        q["published"]["uncertainty_is"] = "stated in the paper"
    pk["substrates"]["sphere"]["reproduced"]["signal_at_b"]["value"] *= 1.5
    c = next(c for c in R._gate_checks(dict(rec, pack=pk, reference=ref))
             if c["check"] == "sphere/published-signal_at_b")
    assert c["uncertainty_stated"] and not c["passed"]


# --------------------------------------------------------------- the grade rule
def test_the_released_geometry_is_derived_from_the_parameters(tmp_path):
    """`same_released_geometry` was a hand-set boolean the publication's own record contradicted: imperial-rocks
    marked its crop `ours` -- Talabi's 0.377 porosity is unreachable over all 3,442,951 crops -- and still
    claimed A. A parameter marked `ours` that changes the geometry now makes it B, and the card says which."""
    geo = R.FreeParameter(name="crop", value="central 300^3", unit="voxels", whose="ours",
                          changes_geometry=True, where="theirs states the size, not the offset", how="ours")
    theirs = R.FreeParameter(name="crop", value="theirs", unit="voxels", whose="theirs",
                             changes_geometry=True, where="stated", how="theirs")
    for params, same, grade in ((theirs, True, "A"), (geo, False, "B")):
        here = tmp_path / ("same" if same else "ours")
        here.mkdir()
        doc = R.Published(value=0.5, unit="-", uncertainty=0.0, uncertainty_is="none stated",
                          printed_in="Pore-network extraction from micro-computerized-tomography images",
                          locator="Table 1", verbatim="a row", document="10.1103/PhysRevE.80.036307")
        fam = _upto_source(here,
                           reference=_reference(published_kind="number",
                                                quantities=(_quantity(0.5, 0.05, published=doc),),
                                                parameters=(params, R.FreeParameter(
                                                    name="D", value=D0, unit="m^2/s", whose="ours",
                                                    where="x", how="y"))))
        rec = fam.stage("reference")
        assert rec["same_released_geometry"] is same
        assert R.grade_of(rec) == grade
        assert rec["geometry_parameters_ours"] == ([] if same else ["crop"])
    assert "NOT on the released geometry" in R.grade_reason(rec)
    assert "same_released_geometry" not in {f.name for f in R.Reference.__dataclass_fields__.values()}


@pytest.mark.parametrize("record,grade", [
    (dict(published_kind="number", same_released_geometry=True), "A"),
    (dict(published_kind="number", same_released_geometry=False), "B"),
    (dict(published_kind="figure", same_released_geometry=True), "B"),
    (dict(published_kind="figure", same_released_geometry=False), "B"),
    (dict(published_kind="analytic", same_released_geometry=True), "analytic"),
    (dict(published_kind="none", same_released_geometry=True), "none"),
    (dict(absent="no published quantity"), "none"),
    (None, "none"),
])
def test_the_grade_follows_from_the_reference_record(record, grade):
    assert R.grade_of(record) == grade


def test_a_reference_record_cannot_state_its_own_grade(tmp_path):
    """The grade is not a field: it is computed. `ling-sand-packs` wrote "A" for a paper with no number."""
    assert "grade" not in {f.name for f in R.Reference.__dataclass_fields__.values()}
    assert "grade" not in {f.name for f in R.Published.__dataclass_fields__.values()}


# --------------------------------------------------------------- the card stage
def test_a_card_whose_snippet_fails_is_not_written(tmp_path, monkeypatch):
    fam, _ = _prepared(tmp_path, monkeypatch, snippet=_bad_snippet)
    with pytest.raises(R.ReferenceRefusal, match="does not produce"):
        fam.stage("card")
    assert not os.path.exists(os.path.join(fam.dir, "README.md"))


def test_a_snippet_that_does_not_finish_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "SNIPPET_CEILING_S", 1.0)
    with pytest.raises(R.ReferenceRefusal, match="did not finish in"):
        R._run_snippet("import time\ntime.sleep(30)\n", str(tmp_path))


def test_a_snippet_is_run_against_the_code_that_built_the_card(tmp_path):
    out = R._run_snippet("import dmipy_sim, os\nprint(os.path.dirname(os.path.dirname(dmipy_sim.__file__)))\n",
                         str(tmp_path))
    assert out["stdout"] == os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(R.__file__))))


# --------------------------------------------------------------- the publish stage
def test_publish_refuses_when_the_gate_passed_no_pack(tmp_path, monkeypatch):
    fam, rec = _prepared(tmp_path, monkeypatch)
    gate = json.loads(open(fam.records.path("gate")).read())
    gate["per_substrate"]["sphere"]["passed"] = False
    gate["failures"] = ["sphere/reproduces-signal_at_b: it does not"]
    with open(fam.records.path("gate"), "w") as fh:
        json.dump(gate, fh, indent=1, sort_keys=True)
    fam.stage("card")                                  # the card is written, and states the failure
    assert "**FAIL**" in open(os.path.join(fam.dir, "README.md")).read()
    with pytest.raises(R.ReferenceRefusal, match="the gate passed no pack"):
        fam.stage("publish")


def test_publish_refuses_a_record_changed_after_the_gate(tmp_path, monkeypatch):
    fam, rec = _prepared(tmp_path, monkeypatch)
    fam.stage("card")
    with open(fam.records.path("design"), "a") as fh:
        fh.write("\n")
    with pytest.raises(R.ReferenceRefusal, match="changed since"):
        fam.stage("publish")


def test_the_manifest_carries_the_gate_verdict_per_pack(tmp_path, monkeypatch):
    """A withheld pack is not deleted -- its bytes are the maintainer's -- but it must not sit in the manifest
    with nothing to say the gate failed it."""
    from dmipy_sim.replay.hub import FakeHub
    from dmipy_sim.replay import publish as pub
    hub = FakeHub(str(tmp_path / "hub"))
    pubn = R.Publication(repo="owner/synthetic", licence="CC-BY-4.0", citation="a test publication",
                         snippet=_snippet, snippet_substrate="sphere", dry=False)
    fam = _publication(tmp_path, publication=pubn)
    fam._hub = hub
    monkeypatch.setattr(R, "code_commit", lambda **k: "0" * 40)
    for st in ("source", "reference", "spec", "design", "walk", "pack", "gate", "card"):
        fam.stage(st)
    rec = fam.read_all("pack")
    off = rec["pack"]["substrates"]["sphere-off"]["pack"]
    local = os.path.join(fam.dir, off["path_local"])
    pub.publish(local, "owner/synthetic", path="packs/synthetic-sphere-off.rpk", hub=hub)  # an earlier run's
    fam.stage("publish")
    rows = {r["path"]: r for r in json.load(open(os.path.join(hub.root, "manifest.json")))["packs"]}
    assert rows["packs/synthetic-sphere.rpk"]["gate"] == "pass"
    assert rows["packs/synthetic-sphere.rpk"]["withheld"] is False
    assert rows["packs/synthetic-sphere-off.rpk"]["gate"] == "fail"
    assert rows["packs/synthetic-sphere-off.rpk"]["withheld"] is True
    assert rows["packs/synthetic-sphere-off.rpk"]["gate_failures"] == ["sphere-off/reproduces-signal_at_b"]
    assert rows["packs/synthetic-sphere-off.rpk"]["gate_record"] == "records/gate.json"
    assert rows["packs/synthetic-sphere-off.rpk"]["sha256"] == off["sha256"]      # the bytes are untouched


def test_the_manifest_and_the_card_name_the_built_and_the_published_commit_distinctly(tmp_path, monkeypatch):
    """dmipy-sim#499: the manifest row and the card state the SAME built commit -- the one the pack's own
    provenance records, sealed in its header and never corrected after the fact -- and each separately names the
    publishing commit, never one unlabelled ``commit`` meaning two different facts."""
    from dmipy_sim.replay.hub import FakeHub
    hub = FakeHub(str(tmp_path / "hub"))
    pubn = R.Publication(repo="owner/synthetic", licence="CC-BY-4.0", citation="a test publication",
                         snippet=_snippet, snippet_substrate="sphere", dry=False)
    fam = _publication(tmp_path, publication=pubn)
    fam._hub = hub
    fake_published = "9" * 40
    monkeypatch.setattr(R, "code_commit", lambda **k: fake_published)
    for st in ("source", "reference", "spec", "design", "walk", "pack", "gate", "card", "publish"):
        fam.stage(st)
    rec = fam.read_all("pack")
    built = rec["pack"]["substrates"]["sphere"]["pack"]["built_commit"]
    if not built:
        pytest.skip("the running code is not a git checkout, so the walk's provenance carries no built commit")
    assert len(built) == 40 and built != fake_published                  # the walk's own real commit, unpatched

    man = json.load(open(os.path.join(hub.root, "manifest.json")))
    row = next(r for r in man["packs"] if r["path"].endswith("synthetic-sphere.rpk"))
    assert row["built_commit"] == built                     # manifest row and pack record state the same built commit
    assert row["published_commit"] == fake_published        # the publishing commit, named as such and not "commit"
    assert row["built_commit"] != row["published_commit"]

    card = open(os.path.join(fam.dir, "README.md")).read()
    assert f"built {built[:8]}, published {fake_published[:8]}" in card


def _prepared(tmp_path, monkeypatch, **kw):
    """The synthetic publication run as far as the gate, in its own directory."""
    pub = R.Publication(repo="owner/synthetic", licence="CC-BY-4.0", citation="a test publication",
                        snippet=kw.pop("snippet", _snippet), snippet_substrate="sphere", dry=True)
    fam = _publication(tmp_path, publication=pub, **kw)
    monkeypatch.setattr(R, "code_commit", lambda **k: "0" * 40)
    for s in ("source", "reference", "spec", "design", "walk", "pack", "gate"):
        fam.stage(s)
    return fam, fam.read_all("pack")


# --------------------------------------------------------------- the organisation page
def _md_tables(text):
    """Every GFM table in ``text`` as ``(header cells, separator cells, row cell counts)``."""
    out, lines = [], text.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.startswith("|") and set(lines[i + 1].replace("|", "").replace(" ", "")) == {"-"}:
            head = [c for c in line.strip().strip("|").split("|")]
            sep = [c for c in lines[i + 1].strip().strip("|").split("|")]
            rows = []
            for r in lines[i + 2:]:
                if not r.startswith("|"):
                    break
                rows.append(len(r.strip().strip("|").split("|")))
            out.append((len(head), len(sep), rows))
    return out


def test_every_card_table_is_a_table(ran):
    """GFM drops a column whose separator is short and refuses a table whose header has an unescaped pipe: the
    packs table had 12 header cells against an 11-cell separator (the `commit` column vanished) and the
    reproduction header carried a literal `|replayed - direct|`."""
    fam, rec = ran
    card = open(os.path.join(fam.dir, "README.md")).read()
    tables = _md_tables(card)
    assert len(tables) >= 4
    for head, sep, rows in tables:
        assert head == sep, (head, sep)
        assert all(r == head for r in rows), (head, rows)


def test_the_organisation_page_refuses_a_publication_with_no_reference_record():
    rows = [dict(name="a", repo="O/a", packs=1, bytes=10,
                 reference=dict(published_kind="figure", same_released_geometry=False, description="x",
                                source_note="y", licence_note="z", sample="s",
                                sample_relation="the same material"),
                 packs_rows=[dict(path="packs/withheld.rpk", gate="fail", withheld=True),
                             dict(path="packs/good.rpk", gate="pass", withheld=False)]),
            dict(name="b", repo="O/b", packs=2, bytes=20, reference=None, packs_rows=[])]
    with pytest.raises(R.ReferenceRefusal, match="publish no records/reference.json"):
        R.organisation_card(rows)
    page = R.organisation_card(rows[:1], example=R.organisation_example(rows[:1]))
    assert "| **B** |" in page and "[a](https://huggingface.co/datasets/O/a)" in page
    # the snippet must read a pack the index holds and the gate passed, not the one it withheld
    assert "hf://O/a/packs/good.rpk" in page
    assert "withheld.rpk" not in page


def test_the_organisation_snippet_never_names_a_withheld_pack():
    rows = [dict(name="a", repo="O/a", packs=2, bytes=10, reference={},
                 packs_rows=[dict(path="packs/withheld.rpk", gate="fail", withheld=True),
                             dict(path="packs/good.rpk", gate="pass", withheld=False)])]
    assert R.organisation_example(rows) == "O/a/packs/good.rpk"
    assert R.organisation_example([dict(name="b", repo="O/b", packs_rows=[])]) is None


# --------------------------------------------------------------- the estimator's analytic error bar
def test_the_log_mean_gradient_is_the_estimators_own_derivative():
    """The delta method needs the log-mean's derivative with respect to the decay; a fold spread does not, and
    is seed-dependent, which is why the protocol will not take one (#482)."""
    from examples.validation.talabi_micro_ct_rocks import log_mean_T2, log_mean_gradient, t2_distribution
    rng = np.random.default_rng(0)
    t = np.arange(1, 400) * 1e-3
    S = 0.6 * np.exp(-t / 0.4) + 0.4 * np.exp(-t / 1.2)
    grid = np.logspace(-3, 1, 60)
    lm, g = log_mean_gradient(t, S, grid)
    assert lm == pytest.approx(log_mean_T2(grid, t2_distribution(t, S, grid)))
    for eps in (1e-6, 1e-5):
        v = rng.normal(size=S.shape); v /= np.linalg.norm(v)
        fd = (log_mean_T2(grid, t2_distribution(t, S + eps * v, grid))
              - log_mean_T2(grid, t2_distribution(t, S - eps * v, grid))) / (2 * eps)
        assert g @ v == pytest.approx(fd, rel=1e-5)


# --------------------------------------------------------------- what the four-publication conversion needed (#493)
def test_a_host_that_states_no_licence_is_recorded_verbatim_and_never_redistributed(tmp_path):
    """resources.drcmr.dk serves the Winther G6 morphology and states no licence at all. The protocol has to be
    able to record that -- #459's own survey does -- and to refuse republishing those bytes."""
    words = ("Copyright (c) 2022. All Rights Reserved. -- looked for on the landing page, the MAPdata directory "
             "and the companion repository; none of the three states a licence.")
    p = tmp_path / "grain.raw"
    p.write_bytes(b"\x00\x01" * 64)
    files = (R.SourceFile(path=str(p), cite_as="grain.raw", role="the synthetic input"),)

    def src(**kw):
        base = dict(key="unstated", url="https://example.invalid/record", host_record="fetched 2026-09-27",
                    licence_id=R.LICENCE_NONE_STATED, licence_url="https://example.invalid/page",
                    licence_text=words, files=files)
        base.update(kw)
        return [R.Source(**base)]

    rec = _publication(tmp_path, sources=src()).stage("source")
    s = rec["sources"]["unstated"]
    assert s["licence_stated"] is False and s["redistributes_bytes"] is False
    assert s["licence_copy"]["chars"] == len(words) and s["licence_copy"]["sha256"]

    for sub, kw, msg in (("b", dict(redistributes_bytes=True), "never republished"),
                         ("c", dict(licence_text="none"), "no licence is recorded by its own words"),
                         ("d", dict(licence_id="CC-BY-4.0"), "a licence TITLE is not a licence text")):
        (tmp_path / sub).mkdir()
        with pytest.raises(R.ReferenceRefusal, match=msg):
            _publication(tmp_path / sub, sources=src(**kw)).stage("source")


def test_the_gate_states_an_unstated_licence_and_passes_it_when_nothing_is_redistributed():
    src = {"unstated": dict(licence_id=R.LICENCE_NONE_STATED, licence_url="https://example.invalid/page",
                            licence_stated=False, redistributes_bytes=False,
                            licence_copy=dict(sha256="a" * 64, chars=120), host_record="fetched",
                            files=[dict(cite_as="x", sha256="b" * 64, bytes=8)])}
    checks = {c["check"]: c for c in R._gate_checks(dict(
        source=dict(sources=src), reference=dict(absent="none"), spec=dict(substrates={}),
        design=dict(derived=dict(tiers_that_hold=[], n_walkers=1), waveforms=[], tolerance={}, pass_band={}),
        walk=dict(substrates={}), pack=dict(substrates={})))}
    c = checks["source/unstated/licence"]
    assert c["passed"] and "states NO licence" in c["detail"]

    src["unstated"]["redistributes_bytes"] = True                 # the same source, republished, must fail
    checks = {c["check"]: c for c in R._gate_checks(dict(
        source=dict(sources=src), reference=dict(absent="none"), spec=dict(substrates={}),
        design=dict(derived=dict(tiers_that_hold=[], n_walkers=1), waveforms=[], tolerance={}, pass_band={}),
        walk=dict(substrates={}), pack=dict(substrates={})))}
    assert not checks["source/unstated/licence"]["passed"]


def test_a_counter_the_producing_run_did_not_report_is_recorded_as_absent_by_name(ran):
    """Neither canonical-pores nor the Winther G6 rebuild reported sub_steps or illegal_crossings anywhere, and
    their packs' headers carry neither. The absence is recorded by name; a number is never filled in by hand."""
    fam, _ = ran
    pack = os.path.join(fam.dir, "packs", "sphere.rpk")
    assert os.path.exists(pack)
    budget, n = 200_000_000_000, 300

    # the synthetic pack is too short-lived to leave a run record, which the header rule refuses on its own, so
    # the counters' own rule is read against a header that has one
    import dmipy_sim.replay.publish as P
    real = P.header_of(pack)
    real["provenance"] = dict(real.get("provenance") or {},
                              run=dict(walk=dict(peak_rss_bytes=1 << 20, wall_s=1.0, status="ok",
                                                 code=dict(commit="0" * 40))))
    mp = pytest.MonkeyPatch()
    mp.setattr(P, "header_of", lambda path: real)
    try:
        got = R._walk_from_pack("sphere", R.RecordedWalk(
            pack_path=pack, not_recorded=("sub_steps", "illegal_crossings"),
            evidence="the walk's run record carries neither counter"), budget, n, fam.dir)
    finally:
        mp.undo()
    assert got["sub_steps"] is None and got["illegal_crossings"] is None
    assert got["counters_not_recorded"] == ["sub_steps", "illegal_crossings"]

    with pytest.raises(R.ReferenceRefusal, match="illegal_crossings is None and not_recorded does not name it"):
        R._walk_from_pack("sphere", R.RecordedWalk(pack_path=pack, sub_steps=3,
                                                  evidence="the log", not_recorded=("sub_steps",)), budget, n, fam.dir)
    with pytest.raises(R.ReferenceRefusal, match="names nothing"):
        R._walk_from_pack("sphere", R.RecordedWalk(pack_path=pack, sub_steps=3, illegal_crossings=0), budget, n, fam.dir)


def test_the_pilot_substrate_is_declared_and_refused_when_it_is_not_one_of_them(tmp_path):
    """`sorted(substrates)[0]` is an arbitrary pilot the moment a publication has 600 of them: canonical-pores' first
    is the 0.1 um cylinder, whose R/6 sub-step rule costs more than every pack it sizes."""
    fam = _publication(tmp_path, design=_design(pilot_substrate="sphere-off"))
    for s in ("source", "reference", "spec"):
        fam.stage(s)
    rec = fam.stage("design")
    assert rec["pilot"]["substrate"] == "sphere-off" and rec["pilot"]["substrate_is"] == "declared"

    (tmp_path / "x").mkdir()
    fam2 = _publication(tmp_path / "x", design=_design(pilot_substrate="no-such-pore"))
    for s in ("source", "reference", "spec"):
        fam2.stage(s)
    with pytest.raises(R.ReferenceRefusal, match="not one of this publication's 2 substrates"):
        fam2.stage("design")


def test_a_reference_record_the_protocol_did_not_write_is_refused_not_graded():
    """ling-sand-packs publishes a pre-protocol records/reference.json that carries `grade` as a FIELD. Reading
    a grade off it raised KeyError from inside the organisation page's renderer, after a publish had succeeded."""
    pre = dict(publication="ling-sand-packs", grade="A", quantity="T2 log-mean",
               sample_relation="the SAME physical object", free_parameters={})
    with pytest.raises(R.ReferenceRefusal, match="states a grade of 'A' as a FIELD"):
        R.grade_of(pre)
    with pytest.raises(R.ReferenceRefusal, match="did not write it"):
        R.grade_reason(pre)
    rows = [dict(name="ling-sand-packs", repo="SubstrateCommons/ling-sand-packs", packs=5, bytes=1,
                 reference=pre, packs_rows=[])]
    with pytest.raises(R.ReferenceRefusal, match="organisation: ling-sand-packs"):
        R.organisation_card(rows)
    # a publication with no reference at all still records `none` and still renders
    assert R.grade_of(dict(absent="this publication reproduces no published quantity")) == "none"


def test_the_reference_stage_can_be_re_run_because_the_resolution_TIME_is_not_an_input(tmp_path):
    """The stage resolves the DOI, and the moment it did so is an OUTPUT of the stage. Including it in the
    inputs digest made the digest change on every run, so with the real Crossref resolver the stage refused the
    record it had itself written one minute earlier. The test resolver returns a fixed timestamp, which is
    exactly why the tests did not see it."""
    import itertools
    clock = itertools.count()

    def resolver(doi, **kw):
        return dict(_resolver(doi, **kw), resolved=f"2026-01-01T00:00:{next(clock):02d}Z")

    fam = _publication(tmp_path, resolver=resolver)
    fam.stage("source")
    first = fam.stage("reference")
    again = fam.stage("reference")                 # a second resolution, a second timestamp, the same record
    assert again == first and again["crossref"]["resolved"] == first["crossref"]["resolved"]


def test_the_round_trip_compares_the_situation_and_not_the_producers_labelling(ran):
    """`spec_of` reconstructs a spec FROM a geometry, so it writes a default id and a provenance describing that
    reconstruction: a producer-built spec can never round-trip those two. It CAN round-trip everything that says
    what was walked, which is what the rule is for -- it caught a pool's water fraction and a seeding rule."""
    fam, rec = ran
    for name, s in rec["spec"]["substrates"].items():
        assert s["round_trips"] and s["round_trip_not_compared"] == list(R.ROUND_TRIP_NOT_COMPARED)
        for k in ("domain", "pools", "walls", "seeding"):
            assert k in s["round_trip_compared"], f"{name} does not compare {k}"
        assert "id" not in s["round_trip_compared"] and "provenance" not in s["round_trip_compared"]
        assert s["spec"]["walls"][0]["name"] and s["spec"]["id"]        # the RECORD keeps the spec whole
    detail = next(c["detail"] for c in rec["gate"]["checks"] if c["check"].endswith("/spec-round-trips"))
    assert "not compared: " + ", ".join(R.ROUND_TRIP_NOT_COMPARED) in detail


def test_the_round_trip_prunes_a_walls_name_without_dropping_the_wall():
    """Dropping the whole of `walls` to avoid comparing one label would drop the field the rule exists for."""
    spec = dict(id="x", description="prose", walls=[dict(name="axolemma", surface=dict(sha256="a" * 64))],
                validity=dict(smallest_feature=1e-6, mesh_edge_feature_ratio=1.62),
                pools=[dict(name="intra", water_fraction=1.0)])
    pruned = R._pruned(spec)
    assert pruned["walls"] == [dict(surface=dict(sha256="a" * 64))]
    assert pruned["validity"] == dict(smallest_feature=1e-6)
    assert pruned["pools"] == spec["pools"] and "id" not in pruned and "description" not in pruned


def test_a_caveat_keyed_on_a_packs_name_is_rendered_beside_that_pack(ran):
    """A caveat about ONE pack read only in a paragraph three sections away from it is a caveat a reader misses.
    parity-fixtures' Disimpy hold (#488) is about one pack and the gate cannot see it, so the card has to put it
    where that pack is: keyed on the pack's own name, rendered under its section and pointed at from the table."""
    fam, rec = ran
    name = sorted(rec["pack"]["substrates"])[0]
    ref = dict(rec["reference"], caveats=dict(rec["reference"].get("caveats") or {},
                                              **{name: "HELD: this pack carries its own caveat."}))
    card = R._render_card(fam.name, fam.publication.repo, dict(rec, reference=ref), rec["gate"],
                          rec["card"]["previews"], "print(1)", dict(seconds=0.1, stdout="1"), "packs/x.rpk")
    inside = card.index("## What is inside")
    here = card.index(f"### {name}", inside)
    nxt = card.find("### ", here + 4)
    section = card[here:nxt if nxt > 0 else card.index("## The reproduction")]
    assert f"**Caveat — `{name}`.**" in section and "HELD: this pack carries its own caveat." in section
    table = card[card.index("## The packs"):inside]
    assert "Read with a caveat of its own:" in table and f"`{name}`" in table
    # and it is still in the publication's own caveat list, so nothing is moved out of the record's own rendering
    assert "HELD: this pack carries its own caveat." in card[card.index("**Caveats:**"):]


def test_not_recorded_is_a_tuple_of_counter_names_and_not_a_sentence(ran):
    """It was matched as a SUBSTRING. One sentence set on every pack of canonical-pores -- "sub_steps,
    illegal_crossings and, for 118 of the 600, peak_rss_bytes" -- therefore declared the peak absent on all 600
    rather than on the 118 that lacked one, and the refusal it was meant to arm never fired for any of them."""
    fam, _ = ran
    pack = os.path.join(fam.dir, "packs", "sphere.rpk")
    for bad in ("sub_steps, illegal_crossings and, for 118 of the 600, peak_rss_bytes",
                ("sub_steps", "peak_rss"), ("steps",)):
        with pytest.raises(R.ReferenceRefusal, match="a tuple of counter NAMES"):
            R._walk_from_pack("sphere", R.RecordedWalk(pack_path=pack, not_recorded=bad,
                                                      evidence="the run record"), 1 << 40, 300, fam.dir)


def test_the_within_budget_check_fires_on_a_peak_over_the_budget_and_states_an_absent_one(ran):
    """Both branches. Neither was asserted: deleting the check, restoring the old refusal, or raising in the
    `peak is None` branch all left the suite green."""
    fam, rec = ran
    def checks_with(walk_sub):
        r = dict(rec, walk=dict(rec["walk"], substrates=walk_sub))
        return {c["check"]: c for c in R._gate_checks(r)}

    name = sorted(rec["pack"]["substrates"])[0]
    base = dict(rec["walk"]["substrates"][name])

    over = checks_with(dict(rec["walk"]["substrates"],
                            **{name: dict(base, peak_rss_bytes=10 ** 12, budget_bytes=10 ** 9)}))
    c = over[f"{name}/walk-within-budget"]
    assert not c["passed"] and "against the design's" in c["detail"]

    under = checks_with(dict(rec["walk"]["substrates"],
                             **{name: dict(base, peak_rss_bytes=10 ** 6, budget_bytes=10 ** 9)}))
    assert under[f"{name}/walk-within-budget"]["passed"]

    absent = checks_with(dict(rec["walk"]["substrates"],
                              **{name: dict(base, peak_rss_bytes=None, budget_bytes=10 ** 9,
                                            counters_not_recorded=["peak_rss_bytes"])}))
    c = absent[f"{name}/walk-within-budget"]
    assert c["passed"] and "recorded no resident peak" in c["detail"] and "peak_rss_bytes" in c["detail"]

    # and a packed substrate with NO walk record at all is a refusal, not a TypeError out of the byte formatter
    with pytest.raises(R.ReferenceRefusal, match="in the pack record and in no walk record"):
        checks_with({k: v for k, v in rec["walk"]["substrates"].items() if k != name})


def test_a_declared_hold_reaches_the_manifest_row_without_becoming_a_verdict(ran, tmp_path):
    """A consumer reads the row. The Disimpy fixture ships with a reservation on #488, whose evidence is a vector
    the scalar gate cannot see, and a row reading `gate: pass` with nothing beside it hid the card's caveat from
    anyone reading the manifest."""
    import dataclasses
    fam, rec = ran
    name = sorted(rec["pack"]["substrates"])[0]
    passed = [n for n, v in rec["gate"]["per_substrate"].items() if v["passed"]]
    held = {passed[0]: "a reservation on dmipy-sim#488"}

    (tmp_path / "h").mkdir()
    pub = dataclasses.replace(fam.publication, hold=held)
    got = R.SubstratePublication(fam.name, str(tmp_path / "h"), sources=fam.sources, reference=fam.reference,
                            design=fam.design, build=fam.build, publication=pub, resolver=_resolver)
    for st in R.STAGES:
        out = got.stage(st)
    rows = out["manifest_verdicts"]
    mine = rows[got._hub_path(passed[0], rec["pack"]["substrates"][passed[0]]["pack"])]
    assert mine["gate"] == "pass" and mine["withheld"] is False          # the verdict is untouched
    assert mine["hold"] == held[passed[0]] and mine["held"] is True      # the reservation is beside it
    assert out["holds"] == held
    card = open(os.path.join(got.dir, "README.md")).read()
    assert "**Published with a hold.**" in card and "dmipy-sim#488" in card

    # a hold on a pack the gate FAILED is refused: it is withheld already
    failed = [n for n, v in rec["gate"]["per_substrate"].items() if not v["passed"]]
    if failed:
        (tmp_path / "f").mkdir()
        bad = R.SubstratePublication(fam.name, str(tmp_path / "f"), sources=fam.sources, reference=fam.reference,
                                design=fam.design, build=fam.build, resolver=_resolver,
                                publication=dataclasses.replace(fam.publication, hold={failed[0]: "why"}))
        for st in R.STAGES[:-1]:
            bad.stage(st)
        with pytest.raises(R.ReferenceRefusal, match="withheld already"):
            bad.stage("publish")
    (tmp_path / "u").mkdir()
    worse = R.SubstratePublication(fam.name, str(tmp_path / "u"), sources=fam.sources, reference=fam.reference,
                              design=fam.design, build=fam.build, resolver=_resolver,
                              publication=dataclasses.replace(fam.publication, hold={"no-such-pack": "why"}))
    for st in R.STAGES[:-1]:
        worse.stage(st)
    with pytest.raises(R.ReferenceRefusal, match="has no pack of"):
        worse.stage("publish")


def test_the_design_records_the_step_certificate_and_the_gate_holds_it(ran):
    """The pilot walks its substrate a second time at a coarser step over the same window, band and block, and the
    design record carries the measured first-order error of the fine step's diffusion spectrum, read off the two
    walks' bands, over the declared waveforms' band (capped at the walk's top band K / (2 T)),
    against the tolerance the walk was sized for; the gate holds it within the pass band and says what the pilot
    resolves (dmrai-lab/dmipy-sim#715)."""
    fam, rec = ran
    st = rec["design"]["pilot"]["step"]
    assert st["eps_declared"] == rec["design"]["pilot"]["step"]["eps_declared"] > 0
    assert st["sub_steps_fine"] > st["sub_steps_coarse"] >= 1 and st["ratio"] == pytest.approx(st["sub_steps_fine"] / st["sub_steps_coarse"])
    assert st["n_bins"] >= 1 and st["eps_se"] > 0 and np.isfinite(st["eps_measured"])
    assert 0 < st["f_band_hz"] <= K_BANDS / (2 * T_WIN) and st["K"] == K_BANDS and st["T_s"] == pytest.approx(T_WIN)
    assert st["band_is"] in ("the largest band the declared waveforms read", "the walk's own top band, K / (2 T)")
    assert st["block_h_s"] == pytest.approx(rec["design"]["block"]["h"])
    assert st["rules"]["step law"] >= 1 and st["dt_p_s"] > 0
    c = next(c for c in rec["gate"]["checks"] if c["check"] == "sphere/step-within-tolerance")
    assert c["passed"] and ("resolves" in c["detail"]) == (not st["resolves"])


def test_a_walk_hook_without_sub_steps_is_refused_by_name(tmp_path):
    """The step pilot walks at a stated sub-step count, so a hook that cannot take one is refused before anything
    is walked twice."""
    def legacy(spec, n, *, T, K, seed):
        return _walk(spec, n, T=T, K=K, seed=seed)
    fam = _publication(tmp_path, build=R.Build(specs={"sphere": _spec, "sphere-off": _spec_off},
                                         pack_id={"sphere": "synthetic/sphere", "sphere-off": "synthetic/sphere-off"},
                                         reproduce=_reproduce, served_vs_channel=_served, served_tier="positions",
                                         walk=legacy))
    with pytest.raises(R.ReferenceRefusal, match="sub_steps"):
        fam.run()


# --------------------------------------------------------------- a publication is named by its record, by version
V1 = Path(__file__).resolve().parents[1] / "data" / "reference_records_v1"


def test_a_stored_version_1_source_record_is_read_as_history_and_not_rewritten(tmp_path):
    """A record written before `record_version` names its publication under `family`. The reader routes on the
    version, reads that key, and the file is left byte for byte as it was written."""
    import hashlib
    import shutil
    for line in (V1 / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split()
        assert hashlib.sha256((V1 / rel).read_bytes()).hexdigest() == digest, rel   # the fixture is the writer's own
    shutil.copytree(V1, tmp_path / "records")
    stored = json.loads((tmp_path / "records" / "source.json").read_text())
    assert "family" in stored and "name" not in stored and "record_version" not in stored
    assert R.record_version(stored) == 1
    assert R.publication_name(stored) == "synthetic"
    before = (tmp_path / "records" / "source.json").read_bytes()
    rec = R.Records(str(tmp_path)).read("source")
    assert R.publication_name(rec) == "synthetic"
    assert (tmp_path / "records" / "source.json").read_bytes() == before


def test_a_records_directory_of_another_publication_is_refused_by_name(tmp_path):
    """The stage on unchanged inputs returns the record it wrote; a records/ directory written for another
    publication is refused naming it, whatever version spelled its name."""
    pub = _publication(tmp_path)
    pub.stage("source")
    other = R.SubstratePublication("another", str(tmp_path), sources=pub.sources, reference=pub.reference,
                                   design=pub.design, build=pub.build, publication=pub.publication,
                                   resolver=_resolver)
    with pytest.raises(R.ReferenceRefusal, match="belongs to the publication 'synthetic'"):
        other.stage("source")


def test_a_new_source_record_states_its_version_and_name_and_no_family_key(tmp_path):
    rec = _publication(tmp_path).stage("source")
    assert rec["record_version"] == R.RECORD_VERSION == 2 and rec["name"] == "synthetic"
    assert "family" not in rec
    assert R.publication_name(rec) == "synthetic"


def test_a_record_of_a_version_the_reader_does_not_know_or_without_its_key_is_refused():
    with pytest.raises(R.ReferenceRefusal, match="version 3"):
        R.publication_name(dict(record_version=3, name="x"))
    with pytest.raises(R.ReferenceRefusal, match="'family'"):
        R.publication_name(dict(name="x"))                  # version 1 states `family`, not `name`
    with pytest.raises(R.ReferenceRefusal, match="'name'"):
        R.publication_name(dict(record_version=2, family="x"))
