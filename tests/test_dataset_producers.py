"""The dataset producers emit specs and construct nothing: CATERPillar tables (sphere unions, four pools), EPFL
strand lists (CACTUS / DiSCo, sphere-swept polylines). The specs validate, round-trip through JSON, walk pool by
pool through `walk` and are embedded in the pack."""
from tests._envelope import stated, walk_envelope
import dataclasses
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pytest

import dmipy_sim as d

import dmipy_replay as dr
from dmipy_sim.engine.core import _walk_geometry
from dmipy_sim.io.caterpillar import read_caterpillar, write_caterpillar, points_inside_union
from dmipy_sim.io.strands import read_strands, write_strands, read_tck, write_tck, concat_centerlines, read_diameters
from dmipy_sim.replay.bank import build_replay_pack
from dmipy_sim.spec import caterpillar_spec, strands_spec, disco_spec, field_grid_of_spec, geometry_from_spec
from dmipy_replay.spec.substrate import load_spec, SpecError, Seeding
from dmipy_sim import walk
from dmipy_replay.spec.tissue import Tissue
from tests.conftest import spec_without_source
from tests.replay_frames import field_along

ENV = dict(bvals=[0.0, 1e9], dirs=[[1, 0, 0]], ogse_periods=[2], shortd_b=1e9, shortd_deltas_frac=[0.05], theta_deg=[0], delta_frac=0.2, Delta_frac=0.5, rho2_list=[1e-5])


@pytest.fixture(scope="module")
def caterpillar_csv(tmp_path_factory):
    """Two straight axon chains (one myelinated, one bare) and one glial soma in a 12 um voxel."""
    tmp = tmp_path_factory.mktemp("cat")
    z = np.arange(-8e-6, 8e-6, 0.25e-6)
    def chain(x, y, r_in, r_out, cid):
        c = np.stack([np.full_like(z, x), np.full_like(z, y), z], 1)
        return c, np.full(len(z), r_in), np.full(len(z), r_out), np.full(len(z), "axon"), np.full(len(z), cid), np.zeros(len(z), int)
    parts = [chain(-3e-6, 0, 1.0e-6, 1.4e-6, 0), chain(3e-6, 0, 1.2e-6, 1.2e-6, 1),
             (np.array([[0, 3.5e-6, 0]]), np.array([1.5e-6]), np.array([1.5e-6]), np.array(["glial_cell"]), np.array([0]), np.array([0]))]
    cat = [np.concatenate([p[i] for p in parts]) for i in range(6)]
    csv = str(tmp / "vox.csv")
    write_caterpillar(csv, *cat)
    with open(str(tmp / "vox_growth_info.txt"), "w") as fh:
        fh.write("Small voxel min limits -6 -6 -6\nSmall voxel max limits 6 6 6\nAxon icvf 0.2\n")
    return csv


def test_caterpillar_table_is_read_by_header_name_in_metres(caterpillar_csv):
    t = read_caterpillar(caterpillar_csv)
    assert t["centers"].shape == (129, 3) and t["r_out"].max() == pytest.approx(1.5e-6)
    assert set(t["cell_type"]) == {"axon", "glial_cell"} and t["box_source"].startswith("growth_info")
    np.testing.assert_allclose(t["box_max"], 6e-6)
    ax = t["cell_type"] == "axon"
    p = np.array([[-3e-6, 0, 0], [3e-6, 0, 0], [0, 3.5e-6, 0], [0, 0, 0]])
    assert points_inside_union(t["centers"][ax], t["r_in"][ax], p).tolist() == [True, True, False, False]
    assert read_caterpillar(caterpillar_csv, cell_types=("axon",))["centers"].shape == (128, 3)


def test_caterpillar_spec_declares_four_pools_three_walls_and_a_reflecting_voxel(caterpillar_csv, tmp_path):
    spec = caterpillar_spec(caterpillar_csv, id="test/cat")
    assert [p.name for p in spec.pools] == ["extra", "intra", "myelin", "glia"]
    assert [(w.name, w.inside_pool, w.outside_pool) for w in spec.walls] == [("axolemma", 1, 2), ("sheath", 2, 0), ("glia", 3, 0)]
    assert all(w.surface.kind == "sphere_union" and w.surface.file == caterpillar_csv for w in spec.walls)
    assert spec.walls[0].surface.column == "inner_radius" and spec.walls[2].surface.cell_type == "glial_cell"
    assert spec.domain.boundary == ["reflect"] * 3 and spec.domain.box_max == [6e-6] * 3
    assert spec.seeding.pools == [0, 1, 2, 3] and spec.validity.smallest_feature == pytest.approx(1.0e-6)
    assert spec.pools[2].susceptibility.chi_iso is not None                      # the dataset producer knows chi
    spec.save(tmp_path / "cat.sub.json")
    assert load_spec(tmp_path / "cat.sub.json") == spec
    with pytest.raises(SpecError, match="pool by pool"):
        geometry_from_spec(spec)
    assert [p.name for p in caterpillar_spec(caterpillar_csv, glia=False).pools] == ["extra", "intra", "myelin"]


def test_caterpillar_spec_declares_the_frame_the_axons_run_along(caterpillar_csv, tmp_path):
    """The frame comes from the sphere chains (dmipy-sim#233), volume-weighted: a bare z was 5.7 deg off on
    myelin15 and refused at build. Straight chains along z declare z; the same chains tilted declare the tilt; and
    a thick tilted axon outweighs a thin straight one by its volume, not by its sphere count."""
    from dmipy_sim.spec.producers import chain_frame
    assert np.allclose(caterpillar_spec(caterpillar_csv).frame.axis, [0.0, 0.0, 1.0])
    t = read_caterpillar(caterpillar_csv)
    ax = t["cell_type"] == "axon"
    tilt = np.array([np.sin(np.radians(12.0)), 0.0, np.cos(np.radians(12.0))])
    from dmipy_replay.replay.so3 import rotation_of
    z = np.array([0.0, 0.0, 1.0])
    R = rotation_of(tilt)                                                 # R z = tilt
    csv = str(tmp_path / "tilted.csv")
    write_caterpillar(csv, t["centers"] @ R.T, t["r_in"], t["r_out"], t["cell_type"], t["cell_id"], t["comp_id"])
    spec = caterpillar_spec(csv, glia=False)
    assert np.allclose(spec.frame.axis, tilt, atol=1e-6) and "frame from the axon sphere chains" in " ".join(spec.provenance["transformations"])
    # a thin straight chain and a thick tilted chain: the axis follows the volume
    thin = np.array([[0.0, 0.0, zz] for zz in np.linspace(-8e-6, 8e-6, 33)])
    thick = (np.array([[0.0, 0.0, zz] for zz in np.linspace(-8e-6, 8e-6, 33)]) @ R.T) + [4e-6, 0, 0]
    cen = np.vstack([thin, thick]); rin = np.r_[np.full(33, 0.3e-6), np.full(33, 2.0e-6)]
    cid = np.r_[np.zeros(33, int), np.ones(33, int)]
    F, axis = chain_frame(cen, rin, cid)
    assert float(axis @ tilt) > float(axis @ z) and np.allclose(F[:, 2], axis)
    F2, axis2 = chain_frame(cen, np.r_[np.full(33, 2.0e-6), np.full(33, 0.3e-6)], cid)
    assert float(axis2 @ z) > float(axis2 @ tilt)
    with pytest.raises(SpecError, match="no axis"):
        chain_frame(cen[:1], rin[:1], cid[:1])


def test_caterpillar_spec_is_walked_pool_by_pool_and_packed(caterpillar_csv):
    spec = caterpillar_spec(caterpillar_csv, id="test/cat")
    w = walk(spec, 160, 1e-3, 2.5e-4, seed=0, n_probe=20_000, field_res=0.5e-6, require_gpu=False, K=3, envelope=walk_envelope(of=spec))
    ids = np.asarray(w.compartment)
    C = np.asarray(w.position_coeffs, np.float64)[:, 0]
    pos = np.stack([C[:, 0], C[:, 0] + C[:, 1]], axis=1)                           # the walk's two exact ends
    assert set(np.unique(ids)) == {0, 1, 2, 3} and w.spec is spec and w.weights is not None
    r_ax = np.hypot(pos[:, :, 0] - np.where(pos[:, :, 0] < 0, -3e-6, 3e-6), pos[:, :, 1])
    assert (r_ax[ids == 1] < 1.2e-6 + 2e-9).all()                                  # intra confined to its axon
    assert (np.abs(pos) <= 6e-6 + 2e-9).all()                                      # nobody left the voxel
    assert (C[ids == 2, 1:] == 0).all()                                            # myelin frozen: no path
    assert (np.linalg.norm(pos[ids == 3] - np.array([0, 3.5e-6, 0]), axis=-1) < 1.5e-6 + 2e-9).all()   # glia in its soma
    assert w.field_basis is not None and w.diffusivity == spec.pool("intra").D
    pk = build_replay_pack(w, id="t/cat", license="x", citation="x", K=3, **stated(dict(ENV, B0_max=7.0), of=w))   # a field pack states its B0
    assert pk.has_relaxation and pk.has_surface and pk.has_field and pk.substrate == spec


@pytest.fixture(scope="module")
def strand_txt(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("strands")
    cls_ = [np.array([[x, 0, -12e-6], [x, 0.5e-6, 0], [x, 0, 12e-6]]) for x in (-5e-6, 0, 5e-6)]
    path = str(tmp / "optimized_final.txt")
    write_strands(path, cls_, [1.5e-6, 1.0e-6, 2.0e-6], 20e-6)
    return path


@pytest.fixture(scope="module")
def disco_files(tmp_path_factory):
    """The three strands of `strand_txt` in DiSCo's release form: a .tck in 25 um voxel units over [0, 20 um]^3 and
    the strand diameters in mm."""
    tmp = tmp_path_factory.mktemp("disco")
    cls_ = [np.array([[x, 0, -12e-6], [x, 0.5e-6, 0], [x, 0, 12e-6]]) + 10e-6 for x in (-5e-6, 0, 5e-6)]
    tck, dia = str(tmp / "DiSCo_Strands_Trajectories.tck"), str(tmp / "DiSCo_Strands_Diameters.txt")
    write_tck(tck, *concat_centerlines(cls_), coordinate_unit_m=25e-6)
    np.savetxt(dia, np.array([2 * r for r in (1.5e-6, 1.0e-6, 2.0e-6)]) / 1e-3)
    return tck, dia


def test_the_track_file_round_trips_in_metres(disco_files):
    tck, dia = disco_files
    cls_ = read_tck(tck, coordinate_unit_m=25e-6)
    assert len(cls_) == 3 and np.allclose(cls_[1], np.array([[0, 0, -12e-6], [0, 0.5e-6, 0], [0, 0, 12e-6]]) + 10e-6, atol=1e-11)
    np.testing.assert_allclose(read_diameters(dia, diameter_unit_m=1e-3), [2 * r for r in (1.5e-6, 1.0e-6, 2.0e-6)], rtol=1e-12)
    nib = pytest.importorskip("nibabel")
    ref = nib.streamlines.load(tck).streamlines                                   # the reference reader agrees
    assert len(ref) == 3 and np.allclose(np.asarray(ref[2]) * 25e-6, cls_[2], atol=1e-11)


def test_write_tck_is_the_inverse_of_read_tck_from_points_and_offsets(tmp_path):
    """dmipy-sim#517: ``write_tck(points, offsets)`` is one contiguous pass (no per-streamline list), the inverse
    of ``read_tck`` -- three streamlines of different lengths (one of them a single point), the 25 um voxel-unit
    scaling the reader states, a dtype no finer than float32 and the exact count/offsets ``concat_centerlines``
    would have built from the same streamlines as a list."""
    rng = np.random.default_rng(0)
    cls_ = [rng.uniform(-9e-6, 9e-6, size=(5, 3)), rng.uniform(-9e-6, 9e-6, size=(1, 3)),
            rng.uniform(-9e-6, 9e-6, size=(8, 3))]
    points, offsets = concat_centerlines(cls_)
    assert offsets.tolist() == [0, 5, 6, 14]
    tck = str(tmp_path / "roundtrip.tck")
    write_tck(tck, points, offsets, coordinate_unit_m=25e-6)
    got = read_tck(tck, coordinate_unit_m=25e-6)
    assert len(got) == 3
    for c, g in zip(cls_, got):
        np.testing.assert_allclose(g, c, atol=1e-10)
    # a float32 points array (the dtype dmipy-tract's flat buffer carries) round-trips too, to float32 precision
    tck32 = str(tmp_path / "roundtrip_f32.tck")
    write_tck(tck32, points.astype(np.float32), offsets, coordinate_unit_m=25e-6)
    got32 = read_tck(tck32, coordinate_unit_m=25e-6)
    for c, g in zip(cls_, got32):
        np.testing.assert_allclose(g, c, atol=1e-11, rtol=1e-6)
    with pytest.raises(ValueError, match="start at 0"):
        write_tck(tck, points, np.array([1, 5, 6, 14]), coordinate_unit_m=25e-6)
    with pytest.raises(ValueError, match="non-decreasing"):
        write_tck(tck, points, np.array([0, 6, 5, 14]), coordinate_unit_m=25e-6)
    with pytest.raises(ValueError, match="end at len"):
        write_tck(tck, points, np.array([0, 5, 6, 13]), coordinate_unit_m=25e-6)


def test_strand_list_round_trips_in_metres(strand_txt):
    t = read_strands(strand_txt)
    assert t["side"] == pytest.approx(20e-6) and t["n_strands"] == 3 and len(t["centerlines"][0]) == 3
    assert t["radii"][2][0] == pytest.approx(2.0e-6)
    with open(strand_txt) as fh:
        assert fh.readline().strip() == "20" and fh.readline().strip() == "3"        # micrometres in the file


def test_strands_spec_is_one_wall_of_swept_polylines_in_a_reflecting_voxel(strand_txt):
    spec = strands_spec(strand_txt, id="test/strands")
    assert [w.name for w in spec.walls] == ["cylinders"] and spec.walls[0].surface.kind == "swept_polyline"
    assert spec.walls[0].surface.instances["radii"] == pytest.approx([1.5e-6, 1.0e-6, 2.0e-6])
    assert spec.domain.box_min == pytest.approx([-10e-6] * 3) and spec.domain.boundary == ["reflect"] * 3
    assert spec.seeding.pools == [0, 1] and spec.validity.smallest_feature == pytest.approx(1.0e-6)
    assert spec.validity.tiers == ["gradient", "relaxation", "surface"]
    # one seeded pool is one geometry, each side of the wall
    g_e = geometry_from_spec(dataclasses.replace(spec, seeding=Seeding([0])))
    g_i = geometry_from_spec(dataclasses.replace(spec, seeding=Seeding([1])))
    assert type(g_e) is d.PackedCurvedCylinders and not g_e.interior and g_e.box is not None and g_i.interior
    w = walk(spec, 120, 1e-3, 2.5e-4, seed=0, n_probe=20_000, require_gpu=False, envelope=walk_envelope(of=spec))
    ids = np.asarray(w.compartment)
    C = np.asarray(w.position_coeffs, np.float64)[:, 0]
    pos = np.stack([C[:, 0], C[:, 0] + C[:, 1]], axis=1)                           # the walk's two exact ends
    assert set(np.unique(ids)) == {0, 1} and (np.abs(pos) <= 10e-6 + 2e-9).all()
    assert not g_e.inside_any(pos[ids == 0].reshape(-1, 3)).any()                  # extra never enters a strand
    with pytest.raises(SpecError, match="not periodic"):
        strands_spec(strand_txt, boundary="periodic")


def test_disco_spec_is_two_tubes_per_strand_at_the_papers_diameters(disco_files, tmp_path, monkeypatch):
    """DiSCo lists its strands' INNER diameters and meshed an outer tube at 1/0.7 of them; its Monte Carlo took the
    signal from the particles inside the inner tube and outside the outer one, at 0.6e-9 m^2/s in both (Data in
    Brief 38 (2021) 107429, sections 1, 2.1, 2.2). The spec is that: the axolemma at the listed radius, the sheath at
    the listed radius over 0.7, a dry unseeded pool between them; the sheath is a field source by default (its
    susceptibility is the myelin's, not its water's), ``field=False`` leaves it inert."""
    from dmipy_sim.spec.producers import DISCO_D, DISCO_G_RATIO
    gt = disco_spec(*disco_files, side_m=20e-6, field=False)
    assert gt.id == "disco/rafael-patino-2021" and [w.name for w in gt.walls] == ["axolemma", "sheath"]
    assert gt.walls[0].surface.instances["radii"] == pytest.approx([1.5e-6, 1.0e-6, 2.0e-6])                      # listed
    assert gt.walls[1].surface.instances["radii"] == pytest.approx([r / DISCO_G_RATIO for r in (1.5e-6, 1.0e-6, 2.0e-6)])
    assert [p.name for p in gt.pools] == ["extra", "intra", "myelin"] and [p.D for p in gt.pools[:2]] == [DISCO_D] * 2
    assert gt.pools[2].water_fraction == 0.0 and gt.pools[2].susceptibility is None and gt.seeding.pools == [0, 1]
    assert gt.validity.tiers == ["gradient", "relaxation", "surface"] and gt.field_source_pools == []
    assert gt.domain.box_min == [0.0] * 3 and gt.domain.box_max == [20e-6] * 3 and gt.domain.boundary == ["reflect"] * 3
    assert any("25e-06" in t or "2.5e-05" in t for t in gt.provenance["transformations"])
    # the walls cite the track file rather than carrying the centerlines: format, coordinate unit, sha256, radii inline
    from dmipy_sim.spec.build import polyline_arrays, resolve_surface_file
    from dmipy_sim.io.strands import read_tck
    import hashlib, os
    sf = gt.walls[0].surface
    assert sf.file == disco_files[0] and sf.format == "tck" and sf.scale == 25e-6 and "centerlines" not in sf.instances
    assert sf.sha256 == hashlib.sha256(open(disco_files[0], "rb").read()).hexdigest()
    cls_, radii = polyline_arrays(sf)
    np.testing.assert_allclose(np.vstack(cls_), np.vstack(read_tck(disco_files[0], coordinate_unit_m=25e-6)))
    assert len(json.dumps(gt.to_dict())) < 20_000
    cited = disco_spec(*disco_files, side_m=20e-6, field=False, cite_tracks_as="substrate/strands.tck")
    assert cited.walls[1].surface.file == "substrate/strands.tck" and cited.walls[1].surface.sha256 == sf.sha256
    with pytest.raises(SpecError, match="neither at that path"):
        polyline_arrays(cited.walls[1].surface)
    monkeypatch.setenv("DMIPY_SIM_SURFACE_DIR", str(tmp_path))
    os.makedirs(tmp_path / "substrate", exist_ok=True)
    import shutil; shutil.copy(disco_files[0], tmp_path / "substrate" / "strands.tck")
    assert len(polyline_arrays(cited.walls[1].surface)[0]) == 3                 # found under the surface cache
    bad = dataclasses.replace(sf, sha256="0" * 64)
    with pytest.raises(SpecError, match="sha256"):
        polyline_arrays(bad)
    w = walk(gt, 90, 8e-4, 2e-4, seed=0, n_probe=20_000, require_gpu=False, envelope=walk_envelope(of=gt))
    ids = np.asarray(w.compartment)
    assert set(np.unique(ids)) == {0, 1} and w.field_basis is None                # nothing walks the dry sheath, no field
    spec = disco_spec(*disco_files, side_m=20e-6)
    assert spec.pools[2].water_fraction == 0.0 and spec.pools[2].susceptibility is not None and spec.seeding.pools == [0, 1]
    assert spec.validity.tiers == ["gradient", "relaxation", "surface", "field"] and spec.field_source_pools == [spec.pools[2]]
    assert spec.walls[0].surface.instances["radii"] == gt.walls[0].surface.instances["radii"]
    w = walk(spec, 90, 8e-4, 2e-4, seed=0, n_probe=20_000, field_res=0.5e-6, require_gpu=False, adaptive_steps=True, envelope=walk_envelope(of=spec))
    ids = np.asarray(w.compartment)
    assert set(np.unique(ids)) == {0, 1} and w.field_basis is not None          # the two pools walk; the sheath is the source


def test_a_strand_whose_radius_varies_is_refused(tmp_path):
    path = str(tmp_path / "beaded.txt")
    write_strands(path, [np.array([[0, 0, -5e-6], [0, 0, 0], [0, 0, 5e-6]])], [np.array([1e-6, 1.5e-6, 1e-6])], 20e-6)
    with pytest.raises(SpecError, match="varies along its length"):
        strands_spec(path)
    assert strands_spec(path, radius_tol=1.0).validity.smallest_feature > 0


def test_a_strand_pack_claims_what_its_walk_recorded(disco_files):
    """A strand spec declares the tiers the engine walks it for; the walk records contact (the curved tubes
    accumulate it), the pack claims C2 and replays rho2; a domain too large to rasterise refuses the field."""
    from dmipy_sim.replay.bank import build_replay_pack
    spec = disco_spec(*disco_files, side_m=20e-6)
    assert spec.validity.tiers == ["gradient", "relaxation", "surface", "field"]
    spec_nf = spec_without_source(spec)                    # no source: no field machinery at all
    w = walk(spec_nf, 120, 1e-3, 2.5e-4, seed=0, n_probe=20_000, require_gpu=False, K=4, envelope=walk_envelope(of=spec_nf))
    assert w.has_surface and w.has_compartments and w.field_basis is None
    pk = build_replay_pack(w, id="t/strands", license="x", citation="x", K=4, **stated(of=w))
    assert pk.has_relaxation and pk.has_surface and pk.meta["replay_envelope"]["surface_relaxivity"]
    seq = dr.set_b(dr.pgse([[1, 0, 0]], 0.2e-3, 0.5e-3, gradient_strengths=0.1, n_t=pk.n_t, slew_rate=np.inf), [1e9])
    w_, ew, _ = pk.walker_signals(seq, tissue=Tissue(rho2=1e-5))
    assert (ew <= w_ * (1 + 1e-3)).all() and ew.sum() < w_.sum()      # contact attenuates (the K = 4 bridge series overshoots by 1e-4)
    with pytest.raises(SpecError, match="voxel budget"):                       # the raster of a domain too large is refused
        field_grid_of_spec(spec, field_budget=1e3)                             # the grid route forced as a cross-check
    # the default field of a strand substrate is the per-segment closed form: no grid, a certified cutoff, a C3 pack
    from dmipy_sim.fields.strand_field import StrandFieldBasis
    wf = walk(spec, 60, 1e-3, 2.5e-4, seed=0, n_probe=20_000, require_gpu=False, field_budget=1e3, adaptive_steps=True, K=4, envelope=walk_envelope(of=spec))
    assert isinstance(wf.field_basis, StrandFieldBasis) and wf.field_basis.certificate["converged"]
    pkf = build_replay_pack(wf, id="t/strands-field", license="x", citation="x", K=4, susc_path_K=4, **stated(of=wf))
    assert pkf.has_field and pkf.meta["compression"]["channels"]["susceptibility_grid"]["source"]["kind"] == "strand_superposition"
    s_off = pkf.replay(seq)[0]
    gre_x, R = field_along(dr.gre(0.5e-3, gradient_directions=[[1, 0, 0]], bvalues=[1e9], delta=0.2e-3, Delta=0.3e-3, n_t=pk.n_t, slew_rate=np.inf), (1, 0, 0))
    s_gre = pkf.replay(gre_x, orientation=R, scanner=7.0, tissue=Tissue(chi_iso=-0.1e-6, chi_aniso=-0.1e-6))[0]
    assert np.isfinite(s_gre) and s_gre != s_off

def test_a_straight_myelinated_curved_tube_is_the_myelinated_cylinder():
    """The straight limit of the curved myelinated tube is the myelinated cylinder: the same pools, the same walls,
    and the same rasterised field basis -- the cross-check a per-segment field along a path is measured against.
    With the strand pack's own radial director the two bases agree to 2e-6 in every term at every B0; with the
    mask-gradient director the general route falls back on (meshes, sphere unions) the anisotropic term with B0
    across the axis is 28 % off (dmipy-sim#213), pinned at its measured size so a better director flips it."""
    from dmipy_sim.fields.susceptibility_field import field_grid_of, predicate_field_basis, assemble_field
    r_in, r_out = 1.0e-6, 1.4e-6
    cl = np.array([[0.0, 0.0, -6e-6], [0.0, 0.0, 6e-6]])
    straight = d.CurvedMyelinatedCylinder(cl, r_in, r_out, pool="intra")
    pack = d.PackedCurvedCylinders([cl], [r_in], interior=True)                 # the strand pack: its radial director
    cyl = d.MyelinatedCylinder(r_in, r_out, (0, 0, 1), compartments=d.Compartments(intra=d.Pool(D=1.7e-9), extra=d.Pool(D=1.7e-9), myelin=d.Pool(D=0.0)))
    lo, hi = np.array([-3e-6, -3e-6, -2e-6]), np.array([3e-6, 3e-6, 2e-6])
    res = 0.2e-6
    inner = pack.inside_any; outer = d.PackedCurvedCylinders([cl], [r_out], interior=True).inside_any      # chunked membership
    exact, _, _ = predicate_field_basis(inner, outer, lo, hi, res=res, mask_supersample=4, director=pack.radial_directors)
    grad, o_curved, _ = predicate_field_basis(inner, outer, lo, hi, res=res, mask_supersample=4)
    fg = field_grid_of(cyl, res=res, box=(lo, hi), mask_supersample=4)              # stored translation-invariant: a few slabs
    assert tuple(exact["shape"][:2]) == tuple(fg.basis["shape"][:2]) and np.allclose(o_curved[:2], np.asarray(fg.origin)[:2])

    def rms(basis, direction, chi_iso, chi_aniso):
        f1 = np.asarray(assemble_field(basis, direction, B0=3.0, chi_iso=chi_iso, chi_aniso=chi_aniso))[:, :, basis["shape"][2] // 2]
        f2 = np.asarray(assemble_field(fg.basis, direction, B0=3.0, chi_iso=chi_iso, chi_aniso=chi_aniso))[:, :, fg.basis["shape"][2] // 2]
        return np.sqrt(np.mean((f1 - f2) ** 2)) / np.sqrt(np.mean(f2 ** 2))
    for direction in ((0, 0, 1.0), (1.0, 0, 0)):                                    # 2e-6: the GPU's float32 basis sits at 1.1e-6
        assert rms(exact, direction, -1e-7, 0.0) < 2e-6 and rms(exact, direction, 0.0, -1e-7) < 2e-6 and rms(exact, direction, -1e-7, -1e-7) < 2e-6
    assert rms(grad, (0, 0, 1.0), 0.0, -1e-7) < 1e-6                                 # the gradient director along the axis
    across = rms(grad, (1.0, 0, 0), 0.0, -1e-7)
    assert 0.2 < across < 0.35, across                                             # and across it (#213)


def test_the_curved_tubes_record_surface_time_and_the_straight_limit_is_the_cylinder():
    """The curved tubes accumulate the wall contact (#76 item 2): a straight curved tube with a surface relaxivity
    attenuates like the analytic cylinder with the same rho2, walked from the same seed; a strand walk carries the
    boundary channel, its pack claims C2, and a replay at rho2 attenuates."""
    from dmipy_sim.replay.bank import build_replay_pack
    R, rho2, D = 2e-6, 20e-6, 2e-9
    # n: the signal of a walker is exp(-rho2 x its wall contact), spread < 0.5, so the SE of a mean is < 0.5 / sqrt(n);
    # n = 5000 gives SE < 0.007 and the 0.025 bound below is 3.5 SE for the Brownstein-Tarr comparison (20000 walkers
    # held it to 0.01). The same-seed comparisons between engine classes see the same noise and agree far more closely.
    n = 5000
    cl = np.array([[0.0, 0.0, -30e-6], [0.0, 0.0, 30e-6]])
    # a PGSE at 0.1 mT/m: b ~ 0.1 s/m^2, exp(-bD) = 1 - 2e-10, so the signal is the wall relaxation alone (a zero-G
    # sequence has no echo to read)
    seq = dr.pgse([[1.0, 0.0, 0.0]], 0.2e-3, 3.8e-3, gradient_strengths=1e-4, n_t=200, slew_rate=np.inf)
    T = seq.echo_idx * seq.dt
    s_cyl = float(np.asarray(d.simulate(n, D, seq, d.Cylinder(radius=R, orientation=(0, 0, 1), surface_relaxivity_t2=rho2),
                                        seed=3, require_gpu=False))[0])
    s_cur = float(np.asarray(d.simulate(n, D, seq, d.CurvedCylinder(cl, R, surface_relaxivity_t2=rho2),
                                        seed=3, require_gpu=False))[0])
    T2 = R / (2 * rho2)                                                                  # Brownstein-Tarr, fast regime
    assert abs(s_cyl - np.exp(-T / T2)) < 0.025 and abs(s_cur - s_cyl) < 0.01, (s_cur, s_cyl, np.exp(-T / T2))
    s_pack = float(np.asarray(d.simulate(n, D, seq, d.PackedCurvedCylinders([cl], [R], interior=True, surface_relaxivity_t2=rho2),
                                         seed=3, require_gpu=False))[0])
    assert abs(s_pack - s_cyl) < 0.01, (s_pack, s_cyl)
    # the strand walk records it and the pack replays it
    w = _walk_geometry(60, D, d.PackedCurvedCylinders([cl], [R], interior=True), 2e-3, 2.5e-4, seed=0, require_gpu=False, K=8)
    assert w.has_surface and float(np.abs(np.asarray(w.boundary_endpoint)).sum()) > 0
    pk = build_replay_pack(w, id="t/curved", license="x", citation="x", K=4, blt_temporal_K=4, **stated(of=w))
    assert pk.has_surface
    wf = dr.pgse([[1.0, 0.0, 0.0]], 0.1e-3, 1.9e-3, gradient_strengths=1e-4, n_t=100, slew_rate=np.inf)
    assert pk.replay(wf, tissue=Tissue(rho2=rho2, D=D))[0] < 0.99 * pk.replay(wf)[0]


@pytest.fixture(scope="module")
def stratified_walk(disco_files):
    from dmipy_sim.spec import StratifiedByVoxel
    from dmipy_replay.phantom import Grid

    spec = disco_spec(*disco_files, side_m=20e-6)
    spec_nf = spec_without_source(spec)      # seeding mechanics, not the field tier
    grid = Grid(shape=(4, 4, 4), voxel_size_m=(5e-6,) * 3, origin_m=(2.5e-6,) * 3)
    w = walk(spec_nf, T_max=8e-4, block_h=2e-4, seed=0, require_gpu=False, K=4,
                  seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": 12, "intra": 8}, census_draws=5000), envelope=walk_envelope(of=spec_nf))
    return spec, grid, w


def test_stratified_seeding_fills_every_occupied_voxel_and_keeps_the_volumes(stratified_walk):
    """Each occupied voxel holds the requested count or all a sliver allows, with the right pool volumes.

    A measured cell-wide certificate cannot supply the finer grid's seeding volumes.
    """
    from dmipy_replay.phantom import Grid
    from dmipy_sim.replay.bank import voxel_fidelity_volumes
    from dmipy_sim.spec import StratifiedByVoxel

    spec, grid, w = stratified_walk
    spec_nf = w.spec
    with pytest.raises(TypeError, match="not both"):
        walk(spec_nf, 50, 8e-4, 2e-4, seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel=4), envelope=walk_envelope(of=spec_nf))
    # the field sampled by the walk: every walker has a series, the pack encodes it and replays the field
    wf = walk(spec, T_max=8e-4, block_h=2e-4, seed=0, require_gpu=False, adaptive_steps=True, K=4,
                   field_cutoff_max_m=25e-6, seeding=StratifiedByVoxel(grid=grid, walkers_per_voxel={"extra": 6, "intra": 4}), envelope=walk_envelope(of=spec))
    # (the adaptive producer's stepping is recorded per pool, here on the field walk: one adaptive walk carries both claims)
    assert wf.has_surface and wf.stepping["rule"] == "adaptive" and set(wf.stepping["pools"]) == {"extra", "intra"}
    assert wf.stepping["pools"]["extra"]["kernel_steps_ratio"] >= 1.0
    assert wf.field_coeffs is not None and wf.field_coeffs.shape == (wf.n_walkers, wf.n_windows, wf.K_c3, 12)
    assert not (np.asarray(wf.compartment) == 2).any()                     # nothing walks the dry sheath
    pkf2 = build_replay_pack(wf, id="t/strands-sampled", license="x", citation="x", K=4, susc_path_K=4, **stated(of=wf))
    pm2 = pkf2.meta["compression"]["channels"]["susc_field_basis"]
    assert pkf2.has_field and pm2["sampling"] == "accumulated_in_walk"
    assert pm2["n_ch"] == 12 and "iso_P_zz" not in pm2["channels"]        # twelve carried; the trace is the reader's
    from dmipy_replay.replay.field import susc_path_decode
    b_, names_ = susc_path_decode(pkf2.arrays, pm2, n_t=pkf2.n_t); assert b_.shape[1] == 12 and names_[3] == "iso_P_xy"
    seq_g = dr.gre(0.5e-3, gradient_directions=[[1, 0, 0]], bvalues=[0.0], delta=0.2e-3, Delta=0.3e-3, n_t=pkf2.n_t, slew_rate=np.inf)   # K = 3 over 0.8 ms: the field alone
    seq_gx, R = field_along(seq_g, (1, 0, 0))
    assert pkf2.replay(seq_gx, orientation=R, scanner=7.0, tissue=Tissue(chi_iso=-0.1e-6, chi_aniso=-0.1e-6), tol=None)[0] != pkf2.replay(seq_g, tol=None)[0]   # the tier is live: every mode read
    ids = np.asarray(w.compartment); r0 = np.asarray(w.position_coeffs)[:, 0, 0]; wt = np.asarray(w.weights)
    ijk, inside = grid.bin(r0); assert inside.all()
    flat = np.ravel_multi_index(tuple(ijk.T), grid.shape)
    n_extra = np.bincount(flat[ids == 0], minlength=64); n_intra = np.bincount(flat[ids == 1], minlength=64)
    assert (n_extra[n_extra > 0] == 12).all() and n_intra.max() == 8 and (n_intra > 0).sum() >= 6
    # a rejection census of each pool's volume per voxel, against the sum of the weights (f x water fraction): the
    # tubes here straddle voxel faces (acceptance ~ 1/4), so the census is read on 5000 draws (2 % spread)
    rng = np.random.default_rng(3); P = rng.uniform(0, 20e-6, (400_000, 3)); v = np.ravel_multi_index(tuple(grid.bin(P)[0].T), grid.shape)
    from dmipy_sim.spec.build import polyline_arrays
    inner = d.PackedCurvedCylinders(polyline_arrays(spec.walls[0].surface)[0],
                                    spec.walls[0].surface.instances["radii"], interior=True)
    f_in = np.bincount(v, weights=inner.inside_any(P), minlength=64) / np.bincount(v, minlength=64)
    wsum_in = np.bincount(flat[ids == 1], weights=wt[ids == 1], minlength=64)
    wf_in = spec.pool("intra").water_fraction
    assert np.abs(wsum_in - f_in * wf_in).max() < 0.03 * wf_in, (wsum_in, f_in * wf_in)
    plain = build_replay_pack(w, id="t/plain", license="x", citation="x", K=4, **stated(of=w))
    pv = plain.meta["fidelity"]["per_voxel"]
    assert pv["grid"]["shape"] == [1, 1, 1] and "scope" not in pv and pv["pools"] == [0, 1]
    with pytest.raises(ValueError, match="voxel_finer_than_certified"):
        voxel_fidelity_volumes(plain, grid=grid)
    cell = Grid.from_meta(pv["grid"])
    _, _, cell_counts = voxel_fidelity_volumes(plain, grid=cell)
    assert cell_counts["extra"].item() == (ids == 0).sum()


def test_matching_voxel_certificate_plans_stratified_seeding(stratified_walk):
    from dmipy_sim.replay.bank import voxel_fidelity_volumes, voxel_floor
    from dmipy_sim.spec import plan_seeding

    _, grid, w = stratified_walk
    ids = np.asarray(w.compartment)
    # a K = 4 pack over 0.8 ms is lean by design: it states the budget its band is held to (the band gate reads it)
    pk = build_replay_pack(w, id="t/strat", license="x", citation="x", K=4, voxel_grid=grid, sigma_star=0.1, planned_floor=0.1, **stated(of=w))
    pv = pk.meta["fidelity"]["per_voxel"]
    assert pv["n_voxels"] == 64 and pv["pools"] == [0, 1] and pv["floor_max"] > 0 and pk.arrays["voxel_certificate"].shape == (64, 2, 3)
    g2, floors, counts = voxel_fidelity_volumes(pk, grid=grid)
    assert g2 == grid and counts["extra"].sum() == (ids == 0).sum() and (floors["extra"][counts["extra"] > 1] > 0).all()
    plan = plan_seeding({"extra": floors["extra"]}, {"extra": counts["extra"]}, target_floor=floors["extra"].max() / 2, grid=grid)
    assert plan.grid == grid
    want = plan.count_for("extra")
    assert want.max() == 4 * 12 and want.min() >= 2                     # halving the floor quadruples the count
    narrower = dataclasses.replace(grid, voxel_size_m=(2.5e-6, *grid.voxel_size_m[1:]))
    with pytest.raises(ValueError, match="voxel_finer_than_certified"):
        voxel_fidelity_volumes(pk, grid=narrower)
    shifted = dataclasses.replace(grid, origin_m=(3e-6, *grid.origin_m[1:]))
    with pytest.raises(ValueError, match="voxel_grid_mismatch"):
        voxel_fidelity_volumes(pk, grid=shifted)
    # the floor on the acquisition the pack is meant for (per shell), from the pack alone
    seq = dr.set_b(dr.pgse(np.eye(3), 0.1e-3, 0.4e-3, gradient_strengths=[0.1] * 3, n_t=100, slew_rate=np.inf), [1e9, 1e9, 2e9])
    fl, cnt = voxel_floor(pk, grid, seq, shells={"b1": [0, 1], "b2": [2]})
    assert set(fl) == {"extra", "intra", "myelin"} and cnt["extra"].sum() == (ids == 0).sum()
    assert fl["extra"]["b1"].shape == grid.shape and (fl["extra"]["b1"][cnt["extra"] > 1] > 0).all() and (fl["myelin"]["b2"] < 1e-6).all()


def test_pooled_whole_cell_certificate_cannot_plan_stratified_seeding():
    from dmipy_replay.phantom import Grid
    from dmipy_sim.replay.bank import voxel_fidelity_volumes

    path = Path(__file__).parent / "data" / "cylinder_k12.rpk"
    assert sha256(path.read_bytes()).hexdigest() == "00c111d156f8dcd85ed21dc0037f77d50295b269ce5ac9e8e3b7273afaf2d227"
    pack = dr.read_rpk(path)
    pv = pack.fidelity["per_voxel"]
    assert pv["scope"] == "whole_cell"
    with pytest.raises(ValueError, match="whole_cell"):
        voxel_fidelity_volumes(pack, grid=Grid.from_meta(pv["grid"]))
