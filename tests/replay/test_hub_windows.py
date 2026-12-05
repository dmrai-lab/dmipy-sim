"""Window-ranged reads of a replay pack from the Hugging Face Hub (dmipy-sim#525 item 2):
``ReplayPack.load(uri, windows=range(k))`` fetches only the pack's leading windows by HTTP byte range and caches
them locally; a one-window read replays bit for bit as the whole file does, and an acquisition that reaches a
window the pack was not loaded with is refused by name.

The byte-range selection is exercised against a local HTTP server that honours ``Range`` (``http.server`` does
not out of the box, so a 40-line handler stands in for the Hub's own resolve URL -- :func:`fetch_windows`'s
``url=`` override is for exactly this). No test writes to the Hub: the published fixture is written by
``tools/publish_windows_fixture.py``, by hand, and the tier-2 test at the end only reads it."""
from tests._envelope import stated
import dmipy_replay.replay.hub as _r_hub
import contextlib
import http.server
import json
import os
import tempfile
import threading

import numpy as np
import numpy.testing as npt
import pytest

import dmipy_sim as d

import dmipy_replay as dr
from dmipy_sim.engine.core import _walk_geometry
from dmipy_replay import ReplayPack, read_rpk
from dmipy_sim.replay import publish as pub
from dmipy_replay.spec.substrate import Domain, PoolSpec, Seeding, SubstrateSpec, Validity
from tests.test_bank import _lean_env, D0, L
from dmipy_sim.replay.container import _certificate_kw, save_pack

#: a pack built here states no per-voxel certificate: the reader from dmipy-replay 0.3 is told to admit it
OPT_IN = _certificate_kw(read_rpk, True)


N_T, DT, N_W = 61, 5e-4, 300          # 30 ms of walk, three windows of 10 ms each
REPO, PATH = "owner/windows", "packs/windows-fixture.rpk"
URI = pub.uri_of(REPO, PATH)


def _fixture_spec():
    """The fixture's substrate: a reflecting slab (0 <= x <= L, free in y and z), the one pool it walks
    (no walker ever leaves it -- :func:`_fixture_master`'s ``comp`` is all zero, so there is nothing to
    exchange with and no second pool to declare), no magnetic pool, no field tier. The domain's own
    reflecting face carries a surface relaxivity, which is what gives the boundary-local-time channel the
    fixture stores (C2) a tier to belong to."""
    return SubstrateSpec("test/windows-fixture",
                         Domain([0.0, -1e-3, -1e-3], [L, 1e-3, 1e-3], ["reflect", "open", "open"],
                                surface_relaxivity=1e-5),
                         [PoolSpec(0, "extra", D0)], [], Seeding([0]),
                         Validity(L, ["gradient", "surface"])).validate().to_dict()


def _fixture_walk():
    """The reflecting slab walked for 30 ms in blocks of 0.5 ms and accumulated in three windows of 10 ms, 19 bands
    each, on the fixture's substrate (one pool, a relaxing face)."""
    import dataclasses
    w = _walk_geometry(N_W, D0, d.Box1D(L), (N_T - 1) * DT, DT, seed=0, require_gpu=False, K=19, window_T=0.01)
    return dataclasses.replace(w, spec=SubstrateSpec.from_dict(_fixture_spec()))


def _fixture_pack():
    """A tiny, deterministic 3-window pack (positions + C1 + C2): bridge_dst at K=19 over 20-block, 10 ms
    windows -- small enough to serve from memory, with real ``sN/`` tensors to select by byte range."""
    return d.build_replay_pack(_fixture_walk(), id="test/windows-fixture", K=19, **stated(_lean_env(), G_max=0.5),
                               window_T=0.01, license="CC-BY-4.0", citation="dmipy-sim window-read test fixture")


def _seq(TE):
    return dr.pgse([[1, 0, 0]], 0.002, 0.006, gradient_strengths=0.2, n_t=TE_N_T(TE), slew_rate=np.inf, TE=TE)


def TE_N_T(TE):
    return int(round(TE / DT)) + 1


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    """The 40 lines ``http.server.SimpleHTTPRequestHandler`` does not give you: a GET that honours ``Range``
    and answers 206 with exactly the requested bytes, serving one in-memory payload (``type(self).data``)."""
    data = b""

    def do_GET(self):
        body = type(self).data
        rng = self.headers.get("Range")
        if rng:
            spec = rng.split("=", 1)[1]
            start_s, _, end_s = spec.partition("-")
            start, end = int(start_s), (int(end_s) if end_s else len(body) - 1)
            end = min(end, len(body) - 1)
            chunk = body[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


@contextlib.contextmanager
def _serve(data):
    handler = type("Handler", (_RangeHandler,), {"data": data})
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/pack.rpk"
    finally:
        httpd.shutdown()
        t.join()


@pytest.fixture(scope="module")
def pack():
    return _fixture_pack()


@pytest.fixture
def served(pack, tmp_path, monkeypatch):
    """The fixture pack served over a local Range-honouring HTTP server, and the reader's cache
    (``$DMIPY_REPLAY_CACHE``) redirected under ``tmp_path``, so that no test reads a window file an earlier run cached."""
    monkeypatch.setenv("DMIPY_REPLAY_CACHE", str(tmp_path / "cache"))
    local = tmp_path / "src.rpk"
    save_pack(pack, str(local))
    data = local.read_bytes()
    with _serve(data) as url:
        yield url, data


def test_a_one_window_read_fetches_only_its_bytes_and_matches_the_whole_file(pack, served, tmp_path, monkeypatch):
    url, data = served
    assert pack.n_windows == 3
    local1 = _r_hub.fetch_windows(URI, range(1), url=url, revision="rev0")
    p1 = read_rpk(local1, **OPT_IN)
    assert p1.meta["windows_present"] == 1
    assert p1.meta["provenance"]["hub_window_read"]["revision"] == "rev0"
    fetched1 = p1.meta["provenance"]["hub_window_read"]["bytes_fetched"]
    assert 0 < fetched1 < len(data)                                        # strictly a part of the whole file
    # every tensor a one-window read can hold (shared + window 0's) is byte-identical to the whole file's
    seg0_names = set(pack._window_arrays(0))
    assert set(p1.arrays) == seg0_names
    for k in seg0_names:
        npt.assert_array_equal(p1.arrays[k], pack.arrays[k], err_msg=k)
    # a one-window acquisition replays bit for bit as the full file does (RPK.md 4.3)
    seq = _seq(0.01)
    npt.assert_array_equal(p1.replay(seq, complex_signal=True), pack.replay(seq, complex_signal=True))

    # a larger k fetches only the missing windows and rewrites the same local file
    local2 = _r_hub.fetch_windows(URI, range(2), url=url, revision="rev0")
    assert local2 == local1
    p2 = read_rpk(local2, **OPT_IN)
    assert p2.meta["windows_present"] == 2
    fetched2 = p2.meta["provenance"]["hub_window_read"]["bytes_fetched"]
    assert fetched2 < fetched1                                            # window 1 alone, not window 0 again
    for k in p2.arrays:
        npt.assert_array_equal(p2.arrays[k], pack.arrays[k], err_msg=k)

    # a second range(1) call, already satisfied, fetches nothing new
    local3 = _r_hub.fetch_windows(URI, range(1), url=url, revision="rev0")
    p3 = read_rpk(local3, **OPT_IN)
    assert p3.meta["windows_present"] == 2                                 # the file already holds more


def test_an_acquisition_beyond_the_loaded_windows_is_refused_by_name(pack, served, tmp_path, monkeypatch):
    url, _ = served
    local = _r_hub.fetch_windows(URI, range(1), url=url, revision="rev0")
    p1 = read_rpk(local, **OPT_IN)
    assert p1.windows_present == 1 and p1.n_windows == 3
    with pytest.raises(ValueError, match=r"load windows=range\(2\)"):
        p1.replay(_seq(0.015), complex_signal=True)                        # reaches into window 1


def test_window_prefix_refuses_a_non_prefix_selection():
    assert _r_hub.window_prefix(range(3)) == 3
    assert _r_hub.window_prefix([0, 1]) == 2
    for bad in (range(1, 3), [1, 2], [0, 2], [], range(0)):
        with pytest.raises(ValueError, match="prefix"):
            _r_hub.window_prefix(bad)


def test_replay_pack_load_takes_windows_through_a_hub_uri_only(pack, served, tmp_path, monkeypatch):
    url, _ = served
    p1 = read_rpk(_r_hub.fetch_windows(URI, range(1), url=url, revision="rev0"), **OPT_IN)
    reloaded = ReplayPack.load(URI, windows=range(1), url=url, revision="rev0", **OPT_IN)
    assert reloaded.windows_present == 1
    npt.assert_array_equal(reloaded.replay(_seq(0.01), complex_signal=True), p1.replay(_seq(0.01), complex_signal=True))
    with pytest.raises(ValueError, match="hf://"):
        ReplayPack.load(str(tmp_path / "x.rpk"), windows=range(1))


def test_pack_substrate_passes_windows_through_to_the_load(monkeypatch):
    from dmipy_replay.phantom import PackSubstrate
    seen = {}
    fake = ReplayPack({"pos_x": np.zeros((2, 4), np.float32)},
                      {"id": "o/p", "windows_present": 2,
                       "walk_params": {"block": {"h": 5e-4, "m": 0, "n_blocks": 2}, "windows": {"n": 2, "T": 1e-3, "walks": []}}})

    def fake_load(cls, uri, *, windows=None, **kw):
        seen["uri"], seen["windows"] = uri, windows
        return fake

    monkeypatch.setattr("dmipy_replay.replay.replay.ReplayPack.load", classmethod(fake_load))   # the class PackSubstrate loads
    sub = PackSubstrate("hf://o/windows/packs/x.rpk", m0=1.0, windows=range(2))
    assert sub.pack is fake and seen["uri"] == "hf://o/windows/packs/x.rpk" and seen["windows"] == range(2)
    m = sub.to_meta()
    assert m["windows"] == 2
    back = PackSubstrate.from_meta(dict(m, id="o/windows/packs/x.rpk"), pack="hf://o/windows/packs/x.rpk")
    assert back._windows == 2
    with pytest.raises(ValueError, match="windows="):
        PackSubstrate("/local/path.rpk", m0=1.0, windows=range(1))


# ------------------------------- the real Hub: read only (tier 2) -------------------------------
FIXTURE_URI = "hf://SubstrateCommons/test-fixtures/windows-fixture.rpk"
"""The published fixture, :func:`_fixture_pack` written by ``tools/publish_windows_fixture.py`` -- by hand, never by a test."""


@pytest.mark.gpu
def test_a_windowed_read_from_the_real_hub(tmp_path, monkeypatch):
    """The published fixture's first window read by HTTP byte range through the public entry point, with no
    ``url=``/``revision=`` override (the real Hub resolver end to end), replays bit for bit as the whole file read
    from the Hub does. The test only reads; it is skipped where the Hub cannot be reached."""
    hf = pytest.importorskip("huggingface_hub")
    monkeypatch.setenv("DMIPY_REPLAY_CACHE", str(tmp_path / "cache"))
    owner, name, path = FIXTURE_URI[len("hf://"):].split("/", 2)
    try:
        hf.HfApi().file_exists(f"{owner}/{name}", path, repo_type="dataset")
    except Exception as e:                                             # no network, or the Hub is down
        pytest.skip(f"the Hub cannot be reached: {e}")
    first = ReplayPack.load(FIXTURE_URI, windows=range(1), **OPT_IN)
    whole = ReplayPack.load(FIXTURE_URI, **OPT_IN)
    assert first.windows_present == 1 and first.n_windows == 3 and whole.windows_present == 3
    for k in first.arrays:
        npt.assert_array_equal(first.arrays[k], whole.arrays[k], err_msg=k)
    npt.assert_array_equal(first.replay(_seq(0.01), complex_signal=True), whole.replay(_seq(0.01), complex_signal=True))
