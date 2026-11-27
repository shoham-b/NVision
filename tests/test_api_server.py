import base64
import gzip

from fastapi.testclient import TestClient

from nvision.cache import CacheBridge
from nvision.cli.api_server import build_app
from nvision.sim.combinations import PLAIN_SWEEP_STRATEGIES
from nvision.sim.defaults import NVISION_SIMPLESWEEP_MAX_STEPS
from nvision.sim.presets import lab_mirror_generator_name, tracking_generator_name, window_grid_study_fields

_MAIN_RESULT_ROW = {
    "generator": "NVCenter-lorentzian",
    "noise": "Gauss(0.01)",
    "strategy": "SimpleSweep",
    "seed": 1,
    "attempt": 1,
    "abs_err_x": 123.0,
    "measurements": 10,
    "duration_ms": 5.0,
    "acquisition_hi": 2960000000.0,
    "acquisition_lo": 2780000000.0,
    "expected_uniform_points": 87.0,
}


def _seed_one_repeat(cache_dir, *, entry_extra: dict | None = None):
    bridge = CacheBridge(cache_dir)
    repo = bridge.get_cache_for_category("NVCenter")
    payload = gzip.compress(b'{"hello": "world"}')
    entry = {
        "path": "graphs/scans/x_r1.json.gz",
        "type": "scan",
        "content_bin": base64.b85encode(payload).decode("ascii"),
        "generator": "NVCenter-lorentzian",
        "noise": "Gauss(0.01)",
        "strategy": "SimpleSweep",
    }
    if entry_extra:
        entry.update(entry_extra)
    repo.save_cached_combination(
        generator="NVCenter-lorentzian",
        noise="Gauss(0.01)",
        strategy="SimpleSweep",
        repeats=1,
        seed=1,
        max_steps=NVISION_SIMPLESWEEP_MAX_STEPS,
        timeout_s=10,
        repeat_offset=0,
        results=[([entry], dict(_MAIN_RESULT_ROW))],
    )
    bridge.close()
    return payload


def _seed_second_generator(cache_dir):
    """A second (generator, noise, strategy) combo, distinct from _seed_one_repeat's,
    for scoping tests -- /api/manifest?generators=... and the /api/combos index."""
    bridge = CacheBridge(cache_dir)
    repo = bridge.get_cache_for_category("NVCenter")
    payload = gzip.compress(b'{"other": "generator"}')
    entry = {
        "path": "graphs/scans/y_r1.json.gz",
        "type": "scan",
        "content_bin": base64.b85encode(payload).decode("ascii"),
        "generator": "NVCenter-voigt",
        "noise": "Gauss(0.02)",
        "strategy": "SimpleSweep",
    }
    row = dict(_MAIN_RESULT_ROW)
    row.update({"generator": "NVCenter-voigt", "noise": "Gauss(0.02)"})
    repo.save_cached_combination(
        generator="NVCenter-voigt",
        noise="Gauss(0.02)",
        strategy="SimpleSweep",
        repeats=1,
        seed=1,
        max_steps=NVISION_SIMPLESWEEP_MAX_STEPS,
        timeout_s=10,
        repeat_offset=0,
        results=[([entry], row)],
    )
    bridge.close()
    return payload


def _build_client(tmp_path):
    """(cache_dir, run_dir) — index.html/app.js/graph-defs are no longer per-run
    files; build_app serves them straight from the repo's static/ directory."""
    cache_dir = tmp_path / "cache"
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return cache_dir, run_dir


def test_status_endpoint(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    client = TestClient(build_app(cache_dir, static_dir))
    r = client.get("/api/status")
    assert r.status_code == 200
    assert r.json() == {"reload_running": False, "last_output": ""}


def test_graph_endpoint_returns_correct_gzip_bytes(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir)
    client = TestClient(build_app(cache_dir, static_dir))

    manifest = client.get("/api/manifest").json()
    scan = next(e for e in manifest if e["type"] == "scan")

    r = client.get(scan["path"])
    assert r.status_code == 200
    # "identity", not "gzip": the payload must reach the client as opaque
    # raw bytes for its own DecompressionStream to handle (see api_server.py's
    # comment on this header) — if this were "gzip", httpx/the browser would
    # transparently gunzip it here, which is exactly the bug that shipped.
    assert r.headers["content-encoding"] == "identity"
    assert gzip.decompress(r.content) == b'{"hello": "world"}'


def test_graph_endpoint_404_for_unknown_combo(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    client = TestClient(build_app(cache_dir, static_dir))
    r = client.get("/api/graph/deadbeefdeadbeef/0/scan.json.gz")
    assert r.status_code == 404


def test_graph_endpoint_404_for_unknown_type(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir)
    client = TestClient(build_app(cache_dir, static_dir))
    manifest = client.get("/api/manifest").json()
    scan = next(e for e in manifest if e["type"] == "scan")
    combo_key = scan["path"].split("/")[3]
    r = client.get(f"/api/graph/{combo_key}/0/bayesian_posterior_data.json.gz")
    assert r.status_code == 404


def test_manifest_does_not_write_any_files(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir)
    client = TestClient(build_app(cache_dir, static_dir))

    r = client.get("/api/manifest")
    assert r.status_code == 200
    assert len(r.json()) >= 1

    # No plots_manifest.json, no graphs/ directory — this must all be in-memory.
    assert not (tmp_path / "plots_manifest.json").exists()
    assert not (static_dir / "plots_manifest.json").exists()
    assert not (static_dir / "graphs").exists()


def test_reload_invalidates_manifest_cache(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    client = TestClient(build_app(cache_dir, static_dir))

    r1 = client.get("/api/manifest")
    assert r1.json() == []

    _seed_one_repeat(cache_dir)

    # Without reload, the in-process cache is stale (still empty).
    r2 = client.get("/api/manifest")
    assert r2.json() == []

    r3 = client.post("/api/reload")
    assert r3.status_code == 200
    assert r3.json()["status"] == "started"

    import time

    for _ in range(50):
        if not client.get("/api/status").json()["reload_running"]:
            break
        time.sleep(0.05)

    r4 = client.get("/api/manifest")
    assert len(r4.json()) >= 1


def test_index_generated_live(tmp_path):
    """index.html is generated on the fly from the repo template, never a
    per-run file — window.MANIFEST must be null so the browser always fetches
    /api/manifest instead of expecting an inlined/static array."""
    cache_dir, run_dir = _build_client(tmp_path)
    client = TestClient(build_app(cache_dir, run_dir))
    r = client.get("/")
    assert r.status_code == 200
    assert "NVision" in r.text
    assert "window.MANIFEST = null;" in r.text
    assert not (run_dir / "index.html").exists()


def test_js_and_graph_defs_served_from_repo(tmp_path):
    """JS/CSS/graph-def templates come straight from the repo's static/
    directory — no per-run copy needed for nv serve to work."""
    cache_dir, run_dir = _build_client(tmp_path)
    client = TestClient(build_app(cache_dir, run_dir))

    r = client.get("/app.js")
    assert r.status_code == 200
    assert len(r.content) > 0

    r2 = client.get("/graphs/scan.json")
    assert r2.status_code == 200
    assert r2.json()["version"] == 1

    r3 = client.get("/no-such-asset.js")
    assert r3.status_code == 404


_BULK_FIELDS_EXTRA = {
    "series": {"s": [1, 2, 3], "e": [10.0, 5.0, 1.0], "u": [20.0, 8.0, 2.0], "tau": 1.0},
    "true_params": {"label": "True Signal Parameters", "params": {"zero_field_freq": 2.87e9}},
    "metrics": {"abs_err_x": 123.0, "primary_converged_step": 2},
}


def test_manifest_strips_bulk_fields(tmp_path):
    """series/true_params/metrics must not appear in the bulk manifest — they're
    the fields driving the 653MB size blowup found against the real cache."""
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir, entry_extra=dict(_BULK_FIELDS_EXTRA))
    client = TestClient(build_app(cache_dir, static_dir))

    manifest = client.get("/api/manifest").json()
    scan = next(e for e in manifest if e["type"] == "scan")
    assert "series" not in scan
    assert "true_params" not in scan
    assert "metrics" not in scan
    # Everything else the picker/dropdown UI needs must still be present.
    assert scan["generator"] == "NVCenter-lorentzian"
    assert scan["path"].startswith("/api/graph/")


def test_repeat_meta_endpoint_returns_stripped_fields(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir, entry_extra=dict(_BULK_FIELDS_EXTRA))
    client = TestClient(build_app(cache_dir, static_dir))

    manifest = client.get("/api/manifest").json()
    scan = next(e for e in manifest if e["type"] == "scan")
    combo_key, repeat_idx = scan["path"].split("/")[3], scan["path"].split("/")[4]

    r = client.get(f"/api/repeat-meta/{combo_key}/{repeat_idx}")
    assert r.status_code == 200
    data = r.json()
    assert data["series"] == _BULK_FIELDS_EXTRA["series"]
    assert data["true_params"] == _BULK_FIELDS_EXTRA["true_params"]
    assert data["metrics"] == _BULK_FIELDS_EXTRA["metrics"]


def test_repeat_meta_404_for_unknown_repeat(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    client = TestClient(build_app(cache_dir, static_dir))
    r = client.get("/api/repeat-meta/deadbeefdeadbeef/0")
    assert r.status_code == 404


def test_scan_fields_endpoint_scoped_by_selection(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir, entry_extra=dict(_BULK_FIELDS_EXTRA))
    client = TestClient(build_app(cache_dir, static_dir))

    r = client.get("/api/scan-fields", params={"generator": "NVCenter-lorentzian", "noise": "Gauss(0.01)"})
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["series"] == _BULK_FIELDS_EXTRA["series"]
    assert data[0]["true_params"] == _BULK_FIELDS_EXTRA["true_params"]
    assert data[0]["generator"] == "NVCenter-lorentzian"
    assert data[0]["strategy"] == "SimpleSweep"

    # A selection matching nothing returns an empty list, not an error.
    r2 = client.get("/api/scan-fields", params={"generator": "NVCenter-voigt", "noise": "Gauss(0.02)"})
    assert r2.status_code == 200
    assert r2.json() == []


def test_combos_endpoint_is_cheap_index_not_full_manifest(tmp_path):
    """/api/combos is the picker/generator-switcher's data source: one row per
    combo with a repeat count, no per-repeat graph entries or heavy fields --
    what lets the picker know every generator exists without paying for a full
    per-repeat scan of the cache (see nvision/cache/bridge.py's list_keys_
    excluding_prefixes fix for the scan itself)."""
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir)
    _seed_second_generator(cache_dir)
    client = TestClient(build_app(cache_dir, static_dir))

    r = client.get("/api/combos")
    assert r.status_code == 200
    combos = r.json()
    assert {c["generator"] for c in combos} == {"NVCenter-lorentzian", "NVCenter-voigt"}
    for c in combos:
        assert "path" not in c  # no graph entries, just the combo index
        assert c["repeats"] == 1


def test_manifest_scoped_by_generators_excludes_other_generators(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir)
    _seed_second_generator(cache_dir)
    client = TestClient(build_app(cache_dir, static_dir))

    r = client.get("/api/manifest", params={"generators": "NVCenter-lorentzian"})
    assert r.status_code == 200
    scoped = r.json()
    assert {e["generator"] for e in scoped if e.get("type") == "scan"} == {"NVCenter-lorentzian"}

    assert all(e.get("type") == "scan" for e in scoped)

    # The unscoped manifest still returns both generators.
    full = client.get("/api/manifest").json()
    assert {e["generator"] for e in full if e.get("type") == "scan"} == {
        "NVCenter-lorentzian",
        "NVCenter-voigt",
    }


def test_manifest_scoped_request_does_not_deadlock_with_unscoped_cache_fill(tmp_path):
    """_get_manifest holds `lock` while calling _build_manifest, which calls
    _get_combos -- itself a `with lock:` block. Regression guard for that
    same-thread re-entrant acquisition (requires lock to be an RLock)."""
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir)
    client = TestClient(build_app(cache_dir, static_dir))

    r = client.get("/api/manifest")
    assert r.status_code == 200


def test_scan_fields_carries_compare_fields(tmp_path):
    """The article views read the stored scalars from /api/scan-fields (metrics are stripped from the bulk
    manifest); removed legacy columns are not served."""
    cache_dir, static_dir = _build_client(tmp_path)
    extra = dict(_BULK_FIELDS_EXTRA)
    extra["metrics"] = {
        **extra["metrics"],
        "final_err_primary": 4.0,
        "detection_step": 3,
        "i_max": 0.5,
        "focus_found_step": 7,
    }
    _seed_one_repeat(cache_dir, entry_extra=extra)
    client = TestClient(build_app(cache_dir, static_dir))

    rows = client.get("/api/scan-fields", params={"generator": "NVCenter-lorentzian", "noise": "Gauss(0.01)"}).json()
    compare = rows[0]["compare"]
    assert compare["final_err_primary"] == 4.0
    assert compare["detection_step"] == 3
    assert compare["i_max"] == 0.5
    assert "focus_found_step" not in compare
    assert "stage_prior_info" not in compare


def test_run_rows_serves_scalar_rows_for_the_requested_strategies(tmp_path):
    """/api/run-rows (the Step size view) returns one scalar row per repeat of the requested strategies,
    with the primary parameter's stop target as ``tau``; other strategies are left out."""
    cache_dir, static_dir = _build_client(tmp_path)
    _seed_one_repeat(cache_dir)
    client = TestClient(build_app(cache_dir, static_dir))

    rows = client.get("/api/run-rows", params={"strategies": "SimpleSweep"}).json()
    assert len(rows) == 1
    row = rows[0]
    assert (row["generator"], row["noise"], row["strategy"], row["repeat"]) == (
        "NVCenter-lorentzian",
        "Gauss(0.01)",
        "SimpleSweep",
        1,
    )
    assert row["measurements"] == 10
    assert row["tau"] is None  # the seeded row names no primary parameter
    assert "series" not in row

    assert client.get("/api/run-rows", params={"strategies": "Bayesian-SBED"}).json() == []


def test_sweep_spacings_lists_the_studied_sweep_strategies(tmp_path):
    cache_dir, static_dir = _build_client(tmp_path)
    client = TestClient(build_app(cache_dir, static_dir))

    names = client.get("/api/sweep-spacings").json()
    assert names == list(PLAIN_SWEEP_STRATEGIES)
    assert names == ["SimpleSweep-optimal-x0.5", "SimpleSweep-optimal", "SimpleSweep-optimal-x2"]


def test_window_grid_study_fields_tell_the_lab_mirror_and_tracking_apart():
    """The lab mirror and tracking record the search grid's grid_* metrics, so /api/generator-grid-info tags them."""
    fields = window_grid_study_fields()

    assert fields[lab_mirror_generator_name(10e6, 1.82e6)] == {
        "grid_study": "lab_mirror",
        "grid_lab_window": 10e6,
        "grid_lab_fwhm": 1.82e6,
    }
    assert fields[tracking_generator_name(0.5)] == {"grid_study": "tracking", "grid_tracking_prior_std": 0.5}
    assert "NVCenter-voigt-span20-gs0-hfunresolved" not in fields


def test_lab_study_folders_and_run_index(tmp_path):
    """/api/lab-study-folders names each lab's folder relative to the served directory; a study without run files has
    an empty run index, and an unknown study is a 404."""
    cache_dir, run_dir = _build_client(tmp_path)
    stats = run_dir / "labs" / "demo"
    stats.mkdir(parents=True)
    (stats / "window40MHz_statistics_perRun.csv").write_text("runNumber\n1\n")
    client = TestClient(build_app(cache_dir, run_dir, lab_dirs=[run_dir / "labs"]))

    assert client.get("/api/lab-study-folders").json() == {"demo": "labs/demo"}
    assert client.get("/api/lab-run-index", params={"name": "demo"}).json() == []
    assert client.get("/api/lab-run-index", params={"name": "other"}).status_code == 404
