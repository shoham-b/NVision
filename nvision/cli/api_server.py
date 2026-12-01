"""FastAPI app serving NVision results entirely from the SQLite cache — no static
manifest, no static graph files, no disk writes of any kind.

Replaces the old "restore missing graphs to disk, then serve as static files" model
(``nvision/cli/serve.py``'s former ``_restore_missing_graphs``) with genuine on-demand
serving: every request reads straight from ``artifacts/cache``.
"""

from __future__ import annotations

import base64
import gzip
import logging
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from nvision.cache import CacheBridge
from nvision.cache.hashing import stable_config_hash
from nvision.cache.locator_keys import MIN_VIEWABLE_CACHE_SCHEMA_VERSION, combination_base_cache_config
from nvision.cli.claims_api import add_claims_route
from nvision.cli.compare_api import add_compare_route
from nvision.cli.detection_aligned_api import add_detection_aligned_route
from nvision.cli.refine_rates_api import add_refine_rates_route
from nvision.cli.search_bounds_api import add_search_bounds_route
from nvision.gui.report import _STATIC_DIR, render_index_html
from nvision.metrics.fit_gap import FIT_GAP_METRIC_KEYS
from nvision.metrics.posterior import POSTERIOR_METRIC_KEYS
from nvision.metrics.run_axes import RUN_AXIS_KEYS
from nvision.runner.cache import _decompress_text
from nvision.sim.combinations import PLAIN_SWEEP_STRATEGIES, CombinationGrid
from nvision.sim.defaults import PARAM_ABSOLUTE_CONVERGENCE_THRESHOLDS
from nvision.sim.presets import window_grid_study_fields
from nvision.tools.artifacts import _slim_manifest_entry
from nvision.tools.json_sanitize import sanitize_non_finite

# JS/CSS assets served straight from the repo's static/ directory — no per-run
# copy needed, since these never vary by run (see task discussion: nv run used
# to copy these into every out_dir via prepare_static_ui_data; nv serve doesn't
# need that indirection at all, only the static-export path does).
_STATIC_ASSET_NAMES = (
    "app.js",
    "bootstrap.js",
    "format-utils.js",
    "plotly-utils.js",
    "run-status.js",
    "reload.js",
    "styles.css",
    "lab-view.js",
    "detection-aligned-view.js",
    "article-view.js",
    "claim-panels.js",
    "compare-view.js",
)

log = logging.getLogger("nvision.api_server")


def _graph_bytes_for_entry(entry: dict) -> bytes | None:
    """Return already-gzip-compressed JSON bytes for one graph entry, or None."""
    content_bin = entry.get("content_bin")
    if content_bin:
        return base64.b85decode(content_bin)
    if entry.get("content"):
        # Legacy zlib+base85 text format — re-gzip so Content-Encoding: gzip stays honest.
        text = _decompress_text(entry)
        return gzip.compress(text.encode("utf-8"))
    return None


# Fields present on every graph-manifest entry that are large and only needed in
# bulk by specific UI features (the per-plot metrics panel, the Highlights
# cross-repeat view) rather than by the picker/dropdown/global manifest scan.
# Dropped from the bulk /api/manifest response; served instead by
# /api/repeat-meta (single repeat) and /api/scan-fields (Highlights, scoped by
# the user's current generator/noise selection) — see nvision/cli/api_server.py
# module docstring history / task_91f913fb for why this split exists.
_BULK_STRIP_FIELDS = frozenset({"series", "true_params", "metrics"})


def _dedupe_latest_combos(combos: list[dict]) -> list[dict]:
    """Keep only the most-recently-updated generation per (generator, noise, strategy).

    A long-lived cache accumulates multiple max_steps/timeout_s generations of
    what's effectively "the same" combo from iterative tuning -- each one fully
    counted in /api/manifest's response, even though the UI only ever displays
    one at a time. Dropping superseded generations from the response (nothing is
    deleted from the cache itself) is what keeps that response from growing
    without bound as the cache accumulates history. Ties broken arbitrarily
    (equal updated_at is not expected in practice). Takes
    CacheBridge.list_combinations_with_updated_at()'s output.
    """
    latest: dict[tuple[str, str, str], dict] = {}
    for combo in combos:
        key = (combo["generator"], combo["noise"], combo["strategy"])
        current = latest.get(key)
        if current is None or combo.get("updated_at", "") >= current.get("updated_at", ""):
            latest[key] = combo
    return list(latest.values())


def _drop_unviewable_combos(combos: list[dict]) -> list[dict]:
    """Drop combos stored under a cache schema the current viewer cannot read, loudly.

    Entries older than MIN_VIEWABLE_CACHE_SCHEMA_VERSION (v8-era entries with no stored schema
    included) carry pre-rename names (``frequency``, ``err_fb_*``, ...) that the UI no longer
    understands; opening them would half-render with empty panels instead of failing. They are
    left on disk untouched -- only hidden from the viewer -- and need a full re-run, not ``nv render``.
    """
    viewable = [c for c in combos if (c.get("schema_version") or 0) >= MIN_VIEWABLE_CACHE_SCHEMA_VERSION]
    n_dropped = len(combos) - len(viewable)
    if n_dropped:
        log.warning(
            "Hiding %d cached combination(s) written under cache schema < %d (pre physical-names rename): "
            "their names are incompatible with the current UI. Re-run them (a full `nv run`, not `nv render`).",
            n_dropped,
            MIN_VIEWABLE_CACHE_SCHEMA_VERSION,
        )
    return viewable


class _NoCacheStaticFiles(StaticFiles):
    """StaticFiles that always disables caching — artifacts change on every run."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response


class _NaNSafeJSONResponse(JSONResponse):
    """Default response class for all dict/list-returning routes below.

    Unconverged fits legitimately produce math.nan/math.inf (see
    nvision/runner/metrics.py's default estimate); sanitize_non_finite keeps
    those out of the wire format (see nvision/tools/json_sanitize.py for why).
    """

    def render(self, content: Any) -> bytes:
        return super().render(sanitize_non_finite(content))


class ReloadState:
    def __init__(self) -> None:
        self.running = False
        self.last_output = ""


def _combo_key(combo: dict) -> str:
    """The cache key this combo was stored under -- not the one the *current* code
    would write it under.

    PHYSICS_CONFIG_FINGERPRINT is folded into every combination key on purpose
    (see nvision/cache/locator_keys.py), so changing a physical constant or bound
    busts the cache for *runs* and old entries are never silently reused as if
    they were drawn under the new physics. Reading is the opposite case: results
    recorded under an older physics config are still perfectly valid results, and
    the viewer has to be able to open them. Recomputing the key from the current
    fingerprint instead of reusing the stored one made every pre-change combo
    load as an empty page -- listed by /api/combos (that index comes from the
    stored configs) but with no manifest entries behind it.

    `physics_fingerprint` comes from CacheBridge.list_combinations_with_updated_at;
    `None` means a v8-era config that predates the field, whose key was hashed
    without the field entirely rather than with some default value.
    """
    ptr_config = combination_base_cache_config(
        generator=combo["generator"],
        noise=combo["noise"],
        strategy=combo["strategy"],
        seed=combo["seed"],
        max_steps=combo["max_steps"],
        timeout_s=combo["timeout_s"],
    )
    if "physics_fingerprint" in combo:
        stored_fp = combo["physics_fingerprint"]
        if stored_fp is None:
            ptr_config.pop("physics_fingerprint", None)
        else:
            ptr_config["physics_fingerprint"] = stored_fp
    if combo.get("schema_version") is not None:
        ptr_config["schema_version"] = combo["schema_version"]
    return stable_config_hash(ptr_config)


def _find_repeat(bridge: CacheBridge, combo_key: str, repeat_idx: int) -> tuple[list[dict] | None, dict] | None:
    """The (entries, main_row) for one repeat, trying every category's store --
    combo_key alone doesn't carry which category it was recorded under (cheap:
    one indexed lookup each).

    Module-level, like _load_combo, to keep build_app's mccabe complexity down;
    shared by the /api/graph and /api/repeat-meta routes, which both need this
    same category-guessing lookup.
    """
    for cat_name in ("NVCenter", "Complementary"):
        repo = bridge.get_cache_for_category(cat_name)
        found = repo._repeats.load_repeat(combo_key, repeat_idx)
        if found is not None:
            return found
    return None


# Per-run scalars behind the article views (/api/scan-fields and the claim endpoints built on it); read from the
# locator results row, falling back to the scan entry's metrics.
_COMPARE_FIELDS = (
    "final_err_primary",
    "uncert",
    "snr",
    # Dip detection, I_max and the axes (nvision/metrics/run_axes.py).
    *RUN_AXIS_KEYS,
    # Run-time posterior metrics of the primary parameter (nvision/metrics/posterior.py); per-step values are in the
    # scan entry's ``series`` (``z``, ``p``, ``g``, ``m``, ``j``, ``x``).
    *POSTERIOR_METRIC_KEYS,
    # Truth-free stuck-belief check of the final belief (nvision/metrics/fit_gap.py).
    *FIT_GAP_METRIC_KEYS,
)


def _scan_field_row(combo: dict, repeat_entries: list[dict] | None, main_row: dict) -> dict | None:
    """One repeat's Highlights-view row (generator/noise/strategy plus its scan
    entry's series/true_params), or None if this repeat has no scan entry.

    Module-level, like _load_combo, to keep build_app's mccabe complexity down.
    """
    scan_entry = (
        next((e for e in repeat_entries if e.get("type") == "scan"), None) if repeat_entries is not None else None
    )
    if scan_entry is None:
        return None
    scan_metrics = scan_entry.get("metrics") or {}
    compare = {k: main_row[k] if main_row.get(k) is not None else scan_metrics.get(k) for k in _COMPARE_FIELDS}
    return {
        "generator": combo["generator"],
        "noise": combo["noise"],
        "strategy": combo["strategy"],
        "repeat": main_row.get("attempt"),
        "compare": compare,
        "failure_reason": main_row.get("failure_reason"),
        "measurements": main_row.get("measurements"),
        "primary_converged_step": main_row.get("primary_converged_step"),
        "series": scan_entry.get("series"),
        "true_params": scan_entry.get("true_params"),
    }


def _generator_grid_info_for(bridge: CacheBridge, combo: dict) -> dict | None:
    """One generator's structural ``grid_*`` metrics from its repeat-0 scan entry --
    see ``_get_generator_grid_info``'s docstring for what these are and why repeat-0
    is enough.

    Module-level (not a build_app closure), like _load_combo: it only needs its own
    arguments, and keeping it out of build_app's body is what keeps that function's
    mccabe complexity down as more endpoints are added there.
    """
    category = CombinationGrid.generator_category(combo["generator"])
    repo = bridge.get_cache_for_category(category)
    found = repo._repeats.load_repeat(_combo_key(combo), 0)
    if found is None:
        return None
    entries, _main_row = found
    scan_entry = next((e for e in entries if e.get("type") == "scan"), None)
    metrics = (scan_entry or {}).get("metrics") or {}
    fields = {k: v for k, v in metrics.items() if k.startswith("grid_") and v is not None}
    return fields | window_grid_study_fields().get(combo["generator"], {})


# Per-repeat scalars served by /api/run-rows (the Step size view): flat result-row fields, no arrays.
_RUN_ROW_FIELDS = (
    "failure_reason",
    "stop_reason",
    "measurements",
    "primary_converged_step",
    "final_err_primary",
    "uncert",
    "primary_param",
    "detection_step",
    "noise_sigma",
)


def _run_row(combo: dict, main_row: dict) -> dict:
    """One repeat's scalar row for /api/run-rows: identity, the ``_RUN_ROW_FIELDS`` and the ``grid_*`` axes.

    ``tau`` is the absolute convergence threshold of the run's primary parameter (Hz), the stop target the
    stop rule compares the claimed uncertainty against; None when the primary has no absolute threshold.
    """
    primary = main_row.get("primary_param")
    row = {
        "generator": combo["generator"],
        "noise": combo["noise"],
        "strategy": combo["strategy"],
        "updated_at": combo.get("updated_at"),
        "repeat": main_row.get("attempt"),
        "tau": PARAM_ABSOLUTE_CONVERGENCE_THRESHOLDS.get(primary) if primary else None,
        **{k: main_row.get(k) for k in _RUN_ROW_FIELDS},
    }
    row.update({k: v for k, v in main_row.items() if k.startswith("grid_")})
    return row


def _load_combo(bridge: CacheBridge, combo: dict) -> tuple[list[dict], list[dict]]:
    """One combo's (graph manifest entries, per-repeat scalar rows) — a single cache read
    per combo feeds both the manifest and /api/run-rows.

    Module-level (not a build_app closure): it only
    needs its own arguments, and keeping it out of build_app's body is what keeps
    that function's mccabe complexity down as more endpoints are added there.
    """
    category = CombinationGrid.generator_category(str(combo["generator"]))
    repo = bridge.get_cache_for_category(category)
    combo_key = _combo_key(combo)
    achieved = int(combo.get("repeats", 0))
    if achieved <= 0:
        return [], []
    meta = repo._repeats.load_repeats_meta(combo_key, achieved)
    if meta is None:
        meta = repo._repeats.load_repeats(combo_key, achieved)
    graph_entries: list[dict] = []
    run_rows: list[dict] = []
    for repeat_idx, (repeat_entries, main_row) in enumerate(meta):
        run_rows.append(_run_row(combo, main_row))
        if repeat_entries is None:
            continue
        for entry in repeat_entries:
            gtype = entry.get("type", "unknown")
            slim = _slim_manifest_entry(entry)
            for field in _BULK_STRIP_FIELDS:
                slim.pop(field, None)
            if not entry.get("plot_skipped") and not entry.get("plots_pending"):
                # Entries whose figure was skipped by design (NVISION_PLOT_SWEEP_STRATEGIES) or is
                # still queued for a graph worker (plots_pending) keep their metadata/series but
                # have no graph to serve yet, so get no path.
                slim["path"] = f"/api/graph/{combo_key}/{repeat_idx}/{gtype}.json.gz"
            graph_entries.append(slim)
    return graph_entries, run_rows


def _load_combo_memo(memo: dict, bridge: CacheBridge, combo: dict) -> tuple[list[dict], list[dict]]:
    """``_load_combo`` memoised in *memo*, keyed on (combo_key, repeat count) so a growing
    combo is re-read; the caller clears *memo* on /api/reload."""
    key = (_combo_key(combo), int(combo.get("repeats", 0)))
    hit = memo.get(key)
    if hit is None:
        hit = memo[key] = _load_combo(bridge, combo)
    return hit


def _warm_combo_memo(memo: dict, bridge: CacheBridge, combos: list[dict]) -> None:
    """Read every combo into *memo* in the background so the first family-scoped manifest
    request after startup doesn't pay the ~90 s cold read on a large cache."""
    import concurrent.futures

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda c: _load_combo_memo(memo, bridge, c), combos))
    except Exception:
        log.exception("combo memo warm-up failed (requests will read combos on demand)")
    finally:
        bridge.close()


def _add_lab_study_route(app: FastAPI, lab_dirs: list[Path], run_dir: Path) -> None:
    """``/api/lab-studies`` (names of the labs found under ``nv serve --lab-dir``, plus
    :data:`~nvision.metrics.lab_reference.SWEEPS_LAB_NAME` once raw sweeps were processed),
    ``/api/lab-study?name=`` (one lab's :func:`nvision.metrics.lab_study.lab_study_payload`) and
    ``/api/lab-sweeps`` (:func:`nvision.metrics.lab_reference.lab_sweeps_payload` over *run_dir*'s sources)."""
    from nvision.metrics.lab_process import run_trace
    from nvision.metrics.lab_reference import SWEEPS_LAB_NAME, lab_sweeps_payload
    from nvision.metrics.lab_study import discover_labs, lab_mat_dir, lab_run_files, lab_study_payload
    from nvision.tools.lab_sources import load_sweep_records

    @app.get("/api/lab-studies")
    def lab_studies() -> list[str]:
        names = list(discover_labs(lab_dirs))
        return [SWEEPS_LAB_NAME, *names] if load_sweep_records(run_dir) else names

    @app.get("/api/lab-sweeps")
    def lab_sweeps() -> dict:
        return lab_sweeps_payload(load_sweep_records(run_dir))

    @app.get("/api/lab-study-folders")
    def lab_study_folders() -> dict[str, str]:
        """Study name -> the folder its processed statistics are read from, relative to the served directory."""
        return {
            name: (path.relative_to(run_dir) if path.is_relative_to(run_dir) else path).as_posix()
            for name, path in discover_labs(lab_dirs).items()
        }

    run_windows: dict[Path, int] = {}

    @app.get("/api/lab-run-index")
    def lab_run_index(name: str) -> list[dict]:
        """``[{"file", "window_mhz"}]`` of one lab's runs, the window being the run's recorded drive_freq scan width."""
        labs = discover_labs(lab_dirs)
        if name not in labs:
            raise HTTPException(status_code=404, detail=f"No lab named {name!r}")
        index = []
        for file in lab_run_files(labs[name]):
            path = lab_mat_dir(labs[name]) / file
            if path not in run_windows:
                try:
                    lo, hi = run_trace(path)["scan_range_mhz"]
                except (ValueError, OSError) as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                run_windows[path] = round(hi - lo)
            index.append({"file": file, "window_mhz": run_windows[path]})
        return index

    @app.get("/api/lab-runs")
    def lab_runs(name: str) -> list[str]:
        labs = discover_labs(lab_dirs)
        if name not in labs:
            raise HTTPException(status_code=404, detail=f"No lab named {name!r}")
        return lab_run_files(labs[name])

    @app.get("/api/lab-run")
    def lab_run(name: str, file: str) -> dict:
        """One run's per-step trace (``lab_process.run_trace``); *file* must be one of ``/api/lab-runs``."""
        labs = discover_labs(lab_dirs)
        if name not in labs:
            raise HTTPException(status_code=404, detail=f"No lab named {name!r}")
        if file not in lab_run_files(labs[name]):
            raise HTTPException(status_code=404, detail=f"No run {file!r} in lab {name!r}")
        try:
            return run_trace(lab_mat_dir(labs[name]) / file)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/lab-detection-aligned")
    def lab_detection_aligned(name: str) -> list[dict]:
        """Per window of one lab: runs aligned at their own detection
        (:func:`nvision.metrics.lab_detection_aligned.analyse_window`), against the lab study's reference."""
        from nvision.metrics.lab_detection_aligned import analyse_window

        labs = discover_labs(lab_dirs)
        if name not in labs:
            raise HTTPException(status_code=404, detail=f"No lab named {name!r}")
        try:
            reference = float(lab_study_payload(labs[name])["reference_mhz"])
            by_window: dict[float, list[dict]] = {}
            for file in lab_run_files(labs[name]):
                trace = run_trace(lab_mat_dir(labs[name]) / file)
                lo, hi = trace["scan_range_mhz"]
                by_window.setdefault(round(hi - lo, 6), []).append(trace)
            return [analyse_window(by_window[w], reference) for w in sorted(by_window)]
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/lab-study")
    def lab_study(name: str) -> dict:
        labs = discover_labs(lab_dirs)
        if name not in labs:
            raise HTTPException(status_code=404, detail=f"No lab named {name!r}")
        try:
            return lab_study_payload(labs[name])
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


def build_app(cache_dir: Path, run_dir: Path, lab_dirs: list[Path] | None = None) -> FastAPI:
    """Build the FastAPI app serving the repo's frontend against *cache_dir*.

    *lab_dirs*: folders searched for the lab studies the UI lists under Data: Lab.

    *run_dir* is only needed for run-specific files that genuinely vary per
    run (``locator_results.parquet``, ``run_status.json``) — index.html, JS, CSS,
    and graph-def templates are generated/served straight from the repo's
    ``static/`` directory, never copied into *run_dir*.
    """
    app = FastAPI(default_response_class=_NaNSafeJSONResponse)
    # compresslevel=1: the default (9) spends minutes compressing a family-scoped manifest
    # for a ~5% smaller body; the payload is local/LAN, so speed wins.
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=1)

    reload_state = ReloadState()
    # In-process caches, invalidated by /api/reload. Rebuilding the manifest means
    # walking every cached combination's :meta sidecars — cheap per call, but not
    # cheap enough to redo on every page load, so we cache it until told otherwise.
    cache: dict[str, Any] = {
        "manifest": None,
        "combos": None,
        "all_combos": None,
        "generator_grid_info": None,
        # (combo_key, repeats) -> _load_combo result; keyed on the repeat count so a growing
        # combo is re-read, cleared on /api/reload so edited repeats are picked up too.
        "combo_memo": {},
        # (generator, noise, repeat stamp) -> /api/refine-rates use-case summary; cleared on /api/reload.
        "refine_memo": {},
    }
    # RLock, not Lock: _get_manifest holds `lock` while calling
    # _build_manifest, which calls _get_combos -- itself a `with lock:` block.
    # A plain Lock would deadlock on that same-thread re-acquisition.
    lock = threading.RLock()

    def _bridge() -> CacheBridge:
        return CacheBridge(cache_dir)

    def _get_combos() -> list[dict]:
        """Cheap combo index (generator/noise/strategy/repeat count/updated_at) --
        no per-repeat scan. Cached alongside the manifest, but computable (and
        cached) independently of it: this is all the picker/generator-switcher UI
        needs, and all `/api/scan-fields` needs to resolve its own combo scope.
        """
        with lock:
            if cache["combos"] is None:
                bridge = _bridge()
                try:
                    everything = _dedupe_latest_combos(
                        _drop_unviewable_combos(bridge.list_combinations_with_updated_at())
                    )
                finally:
                    bridge.close()
                cache["all_combos"] = everything
                cache["combos"] = everything
            return cache["combos"]

    def _get_generator_grid_info() -> dict[str, dict]:
        """Structural swept-parameter coordinates (``grid_*`` -- variant, width,
        contrast, saturation, sigma_inhom, hyperfine, ...) per *distinct generator*,
        read straight from one representative repeat's own recorded metrics (see
        ``nvision/runner/metrics.py``'s grid_* extraction loop) rather than parsed
        back out of the generator name string. The UI's Study/facet pickers use
        this as their single source of truth for how to group and split generators
        into axes -- see nvision-ui's app.js, which used to duplicate this as a
        name-regex parser (and bootstrap.js duplicated a second, independent copy
        of that regex just to decide what to fetch) that could silently drift out
        of sync with whatever grid shape presets.py actually produces.

        One cheap repeat-0 read per distinct generator (bounded by the size of the
        parameter grid -- tens to low hundreds of generators -- not by repeat count
        or combo count), so this stays cheap even though /api/manifest itself is
        not. Cached alongside combos/manifest; invalidated by /api/reload.
        """
        with lock:
            if cache["generator_grid_info"] is None:
                bridge = _bridge()
                try:
                    info: dict[str, dict] = {}
                    seen: set[str] = set()
                    for combo in _get_combos():
                        gen = combo["generator"]
                        if gen in seen:
                            continue
                        seen.add(gen)
                        grid_fields = _generator_grid_info_for(bridge, combo)
                        if grid_fields:
                            info[gen] = grid_fields
                    cache["generator_grid_info"] = info
                finally:
                    bridge.close()
            return cache["generator_grid_info"]

    def _build_manifest(
        generators: frozenset[str] | None = None, full_generators: frozenset[str] | None = None
    ) -> list[dict]:
        """Build graph-manifest entries for the given *generators*, or every combo
        in the cache when *generators* is None.

        When *full_generators* is given, only those generators keep their non-scan entries
        (bayesian_* plots etc.); every other generator contributes just its ``scan`` entries,
        which is all the family-wide views (Stages, Accuracy, Step size) read.
        Non-scan entries are ~85% of a study family's manifest.

        Scoping to a subset of generators is what keeps a page load on a large
        shared cache from having to scan every repeat of every combo up front
        (see nvision-ui's generator picker, which only loads the currently
        selected generator's data this way).
        """
        import concurrent.futures
        import os

        bridge = _bridge()
        try:
            combos = _get_combos()
            if generators is not None:
                combos = [c for c in combos if c["generator"] in generators]
            entries: list[dict] = []
            n_workers = min(os.cpu_count() or 4, max(len(combos), 1), 12)
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                for combo, (combo_entries, _run_rows) in zip(
                    combos, pool.map(lambda c: _load_combo_memo(cache["combo_memo"], bridge, c), combos), strict=True
                ):
                    if full_generators is not None and combo["generator"] not in full_generators:
                        combo_entries = [e for e in combo_entries if e.get("type") == "scan"]
                    entries.extend(combo_entries)
            return entries
        finally:
            bridge.close()

    def _get_manifest() -> list[dict]:
        with lock:
            if cache["manifest"] is None:
                cache["manifest"] = _build_manifest()
            return cache["manifest"]

    threading.Thread(
        target=lambda: _warm_combo_memo(cache["combo_memo"], _bridge(), list(_get_combos())),
        daemon=True,
        name="combo-memo-warmup",
    ).start()

    @app.get("/api/status")
    def status() -> dict:
        return {"reload_running": reload_state.running, "last_output": reload_state.last_output}

    @app.get("/api/combos")
    def combos() -> list[dict]:
        """Cheap picker/generator-switcher data: one row per (generator, noise,
        strategy) combo with its repeat count -- no per-repeat scan. See
        nvision-ui's generator picker, which fetches this before ever asking
        for a scoped /api/manifest.
        """
        return _get_combos()

    @app.get("/api/generator-grid-info")
    def generator_grid_info() -> dict[str, dict]:
        """One cheap repeat-0 read's worth of ``grid_*`` metrics per distinct
        generator -- see ``_get_generator_grid_info``'s docstring. Fetched by
        bootstrap.js alongside /api/combos and used by both it and app.js as the
        structural source for family/facet grouping, instead of each parsing the
        generator name with its own regex."""
        return _get_generator_grid_info()

    @app.get("/api/manifest")
    def manifest(generators: str | None = None, full: str | None = None) -> list[dict]:
        """Full manifest by default; pass ``?generators=a,b`` to scope the build
        to only those generators (see _build_manifest).
        Scoped requests aren't cached: each one only touches a handful of combos,
        so recomputing per request is cheap and avoids per-scope cache invalidation.
        """
        if generators is None:
            return _get_manifest()
        wanted = frozenset(g for g in generators.split(",") if g)
        full_wanted = frozenset(g for g in full.split(",") if g) if full is not None else None
        return _build_manifest(wanted, full_wanted)

    @app.get("/api/graph/{combo_key}/{repeat_idx}/{gtype_with_ext}")
    def graph(combo_key: str, repeat_idx: int, gtype_with_ext: str) -> Response:
        gtype = gtype_with_ext.removesuffix(".json.gz")
        bridge = _bridge()
        try:
            found = _find_repeat(bridge, combo_key, repeat_idx)
            if found is None:
                raise HTTPException(status_code=404, detail="No such repeat")
            entries, _main_row = found
            entry = next((e for e in entries if e.get("type") == gtype), None)
            if entry is None:
                raise HTTPException(status_code=404, detail="No such graph type for this repeat")
            payload = _graph_bytes_for_entry(entry)
            if payload is None:
                raise HTTPException(status_code=404, detail="Graph entry has no content")
            return Response(
                content=payload,
                media_type="application/json",
                # "identity", not "gzip": the payload is already-gzipped bytes that
                # static/plotly-utils.js's _fetchJson decompresses itself via
                # DecompressionStream (URLs ending in .json.gz always did, back when
                # they were static files with no Content-Encoding at all). Labeling
                # this "gzip" made the browser transparently decompress it first,
                # so the client's own decompress then failed on already-plain JSON
                # (net::ERR_ABORTED). "identity" also stops GZipMiddleware from
                # compressing it a second time — it only checks that some
                # Content-Encoding header is present, not which one.
                headers={"Content-Encoding": "identity", "Cache-Control": "no-store"},
            )
        finally:
            bridge.close()

    @app.get("/api/repeat-meta/{combo_key}/{repeat_idx}")
    def repeat_meta(combo_key: str, repeat_idx: int) -> dict:
        """The bulk-stripped fields (metrics/true_params/series) for one repeat's
        scan entry — fetched on demand by the per-plot metrics panel, which only
        ever needs this for the single currently-selected repeat."""
        bridge = _bridge()
        try:
            found = _find_repeat(bridge, combo_key, repeat_idx)
            if found is None:
                raise HTTPException(status_code=404, detail="No such repeat")
            entries, _main_row = found
            scan_entry = next((e for e in entries if e.get("type") == "scan"), None) if entries is not None else None
            if scan_entry is None:
                raise HTTPException(status_code=404, detail="No scan entry for this repeat")
            return {field: scan_entry.get(field) for field in _BULK_STRIP_FIELDS}
        finally:
            bridge.close()

    @app.get("/api/sweep-spacings")
    def sweep_spacings() -> list[str]:
        """Strategy names of the plain sweeps the current code studies (``PLAIN_SWEEP_STRATEGIES``: the reference
        sweep and the optimal-step sweep). The Step size view shows only these: older spacings left in the cache come
        from older code."""
        return list(PLAIN_SWEEP_STRATEGIES)

    _add_lab_study_route(app, lab_dirs or [], run_dir)
    add_refine_rates_route(app, get_combos=_get_combos, cache=cache, make_bridge=_bridge, combo_key=_combo_key)

    @app.get("/api/run-rows")
    def run_rows(strategies: str) -> list[dict]:
        """Per-repeat scalar rows (see ``_run_row``) for every cached combo of the given
        strategies (comma-separated exact names), across all generators and noise levels.
        Powers the Step size view; read from the combo memo the manifest shares."""
        import concurrent.futures
        import os

        wanted = set(strategies.split(","))
        combos = [c for c in _get_combos() if c["strategy"] in wanted]
        bridge = _bridge()
        try:
            n_workers = min(os.cpu_count() or 4, max(len(combos), 1), 12)
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                loaded = pool.map(lambda c: _load_combo_memo(cache["combo_memo"], bridge, c), combos)
                return [row for _entries, rows in loaded for row in rows]
        finally:
            bridge.close()

    add_search_bounds_route(app, _get_combos, _bridge, _combo_key)

    @app.get("/api/scan-fields")
    def scan_fields(generator: str, noise: str) -> list[dict]:
        """Bulk series/true_params for every scan repeat matching the given
        generator(s)/noise(s) — comma-separated. Powers the Highlights view's
        cross-repeat aggregation, scoped to the user's current selection instead
        of shipping these fields for the entire cache in /api/manifest."""
        wanted_generators = set(generator.split(","))
        wanted_noises = set(noise.split(","))

        combos = _get_combos()
        bridge = _bridge()
        try:
            matching = [c for c in combos if c["generator"] in wanted_generators and c["noise"] in wanted_noises]
            out: list[dict] = []
            for combo in matching:
                category = CombinationGrid.generator_category(str(combo["generator"]))
                repo = bridge.get_cache_for_category(category)
                combo_key = _combo_key(combo)
                achieved = int(combo.get("repeats", 0))
                if achieved <= 0:
                    continue
                meta = repo._repeats.load_repeats_meta(combo_key, achieved)
                if meta is None:
                    meta = repo._repeats.load_repeats(combo_key, achieved)
                for repeat_entries, main_row in meta:
                    row = _scan_field_row(combo, repeat_entries, main_row)
                    if row is not None:
                        out.append(row)
            return out
        finally:
            bridge.close()

    add_claims_route(app, scan_fields)
    add_detection_aligned_route(app, scan_fields)
    add_compare_route(app, lab_dirs or [], scan_fields)

    def _clear_caches() -> None:
        with lock:
            cache["manifest"] = None
            cache["combos"] = None
            cache["generator_grid_info"] = None
            cache["combo_memo"] = {}
            cache["refine_memo"].clear()

    # The lab data sync (`nv matlab`, no source) runs as a subprocess; when it exits, new MATLAB runs are in the cache.
    from nvision.tools.lab_sources import BackgroundSync

    lab_sync = BackgroundSync(run_dir, on_done=_clear_caches)
    app.state.lab_sync = lab_sync

    @app.get("/api/lab-sync")
    def lab_sync_state() -> dict:
        return lab_sync.state()

    @app.post("/api/lab-sync")
    def lab_sync_start() -> dict:
        return {"started": lab_sync.start(), **lab_sync.state()}

    @app.post("/api/reload")
    def reload_endpoint() -> dict:
        if reload_state.running:
            return {"status": "already_running", "message": "Reload already in progress"}
        reload_state.running = True
        reload_state.last_output = ""

        def _run():
            try:
                _clear_caches()
                # Force a rebuild now so the next /api/manifest hit is warm, and to
                # surface any errors in last_output immediately rather than lazily.
                _get_manifest()
                reload_state.last_output = "Reloaded from cache."
            except Exception as exc:
                reload_state.last_output = f"Error: {exc}"
            finally:
                reload_state.running = False

        threading.Thread(target=_run, daemon=True).start()
        return {"status": "started", "message": "Reload started"}

    @app.post("/api/stop")
    def stop() -> dict:
        server = getattr(app.state, "uvicorn_server", None)
        if server is not None:
            threading.Thread(target=lambda: setattr(server, "should_exit", True), daemon=True).start()
        return {"status": "stopping", "message": "Server shutting down"}

    @app.get("/")
    def index() -> HTMLResponse:
        return HTMLResponse(render_index_html(run_dir, live=True), headers={"Cache-Control": "no-store"})

    @app.get("/{asset_name}")
    def static_asset(asset_name: str) -> FileResponse:
        if asset_name in _STATIC_ASSET_NAMES:
            return FileResponse(_STATIC_DIR / asset_name, headers={"Cache-Control": "no-store"})
        # Not one of the repo-wide JS/CSS assets — fall through to run-specific files
        # (locator_results.parquet, run_status.json, a stale plots_manifest.json.gz from an
        # older static export, ...). This route is registered before app.mount("/", ...)
        # below, so without this fallback it shadows the mount for every single-segment
        # path and any such file 404s even though it's sitting right there in run_dir.
        run_path = (run_dir / asset_name).resolve()
        if run_path.is_file() and run_path.is_relative_to(run_dir.resolve()):
            return FileResponse(run_path, headers={"Cache-Control": "no-store"})
        raise HTTPException(status_code=404, detail="No such asset")

    @app.get("/graphs/{def_name}")
    def graph_def(def_name: str) -> FileResponse:
        path = _STATIC_DIR / "graphs" / def_name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="No such graph definition")
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    # Run-specific files (locator_results.parquet, ...) last — anything not matched
    # by a route above falls through to whatever's physically in run_dir.
    app.mount("/", _NoCacheStaticFiles(directory=str(run_dir)), name="run_dir")

    return app
