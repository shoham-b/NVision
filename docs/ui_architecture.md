# UI Architecture — `static/`

The UI is a single-page application with no build step. All files are served directly from `static/` (dev server) or `artifacts/` (static export). Both directories are kept in sync.

Its colours, type, spacing and component markup are documented as a design system in [design_system/README.md](design_system/README.md). Read it before adding or restyling UI.

## Vocabulary in the UI (article terms)

The UI shows the article's quantities under shorter labels; the full table is in the [glossary](glossary.md).

* **σ in plots and tables** is the **claimed uncertainty** $\hat\sigma_N$ (weighted particle standard deviation), not a 68 % interval before the posterior is Gaussian. The Simulation page's calibration panels test whether it is honest (coverage); end-of-run accuracy is deliberately not a quality metric.
* **SNR** on every axis and button is the article's $C/\sigma$, with $C$ = `contrast_total` / 2 the per-line contrast: a run named `SNR(x)` has σ = C/x (`sim.presets.sigma_for_contrast_snr`, since 2026-11-08). The SNR picker and the Across cases legend read "SNR = C/σ".
* **Regimes** are search + localize, converge and refine, as in the article. **Detection** (`detection_step`, the dip test at `NVISION_DIP_P_FA`) ends search + localize; the Run view's timeline marks it.
* **I_max** is the stored `i_max`. Van Trees is drawn only from each run's own detection, with J_τ (`docs/evaluation_metrics.md`).

## Known deviations (UI vs. article)

* Chart labels say "σ" and "CRLB"/"Fisher" where the article says $\hat\sigma_N$ and van Trees bound; the labels were not renamed.
* The simulated line moves during each run (see `evaluation_metrics.md`, *Moving line*); the article's theory assumes
  it is still while being measured.

## File map

| File | Lines | Responsibility |
|---|---|---|
| `index.html` | — | HTML shell and `<script>` load order |
| `styles.css` | — | All CSS |
| `bootstrap.js` | ~100 | Loads `manifest.js` / `settings.js` from disk; populates `window.MANIFEST`, `window.SETTINGS`, `window.NVISION_ASSET_PREFIX` |
| `format-utils.js` | ~70 | Pure formatting helpers (`formatHz`, `escapeHtml`, `formatMetricValue`, etc.) — no DOM or Plotly deps |
| `plotly-utils.js` | ~80 | Plotly CDN loading, JSON/gz fetch, array decode (`_fetchJson`, `_decodePlotlyFigure`, `resolveAssetPath`, etc.) |
| `run-status.js` | ~115 | Run status banner polling + help-toggle accordion buttons |
| `app.js` | ~7400 | `main()` — scan/Bayesian Run view, controls, view switching |
| `article-view.js` | ~650 | Simulation page: one panel per article claim (`window.NVArticleView.render`) |
| `claim-panels.js` | ~130 | Panels shared by the Simulation and Lab pages (`window.NVClaimPanels`), fed by a per-source adapter |
| `detection-aligned-view.js` | ~140 | Plots of runs aligned at their own detection (ρ, negentropy, lab rates), used by both pages |
| `lab-view.js` | ~600 | Lab data (`window.NVLab`): study and run pickers; the lab's own runs (claims, run replay) and the recordings table |
| `compare-view.js` | ~230 | Compare (`window.NVCompare`): the case list and the overlaid claimed-uncertainty chart |
| `reload.js` | ~95 | Recalculate button, `r` keyboard shortcut, `init()` entry point that awaits bootstrap then calls `main()` |

## Script load order

```html
<!-- In <head> — run before body renders -->
<script src="bootstrap.js"></script>   <!-- sets window.NVISION_BOOTSTRAP (a Promise) -->
<script src="format-utils.js"></script>
<script src="plotly-utils.js"></script>
<script src="run-status.js"></script>

<!-- At end of <body> — DOM is ready -->
<script src="app.js"></script>         <!-- defines main() -->
<script src="reload.js"></script>      <!-- awaits NVISION_BOOTSTRAP, then calls main() -->
```

`bootstrap.js` must be first because it sets `window.NVISION_BOOTSTRAP`.  
`app.js` must precede `reload.js` because `reload.js` calls `main()`.  
`format-utils.js` and `plotly-utils.js` must precede `app.js` because `main()` calls their globals.

## Global namespace

All files write to `window` globals (no modules, no bundler).

| Global | Set by | Used by |
|---|---|---|
| `window.NVISION_BOOTSTRAP` | `bootstrap.js` | `reload.js` |
| `window.NVISION_ASSET_PREFIX` | `bootstrap.js` | `plotly-utils.js` (`resolveAssetPath`) |
| `window.MANIFEST` | `bootstrap.js` | `app.js` (`main()`) |
| `window.SETTINGS` | `bootstrap.js` | `app.js` (`main()`) |
| `window.RUN_STATUS` | inlined by server | `run-status.js` |
| `resolveAssetPath` | `plotly-utils.js` | `app.js` |
| `ensurePlotly` | `plotly-utils.js` | `app.js` |
| `_fetchJson` | `plotly-utils.js` | `app.js` |
| `_decodePlotlyFigure` | `plotly-utils.js` | `app.js` |
| `formatHz` etc. | `format-utils.js` | `app.js` |
| `renderRunStatusBanner` etc. | `run-status.js` | `app.js` (`initRunStatusBanner`) |
| `main` | `app.js` | `reload.js` |
| `window.NVISION_ALL_GENERATORS` | `bootstrap.js` (live mode only) | `app.js` (generator/study picker) |
| `window.NVISION_LOADED_GENERATORS` | `bootstrap.js` (live mode only) | `app.js` (`nvisionNeedsWiderLoad`) |
| `window.NVISION_GENERATOR_GRID_INFO` | `bootstrap.js` (`/api/generator-grid-info`) | `app.js` (`parseGeneratorFacets`) |
| `window.nvisionGeneratorAxes`, `NVISION_GRID_AXIS_ORDER`/`_INFO` | `bootstrap.js` | `bootstrap.js` and `app.js` (facet/family grouping) |
| `nvisionNeedsWiderLoad`, `nvisionNavigateToGenerator` | `bootstrap.js` | `app.js` (`updateScanSignalControls`) |

## Live manifest fetch is scoped to one generator family

In live mode (`nv serve`), `bootstrap.js` does NOT fetch the whole cache's `/api/manifest` up
front — on a large shared cache (many unrelated generators/noises/strategies/repeats) that full
scan is what made every page load slow, even though any one view only ever looks at one
parameter-study "family" at a time (a family being either a single ungrouped generator, every
generator sharing the same swept-parameter grid coordinates, or — for `nv matlab` real-data
generators — the flat "MATLAB (real data)" study bucket). Instead:

1. `bootstrap.js` fetches two cheap indexes in parallel: `/api/combos` (generator/noise/strategy/
   repeat count, no per-repeat scan) to learn every generator name in the cache, and
   `/api/generator-grid-info` (one repeat-0 read per *distinct generator*, not per repeat/combo —
   still cheap even on a huge cache) for each generator's recorded `grid_*` swept-parameter
   coordinates (`nvision/runner/metrics.py`; see `api_server.py`'s `_get_generator_grid_info`).
2. Both `bootstrap.js` (to decide what to fetch) and `app.js` (to build the Study/facet pickers)
   group generators into families via the single shared `window.nvisionGeneratorAxes` function
   (defined in `bootstrap.js`, called by both), which reads a generator's `grid_*` coordinates —
   never the generator *name* string. There used to be two independent name-regex parsers here
   (one per file, required to be kept in sync by hand) before this was fixed to read the actual
   recorded data instead.
3. It picks the initial family to load — the URL hash's `generator` if present and known,
   otherwise the first generator alphabetically — via `_nvisionFamilyScope`, then fetches only
   `/api/manifest?generators=<family members>`, sets `window.MANIFEST` to that, and records the
   loaded scope on `window.NVISION_LOADED_GENERATORS`.

Families are physics-level, not generator-class-level (`window.nvisionGeneratorAxes`): a Lorentzian
width × contrast grid generator joins the Voigt family as its σ_inhom = 0 slice, and `cw_drive` /
`pulsed_drive` generators form one "drive" family with a CW/pulsed axis (`drive_mode`, derived from
`grid_variant`). Because of the merge, the facet selection σ_inhom = 0 + isotope `unresolved` matches both
the `voigt-grid` generator and the `lorentzian-drift` generator, so their repeats are pooled when both exist.

The pickers follow the SNR x window study: the window axis (`window`, `grid_window_fwhm`, in FWHM) sits first, an
axis with a single value in the family (the study's fixed HWHM and contrast) is listed as "fixed: ..." instead of
getting a one-button picker. A run of the SNR studies is picked by SNR alone: the noise buttons are its `SNR(x)`
names (`SNR x`, ascending), and the study's fixed linewidth and contrast are not axes at all
(`nvisionGeneratorAxes` drops them for a generator with a `grid_window_fwhm`, which varies by window and
`grid_gaussian_share` only; `sigma_inhom` just restates the share). An older `Gauss(sigma)` run of a fixed
contrast is labelled by its SNR as well (`nvisionNoiseSnrLabel`).

`app.js`'s generator/study picker (`updateScanSignalControls`) still builds its options from
*every* generator in the cache (`window.NVISION_ALL_GENERATORS`), not just the loaded ones, so
every generator remains selectable. Picking one outside the loaded scope calls
`window.nvisionNavigateToGenerator(name)`, which updates the URL hash and does a full
`location.reload()` — not an in-place re-fetch — because `main()` owns `plots`/`scanPlots`/etc.
as plain `const`s computed once at call time and is only ever invoked once per page load (the
existing recalculate/`r` flow already reloads the whole page for the same reason). A
`sessionStorage`-backed safety valve in `nvisionNavigateToGenerator` still guards against a reload
loop (defense-in-depth against something like a stale `/api/generator-grid-info` cache mid-reload)
even though the single shared grouping function means the two call sites can no longer disagree
the way two independent parsers previously could.

The static-export path (`nv render`, `nv matlab`) is unaffected: `window.MANIFEST` is inlined (or
fetched from `plots_manifest.json.gz`) as a single already-complete array, so `NVISION_ALL_
GENERATORS`/`NVISION_LOADED_GENERATORS` are never set and the picker falls back to deriving its
generator list from `scanPlots` the way it always did.

## `app.js` internal structure

`main()` is a large closure that owns all shared UI state (`currentPlot`, `plots`, `scanIframe`, etc.). Internal functions that depend on this shared state are intentionally kept inside `main()` rather than extracted — they are hoisted function declarations visible throughout the closure.

Key sections inside `main()` (in order of appearance):

1. **Manifest filtering** — splits `plots` array by `type` into typed arrays (`scanPlots`, `bayesPosteriorDataPlots`, etc.)
2. **Global timeline controls** — Bayesian animation sync (play/pause/step slider)
3. **Bayesian tab system** — tab bar build and section switching
4. **Scan controls** — generator, noise, strategy, repeat pickers; Gauss std slider
5. **Scan plot rendering** — `renderPlotFromJson` (calls `ensurePlotly` + `_fetchJson`); measurement distribution legend sync
6. **Comparison cards** — head-to-head scan comparison; trace building for sampled-measurement plot
7. **Bayesian rendering** — posterior heatmap, convergence, metrics, Fisher, covariance ellipses, jitter
8. **Views** — the `#scan-view-mode` control ("Show:") has three tabs, switched by `showScanViewPanels`. They share
   one set of signal pickers (Study, parameters, SNR), so a selection is made once. A *case* is one set of signal
   settings across its repeated runs.
   * **Single run** (`single`) — one repeat: the scan plot, the Bayesian tabs and, at the bottom, **Failed runs**
     (`renderFailedRunsTab`, `#failed-runs-section`) for the selected study and noise. Every picker is single-select.
   * **This case** (`case`) and **Across cases** (`across`) — `#article-view`, drawn by `static/article-view.js`
     (`NVArticleView.render(root, [generator, noise], scope)`) with the claim panels grouped by regime. This case holds
     the panels of the picked use case. Across cases holds those over every window (or tracking prior) and SNR of the
     picked study, with its other parameters (such as Linewidth) fixed to the picked ones, and rings the picked use
     case. Across cases opens with a data line (use cases, runs per locator, physics fingerprint, dates, and which use
     cases are stale or partial, once for the page instead of on every card) and a **summary**: one small chart per
     claim (search, converge, SBED's q, the sweep's q, speedup, calibration), all against W/Γ on a log axis, with
     y = measured ÷ the article's prediction, so agreement is the dashed line; for a bound the red region is
     forbidden. Points are coloured by SNR and open where the number is not final (late window not linear, a q
     without the linearity gate, or SBED with fewer runs than the sweep); open points stay out of the medians. Each
     chart's footer says how many use cases it uses and why the others are missing, and a click scrolls to its full
     figure. The full figures follow, each with its caption sentence under the chart. A signal outside the three
     claim studies shows a notice. Only the shown tab fetches: `/api/claims`,
     `/api/search-bounds`, `/api/detection-aligned` and `/api/refine-rates`, through one queue, kept for the session.
     What each panel tests is in `docs/evaluation_metrics.md`. Old URL hashes (`view=article`, `stages`, `scaling`,
     `sanity`, `locators`, `accuracy`, `failed-runs`) open Across cases, and so does a Simulated page whose address
     names no view: it is the landing view. A `data=` in the address wins over the Data choice remembered from the
     last visit, also when only the hash changes.
   * **Simulated / Lab / Compare** (`#scan-data-mode`, above "Show:") picks the page; the three tabs work on Simulated
     and Lab. **Compare** overlays up to five cases added with **Add to compare** (on Single run and This case: a
     simulated signal with one locator, or a window of the lab's own runs; raw recordings cannot be added yet). Its one
     chart is the claimed uncertainty over the run, computed for every source by `/api/compare/claimed-sigma`
     (`nvision/metrics/compare_curves.py`): median and quartiles over runs, up to where the case's first run ends. A
     lab study that saved no per-run histories is listed with that reason and not drawn. The list is kept in
     `localStorage` (`nvisionCompare`) and in the address (`cases=`). A new script must also be listed in
     `_STATIC_ASSET_NAMES` (`api_server.py`), or `nv serve` does not send it.
     Everything above describes Simulated. With Lab, `window.NVLab` (`static/lab-view.js`) draws `#lab-controls`
     (Study and the run pickers; what the data is, what the view shows and the source folder open from its "?") and the
     sync line `#lab-sync` beside the switches; the section heading and the Repeat and sweep-comparison rows are
     hidden so the chart is on the first screen. The selection is remembered apart from the simulated one. Two kinds
     of study:
     * **Lab's own Bayesian runs** (`/api/lab-studies`), a case being a drive_freq window: Single run = Window and Run
       (`/api/lab-run-index`), the run replay and the run's claimed σ; This case = that window's claimed σ curves and
       table rows (`renderLabCase`); Across cases = every window, the picked one ringed (`renderLabAcross`).
     * **Recordings through SBED** (one study per folder of `MATLAB:<source>/<folder>/<file>` generators), a case
       being a file: Single run = File and All / Even sweeps, drawn by the simulated Single run panels (shown also when
       the run did not converge, with the reason); This case = the file's claimed σ over the run (`renderLabFileSigma`);
       Across cases = z per file and the folder's held-out comparison table, the picked file marked
       (`renderLabSweeps`).

     The URL hash carries `data=sim`, `data=lab` or `data=compare`, and `lab=<study key>`. `bootstrap.js` picks the data before
     fetching the manifest: the address (`data=`, else a `generator=`), else the last press of the Data switch
     (`localStorage` `nvisionDataMode`), else Lab when there is lab data. On Lab it fetches no manifest, except the
     entries of a recording's generator named in the address. With no lab data, Lab says how to add or sync it.

   The studies **Search grid**, **Lab mirror (simulated)** and **Tracking** record the same `grid_*` metrics;
   `/api/generator-grid-info` adds `grid_study` and the last two studies' own axes
   (`window_grid_study_fields` in `nvision/sim/presets.py`).

9. **Narrowed bounds panel** — reads `layout.meta.narrowed_param_bounds` from the scan figure
10. **Tabs setup** — top-level tab bar (just "Scan measurements")
11. **Event listeners** — wires all control-change and click events

## Data formats

### `plots_manifest.json`

Array of plot-entry objects. Each entry has at minimum:

```json
{ "type": "scan", "generator": "NVCenter-lorentzian", "noise": "Gauss(0.0067)",
  "strategy": "Bayesian-SMC", "repeat": 0, "path": "artifacts/scan_...json.gz" }
```

Plot files are `.json.gz` (gzip-compressed JSON). Numeric arrays are encoded as `{"__f32__": "<base64>"}` (our custom format) or `{"bdata": "<base64>", "dtype": "float64"}` (Plotly Python 5.x).

Both formats are decoded by `_decodePlotlyFigure` in `plotly-utils.js`.

### Bayesian data files

| `type` | Schema key | Content |
|---|---|---|
| `bayesian_posterior_data` | `posterior_v1` | Per-step 2-D posterior heatmap arrays |
| `bayesian_parameter_convergence_data` | `param_convergence_v1` | Per-step parameter uncertainty time-series |
| `bayesian_convergence_metrics_data` | `convergence_metrics_v1` | Convergence streak, patience, per-parameter status |
| `bayesian_fisher_data` | `fisher_v1` | CRLB bounds and uncertainty comparison |
| `bayesian_covariance_ellipses_data` | `covariance_ellipses_v1` | 2-D ellipse parameters per step |

## Artifacts sync

After every change to `static/`, mirror to `artifacts/`:

```powershell
@("bootstrap.js","run-status.js","lab-view.js","claim-panels.js","detection-aligned-view.js","article-view.js","compare-view.js","format-utils.js","plotly-utils.js","app.js","reload.js","index.html","styles.css") |
    ForEach-Object { Copy-Item "static\$_" "artifacts\$_" -Force }
```
