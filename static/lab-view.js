// Lab data (Data: Lab, app.js): two kinds of study, in the views Single run, This case and Across cases.
// The lab's own MATLAB BayesianESR runs (/api/lab-studies), a case being one drive_freq window: Single run replays one
// run; This case is that window's claimed σ curves and table rows; Across cases draws search cost, information after
// detection and calibration over the windows, the picked one ringed (/api/lab-study, /api/lab-detection-aligned).
// Raw recordings run through SBED (`MATLAB:` generators), a case being one file: Single run is app.js's own view of that
// generator; This case is the file's claimed σ over the run and Across cases the held-out comparison over the files
// (/api/lab-sweeps). window.NVLab at the end holds the pickers. Needs ensurePlotly from plotly-utils.js.
// Names of the labs the server found (empty when none was synced and `nv serve` has no --lab-dir).
window.NVISION_LABS = [];
window.labsReady = fetch(`${window.NVISION_ASSET_PREFIX || ''}api/lab-studies`, { cache: 'no-store' })
    .then((r) => (r.ok ? r.json() : []))
    .then((names) => { window.NVISION_LABS = names; })
    .catch(() => {});

// The study name the server lists once raw sweeps were processed (nvision.metrics.lab_reference.SWEEPS_LAB_NAME).
const LAB_SWEEPS_NAME = 'raw sweeps (SBED)';
const labApi = (path) => `${window.NVISION_ASSET_PREFIX || ''}api/${path}`;

// Sync bar shown on every lab page: the sources added with `nv matlab`, the last background sync
// (`nv serve` starts one on launch), its failures, and a "Sync now" button.
async function renderLabSync(bar) {
    let state;
    try {
        const resp = await fetch(labApi('lab-sync'), { cache: 'no-store' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        state = await resp.json();
    } catch (err) {
        bar.innerHTML = '';
        return;
    }
    if (!state.sources.length) {
        bar.innerHTML = '<p style="margin:0; color:#475569; font-size:0.85em;">No lab source added yet: run <code>nv matlab &lt;Drive folder link&gt;</code> to add and sync it; run <code>nv matlab</code> again for later changes.</p>';
        return;
    }
    const st = state.status;
    const when = (iso) => (iso ? new Date(iso).toLocaleString() : '–');
    let line;
    if (state.running) {
        line = '<b>Syncing…</b> new and changed files are being processed.';
    } else if (!st) {
        line = 'Not synced yet.';
    } else {
        const failed = st.sources.flatMap((s) => [...(s.error ? [`${s.label}: ${s.error}`] : []), ...s.failures.map((f) => `${s.label}/${f}`)]);
        const outcome = st.state === 'done' ? 'all files processed'
            : st.state === 'interrupted' ? '<span style="color:#b91c1c;">interrupted before it finished (press Sync now)</span>'
            : `<span style="color:#b91c1c;">${failed.length} problem(s)</span>`;
        line = `Last sync ${when(st.finished || st.started)} · ${outcome}`;
        if (failed.length) line += `<ul style="margin:0.3em 0 0; color:#b91c1c;">${failed.map((f) => `<li style="font-family:ui-monospace,monospace;">${f}</li>`).join('')}</ul>`;
    }
    bar.innerHTML = `
        <div style="display:flex; flex-wrap:wrap; gap:0.6em; align-items:baseline; color:#475569; font-size:0.85em;">
            <span title="Sources: ${state.sources.join(', ')}">${line}</span>
            <button class="link-button" id="lab-sync-now" ${state.running ? 'disabled' : ''}>Sync now</button>
            <span id="lab-sync-done"></span>
        </div>`;
    bar.querySelector('#lab-sync-now').onclick = async () => {
        await fetch(labApi('lab-sync'), { method: 'POST' });
        renderLabSync(bar);
    };
    if (state.running) {
        bar.dataset.wasRunning = '1';
        setTimeout(() => renderLabSync(bar), 3000);
    } else if (bar.dataset.wasRunning) {
        // The sync just finished: the generator lists and studies were read at page load.
        bar.querySelector('#lab-sync-done').innerHTML = 'Sync finished. <button class="link-button" onclick="location.reload()">Reload page</button> to see new runs.';
    }
}


// A design-system colour token, read from styles.css (:root), for Plotly traces.
const labToken = (name) => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();

function labCard(title, help, claim, id, height = 400) {
    return `<div class="chart-card">
        <h3>${title} <span tabindex="0" class="help-icon-visible" title="${help.replace(/"/g, '&quot;')}">?</span></h3>
        <p class="chart-claim">${claim}</p>
        <div id="${id}" style="height:${height}px; width:100%;"></div>
    </div>`;
}

// Lab adapter for the shared claim panels (static/claim-panels.js): one point per drive_freq window, in units of the
// window's own line (W / Γ with Γ the FWHM the runs' model assumes). Claimed quantities only (LAB_REFERENCE).
// The lab runs are the lab's own MATLAB BayesianESR, not NVision's SBED: say so on every lab trace.
const LAB_SERIES = { name: 'Lab MATLAB BayesianESR', symbol: 'circle' };
const labWOverGamma = (w) => w.window_mhz / w.model_fwhm_mhz;
function labSearchPoints(wins, picked) {
    return wins.filter((w) => w.detection_step_median != null).map((w) => ({
        selected: w.window_mhz === picked,
        x: labWOverGamma(w), median: w.detection_step_median, q25: w.detection_step_q25, q75: w.detection_step_q75,
        snr: w.snr, label: `W = ${w.window_mhz} MHz, detected ${w.n_detected}/${w.n_runs}`,
    }));
}
function labRatePoints(wins, picked) {
    return wins.map((w) => ({
        selected: w.window_mhz === picked,
        x: labWOverGamma(w),
        claimedRate: w.claimed_rate ? w.claimed_rate.claimed_rate ?? null : null,
        placement: w.placement ? w.placement.placement_efficiency_median ?? null : null,
        label: `W = ${w.window_mhz} MHz`,
    }));
}
function labCalibrationPoints(windows, picked) {
    return windows.map((r) => ({
        selected: r.window_mhz === picked,
        claimed: r.claimed_sigma_mhz, spread: r.across_run_std_mhz,
        label: `W = ${r.window_mhz} MHz, ${r.n_converged}/${r.n_runs} converged, within 1σ ${r.within_1sigma?.toFixed(2)}`,
    }));
}

const labMedian = (xs) => {
    const v = xs.filter((x) => x != null && Number.isFinite(x)).sort((a, b) => a - b);
    if (!v.length) return null;
    const m = Math.floor(v.length / 2);
    return v.length % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
};

// One lab study's statistics, fetched once per page load.
const labStudyCache = new Map();
function labStudyData(name) {
    if (!labStudyCache.has(name)) {
        const p = fetch(labApi(`lab-study?name=${encodeURIComponent(name)}`), { cache: 'no-store' }).then(async (r) => {
            if (!r.ok) throw new Error((await r.json()).detail || `HTTP ${r.status}`);
            return r.json();
        });
        p.catch(() => labStudyCache.delete(name));
        labStudyCache.set(name, p);
    }
    return labStudyCache.get(name);
}

// The detection-aligned numbers read every run file (about a minute): fetched once per page load, like the statistics.
const labAlignedCache = new Map();
function labAlignedData(name) {
    if (!labAlignedCache.has(name)) {
        const p = fetch(labApi(`lab-detection-aligned?name=${encodeURIComponent(name)}`), { cache: 'no-store' }).then(async (r) => {
            if (!r.ok) throw new Error((await r.json()).detail || `HTTP ${r.status}`);
            return r.json();
        });
        p.catch(() => labAlignedCache.delete(name));
        labAlignedCache.set(name, p);
    }
    return labAlignedCache.get(name);
}

const labFmt = (x, d = 2) => (x == null || Number.isNaN(x) ? '–' : Number(x).toFixed(d));

// Calibration table over `windows`; the row of `picked` (a window in MHz, or null) is tinted.
function labCalibTable(windows, picked = null) {
    const cols = [
        ['Window (MHz)', (r) => r.window_mhz],
        ['Converged', (r) => `${r.n_converged}/${r.n_runs}`],
        ['Claimed σ (MHz)', (r) => labFmt(r.claimed_sigma_mhz)],
        ['Across-run std (MHz)', (r) => labFmt(r.across_run_std_mhz)],
        ['Spread ÷ claimed σ', (r) => labFmt(r.overconfidence)],
        ['Within 1σ (nominal 0.68)', (r) => labFmt(r.within_1sigma)],
        ['Within 2σ (nominal 0.95)', (r) => labFmt(r.within_2sigma)],
    ];
    const cell = 'border:1px solid var(--slate-200); padding:0.35em 0.6em; text-align:right;';
    return `<table style="border-collapse:collapse; width:100%; font-size:0.9em; background:var(--surface);">
        <thead><tr>${cols.map((c) => `<th style="${cell} background:var(--slate-50); color:var(--slate-600);">${c[0]}</th>`).join('')}</tr></thead>
        <tbody>${windows.map((r) => `<tr${r.window_mhz === picked ? ' class="is-picked-row"' : ''}>${cols.map((c) => `<td style="${cell} font-family:ui-monospace,monospace;">${c[1](r)}</td>`).join('')}</tr>`).join('')}</tbody>
    </table>`;
}

const LAB_CALIB_HELP = 'Within kσ: share of runs whose final estimate lies within k claimed σ of the reference. Against the nominal 0.68 and 0.95 of a calibrated Gaussian posterior.';

const labSourceLine = (name, data) => `<p style="margin:0 0 0.5em; color:var(--slate-600); font-size:0.85em;">Lab: <b>${name}</b> · runs of the lab's own MATLAB BayesianESR (not NVision SBED) · reference resonance <span class="claim-value">${labFmt(data.reference_mhz, 2)} MHz</span> (median of the converged runs' final means). Each run is read from its own detection, the first steep, lasting drop of its claimed σ.</p>`;

const labCurveBlocks = () => `<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(420px, 1fr)); gap:1em; margin-top:0.6em;">
    <div>${labPlotHead('Claimed σ vs spread and error', "Solid: median self-reported posterior std (band: quartiles). Dashed: how far the runs' posterior means scatter from each other at that step (std across runs). Dotted: the rms error against the reference.", 'lab-spread')}<div id="lab-spread"></div></div>
    <div>${labPlotHead('Claimed σ vs the elimination model', "Solid: median self-reported posterior std. Dotted: the article's mean curve (elimination search over the window W, then van Trees from each detection with J_d and I_max), fitted to the median at import with W fixed. Dash-dot: van Trees fitted to the runs aligned at their own detection, drawn from the median detection step. Folders imported before the model was stored show the claimed σ only (re-import them with nv matlab).", 'lab-fit')}<div id="lab-fit"></div></div>
</div>`;

// Fills `slot` with the detection-aligned table of `windows` (null: every window), tinting `picked`.
async function labAlignedTable(slot, name, only, picked) {
    try {
        const wins = await labAlignedData(name);
        slot.innerHTML = daLabTable(only == null ? wins : wins.filter((w) => w.window_mhz === only), picked);
        return wins;
    } catch (err) {
        slot.innerHTML = `<p class="notice-amber">Detection-aligned analysis failed: ${err.message}</p>`;
        return null;
    }
}

// This case: one drive_freq window's rows of the two tables and its claimed σ curves.
async function renderLabCase(body, name, window_) {
    body.innerHTML = '<p class="empty-state">Loading…</p>';
    let data;
    try {
        data = await labStudyData(name);
    } catch (err) {
        body.innerHTML = `<p class="empty-state">Lab "${name}" failed to load: ${err.message}.</p>`;
        return;
    }
    const rows = data.windows.filter((r) => r.window_mhz === window_);
    if (!rows.length) {
        body.innerHTML = `<p class="empty-state">The study's statistics have no ${window_} MHz window.</p>`;
        return;
    }
    body.innerHTML = `${labSourceLine(name, data)}
        <h3 class="group-label">Claimed σ over the run, ${window_} MHz window</h3>
        ${labCurveBlocks()}
        <h3 class="group-label">Calibration of this window <span tabindex="0" class="help-icon-visible" title="${LAB_CALIB_HELP}">?</span></h3>
        <div style="overflow-x:auto;">${labCalibTable(rows)}</div>
        <h3 class="group-label">Aligned at each run's detection</h3>
        <div data-aligned style="overflow-x:auto;"><p class="empty-state">Aligning the runs at their own detection (reads every run file)…</p></div>`;
    await ensurePlotly();
    if (!body.isConnected) return;
    labPlotCurves(data, window_);
    await labAlignedTable(body.querySelector('[data-aligned]'), name, window_, null);
}

// Across cases: every window of the study, the picked one ringed on the charts and tinted in the tables.
async function renderLabAcross(body, name, window_) {
    body.innerHTML = '<p class="empty-state">Loading…</p>';
    let data;
    try {
        data = await labStudyData(name);
    } catch (err) {
        body.innerHTML = `<p class="empty-state">Lab "${name}" failed to load: ${err.message}.</p>`;
        return;
    }
    body.innerHTML = `${labSourceLine(name, data)}
        <p class="facet-fixed-note" style="margin:0 0 0.4em;">Every window of the study. Ringed points and the tinted rows: your selection, the ${window_} MHz window.</p>
        <div>
            <h3 class="group-label">Search + localize</h3>
            <div class="chart-pair">
                ${labCard('Search cost vs window',
                    'Each point is one drive_freq window: the median step at which the runs detected the dip (bars: interquartile range), against Eq. search-cost, (8/π)(W/Γ)/(k SNR²) with k = 1 shot, Γ the FWHM of the line the runs assume and SNR = C/σ of their own model and noise. The equation is a lower bound for any strategy at low SNR: before the dip is found no strategy knows where to look.',
                    '<span id="lab-search-claim">Article: the lab search cost grows linearly in W at about 25 × Eq. search-cost.</span>', 'lab-search')}
                ${labCard('Information per measurement after detection',
                    "Blue: the claimed information rate q̂ after each run's own detection, the slope of 1/⟨σ²⟩ per measurement in units of I_max of the lab line, over the second half of the lags. Orange: the placement efficiency, the mean I(d)/I_max of where the runs measured after detection, about each run's own final estimate. Dashed: the rate a sweep over the whole window gets, 8πΓ/(27W) (Eq. sweep-info). Measuring every time on the steepest slope reaches 1 (dotted).",
                    'Article: after detection q̂ and the placement are near 0.4–0.5 in narrow windows and fall to the sweep rate above about 25 Γ.', 'da-lab-rates')}
            </div>
            <h3 class="group-label">Calibration</h3>
            <div class="chart-pair">
                ${labCard('Claimed σ vs repeated-run scatter',
                    "One point per window: the median σ the runs claimed at their end against how far their final estimates scatter from each other. No ground truth exists for lab data, so the scatter also holds any drift of the line between recordings (0.4–0.6 MHz): read 'spread ÷ claimed σ' as an upper bound on the overconfidence. Calibrated runs sit on the dashed line.",
                    '<span id="lab-calib-claim">A calibrated σ matches the scatter of repeated runs.</span>', 'lab-calibration')}
                <div class="chart-card" style="overflow-x:auto;">
                    <h3>Calibration per window <span tabindex="0" class="help-icon-visible" title="${LAB_CALIB_HELP}">?</span></h3>
                    ${labCalibTable(data.windows, window_)}
                </div>
            </div>
            <div data-aligned style="overflow-x:auto; margin-top:1em;"><p class="empty-state">Aligning the runs at their own detection (reads every run file)…</p></div>
            <details style="margin-top:1em;">
                <summary style="cursor:pointer;"><h3 class="group-label" style="display:inline;">Claimed σ over the run, all windows</h3></summary>
                ${labCurveBlocks()}
            </details>
        </div>`;
    let curvesDrawn = false;
    await ensurePlotly();
    if (!body.isConnected) return;
    const over = NVClaimPanels.calibrationPanel(document.getElementById('lab-calibration'),
        [{ ...LAB_SERIES, color: labToken('highlight-1'), points: labCalibrationPoints(data.windows, window_) }],
        'std of the final estimates across runs (MHz)');
    if (over.length) {
        document.getElementById('lab-calib-claim').innerHTML = `Spread ÷ claimed σ, median over windows: <span class="claim-value">${labFmt(labMedian(over))}</span> (1 = calibrated; above 1 = overconfident, or line drift).`;
    }
    const details = body.querySelector('details');
    details.addEventListener('toggle', () => {
        if (details.open && !curvesDrawn) {
            curvesDrawn = true;
            labPlotCurves(data);
        }
    });
    const wins = await labAlignedTable(body.querySelector('[data-aligned]'), name, null, window_);
    if (!wins || !body.isConnected) return;
    const ratios = NVClaimPanels.searchCostPanel(document.getElementById('lab-search'),
        [{ ...LAB_SERIES, color: labToken('highlight-1'), points: labSearchPoints(wins, window_) }]);
    if (ratios.length) {
        document.getElementById('lab-search-claim').innerHTML = `Article: the lab search cost grows linearly in W at about 25 × Eq. search-cost. Here: <span class="claim-value">${ratios.map((r) => r.toFixed(0)).join(', ')} ×</span> over the windows.`;
    }
    NVClaimPanels.ratesPanel(document.getElementById('da-lab-rates'),
        [{ ...LAB_SERIES, color: labToken('highlight-1'), points: labRatePoints(wins, window_) }]);
}

// Claimed σ against the run, per window: against the across-run spread and error, and against the article's mean curve
// fitted at import (c.search_fit). Folders without a stored fit show the claimed σ only: no fit is made up here.
// `only` (a window in MHz, optional) draws that window alone, in the colour it has among all of them.
function labPlotCurves(data, only = null) {
    const palette = ['highlight-1', 'highlight-6', 'highlight-3', 'highlight-2', 'highlight-4', 'highlight-5', 'highlight-7', 'highlight-8'].map(labToken);
    const spreadTraces = [], fitTraces = [];
    data.windows.forEach((r, j) => {
        if (only != null && r.window_mhz !== only) return;
        const c = data.curves[String(r.window_mhz)];
        const name = `${r.window_mhz} MHz`;
        const color = palette[j % palette.length];
        const band = (group) => [
            { x: c.step, y: c.claimed_q75, mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false, legendgroup: group },
            { x: c.step, y: c.claimed_q25, mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: color + '26', hoverinfo: 'skip', showlegend: false, legendgroup: group },
        ];
        const claimed = (group) => ({ x: c.step, y: c.claimed_median, mode: 'lines', line: { color, width: 2.5 }, name: `${name} claimed σ`, legendgroup: group });
        spreadTraces.push(...band(name + 's'), claimed(name + 's'),
            { x: c.actual_step, y: c.across_run_std, mode: 'lines', line: { color, width: 2.5, dash: 'dash' }, name: `${name} across-run spread`, legendgroup: name + 's' });
        if (c.rms_err_mhz) {
            spreadTraces.push({ x: c.rms_err_mhz.map((_, k) => k + 1), y: c.rms_err_mhz, mode: 'lines', line: { color, width: 2.5, dash: 'dot' }, name: `${name} rms error vs reference`, legendgroup: name + 's' });
        }
        fitTraces.push(...band(name + 'f'), claimed(name + 'f'));
        const sf = c.search_fit;
        if (sf) {
            fitTraces.push({ x: c.step, y: sf.model, mode: 'lines', line: { color, width: 3, dash: 'dot' }, name: `${name} mean curve (v=${sf.v_mhz_per_step.toPrecision(2)} MHz/meas, J_d=${sf.j_d_per_mhz2.toPrecision(2)}, I=${sf.i_max_per_mhz2.toPrecision(2)})`, legendgroup: name + 'f' });
            const det = sf.detection;
            if (det && det.n_detected !== undefined) {
                fitTraces.push({
                    x: det.steps, y: det.model, mode: 'lines+markers', line: { color, width: 2, dash: 'dashdot' },
                    marker: { size: det.steps.map((n, i) => (i === 0 ? 11 : 0)), symbol: 'diamond', color },
                    name: `${name} van Trees from each run's detection, median n_d=${det.step}, ${det.n_detected}/${det.n_runs} runs`,
                    legendgroup: name + 'f',
                });
            }
        }
    });
    const sigmaPlot = (id, traces, filename, title) => {
        const rows = traces.filter((t) => t.showlegend !== false).length;
        const bottom = 70 + 24 * rows, plotH = 330;
        const el = document.getElementById(id);
        el.dataset.rows = rows;
        el.style.height = `${plotH + bottom + 10}px`;
        Plotly.newPlot(id, traces, {
            margin: { t: 10, r: 10, b: bottom, l: 60 }, hovermode: 'x unified', font: { size: 13 },
            xaxis: { title: { text: 'measurement step', standoff: 8 }, type: 'log', gridcolor: labToken('chart-grid') },
            yaxis: { title: 'σ (MHz)', type: 'log', gridcolor: labToken('chart-grid') },
            legend: { orientation: 'h', yanchor: 'top', y: -(60 / plotH) },
        }, {
            responsive: true, displaylogo: false,
            modeBarButtonsToRemove: ['toImage'],
            modeBarButtonsToAdd: [{ name: 'Download figure (PNG)', icon: Plotly.Icons.camera, click: () => labExport(id, filename, title, 'png') }],
        });
        wireLabDownloads(id, filename, title);
    };
    sigmaPlot('lab-spread', spreadTraces, 'claimed-sigma-vs-spread', 'Claimed σ vs spread and error');
    sigmaPlot('lab-fit', fitTraces, 'claimed-sigma-vs-model', 'Claimed σ vs the elimination model');
}

// One lab run's claimed σ against measurement step over its window's median and quartiles. data.curves[w].runs is null
// for statistics saved without per-run histories (the lab's own summaries); those windows say so (no fallback to the
// aggregate).
function renderLabRunSigma(pane, data, window_, file) {
    const curves = data.curves[String(window_)];
    const runs = curves ? curves.runs : null;
    const stem = file.replace(/\.mat$/, '');
    const index = runs ? [...runs].sort((p, q) => p.file.localeCompare(q.file, undefined, { numeric: true })) : [];
    if (!runs || !index.some((r) => r.file === stem)) {
        pane.innerHTML = `<p class="empty-state">No saved claimed σ history for this run, so there is no σ plot against its window's runs. The replay above reads the run file itself.</p>`;
        return;
    }
    // Detection step, as in nvision/metrics/lab_search_fit.py detection_step (keep the two in sync): the step (1-based)
    // right after the run's first steep, lasting one-step drop of claimed σ. Steep: ln σ falls by at least
    // DETECTION_STEEP_FRACTION of the run's steepest one-step fall. Lasting: σ never later climbs back above the geometric
    // mean of its values before and after the drop.
    const DETECTION_STEEP_FRACTION = 0.7;
    const detectionStep = (r) => {
        const ls = r.std_mhz.map(Math.log);
        const drops = ls.slice(1).map((v, k) => v - ls[k]);
        const steepest = Math.min(...drops);
        if (!(steepest < 0)) return null;
        for (let k = 0; k < drops.length; k++) {
            if (drops[k] > DETECTION_STEEP_FRACTION * steepest) continue;
            const mid = 0.5 * (ls[k] + ls[k + 1]);
            if (ls.slice(k + 1).every((v) => v <= mid)) return k + 2;
        }
        return null;
    };
    pane.innerHTML = `
        <p id="lab-run-summary" style="margin:0 0 0.5em; color:#475569; font-size:0.85em;"></p>
        ${labPlotHead('Claimed σ and error of one run', "Solid blue: this run's self-reported posterior std after each measurement. Red: its actual error |posterior mean − reference resonance| (the reference is the median final mean of the study's converged runs); red above blue means the run claims more precision than it has. Grey: the median and quartiles over all runs of the window, as on the Aggregated tab. Dotted: the prior σ = W/√12 of the drive_freq window. The diamond marks this run's detection: the step right after its first steep, lasting drop of claimed σ (ln σ falls by at least 0.7 of the run's steepest one-step fall, and σ never climbs back above the geometric mean of its values before and after); the circle the step at which the precision stop fired (replayed for full-budget runs).", 'lab-run-sigma')}
        <div id="lab-run-sigma" style="height:520px"></div>`;
    const r = index.find((x) => x.file === stem);
    const c = curves;
    const steps = r.std_mhz.map((_, k) => k + 1);
    const prior = curves.prior_sigma_mhz, det = detectionStep(r);
    const xEnd = Math.max(steps.length, c.step[c.step.length - 1]);
    const runColor = '#2563eb', grey = '#94a3b8';
    const hline = (y, name) => ({ x: [1, xEnd], y: [y, y], mode: 'lines', line: { color: '#64748b', width: 1.5, dash: 'dot' }, name, hoverinfo: 'skip' });
    const at = (n, symbol, name) => ({ x: [n], y: [r.std_mhz[n - 1]], mode: 'markers', marker: { size: 12, symbol, color: runColor, line: { color: '#fff', width: 1.5 } }, name });
    const traces = [
        { x: c.step, y: c.claimed_q75, mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false, legendgroup: 'win' },
        { x: c.step, y: c.claimed_q25, mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: grey + '40', name: `${window_} MHz quartiles (all runs)`, hoverinfo: 'skip', legendgroup: 'win' },
        { x: c.step, y: c.claimed_median, mode: 'lines', line: { color: grey, width: 2 }, name: `${window_} MHz median`, legendgroup: 'win' },
        hline(prior, `prior σ = W/√12 (${prior.toPrecision(3)} MHz)`),
        { x: steps, y: r.std_mhz, mode: 'lines', line: { color: runColor, width: 2.5 }, name: `${r.file} claimed σ` },
        { x: steps, y: r.err_mhz.map(Math.abs), mode: 'lines', line: { color: '#dc2626', width: 1.8 }, name: `${r.file} |mean − reference|` },
    ];
    if (det !== null) traces.push(at(det, 'diamond', `detection (first steep, lasting drop) at step ${det}`));
    if (r.converged) traces.push(at(r.steps_to_convergence, 'circle', `precision stop at step ${r.steps_to_convergence}`));
    pane.querySelector('#lab-run-summary').textContent = `${r.file} (${index.length} runs in the ${window_} MHz window): ${steps.length} measurements; detection (first steep, lasting drop of claimed σ) at step ${det ?? '– (none)'}; precision stop ${r.converged ? `at step ${r.steps_to_convergence}` : 'never fired'}; final error ${Math.abs(r.err_mhz[r.err_mhz.length - 1]).toPrecision(2)} MHz against claimed σ ${r.std_mhz[r.std_mhz.length - 1].toPrecision(2)} MHz.`;
    // Legend under the axis title, two entries per row, sized as on the Aggregated tab (labExport reads dataset.rows).
    const rows = Math.ceil(traces.filter((t) => t.showlegend !== false).length / 2);
    const bottom = 70 + 24 * rows, plotH = 380;
    const el = document.getElementById('lab-run-sigma');
    el.dataset.rows = rows;
    el.style.height = `${plotH + bottom + 10}px`;
    const filename = `claimed-sigma-${r.file}`, title = `Claimed σ and error of ${r.file}`;
    Plotly.react(el, traces, {
        margin: { t: 10, r: 10, b: bottom, l: 60 }, hovermode: 'x unified', font: { size: 13 },
        xaxis: { title: { text: 'measurement step', standoff: 8 }, type: 'log', gridcolor: '#eeeeee' },
        yaxis: { title: 'σ (MHz)', type: 'log', gridcolor: '#eeeeee' },
        legend: { orientation: 'h', yanchor: 'top', y: -(60 / plotH) },
    }, {
        responsive: true, displaylogo: false,
        modeBarButtonsToRemove: ['toImage'],
        modeBarButtonsToAdd: [{ name: 'Download figure (PNG)', icon: Plotly.Icons.camera, click: () => labExport('lab-run-sigma', filename, title, 'png') }],
    });
    wireLabDownloads('lab-run-sigma', filename, title);
}

// Live replay of one lab run (from /api/lab-runs and /api/lab-run), laid out like the simulation's Run view: a sticky timeline
// (Play, slider, speed) drives the measured-signal plot (samples coloured by step, focus windows shaded) and, below it, the
// posterior evolution and parameter convergence. The lab saves the posterior of the resonance centre as a mean and a std per
// step, so the posterior panel draws that normal approximation, not the lab's particles.
async function renderLabReplay(host, name, referenceMhz, file) {
    const api = (p) => `${window.NVISION_ASSET_PREFIX || ''}api/${p}`;
    host.innerHTML = `
        <h3 style="margin:0 0 0.2em; font-size:1em;">Run replay <span tabindex="0" class="help-icon-visible" title="One lab run, step by step. Press Play or drag the slider: the plots show the run as it was after that many measurements.">?</span></h3>
        <div class="sticky-selectors" style="top:0;">
            <div class="global-timeline-controls">
                <button id="lab-replay-play" class="timeline-btn" type="button"><svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" style="display:inline-block; vertical-align:middle; margin-right:4px;"><path d="M8 5v14l11-7z"/></svg><span>Play</span></button>
                <div class="timeline-slider-container">
                    <div style="position:relative; flex:1; display:flex; align-items:center; margin-right:8px;"><input type="range" id="lab-replay-step" class="timeline-slider" min="1" max="1" value="1" style="width:100%; margin:0;"></div>
                    <span id="lab-replay-label" class="timeline-label">Step: --</span>
                </div>
                <select id="lab-replay-speed" class="speed-select">
                    <option value="500">Speed: 0.5x</option><option value="200">Speed: 1x</option><option value="100" selected>Speed: 2x</option><option value="50">Speed: 4x</option>
                </select>
            </div>
        </div>
        <div id="lab-replay-info" style="font-family:ui-monospace,monospace; font-size:0.85em; color:#334155; margin:0.5em 0 0.3em;"></div>
        <div id="lab-replay-signal" style="width:100%; height:480px;"></div>
        <h3 style="margin:1em 0 0.3em; font-size:1em;">Posterior evolution <span tabindex="0" class="help-icon-visible" title="Normal approximation of the posterior of the resonance centre after every step (from the posterior mean and std the lab saved), up to the shown step; the line marks the shown step. Brighter is more probable; the colour of each row is scaled to its own peak so the late, narrow posteriors stay visible.">?</span></h3>
        <div id="lab-replay-posterior" style="width:100%; height:360px;"></div>
        <h3 style="margin:1em 0 0.3em; font-size:1em;">Parameter convergence <span tabindex="0" class="help-icon-visible" title="Posterior std of the resonance centre against measurement step; the dot is the shown step. Dotted: the width of the focus window.">?</span></h3>
        <div id="lab-replay-conv" style="width:100%; height:300px;"></div>`;
    const $ = (id) => host.querySelector(`#${id}`);
    const cfg = { responsive: true, displaylogo: false };
    let tr = null, timer = null, heat = null;
    const setPlaying = (on) => {
        if (!on) { clearInterval(timer); timer = null; }
        $('lab-replay-play').querySelector('span').textContent = on ? 'Pause' : 'Play';
    };
    // Posterior heatmap grid (rows: steps, columns: drive_freq), built once per run.
    const buildHeat = () => {
        const nx = 400, [a, b] = tr.scan_range_mhz;
        const xs = Array.from({ length: nx }, (_, i) => a + ((b - a) * i) / (nx - 1));
        const z = tr.mean_mhz.map((m, i) => {
            const sd = Math.max(tr.std_mhz[i], 1e-6), row = xs.map((x) => Math.exp(-0.5 * ((x - m) / sd) ** 2));
            const peak = Math.max(...row);
            return row.map((v) => v / peak);
        });
        heat = { xs, z };
    };
    const draw = (k) => {
        // The pickers replaced this replay: its Play timer must not draw into the next run's plots.
        if (!host.isConnected) return setPlaying(false);
        const last = k - 1, x = tr.step.slice(0, k), f = tr.drive_freq_mhz.slice(0, k), sig = tr.signal.slice(0, k);
        const mean = tr.mean_mhz[last], sd = tr.std_mhz[last];
        $('lab-replay-label').textContent = `Step: ${k}/${tr.n_steps}`;
        $('lab-replay-step').value = k;
        const cands = tr.candidates ? tr.candidates[last] || [] : null;
        const lo = tr.window_lo_mhz[last], hi = tr.window_hi_mhz[last], scanW = tr.scan_range_mhz[1] - tr.scan_range_mhz[0];
        $('lab-replay-info').textContent = `measured ${f[last].toFixed(2)} MHz${tr.exploration && tr.exploration[last] ? ' (exploration)' : ''} · posterior ${mean.toFixed(2)} ± ${sd.toFixed(2)} MHz`
            + (cands ? ` · ${cands.length} focus candidate window(s)${cands.length ? `, narrowest ${Math.min(...cands.map(([p, q]) => q - p)).toFixed(1)} MHz` : ''}` : ` · focus window ${(hi - lo).toFixed(1)} MHz (${(100 * (hi - lo) / scanW).toFixed(0)}% of scan)${tr.locked[last] ? ', locked' : ''}`);

        // Focus windows, as in the simulation view: one candidate is the settled window (solid), several are pale boxes.
        const windows = cands !== null ? cands : (tr.locked[last] ? [[lo, hi]] : []);
        const shapes = windows.map(([p, q]) => ({ type: 'rect', xref: 'x', yref: 'paper', x0: p, x1: q, y0: 0, y1: 1, line: { width: 0 }, layer: 'below',
            fillcolor: windows.length === 1 ? 'rgba(245,158,11,0.22)' : 'rgba(234,88,12,0.10)' }));
        const annotations = windows.length === 1 ? [{ text: 'focus window', x: windows[0][0], xref: 'x', y: 1, yref: 'paper', yanchor: 'bottom', xanchor: 'left', showarrow: false, font: { size: 11 } }] : [];
        shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: mean - sd, x1: mean + sd, y0: 0, y1: 1, line: { width: 0 }, fillcolor: 'rgba(37,99,235,0.15)', layer: 'below' });
        if (referenceMhz != null) {
            shapes.push({ type: 'line', xref: 'x', yref: 'paper', x0: referenceMhz, x1: referenceMhz, y0: 0, y1: 1, line: { width: 1.5, color: '#16a34a', dash: 'dash' } });
            annotations.push({ text: 'reference resonance', x: referenceMhz, xref: 'x', y: 1, yref: 'paper', yanchor: 'bottom', xanchor: 'center', showarrow: false, font: { size: 11, color: '#16a34a' } });
        }
        // Dense x grid, with extra points around the centre so a narrow dip stays smooth on a wide scan.
        const curveX = [...Array.from({ length: 600 }, (_, i) => tr.scan_range_mhz[0] + ((tr.scan_range_mhz[1] - tr.scan_range_mhz[0]) * i) / 599),
            ...Array.from({ length: 201 }, (_, i) => mean + ((i - 100) * tr.model.fwhm_mhz) / 20)].sort((p, q) => p - q);
        Plotly.react('lab-replay-signal', [
            { x: f, y: sig, mode: 'markers', name: 'measurements', marker: { size: 7, color: x, colorscale: 'Viridis', cmin: 1, cmax: tr.n_steps, colorbar: { title: { text: 'step' } } },
              hovertemplate: 'step %{marker.color}<br>%{x:.2f} MHz<br>signal %{y:.4g}<extra></extra>' },
            { x: [f[last]], y: [sig[last]], mode: 'markers', showlegend: false, hoverinfo: 'skip', marker: { size: 15, color: 'rgba(0,0,0,0)', line: { color: '#dc2626', width: 2 } } },
            { x: [mean, mean], y: [Math.min(...tr.signal), Math.max(...tr.signal)], mode: 'lines', name: 'posterior mean', line: { color: '#2563eb', width: 2 }, hoverinfo: 'skip' },
            { x: curveX, y: curveX.map((v) => tr.model.baseline * (1 - tr.model.contrast / (1 + ((v - mean) / (tr.model.fwhm_mhz / 2)) ** 2))), mode: 'lines', name: 'most likely signal',
              line: { color: '#dc2626', width: 2.5 }, hovertemplate: '%{x:.2f} MHz<br>%{y:.4f}<extra>most likely signal</extra>' },
        ], {
            margin: { t: 24, r: 10, b: 50, l: 70 }, font: { size: 13 }, shapes, annotations,
            xaxis: { title: 'drive_freq (MHz)', range: tr.scan_range_mhz, gridcolor: '#eeeeee' },
            yaxis: { title: 'signal', gridcolor: '#eeeeee' }, legend: { orientation: 'h', y: -0.2 },
        }, cfg);

        Plotly.react('lab-replay-posterior', [
            { type: 'heatmap', x: heat.xs, y: tr.step.slice(0, k), z: heat.z.slice(0, k), colorscale: 'Viridis', showscale: false, hoverinfo: 'skip' },
            { x: [mean - 2 * sd, mean + 2 * sd], y: [k, k], mode: 'lines', line: { color: '#dc2626', width: 2 }, showlegend: false, hoverinfo: 'skip' },
        ], {
            margin: { t: 10, r: 10, b: 50, l: 70 }, font: { size: 13 },
            xaxis: { title: 'drive_freq (MHz)', range: tr.scan_range_mhz }, yaxis: { title: 'measurement step', range: [tr.n_steps, 1] },
        }, cfg);

        Plotly.react('lab-replay-conv', [
            { x: tr.step, y: tr.std_mhz, mode: 'lines', name: 'posterior std', line: { color: '#cbd5e1', width: 1.5 }, hoverinfo: 'skip' },
            { x, y: tr.std_mhz.slice(0, k), mode: 'lines', name: 'posterior std (so far)', line: { color: '#2563eb', width: 2.5 } },
            { x: tr.step, y: tr.window_hi_mhz.map((h, i) => h - tr.window_lo_mhz[i]), mode: 'lines', name: 'focus window width', line: { color: '#f59e0b', width: 1.5, dash: 'dot' }, hoverinfo: 'skip' },
            { x: [k], y: [sd], mode: 'markers', showlegend: false, hoverinfo: 'skip', marker: { size: 11, color: '#dc2626' } },
        ], {
            margin: { t: 10, r: 10, b: 60, l: 70 }, font: { size: 13 },
            xaxis: { title: 'measurement step', range: [0, tr.n_steps + 1], gridcolor: '#eeeeee' },
            yaxis: { title: 'MHz', type: 'log', gridcolor: '#eeeeee' }, legend: { orientation: 'h', y: -0.3 },
        }, cfg);
    };
    const load = async () => {
        setPlaying(false);
        $('lab-replay-info').textContent = 'Loading the run…';
        try {
            const r = await fetch(api(`lab-run?name=${encodeURIComponent(name)}&file=${encodeURIComponent(file)}`), { cache: 'no-store' });
            if (!r.ok) throw new Error((await r.json()).detail || `HTTP ${r.status}`);
            tr = await r.json();
        } catch (err) {
            $('lab-replay-info').textContent = `Failed to load run: ${err.message}`;
            return;
        }
        if (!host.isConnected) return;
        buildHeat();
        $('lab-replay-step').max = tr.n_steps;
        draw(tr.n_steps);
    };
    $('lab-replay-step').oninput = (e) => { setPlaying(false); draw(Number(e.target.value)); };
    $('lab-replay-play').onclick = () => {
        if (timer) return setPlaying(false);
        let k = Number($('lab-replay-step').value);
        if (k >= tr.n_steps) k = 0;
        setPlaying(true);
        // The tick delay is read from the speed select every frame so changing it mid-play takes effect.
        const tick = () => {
            if (!timer) return;
            k = Math.min(tr.n_steps, k + 1);
            draw(k);
            if (k >= tr.n_steps) return setPlaying(false);
            timer = setTimeout(tick, Number($('lab-replay-speed').value));
        };
        timer = setTimeout(tick, 0);
    };
    load();
}

// Heading + help icon + PNG/SVG download buttons for one lab plot (wired by wireLabDownloads).
function labPlotHead(title, help, id) {
    const btn = 'font-size:0.8em; padding:0.15em 0.7em; margin-left:0.4em; border:1px solid #cbd5e1; border-radius:999px; background:#fff; color:#334155; cursor:pointer;';
    return `<h3 style="margin:0 0 0.3em; font-size:1em; display:flex; align-items:center; gap:0.3em;">${title} <span tabindex="0" class="help-icon-visible" title="${help.replace(/"/g, '&quot;')}">?</span>
        <span style="margin-left:auto; font-weight:normal;"><button type="button" data-dl="${id}" data-fmt="png" style="${btn}">Download PNG</button><button type="button" data-dl="${id}" data-fmt="svg" style="${btn}">SVG</button></span></h3>`;
}

// Downloads the plot as a clean, titled, white-background figure. The export is compact (plot area about 5:4, rendered at 3x) with bigger
// fonts, so text is large relative to the graph; margins and legend position are rescaled for the bigger text, then restored.
async function labExport(id, filename, title, fmt) {
    {
        {
            const gd = document.getElementById(id);
            const k = 20 / gd.layout.font.size;  // text scale-up for the export
            const rows = Number(gd.dataset.rows), plotW = 800, plotH = 640, bottom = Math.round(k * (70 + 24 * rows)), top = 70;
            const orig = { 'font.size': gd.layout.font.size, 'margin.t': gd.layout.margin.t, 'margin.b': gd.layout.margin.b, 'margin.l': gd.layout.margin.l, 'legend.y': gd.layout.legend.y, 'title.text': '', paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)' };
            await Plotly.relayout(gd, { 'font.size': 20, 'title.text': title, 'title.font.size': 26, 'title.x': 0.02, 'margin.t': top, 'margin.b': bottom, 'margin.l': 80, 'legend.y': -(k * 60 / plotH), paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff' });
            try {
                await Plotly.downloadImage(gd, { format: fmt, filename, width: 80 + plotW + 10, height: top + plotH + bottom, scale: 3 });
            } finally {
                await Plotly.relayout(gd, orig);
            }
        }
    }
}

function wireLabDownloads(id, filename, title) {
    document.querySelectorAll(`button[data-dl="${id}"]`).forEach((b) => {
        b.onclick = () => labExport(id, filename, title, b.dataset.fmt);
    });
}

// Claimed σ (MHz) of one file against measurement step, for the parameter picked in the radio group: SBED on all sweeps
// (solid), SBED on the even sweeps (dashed), and the odd-sweep fit's σ and the lab-averaged-sweep fit's σ as horizontal
// lines. Legend clicks toggle each line.
function renderLabSigmaGraph(c) {
    const color = '#1e90ff';
    const draw = () => {
        const param = document.querySelector('input[name="lab-sigma-param"]:checked').value;
        const hline = (sigma, name, dash) => sigma == null ? [] : [{
            x: [c.steps[0], c.steps[c.steps.length - 1]], y: [sigma, sigma], mode: 'lines', line: { color, width: 2, dash },
            name: `${name} (${sigma.toPrecision(2)} MHz)`,
        }];
        const traces = [
            { x: c.steps, y: c[`all_${param}`], mode: 'lines', line: { color, width: 2 }, name: 'SBED, all sweeps' },
            { x: c.steps, y: c[`even_${param}`], mode: 'lines', line: { color, width: 2, dash: 'dash' }, name: 'SBED, even sweeps' },
            ...(c[`searchfit_${param}`] ? [{
                x: c.steps, y: c[`searchfit_${param}`], mode: 'lines', line: { color, width: 2, dash: 'longdash' },
                name: `search + van Trees fit (v ${c[`searchfit_${param}_params`].v_mhz_per_step.toPrecision(2)} MHz/meas, J_d ${c[`searchfit_${param}_params`].j_d_per_mhz2.toPrecision(2)}/MHz², I ${c[`searchfit_${param}_params`].i_max_per_mhz2.toPrecision(2)}/MHz², rms ln ${c[`searchfit_${param}_params`].rms_log.toPrecision(2)})`,
            }] : []),
            ...hline(c[`ref_${param}`], 'odd-sweep fit σ', 'dot'),
            ...hline(c[`lab_${param}`], 'lab averaged sweep fit σ', 'dashdot'),
        ];
        Plotly.react('lab-sweeps-sigma', traces, {
            margin: { t: 10, r: 10, b: 50, l: 60 }, hovermode: 'x unified',
            xaxis: { title: 'measurement step', type: 'log', gridcolor: '#eeeeee' },
            yaxis: { title: `claimed σ of ${param} (MHz)`, type: 'log', gridcolor: '#eeeeee' },
            legend: { orientation: 'h', y: -0.25 },
        }, { responsive: true });
    };
    document.querySelectorAll('input[name="lab-sigma-param"]').forEach((el) => { el.onchange = draw; });
    draw();
}

// /api/lab-sweeps, limited to one folder of recordings when `only` ({source, folder}) is given.
async function labSweepsData(only) {
    const resp = await fetch(labApi('lab-sweeps'), { cache: 'no-store' });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    if (!only) return data;
    return {
        ...data,
        groups: data.groups.filter((g) => g.label === only.source && g.folder === only.folder),
        failed: data.failed.filter((x) => x.label === only.source && (x.file.includes('/') ? x.file.slice(0, x.file.lastIndexOf('/')) : '.') === only.folder),
    };
}

const LAB_NO_RECORDS = '<p class="empty-state">No comparison records for this folder: its runs were not saved by a lab sync, so there is no held-out comparison.</p>';

// This case: how one recording's claimed σ changes over the run. `only` is its folder, `file` its file name.
async function renderLabFileSigma(body, only, file) {
    body.innerHTML = '<p class="empty-state">Loading…</p>';
    let data;
    try {
        data = await labSweepsData(only);
    } catch (err) {
        body.innerHTML = `<p class="notice-amber">Raw sweeps failed to load: ${err.message}.</p>`;
        return;
    }
    const row = data.groups.flatMap((g) => g.rows).find((r) => r.file === file);
    if (!row) {
        body.innerHTML = data.groups.length ? '<p class="empty-state">No comparison record for this file: its run was not saved by a lab sync.</p>' : LAB_NO_RECORDS;
        return;
    }
    if (!row.sigma_curves) {
        body.innerHTML = '<p class="empty-state">This file\'s record has no claimed σ series: sync it again.</p>';
        return;
    }
    body.innerHTML = `
        <div><h3 style="margin:0 0 0.3em; font-size:1em;">Claimed σ vs measurement step <span tabindex="0" class="help-icon-visible" title="SBED's claimed σ after each measurement of this file, against two yardsticks drawn as horizontal lines: the σ of a fit to the odd sweeps (never seen by SBED) and the σ of a fit to the lab's own averaged sweep (all shots; SBED draws from the same shots, so it is not independent). Click a legend entry to hide or show that line; double-click to isolate it.">?</span></h3>
            <div style="margin:0 0 0.4em; font-size:0.85em; color:#475569;">Parameter:
                <label><input type="radio" name="lab-sigma-param" value="zeeman_shift" checked> zeeman_shift</label>
                <label><input type="radio" name="lab-sigma-param" value="zero_field_freq"> zero_field_freq</label></div>
            <div id="lab-sweeps-sigma" style="height:420px"></div></div>`;
    await ensurePlotly();
    if (body.isConnected) renderLabSigmaGraph(row.sigma_curves);
}

// Across cases: raw ESR sweeps run through SBED (from /api/lab-sweeps). Per folder, SBED on all the data, and SBED on
// the even sweeps checked against a fit of the odd ones (z). See nvision/metrics/lab_reference.py.
// `only` ({source, folder}, optional) limits it to one folder of recordings; `picked` (a file name, optional) is ringed
// on the z chart and tinted in the table.
async function renderLabSweeps(body, only = null, picked = null) {
    body.innerHTML = '<p class="empty-state">Loading…</p>';
    const fmt = labFmt;
    let data;
    try {
        data = await labSweepsData(only);
    } catch (err) {
        body.innerHTML = `<p class="notice-amber">Raw sweeps failed to load: ${err.message}.</p>`;
        return;
    }
    if (only && !data.groups.length && !data.failed.length) {
        body.innerHTML = LAB_NO_RECORDS;
        return;
    }
    const cell = 'border:1px solid #e2e8f0; padding:0.35em 0.6em; text-align:right;';
    const mono = 'font-family:ui-monospace,monospace;';
    const pm = (v, s, d = 3) => (v == null ? '–' : `${fmt(v, d)} ± ${fmt(s, d)}`);
    const zCell = (z, atBound) => (atBound ? '<span style="color:#b45309;" title="The reference fit sits on the prior bound of this parameter (for zeeman_shift: 0, the doublet is not resolved), so it has no usable σ_ref and no z is formed. Not counted in the shares.">ref on bound</span>'
        : z == null ? '–' : `<span style="${Math.abs(z) > 2 ? 'color:#b91c1c; font-weight:bold;' : ''}">${z >= 0 ? '+' : ''}${fmt(z)}</span>`);
    const cols = [
        ['File', 'Recording file name.', (r) => `<span style="${mono} text-align:left;">${r.file}</span>`],
        ['Sweeps', 'Complete passes of the instrument over every drive_freq point recorded in the file (shot columns).', (r) => r.n_sweeps],
        ['drive_freq window (MHz)', 'Width of the recorded drive_freq range.', (r) => fmt(r.window_mhz, 0)],
        ['Steps', 'SBED measurements on all the data (budget 300).', (r) => r.steps],
        ['Converged at', 'Step from which the claimed σ of zeeman_shift stayed under the stop ceiling; – if it never did.', (r) => r.converged_step ?? '–'],
        ['zeeman_shift, all data (MHz)', 'SBED on every sweep: estimate ± claimed σ.', (r) => pm(r.zeeman_mhz, r.zeeman_sigma_mhz)],
        ['zeeman_shift, even sweeps (MHz)', 'SBED given only the even sweeps: estimate ± claimed σ. This is the run the z checks.', (r) => pm(r.holdout_zeeman_mhz, r.holdout_zeeman_sigma_mhz)],
        ['Reference, odd sweeps (MHz)', 'Least-squares fit of the odd sweeps, which SBED never saw, with the same model and bounds: value ± σ_ref.', (r) => (r.ref_zeeman_at_bound ? `${fmt(r.ref_zeeman_mhz, 3)} (on bound)` : pm(r.ref_zeeman_mhz, r.ref_zeeman_sigma_mhz))],
        ['z zeeman_shift', '(even-sweep estimate − reference) / √(σ² + σ_ref²). Honest σ: |z| ≤ 1 for about 68% of files, ≤ 2 for 95%. Bold red: |z| > 2.', (r) => zCell(r.z_zeeman, r.ref_zeeman_at_bound)],
        ['z zero_field_freq', 'The same check for the dip centre zero_field_freq.', (r) => zCell(r.z_center, r.ref_center_at_bound)],
        ['Reference χ²/dof', `Goodness of the reference fit. Above ${data.chi2_dof_warn} the Lorentzian model does not describe the data, so σ_ref is too small and |z| too large.`, (r) => `<span style="${r.ref_chi2_dof > data.chi2_dof_warn ? 'color:#b45309; font-weight:bold;' : ''}">${fmt(r.ref_chi2_dof)}</span>`],
        ['Shot reuse', 'Draws per distinct recorded shot in the even-sweep run. SBED draws shots with replacement and counts each draw as new evidence, so well above 1 makes its σ too small.', (r) => fmt(r.shot_reuse, 1)],
    ];
    const head = cols.map((c) => `<th style="${cell} background:#f8fafc; color:#475569;">${c[0]} <span tabindex="0" class="help-icon-visible" title="${c[1]}">?</span></th>`).join('');
    const share = (c) => (c.n ? `${Math.round(c.within_1 * c.n)}/${c.n} within 1σ (nominal 68%) · ${Math.round(c.within_2 * c.n)}/${c.n} within 2σ (95%) · median |z| ${fmt(c.median_abs)}` : 'no z');
    const groups = data.groups.map((g, i) => `
        <h3 style="margin:1.2em 0 0.3em; font-size:1em;"><span style="${mono}">${g.folder}</span> <span style="color:#64748b; font-weight:normal;">· source ${g.label} · ${g.rows.length} file(s)</span></h3>
        <p style="margin:0 0 0.4em; color:#475569; font-size:0.85em;">zeeman_shift: ${share(g.coverage.z_zeeman)}<br>zero_field_freq: ${share(g.coverage.z_center)}</p>
        <div style="overflow-x:auto;"><table style="border-collapse:collapse; width:100%; font-size:0.85em; background:#fff;">
            <thead><tr>${head}</tr></thead>
            <tbody>${g.rows.map((r) => `<tr${r.file === picked ? ' class="is-picked-row"' : ''}>${cols.map((c) => `<td style="${cell} ${mono}">${c[2](r)}</td>`).join('')}</tr>`).join('')}</tbody>
        </table></div>`).join('');
    const failed = data.failed.length
        ? `<h3 style="margin:1.2em 0 0.3em; font-size:1em; color:#b91c1c;">Failed files (${data.failed.length})</h3><ul style="color:#b91c1c; font-size:0.85em;">${data.failed.map((f) => `<li><span style="${mono}">${f.label}/${f.file}</span>: ${f.error}</li>`).join('')}</ul>`
        : '';
    body.innerHTML = `
        <p style="margin:0 0 0.5em; color:#475569; font-size:0.85em;">Raw ESR recordings run through SBED. Real data has no ground truth, so each file is split by sweep: SBED gets the even sweeps and the odd ones are fitted as an independent reference. One file gives one independent z, so the shares are over the files of one folder (one experiment), never pooled across folders.${picked ? ` Ringed point and tinted row: your selection, ${picked}.` : ''}</p>
        <div><h3 style="margin:0 0 0.3em; font-size:1em;">z of zeeman_shift per file <span tabindex="0" class="help-icon-visible" title="Each point is one file: (SBED estimate on the even sweeps − reference fit of the odd sweeps) / combined σ. Shaded: |z| ≤ 1 and ≤ 2. If SBED's claimed σ is honest, about 68% of the points sit in the inner band and 95% in the outer one.">?</span></h3><div id="lab-sweeps-z" style="height:360px"></div></div>
        ${groups}${failed}`;
    await ensurePlotly();
    if (!body.isConnected) return;
    const colors = ['#1e90ff', '#e05c00', '#00a878', '#8b5cf6', '#d946ef', '#0891b2'];
    const column = (g) => `${g.folder} (${g.label})`;
    const traces = data.groups.map((g, i) => ({
        x: g.rows.map(() => column(g)), y: g.rows.map((r) => r.z_zeeman), text: g.rows.map((r) => r.file),
        mode: 'markers', type: 'scatter', name: g.folder, marker: { color: colors[i % colors.length], size: 9 },
        hovertemplate: '%{text}<br>z = %{y:.2f}<extra></extra>',
    }));
    const ring = data.groups.flatMap((g) => g.rows.filter((r) => r.file === picked && r.z_zeeman != null).map((r) => ({ x: column(g), y: r.z_zeeman })));
    if (ring.length) traces.push(NVClaimPanels.ringTrace(ring));
    const band = (h, opacity) => ({ type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: -h, y1: h, fillcolor: '#94a3b8', opacity, line: { width: 0 }, layer: 'below' });
    Plotly.newPlot('lab-sweeps-z', traces, {
        margin: { t: 10, r: 10, b: 60, l: 60 }, showlegend: false, shapes: [band(2, 0.12), band(1, 0.18)],
        xaxis: { title: 'folder (source)' }, yaxis: { title: 'z of zeeman_shift', zeroline: true, gridcolor: '#eeeeee' },
    }, { responsive: true });
}

// ── Study and run pickers of the lab data (window.NVLab, used by app.js while Data is Lab) ──
(function () {
    const KEY = 'nvisionLab';
    const EXPLAIN = {
        own: 'Measured in the lab. The lab’s own MATLAB program chose the measurements, not our SBED. No true answer is known.',
        rec: 'Measured in the lab. Our SBED chose the measurements, using samples from recorded sweeps. No true answer is known, so estimates are compared with a fit to separate sweeps.',
    };
    const KIND_LABELS = { own: 'Lab’s own Bayesian runs', rec: 'Recordings through SBED' };
    const SWEEP_NOISES = [['real', 'All sweeps'], ['real-holdout', 'Even sweeps']];
    const esc = (s) => String(s).replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
    const $ = (id) => document.getElementById(id);

    // The selection is remembered per browser tab, apart from the simulated one.
    let sel = { study: null, own: {}, rec: {} };
    try { sel = { ...sel, ...JSON.parse(sessionStorage.getItem(KEY) || '{}') }; } catch (e) { /* ignore */ }
    const save = () => { try { sessionStorage.setItem(KEY, JSON.stringify(sel)); } catch (e) { /* ignore */ } };

    let drawnBody = null;   // what #lab-body currently shows
    let drawnPickers = null;
    let token = 0;          // a later show() makes an earlier, slower one stop
    const cache = new Map();
    const getJson = (path) => {
        if (!cache.has(path)) {
            const p = fetch(labApi(path), { cache: 'no-store' }).then(async (r) => {
                if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`);
                return r.json();
            });
            p.catch(() => cache.delete(path));
            cache.set(path, p);
        }
        return cache.get(path);
    };

    // The recording folders: `MATLAB:<source>/<folder…>/<file>` generators, grouped by source and folder.
    function recordingStudies(combos) {
        const folders = new Map();
        for (const c of combos) {
            if (!c.generator.startsWith('MATLAB:')) continue;
            const parts = c.generator.slice('MATLAB:'.length).split('/');
            const source = parts.length > 1 ? parts[0] : '';
            const folder = parts.length > 2 ? parts.slice(1, -1).join('/') : '.';
            const key = `rec:${source}/${folder}`;
            if (!folders.has(key)) folders.set(key, { key, kind: 'rec', source, folder, label: folder === '.' ? (source || 'single files') : folder, files: new Map() });
            const files = folders.get(key).files;
            const file = parts[parts.length - 1];
            if (!files.has(file)) files.set(file, { file, generator: c.generator, noises: new Set() });
            files.get(file).noises.add(c.noise);
        }
        const out = [...folders.values()].sort((a, b) => a.label.localeCompare(b.label, undefined, { numeric: true }));
        for (const s of out) if (out.filter((o) => o.label === s.label).length > 1) s.label = `${s.label} (${s.source})`;
        return out;
    }

    async function studies() {
        await window.labsReady;
        const own = (window.NVISION_LABS || []).filter((n) => n !== LAB_SWEEPS_NAME)
            .map((n) => ({ key: `own:${n}`, kind: 'own', name: n, label: n }));
        const rec = recordingStudies(await getJson('combos'));
        // Sweep records without any saved run (every file failed): the comparison table still lists them.
        if (!rec.length && (window.NVISION_LABS || []).includes(LAB_SWEEPS_NAME)) {
            rec.push({ key: 'rec:*', kind: 'rec', all: true, label: 'All recordings (no single runs saved)', files: new Map() });
        }
        return [...own, ...rec];
    }

    function segmented(label, items, current, onPick) {
        const wrap = document.createElement('span');
        wrap.className = 'control-row';
        wrap.style.margin = '0 1.2em 0 0';
        const buttons = items.length === 1
            ? `<span class="single-value">${esc(items[0][1])}</span>`
            : items.map(([v, t]) => `<button type="button" role="radio" aria-checked="${v === current}" class="${v === current ? 'is-active' : ''}" data-value="${esc(v)}">${esc(t)}</button>`).join('');
        wrap.innerHTML = `<span class="control-label">${esc(label)}:</span><span class="segmented-control" role="radiogroup" aria-label="${esc(label)}">${buttons}</span>`;
        wrap.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) onPick(b.dataset.value); });
        return wrap;
    }

    function dropdown(label, items, current, onPick, arrows = false) {
        const wrap = document.createElement('span');
        wrap.className = 'control-row';
        wrap.style.margin = '0 1.2em 0 0';
        wrap.innerHTML = `<span class="control-label">${esc(label)}:</span>
            ${arrows ? `<button type="button" class="control-button" data-step="-1" aria-label="Previous ${esc(label)}">Previous</button>` : ''}
            <select class="control-select" aria-label="${esc(label)}" style="max-width:32em;">${items.map(([v, t]) => `<option value="${esc(v)}" ${v === current ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select>
            ${arrows ? `<button type="button" class="control-button" data-step="1" aria-label="Next ${esc(label)}">Next</button>` : ''}`;
        const select = wrap.querySelector('select');
        select.addEventListener('change', () => onPick(select.value));
        const at = items.findIndex(([v]) => v === current);
        wrap.querySelectorAll('button[data-step]').forEach((b) => {
            const to = at + Number(b.dataset.step);
            b.disabled = to < 0 || to >= items.length;
            b.addEventListener('click', () => onPick(items[to][0]));
        });
        return wrap;
    }

    // What the picked view shows, in the "?" panel beside the Study picker.
    const viewHelp = (text) => { $('lab-view-help').textContent = text; };

    let syncDrawn = false;
    function syncBar() {
        if (syncDrawn) return;
        syncDrawn = true;
        renderLabSync($('lab-sync'));
    }

    // Draws #lab-body once per `key`; `draw` gets the emptied body.
    function body(key, draw) {
        if (drawnBody === key) return;
        drawnBody = key;
        const host = $('lab-body');
        host.innerHTML = '';
        const own = document.createElement('div');   // a slow earlier draw keeps writing into its own detached node
        host.appendChild(own);
        draw(own);
    }

    async function show(view, hooks) {
        const mine = ++token;
        const labView = $('lab-view');
        hooks.showRun(false);
        labView.style.display = 'block';
        syncBar();
        let list;
        try {
            list = await studies();
        } catch (err) {
            body(`error|${err.message}`, (host) => { host.innerHTML = `<p class="notice-amber">Could not list the lab studies: ${esc(err.message)}</p>`; });
            return;
        }
        if (mine !== token) return;
        const select = $('lab-study');
        $('lab-study-row').style.display = list.length ? '' : 'none';
        if (!list.length) {
            sel.study = null;
            $('lab-explain').textContent = 'Lab data is measured in the lab: the lab’s own Bayesian runs, or recorded sweeps run through our SBED.';
            $('lab-source').textContent = '';
            $('lab-pickers').innerHTML = '';
            body('empty', (host) => {
                host.innerHTML = `<p class="empty-state">No processed lab data in this results folder. Add a source with <code>nv matlab &lt;Drive folder link or local folder&gt;</code>, or run <code>nv matlab</code> to sync the sources already added (or press Sync now above), then reload this page.</p>`;
            });
            return;
        }
        const study = list.find((s) => s.key === sel.study) || list[0];
        sel.study = study.key;
        save();
        select.innerHTML = Object.entries(KIND_LABELS).map(([kind, group]) => {
            const options = list.filter((s) => s.kind === kind);
            return options.length ? `<optgroup label="${esc(group)}">${options.map((s) => `<option value="${esc(s.key)}" ${s.key === study.key ? 'selected' : ''}>${esc(s.label)}</option>`).join('')}</optgroup>` : '';
        }).join('');
        select.onchange = () => { sel.study = select.value; save(); show(view, hooks); hooks.changed(); };
        $('lab-explain').textContent = EXPLAIN[study.kind];
        $('lab-source').textContent = '';
        const again = () => { save(); show(view, hooks); hooks.changed(); };
        // Only a recording's Single run reports on its run (app.js sets it).
        if (study.kind !== 'rec' || view !== 'single' || study.all) $('lab-run-status').hidden = true;
        if (study.kind === 'own') await showOwn(study, view, hooks, again, mine);
        else showRecordings(study, view, hooks, again);
        hooks.changed();
    }

    // The key names the view too: a picker's callback redraws the view it was built in.
    function setPickers(key, nodes) {
        if (drawnPickers === key) return;
        drawnPickers = key;
        $('lab-pickers').replaceChildren(...nodes);
    }

    // The picked window among `windows`, else the first; remembered with the picked run per study.
    const pickedWindow = (study, windows) => {
        const chosen = sel.own[study.key] || {};
        return windows.includes(chosen.window) ? chosen.window : windows[0];
    };
    const windowPicker = (study, windows, window_, again) => segmented('Window (MHz)', windows.map((w) => [String(w), String(w)]), String(window_),
        (v) => { sel.own[study.key] = { window: Number(v) }; again(); });

    async function showOwnClaims(study, view, again, mine) {
        viewHelp(view === 'case'
            ? 'The repeated runs of one drive_freq window of the lab’s own MATLAB BayesianESR (not NVision SBED): its claimed σ over the run, against the spread of the runs and the article’s mean curve, and its calibration and detection-aligned numbers.'
            : 'Every drive_freq window of one folder of runs of the lab’s own MATLAB BayesianESR (not NVision SBED): the search cost against Eq. search-cost, the information per measurement after each run’s own detection against the sweep rate, and the claimed σ against the scatter of repeated runs.');
        let data;
        try {
            data = await labStudyData(study.name);
        } catch (err) {
            if (mine === token) {
                setPickers('none', []);
                body(`error|${study.key}|${err.message}`, (host) => { host.innerHTML = `<p class="notice-amber">Lab "${esc(study.name)}" failed to load: ${esc(err.message)}</p>`; });
            }
            return;
        }
        if (mine !== token) return;
        const windows = data.windows.map((w) => w.window_mhz).sort((a, b) => a - b);
        const window_ = pickedWindow(study, windows);
        if ((sel.own[study.key] || {}).window !== window_) sel.own[study.key] = { window: window_ };
        save();
        setPickers(`own|${view}|${study.key}|${window_}`, [windowPicker(study, windows, window_, again)]);
        const draw = view === 'case' ? renderLabCase : renderLabAcross;
        body(`${view}|${study.key}|${window_}`, (host) => draw(host, study.name, window_));
    }

    async function showOwn(study, view, hooks, again, mine) {
        getJson('lab-study-folders').then((folders) => {
            if (mine === token) $('lab-source').textContent = `Source: ${folders[study.name]}`;
        }).catch((err) => { if (mine === token) $('lab-source').textContent = `Source folder unavailable: ${err.message}`; });
        if (view !== 'single') {
            await showOwnClaims(study, view, again, mine);
            return;
        }
        viewHelp('One run of the lab’s own MATLAB BayesianESR (not NVision SBED), replayed from its saved file.');
        if (!cache.has(`lab-run-index?name=${encodeURIComponent(study.name)}`)) {
            setPickers('loading', []);
            body(`loading|${study.key}`, (host) => { host.innerHTML = '<p class="empty-state">Listing the runs (reads every run file once, a few seconds)…</p>'; });
        }
        let index;
        try {
            index = await getJson(`lab-run-index?name=${encodeURIComponent(study.name)}`);
        } catch (err) {
            if (mine === token) body(`error|${study.key}`, (host) => { host.innerHTML = `<p class="notice-amber">Could not list the runs: ${esc(err.message)}</p>`; });
            return;
        }
        if (mine !== token) return;
        if (!index.length) {
            setPickers('none', []);
            body(`noruns|${study.key}`, (host) => { host.innerHTML = '<p class="empty-state">This study has statistics but no run files, so there is no single run to show.</p>'; });
            return;
        }
        const windows = [...new Set(index.map((r) => r.window_mhz))].sort((a, b) => a - b);
        const chosen = sel.own[study.key] || {};
        const window_ = pickedWindow(study, windows);
        const runs = index.filter((r) => r.window_mhz === window_).map((r) => r.file).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
        const file = runs.includes(chosen.file) ? chosen.file : runs[0];
        sel.own[study.key] = { window: window_, file };
        save();
        setPickers(`own|single|${study.key}|${window_}|${file}`, [
            windowPicker(study, windows, window_, again),
            dropdown('Run', runs.map((r) => [r, r.replace(/\.mat$/, '')]), file, (v) => { sel.own[study.key] = { window: window_, file: v }; again(); }, true),
        ]);
        body(`run|${study.key}|${file}`, async (host) => {
            host.innerHTML = '<div data-replay></div><div data-sigma><p class="empty-state">Loading…</p></div>';
            const sigma = host.querySelector('[data-sigma]');
            try {
                const data = await labStudyData(study.name);
                await ensurePlotly();
                if (!host.isConnected) return;
                renderLabReplay(host.querySelector('[data-replay]'), study.name, data.reference_mhz, file);
                renderLabRunSigma(sigma, data, window_, file);
            } catch (err) {
                sigma.innerHTML = `<p class="notice-amber">Run failed to load: ${esc(err.message)}</p>`;
            }
        });
    }

    function showRecordings(study, view, hooks, again) {
        $('lab-source').textContent = study.all ? '' : `Source: ${study.source || 'files run with nv matlab-run'}${study.folder === '.' ? '' : ` / ${study.folder}`}`;
        const folder = study.all ? null : { source: study.source, folder: study.folder };
        const names = [...study.files.keys()].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
        const chosen = sel.rec[study.key] || {};
        const file = names.includes(chosen.file) ? chosen.file : (names[0] ?? null);
        const entry = file === null ? null : study.files.get(file);
        const sweeps = entry === null ? [] : [...SWEEP_NOISES, ...[...entry.noises].filter((n) => !SWEEP_NOISES.some(([v]) => v === n)).map((n) => [n, n])]
            .filter(([v]) => entry.noises.has(v));
        const noise = entry === null ? null : (entry.noises.has(chosen.noise) ? chosen.noise : sweeps[0][0]);
        if (entry !== null) sel.rec[study.key] = { file, noise };
        save();
        const filePicker = () => dropdown('File', names.map((n) => [n, n]), file, (v) => { sel.rec[study.key] = { file: v, noise }; again(); }, true);
        // This case and Across cases compare all sweeps with the even ones, so only Single run picks between them.
        setPickers(entry === null ? 'none' : `rec|${view}|${noise}|${study.key}|${file}`, entry === null ? [] : [
            filePicker(),
            ...(view === 'single' ? [segmented('Sweeps', sweeps, noise, (v) => { sel.rec[study.key] = { file, noise: v }; again(); })] : []),
        ]);
        if (view === 'across') {
            viewHelp('Every raw ESR recording of the folder run through SBED, its claimed σ checked against a fit of sweeps it never saw.');
            body(`across|${study.key}|${file}`, (host) => renderLabSweeps(host, folder, file));
            return;
        }
        if (view === 'case') {
            viewHelp('How SBED’s claimed σ changes over the run of the picked recording, against fits of its sweeps.');
            body(`case|${study.key}|${file}`, (host) => {
                if (entry === null) host.innerHTML = '<p class="empty-state">No single runs are saved for these recordings: see Across cases.</p>';
                else renderLabFileSigma(host, folder, file);
            });
            return;
        }
        if (entry === null) {
            viewHelp('One recording’s SBED run, replayed.');
            body(`norec|${study.key}`, (host) => { host.innerHTML = '<p class="empty-state">No single runs are saved for these recordings: see Across cases.</p>'; });
            return;
        }
        $('lab-view').style.display = 'none';
        hooks.showRun(true);
        hooks.showRecordingRun(entry.generator, noise);
    }

    // What "Add to compare" adds: {case} for the picked window of the lab's own runs, else {why}.
    function currentCase() {
        const key = sel.study || '';
        if (!key.startsWith('own:')) return { why: 'Recorded-sweep runs can’t be compared yet.' };
        const chosen = sel.own[key];
        return chosen && Number.isFinite(chosen.window)
            ? { case: { kind: 'lab', study: key.slice('own:'.length), window: chosen.window } }
            : { why: 'The study is still loading.' };
    }

    window.NVLab = {
        show,
        currentCase,
        current: () => sel.study,
        select: (key) => { if (key) sel.study = key; },
        leave: () => { token += 1; },
    };
})();
