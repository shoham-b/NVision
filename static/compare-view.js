// The Compare page (Data switch, app.js): up to five cases picked on Simulated or Lab, overlaid on one chart.
// A case is a lab window of the lab's own runs ({kind:'lab', study, window}) or a simulated signal and locator
// ({kind:'sim', generator, noise, strategy}). Every curve comes from /api/compare/claimed-sigma
// (nvision/metrics/compare_curves.py), the one computation for both. Needs ensurePlotly from plotly-utils.js and
// window.nvisionGeneratorAxes / nvisionNoiseSnrLabel from bootstrap.js.
(function () {
    const KEY = 'nvisionCompare';
    const MAX_CASES = 5;
    const COLORS = ['highlight-1', 'highlight-2', 'highlight-3', 'highlight-6', 'highlight-5'];
    const DASHES = ['solid', 'dash', 'dot', 'dashdot', 'longdash'];
    const METHODS = {
        'Bayesian-SBED': 'our SBED',
        'Bayesian-SBED-KnownShape': 'our SBED, shape known',
        'SimpleSweep-optimal': 'optimized sweep',
    };
    const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
    const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
    const methodLabel = (strategy) => METHODS[strategy] || strategy;
    const keyOf = (c) => (c.kind === 'lab' ? `lab|${c.study}|${c.window}` : `sim|${c.generator}|${c.noise}|${c.strategy}`);

    function validCase(c) {
        if (c && c.kind === 'lab') return typeof c.study === 'string' && Number.isFinite(c.window);
        return !!c && c.kind === 'sim' && [c.generator, c.noise, c.strategy].every((v) => typeof v === 'string' && v);
    }
    function parseCases(text) {
        const list = JSON.parse(text);
        if (!Array.isArray(list) || list.length > MAX_CASES || !list.every(validCase)) throw new Error('not a list of cases');
        return list;
    }

    let cases = [];
    let loadError = '';
    try {
        const stored = localStorage.getItem(KEY);
        if (stored) cases = parseCases(stored);
    } catch (err) {
        loadError = `The saved comparison list could not be read (${err.message}).`;
    }
    const save = () => { try { localStorage.setItem(KEY, JSON.stringify(cases)); } catch (e) { /* storage blocked: kept for this page only */ } };

    const listeners = [];
    let options = { common: true, unit: 'mhz' };
    const results = new Map();   // case key -> {data} | {error} | {promise}
    let host = null;
    let drawToken = 0;

    function title(c) {
        if (c.kind === 'lab') return `Lab · ${c.study} · ${c.window} MHz · lab’s program`;
        const parsed = window.nvisionGeneratorAxes((window.NVISION_GENERATOR_GRID_INFO || {})[c.generator]);
        const signal = parsed
            ? `${parsed.familyLabel} · ${parsed.axes.map((a) => `${a.label} ${a.value}`).join(', ')}`
            : c.generator;
        return `${signal.startsWith('Simulated') ? '' : 'Simulated · '}${signal} · ${window.nvisionNoiseSnrLabel(c.noise) || c.noise} · ${methodLabel(c.strategy)}`;
    }

    // What limits comparing this case. `first` is the first loaded case's data, the one the others are checked against.
    function limits(c, data, first) {
        const out = [];
        if (c.kind === 'lab') out.push('no known true dip position');
        else out.push('simulated: dip position known, differs between runs');
        out.push(`${data.n_runs} runs`);
        out.push(data.shortest_run === data.longest_run
            ? `${data.longest_run} measurements`
            : `line ends at ${data.shortest_run} measurements, where the first run stopped (longest ${data.longest_run})`);
        if (c.strategy === 'Bayesian-SBED-KnownShape') out.push('starts with the true contrast and linewidth (within 1%)');
        if (c.strategy === 'SimpleSweep-optimal') out.push('sweep step was chosen for its full run length');
        if (first && first !== data) {
            const differs = (a, b) => a != null && b != null && Math.abs(a - b) > 1e-3 * Math.abs(b);
            if (differs(data.window_mhz, first.window_mhz)) out.push(`window ${+data.window_mhz.toPrecision(4)} MHz differs from the first case`);
            if (differs(data.fwhm_mhz, first.fwhm_mhz)) out.push(`linewidth ${+data.fwhm_mhz.toPrecision(3)} MHz differs from the first case`);
        }
        if (data.fwhm_unavailable) out.push(data.fwhm_unavailable);
        return out;
    }

    function load(c) {
        const key = keyOf(c);
        if (!results.has(key)) {
            const params = c.kind === 'lab'
                ? { kind: 'lab', study: c.study, window: c.window }
                : { kind: 'sim', generator: c.generator, noise: c.noise, strategy: c.strategy };
            const url = `${window.NVISION_ASSET_PREFIX || ''}api/compare/claimed-sigma?${new URLSearchParams(params)}`;
            const entry = {};
            entry.promise = fetch(url, { cache: 'no-store' }).then(async (r) => {
                const body = await r.json().catch(() => ({}));
                if (!r.ok) throw new Error(body.detail === 'Not Found' ? 'this server has no comparison data yet: restart nv serve' : body.detail || `HTTP ${r.status}`);
                entry.data = body;
            }).catch((err) => { entry.error = err.message; });
            results.set(key, entry);
        }
        return results.get(key);
    }

    function changed() {
        save();
        listeners.forEach((f) => f());
        if (host && host.style.display !== 'none') render(host);
    }

    function add(c) {
        if (!validCase(c)) throw new Error('not a case');
        if (cases.some((d) => keyOf(d) === keyOf(c))) return 'Already in Compare.';
        if (cases.length >= MAX_CASES) return `Compare holds ${MAX_CASES} cases. Remove one first.`;
        cases.push(c);
        loadError = '';
        changed();
        return `Added. Compare now has ${cases.length}.`;
    }

    function lineSample(i) {
        const dash = { solid: '', dash: '8 4', dot: '2 3', dashdot: '8 3 2 3', longdash: '13 4' }[DASHES[i]];
        return `<svg width="30" height="10" aria-hidden="true"><line x1="0" y1="5" x2="30" y2="5" stroke="${token(COLORS[i])}" stroke-width="2.5" stroke-dasharray="${dash}"/></svg>`;
    }

    function caseList() {
        const first = cases.map((c) => results.get(keyOf(c))).find((r) => r && r.data);
        return cases.map((c, i) => {
            const r = results.get(keyOf(c)) || {};
            const detail = r.error ? `<span class="compare-tag">not on the chart: ${esc(r.error)}</span>`
                : r.data ? limits(c, r.data, first.data).map((t) => `<span class="compare-tag">${esc(t)}</span>`).join('')
                    : '<span class="compare-note">Loading…</span>';
            return `<div class="compare-case">${lineSample(i)}<div><b>${esc(title(c))}</b><br>${detail}</div>
                <button type="button" class="control-button" data-remove="${i}" aria-label="Remove ${esc(title(c))}">Remove</button></div>`;
        }).join('');
    }

    const switcher = (name, items, current) => `<span class="segmented-control" role="radiogroup" aria-label="${name}">${items.map(([v, t, off]) => `<button type="button" role="radio" aria-checked="${v === current}" class="${v === current ? 'is-active' : ''}" data-option="${name}" data-value="${v}" ${off ? 'disabled' : ''}>${esc(t)}</button>`).join('')}</span>`;

    function render(target) {
        host = target;
        if (!host.dataset.bound) {
            host.dataset.bound = '1';
            host.addEventListener('click', (e) => {
                const remove = e.target.closest('button[data-remove]');
                if (remove) { cases.splice(Number(remove.dataset.remove), 1); changed(); return; }
                const option = e.target.closest('button[data-option]');
                if (option) {
                    options = { ...options, ...(option.dataset.option === 'range' ? { common: option.dataset.value === 'common' } : { unit: option.dataset.value }) };
                    render(host);
                }
            });
        }
        const mine = ++drawToken;
        const error = loadError ? `<p class="notice-amber">${esc(loadError)}</p>` : '';
        if (!cases.length) {
            host.innerHTML = `${error}<p class="empty-state">No cases yet. On <b>Simulated</b> or <b>Lab</b>, pick one with the usual controls and press <b>Add to compare</b>.</p>`;
            return;
        }
        const entries = cases.map(load);
        const loaded = entries.map((r, i) => ({ r, i })).filter(({ r }) => r.data);
        const pending = entries.filter((r) => !r.data && !r.error);
        const allWidths = loaded.length > 0 && loaded.every(({ r }) => r.data.fwhm_mhz);
        const unit = options.unit === 'fwhm' && allWidths ? 'fwhm' : 'mhz';
        const common = loaded.length ? Math.min(...loaded.map(({ r }) => r.data.shortest_run)) : null;
        const longest = loaded.length ? Math.max(...loaded.map(({ r }) => r.data.shortest_run)) : null;
        host.innerHTML = `${error}<div>${caseList()}</div>
            <div class="control-row compare-options">
                <span class="control-label">Measurements:</span>
                ${switcher('range', [['common', common ? `First ${common} (all cases have them)` : 'Shared by all cases'], ['full', longest ? `Each line to its end (up to ${longest})` : 'Each line to its end']], options.common ? 'common' : 'full')}
                <span class="control-label">Uncertainty in:</span>
                ${switcher('unit', [['mhz', 'MHz'], ['fwhm', 'Linewidths', !allWidths]], unit)}
            </div>
            <div class="chart-card">
                <h3>Claimed uncertainty over the run <span tabindex="0" class="help-icon-visible" title="Each run’s own uncertainty of the dip position (the spread of its posterior). Line: median over the case’s runs; shade: the middle half of the runs. A line is drawn only while every run of its case is still going. In linewidths, a lab case is divided by the linewidth its program assumed and a simulated case by the true one.">?</span></h3>
                <p class="chart-claim">A lower line means a method claims more certainty, not that it is more accurate.</p>
                <div id="compare-chart" style="height:360px; width:100%;">${loaded.length ? '' : `<p class="empty-state">${pending.length ? 'Loading… a case can take a minute the first time.' : 'No case can be drawn.'}</p>`}</div>
            </div>`;
        if (pending.length) {
            Promise.race(pending.map((r) => r.promise)).then(() => { if (mine === drawToken) render(host); });
        }
        if (loaded.length) draw(loaded, unit, options.common ? common : null, mine);
    }

    async function draw(loaded, unit, cut, mine) {
        await ensurePlotly();
        const div = document.getElementById('compare-chart');
        if (mine !== drawToken || !div) return;
        const traces = [];
        for (const { r, i } of loaded) {
            const d = r.data, color = token(COLORS[i]), scale = unit === 'fwhm' ? 1 / d.fwhm_mhz : 1;
            const keep = d.n.map((n, j) => j).filter((j) => cut === null || d.n[j] <= cut);
            const x = keep.map((j) => d.n[j]), at = (a) => keep.map((j) => a[j] * scale);
            const group = `case${i}`;
            if (d.n_runs > 1) {
                traces.push({ x, y: at(d.q75), mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false, legendgroup: group });
                traces.push({ x, y: at(d.q25), mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: `${color}22`, hoverinfo: 'skip', showlegend: false, legendgroup: group });
            }
            traces.push({ x, y: at(d.median), mode: 'lines', line: { color, width: 2.5, dash: DASHES[i] }, name: `Case ${i + 1}`, legendgroup: group,
                hovertemplate: `${esc(title(cases[i]))}<br>%{y:.3g}<extra>Case ${i + 1}</extra>` });
        }
        div.innerHTML = '';
        Plotly.newPlot(div, traces, {
            template: 'plotly_white', margin: { t: 10, r: 15, b: 55, l: 70 }, hovermode: 'x unified', showlegend: false,
            xaxis: { title: { text: 'measurements' }, type: 'log', gridcolor: token('chart-grid') },
            yaxis: { title: { text: unit === 'fwhm' ? 'claimed uncertainty (linewidths)' : 'claimed uncertainty (MHz)' }, type: 'log', gridcolor: token('chart-grid') },
        }, { responsive: true, displaylogo: false });
    }

    window.NVCompare = {
        add,
        render,
        methodLabel,
        count: () => cases.length,
        onChange: (f) => listeners.push(f),
        // The list as the address carries it (null when empty).
        serialize: () => (cases.length ? JSON.stringify(cases) : null),
        // A list in the address wins over the remembered one.
        fromAddress: (text) => {
            if (!text) return;
            try { cases = parseCases(text); loadError = ''; save(); }
            catch (err) { loadError = `The comparison list in the address could not be read (${err.message}).`; }
            listeners.forEach((f) => f());
        },
    };
})();
