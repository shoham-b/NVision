# ClaimSummary

The top of Across cases: a data line, then one small chart per article claim, all on the same axes. It answers "which claim holds, and where does one break?" before the reader scrolls to the full figures.

**Markup.**
- Data line: `<div class="claims-health">` holding `.health-chip` spans (counts, runs per locator, physics fingerprint in `code`, dates). A stale or partial state is a `.health-chip.health-chip-warn`, written once here instead of on every card.
- Heading: `h3.claims-part` ("Summary: measured ÷ article, by window", with a `HelpIcon`), then `p.claims-legend` with one `<span><i></i>value</span>` per SNR and an `i.open` for open points.
- Grid: `<div class="claims-summary">`, auto-filling columns at least 300px wide.
- Card: `div.summary-card` (add `is-link` plus `data-target`, `tabindex="0"` and `role="link"` when it scrolls to a full figure): `h4` title, `p.summary-claim` (the claim in one sentence), `div.summary-plot` (210px Plotly chart), `p.summary-foot` (use cases counted, what was left out and why).
- A claim with no data shows `div.summary-stale` inside the card in place of the chart: a bold state ("Needs a re-run") and the reason.

**Chart rules.**
- x is always the window W/Γ on a log axis; y is measured ÷ the article's prediction (or the article's own quantity, such as % of the data limit or % of runs within k σ̂).
- The article's value is a dashed `slate-500` line. A bound gets a `red-50` region below it (forbidden). No "agreement" band: a tolerance the article does not state is not drawn.
- One point per use case, coloured by SNR with `series-*` in slot order; filled when final, open when not (not linear, not gated, fewer runs). Open points stay out of the medians in the footer.
- Label the SNR legend "SNR = C/σ" (the article's SNR, C = `contrast_total` / 2).

**Tokens.** Card: `surface`, 1px `slate-200`, `radius-lg`; hover/focus border `primary`. Chips: `slate-100` on `slate-700`; warning chips `amber-50`, `amber-800`, 1px `amber-200`. Stale state: `amber-50`, dashed `amber-200`, `amber-800`.

Hand-written from `static/styles.css` (`.claims-*`, `.health-chip*`, `.summary-*`) and `static/article-view.js` (`drawHealth`, `drawSummary`).
