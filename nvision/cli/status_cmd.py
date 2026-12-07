"""``nv status``: where the latest (or a chosen) recorded run stands, read-only.

It reads the run history and the cache pointers (``achieved_repeats``), like ``nv runs`` and ``nv cache progress``,
so it is safe while ``nv run`` / ``nv groups`` is still writing. ``--json`` prints the same summary for scripts and
agents. No estimate of the time left is given: a run that reuses cached repeats (``--resume``, or a combination
already done) makes its rate unknowable from the cache alone.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from nvision.cli.app_instance import app

# A run whose log was written to less than this many seconds ago is taken to be still running.
RUNNING_IDLE_S = 120.0
# Rows of the "still below target" table.
MAX_BEHIND_ROWS = 15

Combo = tuple[str, str, str]


def summarize_run(
    run: dict[str, Any],
    *,
    started: list[Combo],
    achieved: dict[Combo, int],
    planned: list[Combo] | None,
    log_age_s: float | None,
    now_utc: datetime,
) -> dict[str, Any]:
    """The status of one recorded run as a plain dict (the ``--json`` output).

    ``run``: a run-history entry (``nvision.cli.run_history``). ``started``: the combinations it started, from the
    history once it ended or from its log while it runs. ``achieved``: repeats in the cache per combination.
    ``planned``: every combination of its run group, or None when it ran without one; the history does not record
    filters, so a filtered run plans fewer than this. ``log_age_s``: seconds since its log was written, None when
    the log is gone.
    """
    target = int(run["repeats"])
    started_at = datetime.strptime(run["started_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    # Progress is over what the run is for: its group's combinations when it has one (a combination it skipped
    # because the cache already held it counts as done), else the combinations it started.
    scope = list(planned) if planned is not None else list(started)
    per_combo = [(c, achieved.get(c, 0)) for c in scope]
    done = [c for c, a in per_combo if a >= target]
    partial = [c for c, a in per_combo if 0 < a < target]
    behind = sorted(((c, a) for c, a in per_combo if a < target), key=lambda ca: (ca[1], ca[0]))
    running = run["started"] is None and log_age_s is not None and log_age_s < RUNNING_IDLE_S
    out: dict[str, Any] = {
        "id": run["id"],
        "group": run["group"],
        "started_at_utc": run["started_at"],
        "elapsed_s": round((now_utc - started_at).total_seconds()),
        "running": running,
        "log": run["log"],
        "log_age_s": None if log_age_s is None else round(log_age_s),
        "resumed_from": run["resumed_from"],
        "repeats_per_combination": target,
        "scope": "group" if planned is not None else "started",
        "combinations": {
            "total": len(scope),
            "done": len(done),
            "partial": len(partial),
            "missing": len(scope) - len(done) - len(partial),
            "executed_by_this_run": len(started),
        },
        # Repeats count up to the target per combination: a combination cached beyond it does not hide another's gap.
        "repeats": {"done": sum(min(a, target) for _c, a in per_combo), "target": target * len(scope)},
        "below_target": [{"generator": g, "noise": n, "strategy": s, "repeats": a} for (g, n, s), a in behind],
    }
    if planned is not None:
        out["scope_note"] = "every combination of the run group; filters given to the run are not recorded"
    return out


def _format_age(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


@app.command("status")
def status(
    run_ref: Annotated[
        str,
        typer.Option("--run", help="Which run: latest (default), ~N for the N-th last, or an id or id prefix."),
    ] = "latest",
    out: Annotated[
        Path | None, typer.Option("--out", help="Artifacts directory (default: the repo's artifacts/).")
    ] = None,
    logs_root: Annotated[
        Path | None, typer.Option("--logs-root", help="Run logs directory (default: the repo's logs/, as for nv run).")
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the summary as JSON (for scripts and agents).")
    ] = False,
) -> None:
    """Show where the latest run stands: combinations started, repeats done, and whether it is running."""
    from rich.console import Console
    from rich.table import Table

    from nvision.cache import CacheBridge
    from nvision.cli import run_history
    from nvision.cli.serve import _default_port_for_dir, _port_is_open
    from nvision.sim import run_groups
    from nvision.tools.paths import ARTIFACTS_ROOT, LOGS_ROOT

    root = out or ARTIFACTS_ROOT
    console = Console(stderr=json_output)
    bridge = CacheBridge(root / "cache")
    spinner = console.status("Reading the cache (tens of seconds on a large one)...")
    spinner.start()
    try:
        runs = run_history.load_runs(bridge.nv_center)
        # Repeats in the cache per combination (the most of any generation of it).
        achieved: dict[Combo, int] = {}
        for c in bridge.list_combinations():
            key = (c["generator"], c["noise"], c["strategy"])
            achieved[key] = max(achieved.get(key, 0), int(c["repeats"]))
    finally:
        spinner.stop()
        bridge.close()
    if not runs:
        typer.echo("No runs recorded yet (runs are recorded from the next `nv run` / `nv groups`).", err=True)
        raise typer.Exit(1)
    try:
        run = run_history.find_run(runs, run_ref)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc

    log_path = (logs_root or LOGS_ROOT) / run["log"]
    log_age_s = time.time() - log_path.stat().st_mtime if log_path.exists() else None
    if run["started"] is not None:
        started = [tuple(c) for c in run["started"]]
    elif log_path.exists():
        started = sorted(run_history.parse_started_combos_from_log(log_path))
    else:
        started = []
    planned = None
    if run["group"]:
        try:
            planned = run_groups.get_run_group(run["group"]).combinations()
        except KeyError:
            planned = None
    summary = summarize_run(
        run, started=started, achieved=achieved, planned=planned, log_age_s=log_age_s, now_utc=datetime.now(tz=UTC)
    )
    port = _default_port_for_dir(root)
    summary["server"] = {"url": f"http://localhost:{port}", "up": _port_is_open(port)}

    if json_output:
        typer.echo(json.dumps(summary, indent=2))
        return

    c, r = summary["combinations"], summary["repeats"]
    state = "[green]running[/green]" if summary["running"] else "not running"
    if not summary["running"] and run["started"] is None and log_age_s is not None:
        state += f" (log idle for {_format_age(log_age_s)})"
    console.print(
        f"[bold]Run {summary['id']}[/bold] | group {summary['group'] or '-'} | "
        f"started {_format_age(summary['elapsed_s'])} ago | {state}"
    )
    where = f"the {summary['group']} group" if summary["scope"] == "group" else "the combinations this run started"
    pct = 100.0 * r["done"] / r["target"] if r["target"] else 0.0
    console.print(
        f"Combinations of {where}: {c['total']} | done {c['done']} | partial {c['partial']} | missing {c['missing']} "
        f"(target {summary['repeats_per_combination']} repeats each)."
    )
    console.print(f"Repeats: {r['done']} / {r['target']} ({pct:.0f} %). This run executed {c['executed_by_this_run']}.")
    if summary["below_target"]:
        table = Table(title=f"Below target: {len(summary['below_target'])}, fewest repeats first")
        for col in ("Generator", "Noise", "Strategy", "Repeats"):
            table.add_column(col, justify="right" if col == "Repeats" else "left", overflow="fold")
        for row in summary["below_target"][:MAX_BEHIND_ROWS]:
            table.add_row(row["generator"], row["noise"], row["strategy"], str(row["repeats"]))
        console.print(table)
        if len(summary["below_target"]) > MAX_BEHIND_ROWS:
            console.print(
                f"[dim]... and {len(summary['below_target']) - MAX_BEHIND_ROWS} more (--json lists all).[/dim]"
            )
    server = summary["server"]
    console.print(
        f"Results: {server['url']} (nv serve is {'up' if server['up'] else 'not running; start it with `nv serve`'})."
    )
