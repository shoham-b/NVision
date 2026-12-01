"""Shared CLI option definitions using Typer Annotated types."""

from typing import Annotated

import typer

RepeatsOption = Annotated[
    int,
    typer.Option(
        "--repeats",
        rich_help_panel="Budget",
        help="Number of simulation repeats per scenario",
    ),
]

LocMaxStepsOption = Annotated[
    int,
    typer.Option(
        "--loc-max-steps",
        rich_help_panel="Budget",
        help="Max steps for Bayesian locator measurement loop",
    ),
]

LocTimeoutOption = Annotated[
    int,
    typer.Option(
        "--loc-timeout",
        rich_help_panel="Budget",
        help="Timeout in seconds for a single locator run",
    ),
]

NoCacheOption = Annotated[
    bool,
    typer.Option(
        "--no-cache",
        rich_help_panel="Cache",
        help="Disable caching for this run",
    ),
]

PurgeOption = Annotated[
    bool,
    typer.Option(
        "--purge/--no-purge",
        rich_help_panel="Cache",
        help=(
            "Delete existing cache entries (and their on-disk plot artifacts) for every "
            "combination this run is about to touch, before any task starts. Unlike "
            "--no-cache, which only bypasses reading old entries and leaves them on disk, "
            "--purge actually removes them first -- use it to guarantee a truly clean slate "
            "instead of stale entries lingering under a combination the new run also writes."
        ),
    ),
]

DryRunOption = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        rich_help_panel="Cache",
        help="Do not write results to cache",
    ),
]

RunnersOption = Annotated[
    int,
    typer.Option(
        "--runners",
        rich_help_panel="Machine and output",
        min=1,
        help="Number of runner processes (use 1 for sequential execution).",
    ),
]

ShardIndexOption = Annotated[
    int | None,
    typer.Option(
        "--shard-index",
        rich_help_panel="Machine and output",
        help="0-based index of this shard, for splitting one run across multiple hosts/pods. "
        "Falls back to the CLOUD_RUN_TASK_INDEX env var when unset.",
    ),
]

ShardCountOption = Annotated[
    int | None,
    typer.Option(
        "--shard-count",
        rich_help_panel="Machine and output",
        help="Total number of shards this run is hyperfine_shift across. "
        "Falls back to the CLOUD_RUN_TASK_COUNT env var when unset.",
    ),
]

OpenBrowserOption = Annotated[
    bool,
    typer.Option(
        "--open/--no-open",
        rich_help_panel="Machine and output",
        help="Start the results server (and open it in a browser) as soon as the run starts, "
        "so progress can be watched live instead of only after it finishes.",
    ),
]


NoProgressOption = Annotated[
    bool,
    typer.Option(
        "--no-progress",
        rich_help_panel="Machine and output",
        help="Disable progress bars / Rich progress UI",
    ),
]

RetryFailedOption = Annotated[
    bool,
    typer.Option(
        "--retry-failed",
        rich_help_panel="Resume",
        help=(
            "Only re-run combinations that failed with MemoryError in the most recent log. "
            "When combined with a group command, restricts to failures within that group."
        ),
    ),
]

ResumeOption = Annotated[
    bool,
    typer.Option(
        "--resume",
        rich_help_panel="Resume",
        help=(
            "Resume the latest recorded run (see `nv runs`): reuses cached results for every combination in "
            "its stop/resume chain, continuing partial repeats; other combinations run fresh. "
            "Pick a different run with --resume-run, or by time with --resume-since."
        ),
    ),
]

ResumeSinceOption = Annotated[
    str | None,
    typer.Option(
        "--resume-since",
        rich_help_panel="Resume",
        help=(
            "Implies --resume, and additionally reuses every combination whose cached results were "
            "written at or after this local time (ISO, e.g. '2026-10-20 20:00' or '2026-10-20'). "
            "Use it to pick up a run whose chain was not recorded."
        ),
    ),
]

ResumeRunOption = Annotated[
    str | None,
    typer.Option(
        "--resume-run",
        rich_help_panel="Resume",
        help=(
            "Implies --resume, continuing a specific earlier run instead of the latest. Takes an id from "
            "`nv runs`, an id prefix, 'latest', or '~N' (N-th last run)."
        ),
    ),
]
