"""The ``nv`` Typer app, with commands loaded only when they run.

Every command module registers itself on ``app`` when it is imported, and importing one pulls in numba, scipy and
the SMC belief. ``LazyGroup`` lists the commands from ``COMMANDS`` instead, so ``nv --help`` (and a typo) answers in
well under a second; a command's module is imported only when that command is invoked or its own ``--help`` is asked
for. ``tests/test_cli_lazy.py`` checks that ``COMMANDS`` names every registered command with its real description.
"""

from __future__ import annotations

import importlib
from typing import Any

import typer
from typer.core import TyperCommand, TyperGroup

# Top-level help panels, in the order the help shows them.
PANEL_RUN = "Run simulations"
PANEL_LOOK = "Look at results"
PANEL_LAB = "Lab data"
PANEL_CACHE = "Cache and metrics"

# name -> (module that registers it, help panel, one-line description = the first line of the command's docstring)
COMMANDS: dict[str, tuple[str, str, str]] = {
    "run": (
        "nvision.cli.run",
        PANEL_RUN,
        "Run simulations: a run group or the filtered scenario grid, cached as they finish.",
    ),
    "run-single": ("nvision.cli.groups_cmd", PANEL_RUN, "Run a single (generator, noise, strategy) combination."),
    "groups": (
        "nvision.cli.groups_cmd",
        PANEL_RUN,
        "Run preset simulation groups (see nvision.sim.run_groups.RunGroup).",
    ),
    "run-all": (
        "nvision.cli.groups_cmd",
        PANEL_RUN,
        "Run all experiments (alias for ``nvision groups run voigt-grid``).",
    ),
    "demo": ("nvision.cli.demo", PANEL_RUN, "Quick demo to validate improvements - fast, focused, visual."),
    "beta": (
        "nvision.cli.demo",
        PANEL_RUN,
        "Beta testing command - runs like demo but uses beta_artifacts by default.",
    ),
    "status": (
        "nvision.cli.status_cmd",
        PANEL_LOOK,
        "Show where the latest run stands: combinations started, repeats done, and whether it is running.",
    ),
    "runs": (
        "nvision.cli.runs_cmd",
        PANEL_LOOK,
        "List recorded runs (newest first) with their ids, for ``--resume-run <id>``.",
    ),
    "serve": (
        "nvision.cli.serve",
        PANEL_LOOK,
        "Start a local API server for viewing NVision results, live from the cache.",
    ),
    "serve-stop": ("nvision.cli.serve", PANEL_LOOK, "Stop a running background server."),
    "render": ("nvision.cli.render", PANEL_LOOK, "Render reports and graphs from cache without running simulations."),
    "graphs": (
        "nvision.cli.graphs_cmd",
        PANEL_LOOK,
        "Build the graphs still queued in DIRECTORY, then archive the completed combinations.",
    ),
    "compare": (
        "nvision.cli.compare_cmd",
        PANEL_LOOK,
        "Compare every locator on the same footing: calibration, final accuracy and dip detection.",
    ),
    "matlab": (
        "nvision.cli.matlab_cmd",
        PANEL_LAB,
        "Add the lab's MATLAB data (a Drive link or a local path) and show it in ``nv serve``.",
    ),
    "cache": ("nvision.cli.cache_cmd", PANEL_CACHE, "Manage simulation cache."),
    "metrics": ("nvision.cli.metrics_cmd", PANEL_CACHE, "Metric utilities."),
}


class LazyGroup(TyperGroup):
    """Lists ``COMMANDS`` without importing them; imports a command's module when it is resolved to run."""

    # Typer bundles its own Click (``typer._click``), so contexts and commands are typed loosely here.
    def list_commands(self, ctx: Any) -> list[str]:
        return list(COMMANDS)

    def get_command(self, ctx: Any, cmd_name: str) -> Any:
        # Already registered (its module was imported): the real command costs nothing more.
        if cmd_name in self.commands:
            return self.commands[cmd_name]
        entry = COMMANDS.get(cmd_name)
        if entry is None:
            return None
        _module, panel, short = entry
        # A stand-in for the help listing; ``resolve_command`` swaps in the real one before anything runs.
        return TyperCommand(cmd_name, help=short, short_help=short, rich_help_panel=panel)

    def resolve_command(self, ctx: Any, args: list[str]) -> tuple[str | None, Any, list[str]]:
        name = str(args[0]) if args else None
        if name in COMMANDS and name not in self.commands:
            self.commands[name] = _load(name)
        return super().resolve_command(ctx, args)


def _load(name: str) -> Any:
    """Import the module that registers ``name`` on ``app`` and return its Click command."""
    importlib.import_module(COMMANDS[name][0])
    command = typer.main.get_command(app)
    if name not in getattr(command, "commands", {}):
        raise RuntimeError(
            f"{COMMANDS[name][0]} did not register the command {name!r} (see COMMANDS in app_instance.py)"
        )
    return command.commands[name]


# Centralized Typer app instance to avoid circular imports between main.py and subcommands.
app = typer.Typer(
    cls=LazyGroup,
    help="NVision: run locator simulations, then look at the results (`nv serve`). `nv <command> --help` for details.",
    pretty_exceptions_show_locals=False,
)
