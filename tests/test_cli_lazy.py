"""The ``nv`` root lists commands without importing them (nvision.cli.app_instance.LazyGroup)."""

from __future__ import annotations

import importlib
import subprocess
import sys

import typer

from nvision.cli.app_instance import COMMANDS, app


def _all_commands() -> dict[str, object]:
    for module, _panel, _short in COMMANDS.values():
        importlib.import_module(module)
    import nvision.cli.main  # noqa: F401  (the root callback)

    return typer.main.get_command(app).commands


def test_commands_table_matches_the_registered_commands():
    """Every registered command is in COMMANDS under the module that registers it, with its real description."""
    real = _all_commands()
    assert sorted(real) == sorted(COMMANDS), "COMMANDS and the registered commands differ"
    for name, (_module, _panel, short) in COMMANDS.items():
        first_line = (real[name].help or "").strip().splitlines()[0]
        assert first_line == short, f"{name}: COMMANDS says {short!r}, the command's docstring says {first_line!r}"


def test_top_level_help_loads_no_command_module():
    """`nv --help` answers from COMMANDS: no command module, and none of numba, scipy or the SMC belief, is imported."""
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from nvision.__main__ import app\n"
        "result = CliRunner().invoke(app, ['--help'])\n"
        "assert result.exit_code == 0, result.output\n"
        "assert 'status' in result.output and 'Run simulations' in result.output\n"
        "heavy = [m for m in ('numba', 'scipy', 'nvision.belief', 'nvision.cli.run', 'nvision.cli.cache_cmd')"
        " if m in sys.modules]\n"
        "print(heavy)\n"
        "assert not heavy, heavy\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_a_command_loads_when_invoked():
    """`nv runs --help` imports the module that registers `runs` (checked in a fresh process, unlike the stand-in)."""
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from nvision.__main__ import app\n"
        "assert 'nvision.cli.runs_cmd' not in sys.modules\n"
        "result = CliRunner().invoke(app, ['runs', '--help'])\n"
        "assert result.exit_code == 0, result.output\n"
        "assert 'nvision.cli.runs_cmd' in sys.modules\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_unknown_command_is_an_error():
    from typer.testing import CliRunner

    from nvision.__main__ import app as root

    result = CliRunner().invoke(root, ["no-such-command"])
    assert result.exit_code != 0
    assert "No such command" in result.output
