from __future__ import annotations

# Commands are loaded on demand (nvision.cli.app_instance.LazyGroup): importing every command module here would load
# numba, scipy and the SMC belief before `nv --help` could answer.
from nvision.cli.main import app


def main() -> None:
    """Run the Typer CLI."""
    from dotenv import load_dotenv

    # Load environment variables from .env
    load_dotenv()
    app()


__all__ = ["app", "main"]

if __name__ == "__main__":  # pragma: no cover
    main()
