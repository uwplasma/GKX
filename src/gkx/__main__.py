"""``gkx`` and ``python -m gkx``: run the command line, or say why it cannot start."""

import sys


def main() -> int:
    """Run one command; ``gkx doctor`` reports even when JAX cannot be imported."""

    try:
        from gkx.cli import main as run
    except Exception:
        if sys.argv[1:2] != ["doctor"]:
            raise
        from gkx.doctor import main as run  # repeats the import and reports it
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
