"""Module execution entrypoint for `python3 -m wetblue_tanning_batch`."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from wetblue_tanning_batch.cli import main


def resolve_cli_args(argv: Sequence[str] | None = None) -> list[str]:
    """Normalize command-line arguments passed to the module runner."""
    if argv is not None:
        return list(argv)
    return list(sys.argv[1:])


def run_module_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the package CLI with explicit error handling and exit status."""
    args = resolve_cli_args(argv)
    if not args and os.environ.get("WETBLUE_DEFAULT_CMD"):
        args = [os.environ["WETBLUE_DEFAULT_CMD"]]
    try:
        return main(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        sys.stderr.write(f"wetblue_tanning_batch fatal error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(run_module_cli())
