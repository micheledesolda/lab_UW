"""Dispatch both reference validation entry points."""

import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run reference validation or the coupled PZT block workflow."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["pzt-block"]:
        from .pzt_block import main as run_pzt_block

        return run_pzt_block(arguments[1:])

    from .cli import main as run_reference

    return run_reference(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
