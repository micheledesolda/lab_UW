"""Inspect ultrasound acquisitions using a JSON control file."""


def main() -> int:
    """Run the standalone inspection workflow."""
    from lab_uw.workflows.inspection_files import main as inspect

    return inspect()


if __name__ == "__main__":
    raise SystemExit(main())
