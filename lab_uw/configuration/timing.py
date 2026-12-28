"""Resolve inspection synchronization settings and their input file."""

from pathlib import Path


def inspection_timing(
    document: dict, directory: Path
) -> tuple[Path | None, dict | None]:
    """Take optional mechanical settings from an inspection control document."""
    if not isinstance(document, dict):
        raise ValueError("inspection configuration must be a JSON object")
    mechanical = document.pop("mechanical", None)
    synchronization = document.pop("synchronization", None)
    if mechanical is None:
        return None, None
    file = (directory / Path(mechanical["file"]).expanduser()).resolve()
    if not isinstance(synchronization, dict) or "tolerance_s" not in synchronization:
        raise ValueError("Mechanical inspection needs an explicit timing tolerance")
    return file, synchronization
