"""Recognize experimental projects by paths alone."""

import json
from pathlib import Path

FOLDERS = (
    "data_tsv_files",
    "data_tsv_files/only_p",
    "data_tsv_files/only_s",
    "data_tsv_files_p",
    "data_tsv_files_s",
)


def inventory(root: Path) -> tuple[dict[str, Path], Path | None]:
    """Index visible regular exports without descending into unrelated directories."""
    files = {}
    missing = []
    for group in ("DDS", "calibrazione"):
        base = root / group / "uw_data"
        found = _exports(base)
        files.update({p.relative_to(root).as_posix(): p for p in found})
        if not base.is_dir():
            missing.append(f"Manca {group}/uw_data")
        elif not found:
            missing.append(
                f"{group}/uw_data: manca *.bscan.tsv in {', '.join(FOLDERS)}"
            )
    if not files:
        raise ValueError(". ".join(missing))
    mechanical = root / "DDS" / "mechanical_data" / f"{root.name}_data_rp"
    return files, mechanical if mechanical.is_file() else None


def _exports(base: Path) -> list[Path]:
    return [
        p
        for folder in FOLDERS
        for p in sorted((base / folder).glob("*.bscan.tsv"))
        if not p.name.startswith(".") and p.is_file()
    ]


def acquisition_timing(document: dict, project: str, source: str) -> dict | None:
    """Resolve explicit per-export settings without deriving delays from PRF."""
    if document.get("project") != project:
        return None
    local = document["acquisitions"].get(source)
    if local is None:
        return None
    return document["synchronization"] | local


def resolve_timing(
    path: Path,
    settings: dict,
    *,
    document: dict | None = None,
    index: int | None = None,
) -> dict | None:
    """Use a project profile for every matching file, independent of list order."""
    if document is None:
        profile = (
            Path(__file__).resolve().parents[2] / "configs/inspection/dds_project.json"
        )
        document = json.loads(profile.read_text()) if profile.exists() else {}
    path = path.resolve()
    for root in path.parents:
        if root.name == document.get("project"):
            local = acquisition_timing(
                document, root.name, path.relative_to(root).as_posix()
            )
            if local is None and settings:
                raise ValueError(f"Missing timing for {path.name}")
            return local
    if not settings:
        return None
    local = dict(settings)
    if index is not None:
        local.setdefault("trigger_pair", index)
    return local
