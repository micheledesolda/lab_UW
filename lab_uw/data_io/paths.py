"""Locate experiment data and create output directories."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

PathLike = str | Path


@dataclass(frozen=True)
class ProjectPaths:
    base_dir: Path

    @classmethod
    def from_base(cls, base_dir: PathLike | None = None) -> ProjectPaths:
        """Resolve the explicit base, LAB_UW_BASE or the cwd parent."""
        if base_dir is None:
            base_dir = os.getenv("LAB_UW_BASE") or Path.cwd().parent
        return cls(Path(base_dir).expanduser().resolve())

    def machine_root(self, machine: str) -> Path:
        return self.base_dir / f"experiments_{machine}"

    def experiment_root(self, machine: str, experiment: str) -> Path:
        return self.machine_root(machine) / experiment

    def data_dir(self, machine: str, experiment: str, rel: PathLike) -> Path:
        return self.experiment_root(machine, experiment) / Path(rel)

    def analysis_root(self, machine: str, experiment: str) -> Path:
        return self.experiment_root(machine, experiment) / "data_analysis"

    def images_root(self, machine: str, experiment: str) -> Path:
        return self.experiment_root(machine, experiment) / "standard_images"

    def ensure_dirs(self, *paths: PathLike) -> list[Path]:
        out: list[Path] = []
        for value in paths:
            path = Path(value)
            path.mkdir(parents=True, exist_ok=True)
            out.append(path)
        return out

    def list_files(
        self,
        folder: PathLike,
        glob: str = "*",
        exts: Optional[Sequence[str]] = None,
    ) -> list[Path]:
        folder = Path(folder)
        if not folder.exists():
            raise FileNotFoundError(f"Directory not found: {folder}")
        items = sorted(folder.glob(glob))
        files = [p for p in items if p.is_file()]
        if exts:
            exts_lc = {e.lower() for e in exts}
            files = [p for p in files if p.suffix.lower() in exts_lc]
        return files


def acquisition_stem(path: Path) -> str:
    """Strip known file format suffixes while retaining acquisition identifiers."""
    stem = Path(path.name)
    if stem.suffix.lower() not in {".tsv", ".txt", ".h5", ".hdf5"}:
        return stem.name
    stem = stem.with_suffix("")
    return stem.stem if stem.suffix.lower() == ".bscan" else stem.name
