"""Record storage parameters and numerical settings for channel processing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RecordSelection:
    """All acquisition rows, with optional subsetting by increasing row index."""

    unit: str
    cache: Path
    memory_mb: float
    block_rows: int
    indices: tuple[int, ...] | None = None


@dataclass(frozen=True)
class FilterConfig:
    """Shared Butterworth cutoffs in MHz for the configured channels."""

    lower: float | None
    upper: float | None
    order: int

    def for_channel(self, name: str) -> FilterConfig:
        """Use the common filter for every named input."""
        if not name.strip():
            raise ValueError("Missing channel name")
        return self


@dataclass(frozen=True)
class SpectrumConfig:
    """Parameters defining the unnormalized complex Fourier bins."""

    limit_mhz: float | None
    remove_mean: bool
    taper: float
    padding: int
