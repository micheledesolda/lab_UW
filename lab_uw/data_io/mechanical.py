"""Read native mechanical measurements and their trigger evidence."""

from pathlib import Path

import numpy as np
import pandas as pd


class MechanicalData:
    """Mechanical clock, native rows and their recorded units."""

    def __init__(self, mech_data: pd.DataFrame, metadata: dict):
        self.mech_data = mech_data
        self.metadata = metadata

    @classmethod
    def open(cls, path: Path | str) -> "MechanicalData":
        """Read the column names, units and native samples."""
        path = Path(path)
        header = pd.read_csv(path, engine="python", sep=None, nrows=1)
        if "\t".join(header.columns) == _first_line(path):
            data = pd.read_csv(
                path, sep="\t", skiprows=[1], float_precision="round_trip"
            )
        else:
            data = pd.read_csv(path, engine="python", sep=None, skiprows=[1])
        return cls(data, {"file_path": path, "units": header.iloc[0].to_dict()})

    def rising_edges(self, threshold_v: float = 2.5) -> np.ndarray:
        """Return native row positions of the first sample above threshold."""
        signal = self.mech_data["sync"].to_numpy(dtype=float)
        if not np.isfinite(threshold_v) or not np.isfinite(signal).all():
            raise ValueError("Non-finite trigger threshold or signal")
        return (
            np.flatnonzero((signal[:-1] < threshold_v) & (signal[1:] >= threshold_v))
            + 1
        )


def _first_line(path: Path) -> str:
    with path.open() as stream:
        return stream.readline().rstrip("\r\n")
