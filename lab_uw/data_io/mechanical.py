"""Read mechanical records and identify synchronization peaks."""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

logger = logging.getLogger(__name__)


class MechanicalDataHandler:
    """
    Load mechanical measurements and extract synchronization signals.
    """

    def __init__(self, mech_data: pd.DataFrame, metadata: dict):
        self.mech_data = mech_data
        self.metadata = metadata

    @classmethod
    def load_mechanical_data(cls, infile_path: Path) -> "MechanicalDataHandler":
        try:
            mech_data = pd.read_csv(
                infile_path, engine="python", sep=None, skiprows=[1]
            )
            metadata = {"file_path": Path(infile_path)}
            logger.info(f"Mechanical data loaded successfully from {infile_path}.")
            return cls(mech_data=mech_data, metadata=metadata)
        except Exception as e:
            logger.error(f"Error loading mechanical data from {infile_path}: {e}")
            raise

    # Resolve the mechanical file inside its supplied folder.
    @classmethod
    def find_and_load(
        cls,
        folder: Path,
        filename: str,
    ) -> Tuple[pd.DataFrame, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Load mechanical CSV from an explicit folder/filename and return
        (mech_data, sync_data, sync_peaks).
        """
        path = Path(folder) / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} not found.")
        handler = cls.load_mechanical_data(path)
        sync_data, sync_peaks = handler.find_sync_values()
        return handler.mech_data, sync_data, sync_peaks

    def find_sync_values(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        try:
            sync_data = self.mech_data["sync"].values
            sync_peaks, _ = find_peaks(sync_data, prominence=4.2, height=4)
            logger.info(f"Found {len(sync_peaks)} synchronization peaks.")
            return sync_data, sync_peaks
        except KeyError:
            logger.error("Missing mechanical synchronization column 'sync'.")
            return None, None
