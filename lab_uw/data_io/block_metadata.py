"""Block metadata read and write operations."""

import json
import logging
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)


class BlockMetadataHandler:
    """
    Loads geometry and velocity metadata for blocks (side blocks, central block, etc.)
    from a JSON file (e.g., blocks_metadata.json).
    """

    def __init__(self, metadata_dict: dict):
        """
        Initialize the BlockMetadataHandler with a dictionary of block metadata.

        Parameters
        ----------
        metadata_dict : dict
            Dictionary loaded from JSON, containing multiple block entries
            (e.g., 'central_block1', 'mauro_side1', etc.).
        """
        self._metadata_dict = metadata_dict

    @classmethod
    def from_json(cls, config_path: Path) -> "BlockMetadataHandler":
        """
        Create a BlockMetadataHandler instance by loading from a JSON file.

        Parameters
        ----------
        config_path : Path
            Path to the blocks_metadata.json file.

        Returns
        -------
        BlockMetadataHandler
            A handler instance containing all blocks' metadata.
        """
        try:
            with config_path.open("r") as f:
                raw_data = json.load(f)
            return cls(raw_data)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.error(f"Failed to load block metadata from {config_path}: {e}")
            raise

    def get_block_params(self, block_key: str) -> dict:
        """
        Retrieve parameters for a specific block (e.g., 'mauro_side1').

        Parameters
        ----------
        block_key : str
            Key identifying the block, for example 'pignalberi_side1'.

        Returns
        -------
        dict
            Dictionary of parameters for that block.

        Raises
        ------
        KeyError
            If the specified block_key is not found.
        """
        if block_key not in self._metadata_dict:
            raise KeyError(f"Block '{block_key}' not found in metadata.")
        return self._metadata_dict[block_key]

    def rename_block_key(self, old_key: str, new_key: str) -> None:
        """
        Rename a block key in the internal metadata dictionary.

        Parameters
        ----------
        old_key : str
            Existing block key to rename.
        new_key : str
            New block key name to use.

        Raises
        ------
        KeyError
            If old_key is not found.
        """
        if old_key not in self._metadata_dict:
            raise KeyError(f"Block '{old_key}' not found in metadata.")
        # Move the data under 'old_key' to 'new_key' and remove 'old_key'
        self._metadata_dict[new_key] = self._metadata_dict.pop(old_key)

    def update_block_params(self, block_key: str, updates: dict) -> None:
        """
        Update (or add) parameters for a specific block in the dictionary.

        Parameters
        ----------
        block_key : str
            The block to be updated (e.g., 'mauro_side1').
        updates : dict
            A dictionary of key-value pairs to be merged into that block's metadata.
            Create missing keys and overwrite existing values.
        """
        if block_key not in self._metadata_dict:
            # Optionally raise an error instead of creating a new block:
            # raise KeyError(f"Block '{block_key}' not found, cannot update.")
            logger.info(f"Block '{block_key}' not found; creating a new block entry.")
            self._metadata_dict[block_key] = {}

        for k, v in updates.items():
            self._metadata_dict[block_key][k] = v

    def save_blocks_metadata(self, config_path: Path) -> None:
        """
        Save the internal metadata dictionary to a JSON file.

        Parameters
        ----------
        config_path : Path
            File path at which to save the JSON data.
        """
        try:
            with config_path.open("w") as f:
                json.dump(self._metadata_dict, f, indent=2)
            logger.info(f"Block metadata successfully saved to {config_path}")
        except OSError as e:
            logger.error(f"Failed to write block metadata to {config_path}: {e}")
            raise

    @classmethod
    def load_blocks_metadata(
        cls, config_path: Path, block_keys: Tuple[str, ...]
    ) -> Tuple[dict, ...]:
        """
        Pass the full JSON path (for example base/metadata/blocks_metadata.json)
        and the block keys to extract.
        """
        handler = cls.from_json(Path(config_path))
        return tuple(handler.get_block_params(bk) for bk in block_keys)
