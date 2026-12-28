"""Channel indexing for one ultrasonic recording."""

from __future__ import annotations

from collections.abc import ItemsView, Iterator, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lab_uw.data_io.ultrasonic import UltrasonicData


class MultiChannelUltrasonicData:
    """Channel-indexed handlers belonging to one recorded acquisition."""

    def __init__(
        self,
        channels: Mapping[str, UltrasonicData],
        metadata: dict | None = None,
    ):
        self.channels = dict(channels)
        self.metadata = {} if metadata is None else dict(metadata)
        if not self.channels:
            raise ValueError("At least one ultrasonic channel is required.")

    def __getitem__(self, channel_name: str) -> "UltrasonicData":
        return self.channels[channel_name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.channels)

    def __len__(self) -> int:
        return len(self.channels)

    def items(self) -> ItemsView[str, UltrasonicData]:
        return self.channels.items()

    def select_channels(self, requested: set[str] | None) -> list[UltrasonicData]:
        """Retain the acquisition's channel order and canonical names."""
        selected = [
            c
            for name, c in self.items()
            if requested is None or name.strip().lower() in requested
        ]
        if not selected:
            raise ValueError(f"No requested channel among {list(self.channels)}")
        return selected
