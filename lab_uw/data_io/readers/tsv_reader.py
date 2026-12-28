"""Index Mistras B-scan exports and decode only the requested records."""

import re
from pathlib import Path

import numpy as np

from lab_uw.data_io.schema import MultiChannelUWFrame, UWFrame

_CHANNEL = re.compile(r"^Bscan Image from channel\s*:\s*([^(]+)", re.I)
_EMPTY = re.compile(r"empty\s+line\s+at\s+(\d+)\s+index", re.I)
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def index_tsv(path: Path) -> dict[str, dict]:
    """Collect header and physical byte offsets without parsing amplitudes."""
    with path.open("rb") as stream:
        return _index_blocks(stream, path)


def _index_blocks(stream, path: Path) -> dict[str, dict]:
    blocks = {}
    block = None
    for line in iter(stream.readline, b""):
        if block and len(block["header"]) == 4 and line[:1] in b"0123456789+-":
            block["offsets"].append(stream.tell() - len(line))
            continue
        text = line.decode("iso8859").strip()
        if not text:
            continue
        match = _CHANNEL.match(text)
        if match:
            name = match[1].strip()
            if name in blocks:
                raise ValueError(f"Duplicate channel name {name!r} in {path}")
            block = {"header": [text], "offsets": [], "empty": None}
            blocks[name] = block
        elif block is None:
            raise ValueError(f"Expected a channel header in {path}")
        elif len(block["header"]) < 4:
            block["header"].append(text)
        elif marker := _EMPTY.search(text):
            block["empty"] = int(marker[1])
        else:
            block["offsets"].append(stream.tell() - len(line))
    if not blocks:
        raise ValueError(f"No B-scan channel blocks found in {path}")
    return blocks


def tsv_metadata(path: Path, name: str, block: dict) -> dict:
    """Decode sample spacing and nominal acquisition coordinates independently."""
    header = block["header"]
    try:
        t0, _, samples, dt = map(float, _NUMBER.findall(header[2]))
        start, end, step = map(float, _NUMBER.findall(header[3]))
        if samples < 1 or samples % 1 or dt <= 0 or step <= 0 or end < start:
            raise ValueError("Invalid sample or acquisition scale")
    except (IndexError, ValueError) as error:
        raise ValueError(
            f"Incomplete or invalid metadata for channel {name!r}"
        ) from error
    count = len(block["offsets"])
    expected = int(np.ceil((end - start) / step))
    return {
        "source_path": str(path),
        "number_of_samples": int(samples),
        "sampling_rate": dt,
        "time_ax_waveform": t0 + np.arange(int(samples)) * dt,
        "acquisition_frequency": step,
        "number_of_waveforms": count,
        "expected_number_of_waveforms": expected,
        "time_ax_acquisition": start + np.arange(count) * step,
        "channel_name": name,
        "is_complete": block["empty"] is None and count == expected,
        "empty_line_number": block["empty"],
        "raw_header": tuple(header),
    }


def read_tsv_rows(
    path: Path,
    offsets: list[int],
    samples: int,
    name: str,
    rows: np.ndarray,
) -> np.ndarray:
    """Read selected physical rows; retain their recorded sample values."""
    values = np.empty((len(rows), samples))
    with path.open("rb") as stream:
        for output, row in enumerate(rows):
            stream.seek(offsets[row])
            fields = stream.readline().split()
            if len(fields) != samples:
                raise ValueError(
                    f"Channel {name!r}, waveform {row}: expected {samples} "
                    f"samples, found {len(fields)}."
                )
            values[output] = fields
    return values


def read_tsv(path: Path) -> UWFrame | MultiChannelUWFrame:
    """Read an entire export when converting or explicitly loading all samples."""
    frames = {}
    for name, block in index_tsv(path).items():
        metadata = tsv_metadata(path, name, block)
        data = read_tsv_rows(
            path,
            block["offsets"],
            metadata["number_of_samples"],
            name,
            np.arange(metadata["number_of_waveforms"]),
        )
        frames[name] = UWFrame(data, metadata)
    if len(frames) == 1:
        return next(iter(frames.values()))
    return MultiChannelUWFrame(
        frames,
        {"source_path": str(path), "channel_names": tuple(frames)},
    )
