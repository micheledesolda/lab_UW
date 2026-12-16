"""Bounded row batches, owned disk caches and page release for borrowed views."""

import mmap
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .parameters import RecordSelection


def release_mapped_pages(array: np.ndarray, *, flush: bool = False) -> None:
    """Advise the OS to release mapped pages without closing the array.

    Flush owned writable caches unconditionally when requested.
    Otherwise,
    flush only before advisory release, which is best effort.
    """
    current = array
    while current is not None and not isinstance(current, np.memmap):
        current = getattr(current, "base", None)
    if current is None:
        return
    if flush:
        current.flush()
    mapping = getattr(current, "_mmap", None)
    if (
        mapping is not None
        and hasattr(mapping, "madvise")
        and hasattr(mmap, "MADV_DONTNEED")
    ):
        try:
            if not flush:
                current.flush()
            mapping.madvise(mmap.MADV_DONTNEED)
        except (OSError, ValueError):
            pass


_BYTES_PER_MIB = 1024**2
# Reserve space for filtering and FFT intermediates in each block.
_FILTER_WORK_ARRAYS = 8
_FFT_WORK_ARRAYS = 5


def _close_cache(array):
    try:
        array.flush()
    finally:
        array._mmap.close()


def block_rows(full_samples: int, nfft: int, options: RecordSelection) -> int:
    """Bound row batches by both the configured row and memory limits."""
    if not np.isfinite(options.memory_mb) or options.memory_mb <= 0:
        raise ValueError("processing_memory_mb must be positive.")
    if not isinstance(options.block_rows, int) or options.block_rows < 1:
        raise ValueError("processingblock_rows must be a positive integer.")
    per_row = max(
        full_samples * np.dtype(np.float64).itemsize * _FILTER_WORK_ARRAYS,
        nfft * np.dtype(np.complex128).itemsize * _FFT_WORK_ARRAYS,
    )
    return max(
        1,
        min(
            options.block_rows,
            int(options.memory_mb * _BYTES_PER_MIB // per_row),
        ),
    )


def allocate(
    resources: ExitStack, directory: Path, shape: tuple[int, int], dtype: type = float
) -> np.memmap:
    """Own a separate mapping until the supplied channel or figure scope exits."""
    folder = resources.enter_context(TemporaryDirectory(dir=directory))
    array = np.lib.format.open_memmap(
        Path(folder) / "values.npy", mode="w+", dtype=dtype, shape=shape
    )
    resources.callback(_close_cache, array)
    return array


def copy_rows(
    data: np.ndarray, indices: np.ndarray, limits: RecordSelection, resources: ExitStack
) -> np.ndarray:
    """Copy validated row indices without materializing the full selection in RAM."""
    rows = block_rows(data.shape[1], 0, limits)
    selected = allocate(
        resources, limits.cache, (len(indices), data.shape[1]), data.dtype.type
    )
    for start in range(0, len(indices), rows):
        selected[start : start + rows] = data[indices[start : start + rows]]
        release_mapped_pages(selected, flush=True)
        release_mapped_pages(data)
    return selected
