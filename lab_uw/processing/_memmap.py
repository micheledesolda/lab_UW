"""Page release for borrowed views and owned disk caches."""

import mmap

import numpy as np


def release_mapped_pages(array, *, flush=False):
    """Advise the OS to release mapped pages without closing the array.

    Flush owned writable caches unconditionally when requested.
    Otherwise,
    flush only before advisory release, which is best effort.
    """
    current = array
    while current is not None:
        if isinstance(current, np.memmap):
            if flush:
                current.flush()
            mapping = getattr(current, '_mmap', None)
            if (
                mapping is not None
                and hasattr(mapping, 'madvise')
                and hasattr(mmap, 'MADV_DONTNEED')
            ):
                try:
                    if not flush:
                        current.flush()
                    mapping.madvise(mmap.MADV_DONTNEED)
                except (OSError, ValueError):
                    pass
            break
        current = getattr(current, 'base', None)
