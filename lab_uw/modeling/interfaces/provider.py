"""Common DDS response assembly for sampled and continuous providers."""

import numpy as np

from .scattering import (
    ETA,
    METALS,
    ORDERS,
    bulk_segment,
    cascade,
    mirrored,
    propagation,
    reconstruct,
    split_scattering,
    surface_response,
)


class MatrixProvider:
    """Compose a DDS response from provider-supplied interface sectors."""

    def response(
        self,
        index,
        frequency,
        *,
        lengths_mm,
        mode,
        offsets_mm=(0.0, 0.0, 0.0, 0.0),
        reduced=None,
        bulk_material=None,
    ):
        lengths = np.asarray(lengths_mm, float)
        offsets = np.asarray(offsets_mm, float)
        if (
            lengths.shape != (5,)
            or np.any(lengths < 0)
            or not np.all(np.isfinite(lengths))
        ):
            raise ValueError("Five finite nonnegative bulk lengths required")
        if (
            offsets.shape != (4,)
            or not np.all(np.isfinite(offsets))
            or mode not in (0, 1)
        ):
            raise ValueError("Four finite lateral offsets and mode P=0/SV=1 required")
        aligned = np.allclose(offsets - offsets[0], 0.0, atol=1e-12, rtol=0)
        # Near the static limit the condensed Schur solves lose digits under
        # parity projection. Retain the original full-order assembly there.
        reduced = aligned and frequency > 0.025 if reduced is None else bool(reduced)
        if reduced and not aligned:
            raise ValueError("Parity reduction requires aligned teeth")
        steel = self.sectors(index, "steel", frequency)
        titanium = self.sectors(index, "titanium", frequency)
        if reduced:
            a, b = split_scattering(steel[mode]), split_scattering(titanium[mode])
            signs = np.r_[1.0 if mode == 0 else -1.0, np.tile([1.0, -1.0], 12)]
        else:
            a, b = reconstruct(steel), reconstruct(titanium)
            signs = np.tile([1.0, -1.0], 25)
        interfaces = [a, mirrored(b, signs), b, mirrored(a, signs)]
        if not reduced:
            for j, offset in enumerate(offsets):
                phase = np.repeat(np.exp(-2j * np.pi * ORDERS * offset), 2)
                interfaces[j] = tuple(
                    phase[:, None] * m * phase.conj()[None, :] for m in interfaces[j]
                )
        omega = 2 * np.pi * frequency + 1j * ETA
        g = self.rows[int(index)]
        mats = [METALS["steel"], g, METALS["titanium"], g, METALS["steel"]]
        s = propagation(mats[0], omega, lengths[0], mode if reduced else None)
        for j in range(4):
            if bulk_material is not None and j + 1 in (1, 3):
                segment = bulk_segment(
                    g, bulk_material, omega, lengths[j + 1], mode if reduced else None
                )
            else:
                segment = propagation(
                    mats[j + 1], omega, lengths[j + 1], mode if reduced else None
                )
            s = cascade(cascade(s, interfaces[j]), segment)
        return surface_response(s, omega, mode, reduced)
