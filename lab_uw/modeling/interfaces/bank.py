"""Read-only access to the original 200-material P2 teeth bank.

No FEM, matrix regeneration, material interpolation, or FD quotient is used.
Numerical units: mm, microseconds, g/cm3. exp(-i*omega*t), omega=2*pi*f+i*eta.
"""

from collections import OrderedDict
from pathlib import Path
import hashlib
import json
import numpy as np


from .provider import MatrixProvider
from .scattering import ETA, METALS, ORDERS

FREQUENCIES = np.arange(321, dtype=float) * 0.025


def materials():
    rows = []
    for rho in np.linspace(1.5, 3.0, 5):
        for cs in np.linspace(0.8, 1.8, 10):
            for nu in np.linspace(0.15, 0.45, 4):
                cp = cs * np.sqrt(2 * (1 - nu) / (1 - 2 * nu))
                rows.append(
                    dict(
                        index=len(rows),
                        rho=float(rho),
                        cs=float(cs),
                        cp=float(cp),
                        nu=float(nu),
                        G_GPa=float(rho * cs * cs),
                        K_GPa=float(rho * (cp * cp - 4 * cs * cs / 3)),
                    )
                )
    return rows


class P2MatrixBank(MatrixProvider):
    def __init__(self, directory, *, frequency_interpolation="linear", cache_size=2):
        self.directory = Path(directory).expanduser().resolve()
        self.interpolation = frequency_interpolation
        if self.interpolation not in ("linear", "none"):
            raise ValueError("frequency_interpolation must be 'linear' or 'none'")
        self.cache_size = max(2, int(cache_size))
        self.cache = OrderedDict()
        self.rows = materials()
        self.fingerprints = {}
        self.read_count = 0

    def path(self, index, metal):
        if not 0 <= int(index) < 200 or int(index) != index:
            raise ValueError("Invalid material index")
        if metal not in METALS:
            raise ValueError("Only steel and titanium bank ports exist")
        return self.directory / f"material_{int(index):03d}_{metal}.npz"

    def preflight(self, indices=range(200)):
        missing = [
            str(self.path(i, m))
            for i in indices
            for m in METALS
            if not self.path(i, m).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} bank families missing; extract the original matrix archives into "
                f"{self.directory}. First missing: {missing[0]}. No matrices are generated."
            )

    def _read(self, index, metal):
        key = int(index), metal
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        path = self.path(index, metal)
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata"]))
            sectors = d["sectors"].copy()
            freq = d["frequency_mhz"].copy()
            orders = d["orders"].copy()
        expected = self.rows[int(index)]
        checks = [
            sectors.shape == (321, 2, 50, 50),
            np.array_equal(orders, ORDERS),
            freq.shape == (321,) and np.allclose(freq, FREQUENCIES, rtol=0, atol=1e-10),
            meta.get("metal_name") == metal,
            meta.get("material", {}).get("index") == int(index),
            meta.get("intrinsic_loss") == 0.0,
            meta.get("finite_element", "").startswith("P2"),
            meta.get("height_mm") == 0.5,
            meta.get("pitch_mm") == 1.0,
            meta.get("laplace_eta_per_us") == ETA,
        ]
        checks += [
            np.isclose(
                meta["material"].get(k, np.nan), expected[k], rtol=1e-12, atol=1e-12
            )
            for k in ("rho", "cp", "cs", "nu")
        ]
        checks += [
            np.isclose(meta["metal"].get(k, np.nan), v, rtol=1e-12, atol=1e-12)
            for k, v in METALS[metal].items()
        ]
        if not all(checks) or not np.all(np.isfinite(sectors)):
            raise ValueError(f"Bank metadata/format mismatch: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.fingerprints[path.name] = digest
        self.read_count += 1
        self.cache[key] = (sectors, meta)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return self.cache[key]

    def sectors(self, index, metal, frequency):
        data, _ = self._read(index, metal)
        f = float(frequency)
        if not np.isfinite(f) or not 0 <= f <= 8.0 + 1e-12:
            raise ValueError("Frequency outside [0,8] MHz")
        x = min(320.0, f / 0.025)
        j = int(round(x))
        if abs(x - j) <= 1e-8:
            return data[j]
        if self.interpolation == "none":
            raise ValueError(
                "FFT frequency is not a bank node; explicitly enable linear interpolation"
            )
        lo = int(np.floor(x))
        w = x - lo
        return (1 - w) * data[lo] + w * data[lo + 1]
