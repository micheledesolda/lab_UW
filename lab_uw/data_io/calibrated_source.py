#### QUESTO MODULO HA MOLTE STRINGHE DI PRINT IN ITALIANO
#### CONTINENE FUNZIONI CHE SONO PRATICAMENTE TUTTE CONVERTIBILI IN METODI DI UltrasonicDataHandler,
#### VISTO CHE I DATI PER LE NOSTRE SORGENTI VENGONO DA DATI ULTRASONICI, POI PENSIAMO A
#### CONVERTIRILI IN FORZE O TRAZIONI. QUA VA QUINDI MESSA UNA CLASSE CHE EREDITA DA UltrasonicDataHandler,
#### E POI CONVERTE NELLE VARIE OPZIONI PER LA SORGENTE CHE VOGLIAMO IMPLEMENTARE
"""Read, write and verify the effective calibrated source product."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .schema import (
    PRODUCT,
    UWFrame,
    arrays,
    source_id,
    validate_handler,
    wave_type,
)


def load_source(
    path, *, expected_wave_type=None, frequency_min=None, frequency_max=None
):
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        time, waveform = arrays(data['time_us'], data['waveform'])
        meta = json.loads(str(data['metadata_json'].item()))
    handler = UWFrame(
        waveform_data=waveform.copy(),
        metadata={
            'time_ax_waveform': time.copy(),
            'number_of_samples': len(time),
            'number_of_waveforms': 1,
            'product_type': PRODUCT,
            'source_calibration': meta,
        },
    )
    validate_handler(handler)
    if (
        expected_wave_type is not None
        and wave_type(expected_wave_type) != meta['wave_type']
    ):
        raise ValueError(
            'Sorgente P/S incompatibile con la polarizzazione richiesta.'
        )
    for key, value in [
        ('frequency_min_mhz', frequency_min),
        ('frequency_max_mhz', frequency_max),
    ]:
        if value is not None and not np.isclose(
            float(value), float(meta[key]), rtol=1.0e-10, atol=1.0e-12
        ):
            raise ValueError(
                'Banda della sorgente incompatibile: '
                f'{key}={meta[key]}, richiesto {value}.'
            )
    return handler


def write_source(path, time, waveform, metadata):
    """Publish a calibrated NPZ atomically and return its metadata."""
    meta = dict(metadata, id=source_id(time, waveform, metadata))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(
                stream,
                time_us=time,
                waveform=waveform,
                metadata_json=json.dumps(
                    meta, sort_keys=True, allow_nan=False
                ),
            )
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return meta


def annotate_source(row, handler):
    annotate_identity(row, validate_handler(handler))


def annotate_identity(row: dict, meta: dict | None) -> None:
    """Write the verified effective source identity and gain policy."""
    if meta is not None:
        row.update(
            source_calibration_id=meta["id"],
            source_reference_gain=meta["reference_gain"],
            source_reference_case=meta["reference_case"],
            amplitude_calibration_policy="fixed_steel_reference",
        )


def require_saved_source(row, handler):
    require_saved_source_identity(row, validate_handler(handler))


def require_saved_source_identity(row: dict, calibration: dict | None) -> None:
    """Check a result row against the verified source metadata."""
    if row.get("source_calibration_id") != (calibration or {}).get("id"):
        raise ValueError(
            "La sorgente calibrata è cambiata rispetto ai "
            "risultati salvati: usare una nuova cartella di analisi."
        )


def require_checkpoint_source(state: dict, calibration: dict | None) -> None:
    """Check the runtime source identity before restoring model attributes."""
    saved = state["simulation_attributes"].get("source_calibration")
    if (saved or {}).get("id") != (calibration or {}).get("id"):
        raise ValueError("Checkpoint e sorgente calibrata non corrispondono.")
