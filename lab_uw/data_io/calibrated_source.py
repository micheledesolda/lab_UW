#### QUESTO MODULO HA MOLTE STRINGHE DI PRINT IN ITALIANO
#### CONTINENE FUNZIONI CHE SONO PRATICAMENTE TUTTE CONVERTIBILI IN METODI DI UltrasonicDataHandler,
#### VISTO CHE I DATI PER LE NOSTRE SORGENTI VENGONO DA DATI ULTRASONICI, POI PENSIAMO A
#### CONVERTIRILI IN FORZE O TRAZIONI. QUA VA QUINDI MESSA UNA CLASSE CHE EREDITA DA UltrasonicDataHandler,
#### E POI CONVERTE NELLE VARIE OPZIONI PER LA SORGENTE CHE VOGLIAMO IMPLEMENTARE
"""Read, write and verify the effective calibrated source product."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

PRODUCT = 'reference_calibrated_effective_source'


def wave_type(value):
    value = str(value).lower().lstrip('_')
    if value not in ('p', 's'):
        raise ValueError('La polarizzazione deve essere P oppure S.')
    return value


def arrays(time, waveform):
    time, waveform = (
        np.asarray(a, dtype='<f8').reshape(-1) for a in (time, waveform)
    )
    if len(time) < 3 or time.shape != waveform.shape:
        raise ValueError(
            'Asse temporale e sorgente devono avere almeno '
            'tre campioni e uguale lunghezza.'
        )
    if not np.all(np.isfinite(time)) or not np.all(np.isfinite(waveform)):
        raise ValueError('La sorgente contiene campioni non finiti.')
    if (
        np.any(np.diff(time) <= 0)
        or abs(time[0]) > 1.0e-10
        or not np.any(waveform)
    ):
        raise ValueError(
            'La sorgente deve avere tempo relativo crescente '
            'da zero ed energia positiva.'
        )
    return time, waveform


def source_id(time, waveform, metadata):
    values = {k: v for k, v in metadata.items() if k != 'id'}
    h = hashlib.sha256(
        json.dumps(values, sort_keys=True, allow_nan=False).encode()
    )
    for a in arrays(time, waveform):
        h.update(a.tobytes())
    return h.hexdigest()


def validate_handler(handler):
    meta = getattr(handler, 'metadata', {}).get('source_calibration')
    if meta is None:
        return None
    if meta.get('schema') != 1 or meta.get('product_type') != PRODUCT:
        raise ValueError('Formato della sorgente calibrata non riconosciuto.')
    if source_id(
        handler.metadata['time_ax_waveform'], handler.waveform_data, meta
    ) != meta.get('id'):
        raise ValueError(
            'Sorgente calibrata modificata dopo il '
            'salvataggio: ricalibrare senza troncarla o riscalarla.'
        )
    wave_type(meta['wave_type'])
    return meta


def load_source(
    path, *, expected_wave_type=None, frequency_min=None, frequency_max=None
):
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        time, waveform = arrays(data['time_us'], data['waveform'])
        meta = json.loads(str(data['metadata_json'].item()))
    handler = SimpleNamespace(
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
    meta = validate_handler(handler)
    if meta is not None:
        row.update(
            source_calibration_id=meta['id'],
            source_reference_gain=meta['reference_gain'],
            source_reference_case=meta['reference_case'],
            amplitude_calibration_policy='fixed_steel_reference',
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
