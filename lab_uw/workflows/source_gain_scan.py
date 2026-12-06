"""Fixed source-gain scans on a coarse homogeneous DDS material grid.

For a linear forward operator, F[m, a*s] = a*F[m, s]. One unnormalised
forward per material suffices. The waveform objective scores each gain
explicitly. The calibrated source file is unchanged.
"""

from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
from itertools import product
from multiprocessing import Pool
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from lab_uw.data_io.calibrated_source import validate_handler
from lab_uw.inversion.objective import relative_waveform_objective
from lab_uw.processing.windows import (
    global_direct_window,
    sample_interval_mask,
    taper_weights,
)


_RESULT_NPZ = 'source_gain_scan.npz'
_SUMMARY_JSON = 'summary.json'
_MINIMA_CSV = 'minima_by_gain.csv'
_CANDIDATES_CSV = 'all_candidates.csv'


def _axis(values, name, positive=True):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError(f'{name}: expected a finite, nonempty 1-D array.')
    if np.any(a <= 0 if positive else a < 0):
        rule = "positive" if positive else "nonnegative"
        raise ValueError(f'{name}: values must be {rule}.')
    return np.unique(a)


def _coarse(values, count):
    a = _axis(values, 'material axis', positive=False)
    count = int(count)
    if count < 2:
        raise ValueError('Coarse-axis point counts must be at least two.')
    return a[
        np.unique(
            np.rint(np.linspace(0, len(a) - 1, min(count, len(a)))).astype(int)
        )
    ]


def _scan_axes(params):
    o = params['source_gain_scan']
    gain = _axis(
        o.get('gain_values', np.r_[np.geomspace(0.1, 20.0, 41), 1.0]), 'gain'
    )
    c = _coarse(
        o.get(
            'velocity_values_cm_us', params['impedance_velocity_values_cm_us']
        ),
        o.get('velocity_points', 5),
    )
    nu = _coarse(
        o.get('damping_values_cm2_us', params['impedance_damping_values']),
        o.get('damping_points', 5),
    )
    # Keep the original density spacing for both polarizations.
    rho = _axis(
        o.get(
            'density_values_g_cm3', params['impedance_density_values_g_cm3']
        ),
        'density',
    )
    return c, nu, rho, gain


def _score_gains(
    observed, prediction, interval, gains, *, gamma=1.0, taper=0.0
):
    result = [
        relative_waveform_objective(
            observed,
            float(a) * prediction,
            interval,
            spectral_gamma=gamma,
            taper_fraction=taper,
        )
        for a in gains
    ]
    return {
        key: np.asarray([r[key] for r in result], dtype=float)
        for key in ['total', 'amplitude_ratio', 'spectral_shape_misfit']
    }


def _worker(task):
    from lab_uw.modeling.modeler import UltrasonicModeler

    i, arguments, gains, gamma, taper = task
    model = UltrasonicModeler()
    model.forward_simulation(**arguments)
    if float(model.trace_scale) != 1.0 or model.normalize_waveform:
        raise RuntimeError(
            'The gain scan requires an unprofiled forward with trace_scale=1.'
        )
    prediction = np.asarray(model.raw_synthetic_waveform, dtype=float)
    if not np.isfinite(prediction).all():
        raise FloatingPointError(
            f'Nonfinite prediction at material candidate {i}.'
        )
    scored = _score_gains(
        arguments['observed_waveform'],
        prediction,
        arguments['misfit_interval'],
        gains,
        gamma=gamma,
        taper=taper,
    )
    if not np.isfinite(scored['total']).all():
        raise FloatingPointError(
            f'Nonfinite misfit at material candidate {i}.'
        )
    return i, prediction, scored


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _export_identity(metadata, *arrays):
    digest = hashlib.sha256(
        json.dumps(_plain(metadata), sort_keys=True, allow_nan=False).encode()
    )
    for values in arrays:
        array = np.ascontiguousarray(values)
        digest.update(array.nbytes.to_bytes(8, 'little'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _verify_existing_export(path, identity):
    """Accept an existing NPZ only if it carries the full identity."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(saved['metadata_json'].item())
        if isinstance(metadata, dict):
            if metadata.get('export_identity') == identity:
                return
    except (OSError, ValueError, KeyError, TypeError, BadZipFile):
        pass
    raise ValueError(f'Incompatible source-gain export already at {path}')


def _export_input_case(
    root, stem, *, observed, time, mask, source, params, assembly,
    publish=True,
):
    """Export the exact preprocessed trace, source and geometry."""
    keys = [
        'absorbing',
        'embedding_mode',
        'boundary_condition',
        'source_injection',
        'receiver_quantity',
        'frequency_cutoff',
        'frequency_min',
        'direct_window_padding_us',
        'misfit_duration_us',
        'global_spectral_gamma',
        'global_objective_taper_fraction',
        'local_spectral_gamma',
        'local_objective_taper_fraction',
        'points_per_wavelength',
        'impedance_points_per_wavelength',
        'min_velocity2simulate',
        'max_velocity2simulate',
        'source_receiver_config',
        'global_search_workers',
        'parallel_cpu_reserve',
        'impedance_velocity_values_cm_us',
        'impedance_damping_values',
        'impedance_density_values_g_cm3',
        'velocity_initial_list',
        'source_gain_scan',
    ]
    meta = _plain(
        dict(
            schema=1,
            assembly=assembly,
            params={k: params[k] for k in keys if k in params},
            source_calibration=source.metadata.get('source_calibration'),
        )
    )
    inputs = (time, observed, mask)
    if meta['source_calibration'] is None:
        inputs += (source.metadata['time_ax_waveform'], source.waveform_data)
    identity = _export_identity(meta, *inputs)
    meta['export_identity'] = identity
    path = root / f'{stem}_{identity[:12]}_input.npz'
    if not os.path.lexists(path):
        if not publish:
            return path
        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, suffix='.npz') as stream:
            np.savez_compressed(
                stream, observed_waveform=observed, time_us=time,
                misfit_mask=mask, source_time_us=source.metadata[
                    'time_ax_waveform'
                ],
                source_waveform=source.waveform_data,
                metadata_json=np.array(json.dumps(meta, allow_nan=False)),
            )
            stream.flush()
            try:
                os.link(stream.name, path)
            except FileExistsError:
                pass
    _verify_existing_export(path, identity)
    return path


def _verify_scan_reuse(dest, identity, gains, plot_maps, input_options):
    _verify_existing_export(dest, identity)
    directory = dest.parent
    expected = [
        _export_input_case(**input_options, publish=False),
        directory / _SUMMARY_JSON,
        directory / _MINIMA_CSV,
        directory / _CANDIDATES_CSV,
    ]
    if plot_maps:
        from lab_uw.visualization.material_maps import gain_scan_figure_paths

        maps, summary = gain_scan_figure_paths(directory, gains)
        expected.extend([*maps, summary])
    missing = [str(path) for path in expected if not path.is_file()]
    if missing:
        raise ValueError('Incomplete source-gain export. Missing files: '
                         + ', '.join(missing))


def _scan_identity(
    args, record, source_id, frequency_min, plot_maps,
    time, observed, mask, gains,
):
    # Each task already contains the material profiles and the effective
    # grid/clock limits. Hash those arguments without the shared trace,
    # window and STF, whose values or verified identity are hashed once.
    shared = {
        'observed_time', 'observed_waveform', 'misfit_interval', 'stf_handler',
    }
    trials = [
        (index, {key: value for key, value in forward.items()
                 if key not in shared})
        for index, forward, *_ in args
    ]
    return _export_identity(
        dict(
            schema=2, record=record, source_id=source_id, trials=trials,
            frequency_min=frequency_min, plot_maps=plot_maps,
        ),
        time, observed, mask, gains,
    )


def _gain_minima(c, nu, rho, gains, J, density_profile):
    table = []
    for ia, a in enumerate(gains):
        slab = J[..., ia]
        ic, inu, irho = np.unravel_index(np.argmin(slab), slab.shape)
        value = float(slab[ic, inu, irho])
        ties = np.flatnonzero(
            np.isclose(density_profile[:, ia], value, rtol=1e-10, atol=1e-12)
        )
        table.append(
            dict(
                source_gain=float(a),
                misfit=value,
                velocity_cm_us=float(c[ic]),
                damping_cm2_us=float(nu[inu]),
                density_g_cm3=float(rho[irho]),
                tied_minimum_densities_g_cm3=';'.join(
                    format(float(rho[i]), '.17g') for i in ties
                ),
                velocity_on_boundary=ic in (0, len(c) - 1),
                damping_on_boundary=inu in (0, len(nu) - 1),
                density_on_boundary=irho in (0, len(rho) - 1),
            )
        )
    return table


def _plot_gain_scan_best_fits(outputs, stage):
    """Compare per-record winners of L2, spectral shape and their sum."""
    from lab_uw.processing.spectra import SpectralComparison
    from lab_uw.visualization.data import plot_spectral_comparison
    from lab_uw.visualization.inversion import InversionPlotter

    plotter = InversionPlotter()
    rows = []
    for path in outputs:
        with np.load(path, allow_pickle=False) as scan:
            meta = json.loads(scan['metadata_json'].item())
            time, data, mask = (scan[key] for key in (
                'time_us', 'observed_waveform', 'misfit_mask',
            ))
            gains = scan['source_gain']
            shape = scan['spectral_shape_misfit']
            l2 = scan['misfit'] - meta['spectral_gamma'] * shape
            unit = int(np.argmin(np.abs(gains - 1.0)))
            traces = {
                tuple(index): trace for index, trace in zip(
                    scan['baseline_material_indices'], scan['baseline_traces'],
                    strict=True,
                )
            }
            weights = taper_weights(int(mask.sum()), meta['objective_taper_fraction'])
            observed = data[mask] * weights
            start, stop = time[mask][[0, -1]]
            view = (time >= start - 0.5) & (time <= stop + 0.5)
            frequency = np.fft.rfftfreq(
                observed.size, d=float(np.median(np.diff(time[mask]))),
            )
            recorded_spectrum = np.abs(np.fft.rfft(observed))
            for label, objective in (
                ('l2', l2), ('hellinger', shape[..., unit]), ('l2_hellinger', l2 + shape),
            ):
                index = np.unravel_index(np.argmin(objective), objective.shape)
                material = index[:3]
                raw = traces[material]
                gain = float(gains[index[-1]]) if len(index) == 4 else None
                display_gain = gain
                if display_gain is None:
                    # Hellinger leaves gain free. Match the RMS for the plot
                    # so the time-domain alignment remains visible.
                    display_gain = np.linalg.norm(observed) / max(
                        np.linalg.norm(raw[mask] * weights), 1e-15,
                    )
                synthetic = display_gain * raw
                scores = relative_waveform_objective(
                    data, synthetic, mask, spectral_gamma=1,
                    taper_fraction=meta['objective_taper_fraction'],
                )
                spectral_score = float(shape[(*material, unit)])
                rec = meta['rec_n']
                stem = stage / f'rec_{rec}_{label}'
                plotter.plot_simulation_waveform(
                    time[view], synthetic[view], data[view], mask[view],
                    str(stem) + '_waveform.png',
                )
                simulated_spectrum = np.abs(np.fft.rfft(raw[mask] * weights))
                comparison = SpectralComparison(
                    frequency, recorded_spectrum, simulated_spectrum,
                    recorded_spectrum / np.linalg.norm(recorded_spectrum),
                    simulated_spectrum / max(np.linalg.norm(simulated_spectrum), 1e-15),
                    float(np.sqrt(max(spectral_score, 0.0))),
                )
                plot_spectral_comparison(
                    comparison, first_label='Observed', second_label='Simulated',
                    title=f'Record {rec} · {label} · Hellinger² = {spectral_score:.4f}',
                    output_path=Path(str(stem) + '_spectrum.png'), show_distance=False,
                )
                rows.append(dict(
                    rec_n=rec, objective=label, minimum=float(objective[index]),
                    scanned_gain=gain, waveform_plot_gain=display_gain,
                    relative_l2=float(scores['relative_l2']),
                    hellinger_squared=spectral_score,
                    velocity_m_s=1e4 * float(scan['velocity_cm_us'][material[0]]),
                    damping_m2_s=100 * float(scan['damping_cm2_us'][material[1]]),
                    density_g_cm3=float(scan['density_g_cm3'][material[2]]),
                ))
    with (stage / 'best_fits.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize_gain_scans(output_root, outputs, gains, plot_maps):
    """Rank common gains by mean profiled misfit across these records."""
    records = []
    identities = []
    for path in outputs:
        meta = json.loads((path.parent / _SUMMARY_JSON).read_text())
        with (path.parent / _MINIMA_CSV).open(newline='') as stream:
            minima = list(csv.DictReader(stream))
        if not np.array_equal([float(row['source_gain']) for row in minima], gains):
            raise ValueError(f'Gain summary has an incompatible gain axis: {path}')
        records.append((meta['rec_n'], minima))
        identities.append(meta['export_identity'])

    axes = ('velocity', 'damping', 'density')
    misfits = np.array([
        [float(row['misfit']) for row in minima] for _, minima in records
    ])
    interior = np.array([
        [all(row[f'{axis}_on_boundary'] == 'False' for axis in axes)
         for row in minima] for _, minima in records
    ])
    mean = misfits.mean(axis=0)
    counts = interior.sum(axis=0)
    order = np.argsort(mean, kind='stable')
    record_ranks = np.argsort(
        np.argsort(misfits, axis=1, kind='stable'), axis=1,
    ) + 1
    interior_order = order[counts[order] == len(records)]
    interior_rank = {index: rank for rank, index in enumerate(interior_order, 1)}
    identity = _export_identity(identities)
    out = output_root / f'common_gain_{identity[:12]}'
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output_root) as temporary:
        stage = Path(temporary)
        with (stage / 'ranked_minima.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow([
                'mean_misfit_rank', 'all_interior_rank', 'record_misfit_rank',
                'source_gain',
                'mean_misfit', 'interior_count', 'record_count', 'rec_n',
                'misfit', 'velocity_m_s', 'damping_m2_s', 'density_g_cm3',
                'velocity_on_boundary', 'damping_on_boundary', 'density_on_boundary',
            ])
            for rank, index in enumerate(order, 1):
                for (rec_n, minima), ranks in zip(records, record_ranks, strict=True):
                    row = minima[index]
                    writer.writerow([
                        rank, interior_rank.get(index, ''), ranks[index], gains[index],
                        mean[index], counts[index], len(records), rec_n,
                        row['misfit'], 1e4 * float(row['velocity_cm_us']),
                        100 * float(row['damping_cm2_us']), row['density_g_cm3'],
                        *(row[f'{axis}_on_boundary'] for axis in axes),
                    ])
        if plot_maps:
            from lab_uw.visualization.material_maps import plot_common_gain_minima

            plot_common_gain_minima(
                gains, records, mean, counts, stage / 'common_gain_minima.png',
            )
            _plot_gain_scan_best_fits(outputs, stage)
        for product_path in stage.iterdir():
            product_path.replace(out / product_path.name)
    print(f'Common-gain diagnostics saved: {out}', flush=True)


def run_source_gain_scan(
    *,
    paired,
    observed_waveform_data,
    waveform_metadata,
    stf_handler,
    params,
    assembly_dict,
    infile_path,
    update_assembly,
    predict_windows,
    build_material,
    velocity_limits,
    resolve_worker_count,
):
    """Run the fixed-gain DDS diagnostic on selected records."""
    o = params['source_gain_scan']
    source_meta = validate_handler(stf_handler)
    source_id = (
        source_meta['id'] if source_meta is not None else _export_identity(
            {'source_mode': 'ordinary_stf'},
            stf_handler.metadata['time_ax_waveform'], stf_handler.waveform_data,
        )
    )
    if params.get('teeth_bank_enabled') or params.get(
        'teeth_continuous_enabled'
    ):
        raise ValueError(
            'This scan uses the current DDS finite-difference/ramp operator; '
            'teeth-bank and continuous-teeth modes must be disabled.'
        )
    c, nu, rho, gains = _scan_axes(params)
    if (
        float(
            params.get('source_receiver_config', {}).get(
                'source_amplitude', 1.0
            )
        )
        != 1.0
    ):
        raise ValueError(
            'Keep source_amplitude=1; source_gain_scan.gain_values contains a.'
        )
    time = np.asarray(waveform_metadata['time_ax_waveform'], dtype=float)
    records = o.get('record_numbers', [334906])
    wanted = None if records is None else {int(v) for v in records}
    if wanted is not None and not wanted:
        raise ValueError(
            'record_numbers must contain at least one record '
            'or be None for the first.'
        )
    chosen = []
    for row in paired.itertuples(index=False):
        if not np.isfinite(getattr(row, 'Index', np.nan)):
            continue
        assembly = deepcopy(assembly_dict)
        update_assembly(assembly_dict=assembly, mech_data=row)
        rec = int(assembly['rec_n'])
        if wanted is None or rec in wanted:
            chosen.append((row, assembly))
            if wanted is None:
                break
    found = {int(a['rec_n']) for _, a in chosen}
    if wanted is not None and found != wanted:
        raise ValueError(
            'Requested scan records not available after '
            f'selection: {sorted(wanted-found)}'
        )
    if not chosen:
        raise ValueError(
            'No valid acquisition selected for the source-gain scan.'
        )
    if len(found) != len(chosen):
        raise ValueError(
            'A requested mechanical record maps to more than one waveform.'
        )
    gamma = float(
        params.get(
            'global_spectral_gamma', params.get('local_spectral_gamma', 1.0)
        )
    )
    taper = float(
        params.get(
            'global_objective_taper_fraction',
            params.get('local_objective_taper_fraction', 0.0),
        )
    )
    ppw = int(
        o.get(
            'points_per_wavelength',
            params.get('impedance_points_per_wavelength', 8),
        )
    )
    if ppw < 2:
        raise ValueError('points_per_wavelength must be at least two.')
    output_root = Path(params['outdir_path_l2norm']) / 'source_gain_scan'
    outputs = []
    for row, assembly in chosen:
        observed = np.asarray(
            observed_waveform_data[int(row.uw_idx)], dtype=float
        )
        if time.shape != observed.shape or not np.isfinite(observed).all():
            raise ValueError(
                'Observed trace and time must have the same finite 1-D shape.'
            )
        explicit = o.get('window_us')
        if explicit is None:
            interval = global_direct_window(
                time, assembly, params, predict_windows
            )
            mask = sample_interval_mask(interval, len(time))
        else:
            lo, hi = map(float, explicit)
            if (
                not np.isfinite([lo, hi]).all()
                or lo >= hi
                or lo < time[0]
                or hi > time[-1]
            ):
                raise ValueError(
                    'window_us must be increasing and inside '
                    'the observed samples.'
                )
            mask = (time >= lo) & (time <= hi)
        if mask.sum() < 4:
            raise ValueError(
                'Source-gain scan window has fewer than four samples.'
            )
        weights = taper_weights(int(mask.sum()), taper)
        if np.linalg.norm(observed[mask] * weights) <= 1e-12:
            raise ValueError(
                'Observed energy in scan window is too small '
                'for a relative objective.'
            )
        record_id = assembly['rec_n']
        stem = f'{Path(infile_path).stem}_rec_{record_id}'
        input_options = dict(
            root=output_root / 'inputs', stem=stem, observed=observed,
            time=time,
            mask=mask, source=stf_handler, params=params, assembly=assembly,
        )
        if o.get('export_only', False):
            case = _export_input_case(**input_options)
            outputs.append(case)
            print(f'Portable source-gain input saved: {case}', flush=True)
            continue
        args = []
        for ic, inu, ir in product(
            range(len(c)), range(len(nu)), range(len(rho))
        ):
            material = build_material(
                deepcopy(assembly),
                params,
                gouge_velocity=c[ic],
                gouge_damping=nu[inu],
                gouge_density=rho[ir],
            )
            minimum, maximum = velocity_limits(params, material)
            forward = dict(
                geometry_type='dds',
                observed_time=time,
                observed_waveform=observed,
                stf_handler=stf_handler,
                frequency_cutoff=params['frequency_cutoff'],
                minimum_velocity=minimum,
                maximum_velocity=maximum,
                assembly_dict=material,
                misfit_interval=mask,
                absorbing=params['absorbing'],
                maximum_damping=float(nu[inu]),
                embedding_mode=params['embedding_mode'],
                boundary_condition=params['boundary_condition'],
                source_injection=params['source_injection'],
                receiver_quantity=params['receiver_quantity'],
                points_per_wavelength=ppw,
                store_wavefield=False,
                normalize_waveform=False,
                source_receiver_config=deepcopy(
                    params['source_receiver_config']
                ),
                enable_plotting=False,
                spectral_gamma=gamma,
                objective_taper_fraction=taper,
            )
            args.append(((ic, inu, ir), forward, gains, gamma, taper))
        plot_maps = o.get('plot_maps', True)
        identity = _scan_identity(
            args, assembly, source_id, params['frequency_min'],
            plot_maps, time, observed, mask, gains,
        )
        out = output_root / f'{stem}_{identity[:12]}'
        dest = out / _RESULT_NPZ
        if os.path.lexists(out):
            _verify_scan_reuse(
                dest, identity, gains, plot_maps, input_options,
            )
            outputs.append(dest)
            continue
        _export_input_case(**input_options)
        workers = resolve_worker_count(
            params, 'global_search_workers', len(args)
        )
        polarization = str(assembly['wave_type']).strip('_').upper()
        context = f'{polarization} waves - record {record_id}'
        print(
            f'{context}: {len(args)} FD models, {len(gains)} gains each; '
            f'{ppw} PPW; {workers} workers.',
            flush=True,
        )
        J = np.empty((len(c), len(nu), len(rho), len(gains)))
        amplitude = np.empty_like(J)
        shape = np.empty_like(J)
        traces = np.empty((len(args), len(time)))
        indices = np.empty((len(args), 3), dtype=int)

        def gather(results):
            for n, (idx, pred, scores) in enumerate(results):
                J[idx] = scores['total']
                amplitude[idx] = scores['amplitude_ratio']
                shape[idx] = scores['spectral_shape_misfit']
                traces[n] = pred
                indices[n] = idx
                if (n + 1) % max(1, len(args) // 10) == 0 or n + 1 == len(
                    args
                ):
                    print(
                        f'  gain scan: {n+1}/{len(args)} material models',
                        flush=True,
                    )

        if workers == 1:
            gather(map(_worker, args))
        else:
            with Pool(processes=workers) as pool:
                gather(pool.imap(_worker, args, chunksize=1))
        density_profile = np.min(J, axis=(0, 1))
        minima = _gain_minima(c, nu, rho, gains, J, density_profile)
        best_index = tuple(map(int, np.unravel_index(np.argmin(J), J.shape)))
        meta = dict(
            schema=1,
            export_identity=identity,
            axis_order=[
                'velocity_cm_us',
                'damping_cm2_us',
                'density_g_cm3',
                'source_gain',
            ],
            wave_type=str(assembly['wave_type']).strip('_').upper(),
            rec_n=int(assembly['rec_n']),
            acquisition_time_s=float(assembly['acquisition_time']),
            source_calibration_id=source_meta['id'] if source_meta else None,
            reference_gain=(
                float(source_meta['reference_gain']) if source_meta else None
            ),
            DDS_trace_scale=1.0,
            amplitude_profiled=False,
            gain_applied=(
                'a times the unit-gain raw receiver trace; exact '
                'linear source scaling'
            ),
            spectral_gamma=gamma,
            objective_taper_fraction=taper,
            points_per_wavelength=ppw,
            frequency_min_mhz=float(params['frequency_min']),
            frequency_cutoff_mhz=float(params['frequency_cutoff']),
            source_receiver_config=params['source_receiver_config'],
            window_us=[float(time[mask][0]), float(time[mask][-1])],
            number_of_forwards=len(args),
            number_of_objective_evaluations=int(J.size),
            best_index=list(best_index),
            best_sampled=_minimum_at_index(c, nu, rho, gains, J, best_index),
            density_tie_tolerance=dict(rtol=1e-10, atol=1e-12),
            maps=(
                'At fixed a, minimize only the unshown material '
                'parameter; no interpolation.'
            ),
            interpretation=(
                'Sampled grid minima; uniqueness between samples '
                'is not established.'
            ),
        )
        # Render in isolation, then reserve the destination exclusively.
        # Publish the NPZ last so reuse only sees a completed bundle.
        with TemporaryDirectory(dir=output_root) as temporary:
            stage = Path(temporary)
            with (stage / dest.name).open('wb') as f:
                np.savez_compressed(
                    f,
                    velocity_cm_us=c,
                    damping_cm2_us=nu,
                    density_g_cm3=rho,
                    source_gain=gains,
                    misfit=J,
                    amplitude_ratio=amplitude,
                    spectral_shape_misfit=shape,
                    gain_density_misfit=density_profile,
                    baseline_traces=traces,
                    baseline_material_indices=indices,
                    time_us=time,
                    observed_waveform=observed,
                    misfit_mask=mask,
                    metadata_json=np.array(json.dumps(meta)),
                )
            (stage / _SUMMARY_JSON).write_text(
                json.dumps(meta, indent=2, allow_nan=False) + '\n'
            )
            with (stage / _MINIMA_CSV).open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(minima[0]))
                w.writeheader()
                w.writerows(minima)
            with (stage / _CANDIDATES_CSV).open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        'velocity_cm_us',
                        'damping_cm2_us',
                        'density_g_cm3',
                        'source_gain',
                        'misfit',
                        'amplitude_ratio',
                    ]
                )
                for ic, inu, ir, ia in np.ndindex(J.shape):
                    w.writerow(
                        [
                            format(float(v), '.17g')
                            for v in [
                                c[ic],
                                nu[inu],
                                rho[ir],
                                gains[ia],
                                J[ic, inu, ir, ia],
                                amplitude[ic, inu, ir, ia],
                            ]
                        ]
                    )
            if plot_maps:
                from lab_uw.visualization.material_maps import plot_gain_scan

                plot_gain_scan(
                    c, nu, rho, gains, J, density_profile, minima,
                    stage, context,
                )
            try:
                out.mkdir()
            except FileExistsError:
                _verify_scan_reuse(
                    dest, identity, gains, plot_maps, input_options,
                )
            else:
                for product_path in stage.iterdir():
                    if product_path.name != dest.name:
                        product_path.rename(out / product_path.name)
                (stage / dest.name).rename(dest)
        outputs.append(dest)
        print(f'Source-gain scan saved: {dest}', flush=True)
    if len(outputs) > 1 and not o.get('export_only', False):
        _summarize_gain_scans(output_root, outputs, gains, plot_maps)
    return outputs


def _minimum_at_index(c, nu, rho, gains, J, index):
    ic, inu, ir, ia = index
    return dict(
        velocity_cm_us=float(c[ic]),
        damping_cm2_us=float(nu[inu]),
        density_g_cm3=float(rho[ir]),
        source_gain=float(gains[ia]),
        misfit=float(J[index]),
    )
