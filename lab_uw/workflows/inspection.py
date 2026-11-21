"""Standalone and inversion inspection of ultrasonic acquisitions."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
import csv
from functools import partial
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, sosfreqz
from scipy.signal.windows import tukey

from lab_uw.data_io.data_io import (
    MultiChannelUltrasonicDataHandler,
    UltrasonicDataHandler,
)
from lab_uw.inversion_windows import direct_misfit_interval
from lab_uw.processing._memmap import release_mapped_pages
from lab_uw.visualization.data import (
    DataPlotter,
    INSPECTION_PLOT_STYLE,
    _plot_inversion_spectrum,
    _plot_inversion_waveform,
    plot_inspection_overview,
)

ALL_IMAGE_TYPES = (
    "full_record_examples",
    "direct_waveforms",
    "direct_amplitude_maps",
    "direct_spectrum_maps",
    "direct_spectrum_distributions",
    "direct_spectrum_examples",
    "direct_waveform_differences",
    "direct_spectral_differences",
    "direct_difference_spectra",
)

DDS_IMAGE_TYPES = (
    'full_record_examples',
    'direct_waveforms',
    'direct_amplitude_maps',
    'direct_spectrum_maps',
    'direct_spectrum_examples',
)

_BYTES_PER_MIB = 1024**2
# Reserve space for filtering and FFT intermediates in each block.
_FILTER_WORK_ARRAYS = 8
_FFT_WORK_ARRAYS = 5
_MIN_FFT_LENGTH = 256
_SAMPLING_RTOL = 1e-5
_SAMPLING_ATOL_US = 1e-10
_EXPLICIT_WINDOW_MARGIN_IN_SAMPLES = 1 + 1e-6
_WAVEFORM_AXIS_MARGIN = 1.08
_SPECTRUM_AXIS_MARGIN = 1.05

# Defaults for DDS documents that omit these inspection options.
_DDS_SPECTRAL_TAPER_FRACTION = 0.10
_DDS_SPECTRAL_ZERO_PADDING_FACTOR = 4


def _release_disk_arrays(arrays):
    for array in arrays:
        release_mapped_pages(array, flush=True)


def _close_cache(array):
    try:
        array.flush()
    finally:
        array._mmap.close()


def _prepare_full_record(uw, *, acquisition_time_unit):
    """
    Check axes and copy metadata, converting acquisitions to seconds.
    """
    data = np.asarray(uw.waveform_data)
    metadata = dict(uw.metadata)
    time = np.asarray(metadata["time_ax_waveform"], dtype=float)
    if data.ndim != 2 or not data.size or time.shape != (data.shape[1],):
        raise ValueError(
            "Expected non-empty (waveforms, samples) data with "
            "matching trace times."
        )
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError(
            "Data must be finite and trace times strictly increasing."
        )
    dt_us = float(metadata["sampling_rate"])
    if (
        not np.isfinite(dt_us)
        or dt_us <= 0
        or not np.allclose(
            np.diff(time), dt_us, rtol=_SAMPLING_RTOL, atol=_SAMPLING_ATOL_US
        )
    ):
        raise ValueError(
            "Trace times must be uniformly sampled at "
            "metadata['sampling_rate'] us."
        )
    times = np.asarray(metadata["time_ax_acquisition"], dtype=float)
    if (
        times.shape != (data.shape[0],)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "Acquisition times must match waveform rows and strictly increase."
        )
    unit = metadata.get("time_ax_acquisition_unit", acquisition_time_unit)
    scales = {"s": 1.0, "ms": 1e-3, "us": 1e-6}
    if unit not in scales:
        raise ValueError(
            "Specify acquisition_time_unit as 's', 'ms', or 'us'."
        )
    metadata.update(
        number_of_samples=data.shape[1],
        number_of_waveforms=data.shape[0],
        time_ax_waveform=time,
        time_ax_acquisition=times * scales[unit],
        time_ax_acquisition_unit="s",
    )
    return UltrasonicDataHandler(data, metadata)


def _filter_response(frequency_mhz, dt_us, options):
    """Return the forward/backward filter gain on a MHz axis."""
    if options['freq_min'] is None and options['freq_max'] is None:
        return np.ones_like(frequency_mhz)
    if options['freq_min'] is not None and options['freq_max'] is not None:
        cutoff, kind = [options['freq_min'], options['freq_max']], "bandpass"
    elif options['freq_min'] is not None:
        cutoff, kind = options['freq_min'], "highpass"
    else:
        cutoff, kind = options['freq_max'], "lowpass"
    sos = butter(
        options['filter_order'],
        cutoff,
        btype=kind,
        fs=1.0 / dt_us,
        output="sos",
    )
    _, transfer = sosfreqz(sos, worN=frequency_mhz, fs=1.0 / dt_us)
    return np.abs(transfer) ** 2


def _block_rows(full_samples, nfft, options):
    if (
        not np.isfinite(options['processing_memory_mb'])
        or options['processing_memory_mb'] <= 0
    ):
        raise ValueError('processing_memory_mb must be positive.')
    if (
        not isinstance(options['processing_block_rows'], int)
        or options['processing_block_rows'] < 1
    ):
        raise ValueError('processing_block_rows must be a positive integer.')
    per_row = max(
        full_samples * np.dtype(np.float64).itemsize * _FILTER_WORK_ARRAYS,
        nfft * np.dtype(np.complex128).itemsize * _FFT_WORK_ARRAYS,
    )
    return max(
        1,
        min(
            options['processing_block_rows'],
            int(options['processing_memory_mb'] * _BYTES_PER_MIB // per_row),
        ),
    )


def _consecutive_block(block, previous, first):
    if previous is not None:
        block = np.concatenate((previous, block))
        first -= 1
    return block, slice(first, first + len(block) - 1)


@contextmanager
def _channel_products(
    full,
    window,
    examples,
    cache_parent,
    *,
    options,
    already_preprocessed=False,
    image_types_to_process,
):
    """Compute requested products from complete traces in blocks.

    Waveforms keep their input units. Times are in µs and frequencies
    in MHz. Input samples are borrowed and left untouched. Copy memmap
    products before leaving this context if they are needed later. Full
    traces are filtered before cropping unless already_preprocessed is
    true.
    """
    selected = image_types_to_process
    count, full_samples = full.waveform_data.shape
    example_waveforms = bool(
        selected.intersection({'full_record_examples', 'direct_waveforms'})
    )
    example_spectra = 'direct_spectrum_examples' in selected
    need_direct = bool(selected.difference({'full_record_examples'}))
    need_filtered = bool(
        selected.intersection({'direct_waveforms', 'direct_amplitude_maps'})
    )
    need_amplitude = bool(
        selected.intersection(
            {'direct_spectrum_maps', 'direct_spectrum_distributions'}
        )
    )
    wave_changes = count > 1 and 'direct_waveform_differences' in selected
    spectral_changes = count > 1 and 'direct_spectral_differences' in selected
    difference_spectra = count > 1 and 'direct_difference_spectra' in selected
    fft_all = need_amplitude or spectral_changes or difference_spectra
    all_rows = need_filtered or fft_all or wave_changes

    metadata = dict(full.metadata)
    sample_slice = slice(None)
    samples = full_samples
    if need_direct:
        direct = UltrasonicDataHandler(
            full.waveform_data, metadata
        ).select_waveform_window(*window)
        metadata = dict(direct.metadata)
        samples = direct.waveform_data.shape[1]
        start = int(
            np.searchsorted(
                full.metadata['time_ax_waveform'],
                metadata['time_ax_waveform'][0],
            )
        )
        sample_slice = slice(start, start + samples)
        del direct

    nfft = nfreq = 0
    frequency = frequency_limit = taper = None
    if fft_all or example_spectra:
        padding = options['spectral_zero_padding_factor']
        taper_fraction = options['spectral_taper_fraction']
        limit = options['spectrum_max_mhz']
        if not isinstance(padding, int) or padding < 1:
            raise ValueError(
                'spectral_zero_padding_factor must be a positive integer.'
            )
        if not 0 <= taper_fraction <= 1:
            raise ValueError('spectral_taper_fraction must lie in [0, 1].')
        padded_length = padding * 2 ** int(np.ceil(np.log2(samples)))
        nfft = max(_MIN_FFT_LENGTH, padded_length)
        all_frequency = rfftfreq(nfft, d=float(full.metadata['sampling_rate']))
        frequency_limit = (
            all_frequency[-1]
            if limit is None
            else min(float(limit), all_frequency[-1])
        )
        if not frequency_limit > 0:
            raise ValueError('spectrum_max_mhz must be positive.')
        nfreq = int(
            np.searchsorted(all_frequency, frequency_limit, side='right')
        )
        frequency = all_frequency[:nfreq]
        if taper_fraction:
            taper = tukey(samples, alpha=taper_fraction)

    def transform(block):
        work = np.array(block, dtype=np.float64, copy=True, order='C')
        if options['spectral_remove_mean']:
            work -= work.mean(axis=-1, keepdims=True)
        if taper is not None:
            work *= taper
        return rfft(work, n=nfft, axis=-1, workers=1)[:, :nfreq]

    rows = _block_rows(full_samples, nfft, options)
    cache_parent = Path(cache_parent)
    cache_parent.mkdir(parents=True, exist_ok=True)
    arrays = []
    with (
        TemporaryDirectory(prefix='uw_plots_', dir=cache_parent) as temporary,
        ExitStack() as resources,
    ):

        def disk_array(name, shape, needed):
            if not needed:
                return None
            array = np.lib.format.open_memmap(
                Path(temporary) / (name + '.npy'),
                mode='w+',
                dtype=np.float64,
                shape=shape,
            )
            resources.callback(_close_cache, array)
            arrays.append(array)
            return array

        filtered = disk_array('direct', (count, samples), need_filtered)
        amplitude = disk_array('amplitude', (count, nfreq), need_amplitude)
        changes = disk_array(
            'waveform_changes', (count - 1, samples), wave_changes
        )
        amplitude_changes = disk_array(
            'amplitude_changes', (count - 1, nfreq), spectral_changes
        )
        change_spectra = disk_array(
            'change_spectra', (count - 1, nfreq), difference_spectra
        )
        example_filtered_full = (
            np.empty((len(examples), full_samples), dtype=np.float64)
            if example_waveforms and not already_preprocessed
            else None
        )
        example_filtered_amplitude = (
            np.empty((len(examples), nfreq), dtype=np.float64)
            if example_spectra and not already_preprocessed
            else None
        )
        previous_direct = previous_transform = None
        spectral_peak = pending_bytes = 0.0
        cache_bytes = sum(array.nbytes for array in arrays)
        budget_bytes = options['processing_memory_mb'] * _BYTES_PER_MIB
        print(
            f'    processing: <= {rows} records/block; '
            f'{cache_bytes / _BYTES_PER_MIB:.1f} MiB temporary disk cache',
            flush=True,
        )
        # With only example plots, visit only those acquisitions.
        work_count = count if all_rows else len(examples)
        for first in range(0, work_count, rows):
            last = min(first + rows, work_count)
            indices = (
                np.arange(first, last) if all_rows else examples[first:last]
            )
            raw = (
                full.waveform_data[first:last]
                if all_rows
                else full.waveform_data[indices]
            )
            if not np.isfinite(raw).all():
                raise ValueError(
                    'Non-finite waveform samples in acquisitions '
                    f'{indices.tolist()}.'
                )
            complete = raw
            if not already_preprocessed:
                block_metadata = dict(
                    full.metadata, number_of_waveforms=len(indices),
                    time_ax_acquisition=full.metadata[
                        'time_ax_acquisition'
                    ][indices],
                )
                complete = UltrasonicDataHandler(raw, block_metadata).bandpass(
                    freqmin=options['freq_min'],
                    freqmax=options['freq_max'],
                    order=options['filter_order'],
                ).waveform_data
                metadata.update(
                    {
                        k: v
                        for k, v in block_metadata.items()
                        if k.startswith('filter_')
                    }
                )
            block = complete[:, sample_slice]
            if filtered is not None:
                filtered[first:last] = block
            transformed = transform(block) if fft_all else None
            amp = np.abs(transformed) if fft_all else None
            if amplitude is not None:
                amplitude[first:last] = amp
            if amp is not None:
                spectral_peak = max(spectral_peak, float(amp.max()))
            if not already_preprocessed and examples.size:
                example_rows = np.flatnonzero(
                    (examples >= indices[0]) & (examples <= indices[-1])
                )
                positions = np.searchsorted(indices, examples[example_rows])
                if example_filtered_full is not None:
                    example_filtered_full[example_rows] = complete[positions]
                if example_spectra and example_rows.size:
                    example_transform = (
                        transformed[positions] if fft_all
                        else transform(block[positions])
                    )
                    example_amp = np.abs(example_transform)
                    example_filtered_amplitude[example_rows] = example_amp
                    spectral_peak = max(
                        spectral_peak, float(example_amp.max())
                    )
                    del example_transform, example_amp
            if wave_changes:
                joined, pairs = _consecutive_block(
                    block, previous_direct, first
                )
                changes[pairs] = np.diff(joined, axis=0)
                previous_direct = np.array(block[-1:], copy=True)
                del joined
            if spectral_changes or difference_spectra:
                joined, pairs = _consecutive_block(
                    transformed, previous_transform, first
                )
                if spectral_changes:
                    amplitude_changes[pairs] = np.diff(np.abs(joined), axis=0)
                if difference_spectra:
                    change_spectra[pairs] = np.abs(np.diff(joined, axis=0))
                previous_transform = np.array(transformed[-1:], copy=True)
                del joined
            pending_bytes += cache_bytes * len(indices) / count
            if pending_bytes >= budget_bytes:
                _release_disk_arrays(arrays)
                release_mapped_pages(full.waveform_data)
                pending_bytes = 0
            del complete, block, transformed, amp, raw
        _release_disk_arrays(arrays)
        difference_metadata = None
        if wave_changes or spectral_changes or difference_spectra:
            times = metadata['time_ax_acquisition']
            difference_metadata = dict(
                metadata,
                number_of_waveforms=count - 1,
                time_ax_acquisition=times[:-1] + 0.5 * np.diff(times),
                difference_definition='next_minus_current',
                difference_time_reference='pair_midpoint',
            )
        example_original_full = (
            full.waveform_data[examples] if examples.size else None
        )
        example_direct = (
            example_original_full[:, sample_slice]
            if examples.size and need_direct
            else None
        )
        example_transform = (
            transform(example_direct) if example_spectra else None
        )
        example_amplitude = (
            np.abs(example_transform) if example_spectra else None
        )
        if example_amplitude is not None:
            spectral_peak = max(spectral_peak, float(example_amplitude.max()))
        if already_preprocessed:
            if example_waveforms:
                example_filtered_full = example_original_full.astype(
                    np.float64, copy=False
                )
            example_filtered_amplitude = example_amplitude
        yield dict(
            filtered=filtered,
            amplitude=amplitude,
            changes=changes,
            amplitude_changes=amplitude_changes,
            change_spectra=change_spectra,
            frequency=frequency,
            frequency_limit=frequency_limit,
            metadata=metadata,
            difference_metadata=difference_metadata,
            example_original_full=example_original_full,
            example_filtered_full=example_filtered_full,
            example_direct=example_direct,
            example_filtered_direct=(
                example_filtered_full[:, sample_slice]
                if example_waveforms and need_direct
                else None
            ),
            example_amplitude=example_amplitude,
            example_filtered_amplitude=example_filtered_amplitude,
            example_phase=(
                np.angle(example_transform)
                if example_spectra and options['show_phase_spectrum']
                else None
            ),
            spectral_peak=spectral_peak or 1.0,
            block_rows=rows,
            cache_bytes=cache_bytes,
            cache_path=temporary,
        )


def _output_stem(infile_path):
    stem = Path(infile_path)
    while stem.suffix:
        stem = stem.with_suffix("")
    return stem.name


def resolve_direct_window(infile_path, channel_name, windows):
    channel = str(channel_name).strip().lower()
    try:
        return tuple(windows[channel])
    except KeyError:
        raise ValueError(
            f"Nessuna finestra definita per il canale {channel_name!r} "
            f"nel file {infile_path!s}."
        ) from None


def choose_examples(number_of_waveforms, options):
    if options['example_indices'] is None:
        if (
            not isinstance(options['number_of_example_waveforms'], int)
            or options['number_of_example_waveforms'] < 1
        ):
            raise ValueError(
                "number_of_example_waveforms must be a positive integer."
            )
        return np.unique(
            np.linspace(
                0,
                number_of_waveforms - 1,
                min(
                    options['number_of_example_waveforms'], number_of_waveforms
                ),
                dtype=int,
            )
        )
    indices = np.asarray(options['example_indices'])
    if (
        indices.ndim != 1
        or not indices.size
        or not np.issubdtype(indices.dtype, np.integer)
    ):
        raise ValueError(
            "example_indices must be a non-empty list of integer indices."
        )
    if np.any(indices < 0) or np.any(indices >= number_of_waveforms):
        raise ValueError(
            "example_indices must lie between 0 and "
            f"{number_of_waveforms - 1}."
        )
    return np.unique(indices)


def _render(method, *args, **kwargs):
    existing = set(plt.get_fignums())
    try:
        return method(*args, **kwargs)
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)
        gc.collect()


def _render_products(
    product, full, examples, window, options, plotter, selected, output,
    already_preprocessed,
):
    waveform_plot = (
        partial(_plot_inversion_waveform, plotter)
        if already_preprocessed else plotter.signal_vs_filtered_signal_plot
    )
    wave_examples = []
    metadata = product['metadata']
    for category, title, original, filtered, axes in (
        ('full_record_examples', 'Full waveform record',
         'example_original_full', 'example_filtered_full', full.metadata),
        ('direct_waveforms', 'Direct arrival',
         'example_direct', 'example_filtered_direct', metadata),
    ):
        if category in selected:
            raw, processed = product[original], product[filtered]
            peak = max(float(np.abs(raw).max()),
                       float(np.abs(processed).max())) or 1.0
            wave_examples.append((category, title, raw, processed, axes, peak))

    acquisition = full.metadata['time_ax_acquisition']
    for row, index in enumerate(examples):
        for category, title, raw, processed, axes, peak in wave_examples:
            extra = (
                {'highlight_window': window}
                if category == 'full_record_examples' else {}
            )
            _render(
                waveform_plot, single_waveform=raw[row],
                single_waveform_filtered=processed[row], metadata=axes,
                freq_max=options['freq_max'],
                outfile_path=output(category, f'_wave_{index:06d}'),
                title=(f'{title}: acquisition {index}\n'
                       f'Experiment time: {acquisition[index]:.3f} s'),
                amplitude_ylim=(-_WAVEFORM_AXIS_MARGIN * peak,
                                _WAVEFORM_AXIS_MARGIN * peak),
                **extra,
            )

    if 'direct_waveforms' in selected:
        _render(
            plotter.uw_all_plot, data=product['filtered'], metadata=metadata,
            step_wf_to_plot=1, highlight_start=0, highlight_end=0,
            max_waveforms=options['number_of_overlay_waveforms'],
            xlim_plot=window[1], ticks_steps_waveforms=None,
            outfile_path=output('direct_waveforms', '_overlay'),
        )
    if 'direct_amplitude_maps' in selected:
        _render(plotter.amplitude_map, product['filtered'], metadata,
                outfile_path=output('direct_amplitude_maps'))

    frequency, limit = product['frequency'], product['frequency_limit']
    spectrum_args = (frequency, product['amplitude'], metadata, limit)
    if 'direct_spectrum_maps' in selected:
        _render(plotter.amplitude_spectrum_map, *spectrum_args,
                outfile_path=output('direct_spectrum_maps'))
    if 'direct_spectrum_distributions' in selected:
        _render(plotter.amplitude_spectrum_distribution, *spectrum_args,
                outfile_path=output('direct_spectrum_distributions'))

    if 'direct_spectrum_examples' in selected:
        spectrum_plot = (
            partial(_plot_inversion_spectrum, plotter)
            if already_preprocessed
            else plotter.filtered_amp_and_phase_spectrum_plot
        )
        show_phase = options['show_phase_spectrum']
        show_filter = options['show_filter_response']
        gain = None
        if show_filter:
            gain = _filter_response(
                frequency, float(full.metadata['sampling_rate']), options
            )
        for row, index in enumerate(examples):
            phase = None
            if show_phase:
                phase = product['example_phase'][row].copy()
                phase[1:][np.abs(np.diff(phase)) > np.pi] = np.nan
            _render(
                spectrum_plot,
                signal_freqs=frequency,
                amp_spectrum=product['example_amplitude'][row],
                phase_spectrum=phase,
                filtered_amp_spectrum=product['example_filtered_amplitude'][
                    row
                ],
                lowpass_filter=gain, freq_max=limit,
                show_phase=show_phase, show_filter=show_filter,
                amplitude_ylim=(0, _SPECTRUM_AXIS_MARGIN
                                * product['spectral_peak']),
                amplitude_unit=full.metadata.get('amplitude_unit', 'a.u.'),
                title=(f'Direct-arrival spectrum: acquisition {index}\n'
                       f'Experiment time: {acquisition[index]:.3f} s'),
                outfile_path=output(
                    'direct_spectrum_examples', f'_wave_{index:06d}'
                ),
            )

    differences = selected.intersection({
        'direct_waveform_differences', 'direct_spectral_differences',
        'direct_difference_spectra',
    })
    if differences and full.waveform_data.shape[0] == 1:
        print('    Single waveform: no consecutive-difference maps.')
        return
    difference_metadata = product['difference_metadata']
    if 'direct_waveform_differences' in differences:
        _render(plotter.amplitude_map, product['changes'], difference_metadata,
                difference=True,
                outfile_path=output('direct_waveform_differences'))
    for category, key, kwargs in (
        ('direct_spectral_differences', 'amplitude_changes',
         {'difference': True}),
        ('direct_difference_spectra', 'change_spectra',
         {'title': 'Spectrum of consecutive waveform differences'}),
    ):
        if category in differences:
            _render(plotter.amplitude_spectrum_map, frequency, product[key],
                    difference_metadata, limit, outfile_path=output(category),
                    **kwargs)


def process_channel(
    uw,
    infile_path,
    channel_name,
    *,
    options,
    output_dirs,
    plotter,
    already_preprocessed=False,
    window_us=None,
    on_products=None,
):
    """Render a channel and expose its requested products to a callback.

    Sample times and window bounds are in µs; acquisition times are
    converted to seconds. The input handler is borrowed. When
    already_preprocessed, render its values without a second filter.
    Output keys select categories and their numeric products.
    Figures created by this call and temporary mappings are released
    on return or error. Callbacks must copy data they need to keep.
    """
    initial_figures = set(plt.get_fignums())
    selected = set(output_dirs).intersection(ALL_IMAGE_TYPES)
    if not selected:
        return
    full = _prepare_full_record(
        uw, acquisition_time_unit=options['acquisition_time_unit']
    )
    window = (
        resolve_direct_window(infile_path, channel_name, options['windows_us'])
        if window_us is None
        else tuple(window_us)
    )
    count = full.waveform_data.shape[0]
    need_examples = bool(
        selected.intersection(
            {
                'full_record_examples',
                'direct_waveforms',
                'direct_spectrum_examples',
            }
        )
    )
    examples = (
        choose_examples(count, options)
        if need_examples
        else np.empty(0, dtype=int)
    )
    safe_channel = str(channel_name).replace(':', '_').replace(' ', '_')
    name = f'{_output_stem(infile_path)}_{safe_channel}'
    window_tag = f'direct_{window[0]:g}-{window[1]:g}us'

    def output(category, suffix=''):
        tag = 'full' if category == 'full_record_examples' else window_tag
        return str(Path(output_dirs[category]) / f'{name}_{tag}{suffix}')

    if 'direct_waveforms' in selected and (
        not isinstance(options['number_of_overlay_waveforms'], int)
        or options['number_of_overlay_waveforms'] < 1
    ):
        raise ValueError(
            'number_of_overlay_waveforms must be a positive integer.'
        )
    print(
        f'  {channel_name}: {count} waveforms; direct window {window} us; '
        f'examples={examples.tolist()}',
        flush=True,
    )
    output_parent = Path(next(iter(output_dirs.values()))).parent
    cache_parent = (
        Path(options['cache_directory'])
        if options['cache_directory'] is not None
        else output_parent / 'processing_cache'
    )

    product = None
    try:
        with _channel_products(
            full, window, examples, cache_parent, options=options,
            already_preprocessed=already_preprocessed,
            image_types_to_process=selected,
        ) as product:
            _render_products(
                product, full, examples, window, options, plotter,
                selected, output, already_preprocessed,
            )
            if on_products is not None:
                _render(on_products, product, plotter)
    finally:
        for number in set(plt.get_fignums()) - initial_figures:
            plt.close(number)
        if product is not None:
            product.clear()
        gc.collect()


def inspect_experiment(
    manager,
    machine_name,
    experiment_name,
    data_type,
    *,
    options,
    plot_settings,
    image_types,
):
    """Export products and count failed files or channels."""
    unknown = set(image_types).difference(ALL_IMAGE_TYPES)
    if unknown:
        raise ValueError(f'Unknown image categories: {sorted(unknown)}')
    if not image_types:
        print('No image categories selected; nothing to process.')
        return 0
    inputs = manager.make_infile_path_list(
        machine_name, experiment_name, data_type=data_type
    )
    folders = manager.make_images_folders(
        machine_name, experiment_name, image_types
    )
    output_dirs = dict(zip(image_types, folders))
    plotter = DataPlotter(settings=plot_settings)
    failures = 0
    for infile_path in sorted(inputs):
        acquisition = uw = None
        print(f'PROCESSING UW DATA IN {infile_path}:', flush=True)
        try:
            acquisition = UltrasonicDataHandler.open(Path(infile_path))
            # Release each completed channel before moving to the next
            # one.
            names = (
                list(acquisition.channels)
                if isinstance(acquisition, MultiChannelUltrasonicDataHandler)
                else [None]
            )
            for name in names:
                uw = (
                    acquisition.channels.pop(name)
                    if name is not None
                    else acquisition
                )
                channel_name = (
                    name
                    if name is not None
                    else uw.metadata.get('channel_name', 'channel')
                )
                try:
                    process_channel(
                        uw,
                        infile_path,
                        channel_name,
                        options=options,
                        plotter=plotter,
                        output_dirs=output_dirs,
                    )
                except Exception:
                    failures += 1
                    traceback.print_exc()
                finally:
                    uw = None
                    gc.collect()
        except Exception:
            failures += 1
            traceback.print_exc()
        finally:
            # Do not retain the previous input while the next reader
            # allocates.
            acquisition = uw = None
            gc.collect()
    return failures


def _window(
    paired,
    metadata,
    stf,
    params,
    assembly,
    options,
    *,
    update_assembly,
    predict_windows,
):
    explicit = options.get('window_us')
    if explicit is None:
        explicit = params.get('adaptive_inversion', {}).get('signal_window_us')
    if explicit is None:
        explicit = params.get('wave_difference_diagnostic', {}).get(
            'window_us'
        )
    time = np.asarray(metadata['time_ax_waveform'], dtype=float)
    if explicit is not None:
        lo, hi = map(float, explicit)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError('Invalid mechanical inspection window_us.')
        dt_us = float(np.median(np.diff(time)))
        tolerance = dt_us * _EXPLICIT_WINDOW_MARGIN_IN_SAMPLES
        if lo < time[0] - tolerance or hi > time[-1] + tolerance:
            raise ValueError(
                'Mechanical inspection window lies outside the samples '
                'available to the inversion.'
            )
        # Match the inclusive sample mask used by the diagnostic and
        # solver.
        mask = (time >= lo) & (time <= hi)
    else:
        first = deepcopy(assembly)
        update_assembly(
            assembly_dict=first, mech_data=next(paired.itertuples(index=False))
        )
        windows = predict_windows(
            first,
            params['velocity_initial_list'],
            wave_type=first['wave_type'],
        )
        source_time = np.asarray(stf.metadata['time_ax_waveform'])
        mask = direct_misfit_interval(
            time,
            arrival_min_us=windows['direct'][0],
            arrival_max_us=windows['direct'][1],
            stf_duration_us=float(source_time[-1] - source_time[0]),
            padding_us=params['direct_window_padding_us'],
        )
        if np.asarray(mask).dtype != bool:
            selected = np.zeros(time.size, dtype=bool)
            selected[mask] = True
            mask = selected
    selected = time[mask]
    if selected.size < 4:
        raise ValueError(
            'Mechanical inspection direct window has fewer than four samples.'
        )
    return float(selected[0]), float(selected[-1])


def _write_selection(base, infile_path, paired, raw_times, channel, window,
                     params, channel_options):
    indices = paired['uw_idx'].to_numpy()
    times = paired['uw_time_s'].to_numpy(dtype=float)
    record_column = 'records_na' if 'records_na' in paired else 'Index'
    endpoints = {}
    for name, i in (('first', 0), ('last', -1)):
        endpoint = {
            'uw_idx': int(indices[i]),
            'uw_time_s': float(times[i]),
            'mechanical_time_s': float(paired['time_s'].iloc[i]),
        }
        if record_column in paired:
            value = paired[record_column].iloc[i]
            endpoint['record'] = float(value) if np.isfinite(value) else None
        endpoints[name] = endpoint
    with (base / 'selected_records.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ['selection_position', 'input_acquisition_time_s', *paired.columns]
        )
        for i, row in enumerate(paired.itertuples(index=False, name=None)):
            writer.writerow([i, float(raw_times[indices[i]]), *row])
    summary = {
        'schema': 1,
        'input_file': str(Path(infile_path).resolve()),
        'inspection_api': 'lab_uw.workflows.inspection',
        'channel': channel,
        'number_of_waveforms': len(indices),
        'direct_window_us': list(window),
        **endpoints,
        'maximum_selected_index_gap': (
            int(np.diff(indices).max()) if len(indices) > 1 else 0
        ),
        'maximum_selected_time_gap_s': (
            float(np.diff(times).max()) if len(times) > 1 else 0.
        ),
        'frequency_min_mhz': params.get('frequency_min'),
        'frequency_cutoff_mhz': params.get('frequency_cutoff'),
        'minimum_SNR_configured': params.get('minimum_SNR'),
        'stage': 'after_mechanical_selection_before_SNR',
        'input_already_preprocessed': True,
        'additional_signal_filter': False,
        'SNR_selection_applied': False,
        'amplitude_normalization': False,
        'time_alignment': False,
        'spectrum_remove_mean': bool(channel_options['spectral_remove_mean']),
        'spectrum_taper_fraction': channel_options['spectral_taper_fraction'],
        'processing_memory_mb': channel_options['processing_memory_mb'],
        'record_column': record_column,
    }
    (base / 'selected_records.json').write_text(
        json.dumps(summary, indent=2) + '\n'
    )


@contextmanager
def _selected_record(data, indices, metadata, times, directory, options):
    """Borrow input samples and own the temporary selection mapping."""
    selected_metadata = dict(
        metadata, number_of_waveforms=len(indices),
        time_ax_acquisition=times.copy(), time_ax_acquisition_unit='s',
    )
    row_bytes = data.shape[1] * data.dtype.itemsize
    budget_bytes = options['processing_memory_mb'] * _BYTES_PER_MIB
    rows = max(1, min(options['processing_block_rows'],
                      int(budget_bytes // max(1, 2 * row_bytes))))
    with TemporaryDirectory(prefix='selected_input_', dir=directory) as temp:
        selected = np.lib.format.open_memmap(
            Path(temp) / 'input.npy', mode='w+', dtype=data.dtype,
            shape=(len(indices), data.shape[1]),
        )
        try:
            pending_bytes = 0
            for first in range(0, len(indices), rows):
                last = min(first + rows, len(indices))
                selected[first:last] = data[indices[first:last]]
                pending_bytes += (last - first) * row_bytes
                if pending_bytes >= budget_bytes:
                    release_mapped_pages(selected, flush=True)
                    release_mapped_pages(data)
                    pending_bytes = 0
            release_mapped_pages(selected, flush=True)
            yield UltrasonicDataHandler(selected, selected_metadata)
        finally:
            selected._mmap.close()


def inspect_selected(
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
):
    """Inspect preprocessed records and return the plots-only flag.

    Copy selected rows in bounded blocks to a temporary disk array.
    Preserve the waveform values and the synchronized acquisition times.
    """
    options = params.get('mechanical_selection_inspection', {})
    if not options.get('enabled', False):
        return False
    if paired.empty:
        return bool(options.get('only', False))
    data = np.asarray(observed_waveform_data)
    indices = np.asarray(paired['uw_idx'])
    if (
        data.ndim != 2
        or indices.ndim != 1
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices < 0)
        or np.any(indices >= len(data))
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError(
            'Mechanical inspection needs increasing, unique, '
            'valid uw_idx rows.'
        )
    times = np.asarray(paired['uw_time_s'], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(
            'Mechanical inspection synchronized UW times must strictly '
            'increase.'
        )
    window = _window(
        paired,
        waveform_metadata,
        stf_handler,
        params,
        assembly_dict,
        options,
        update_assembly=update_assembly,
        predict_windows=predict_windows,
    )
    budget = float(options.get('processing_memory_mb', 32))
    if not np.isfinite(budget) or budget <= 0:
        raise ValueError('processing_memory_mb must be positive.')
    block_rows = int(options.get('processing_block_rows', 128))
    if block_rows < 1:
        raise ValueError('processing_block_rows must be positive.')
    plot_settings = {
        **INSPECTION_PLOT_STYLE,
        'processing_memory_mb': budget,
        'additional_formats': ('.pdf',) if options.get('save_pdf') else (),
        'dpi': int(options.get('dpi', 200)),
        'pdf_raster_dpi': 150,
        'map_max_columns': int(options.get('map_max_columns', 1600)),
        'map_max_rows': int(options.get('map_max_rows', 1024)),
    }
    channel_options = {
        'processing_memory_mb': budget,
        'processing_block_rows': block_rows,
        'number_of_example_waveforms': int(
            options.get('number_of_example_waveforms', 30)
        ),
        'example_indices': None,
        'number_of_overlay_waveforms': int(
            options.get('number_of_overlay_waveforms', 12)
        ),
        'acquisition_time_unit': 's',
        'cache_directory': None,
        'freq_min': None,
        'freq_max': None,
        'spectrum_max_mhz': options.get(
            'spectrum_max_mhz', params.get('frequency_cutoff')
        ),
        'spectral_remove_mean': options.get('spectral_remove_mean', True),
        'spectral_taper_fraction': options.get(
            'spectral_taper_fraction', _DDS_SPECTRAL_TAPER_FRACTION
        ),
        'spectral_zero_padding_factor': options.get(
            'spectral_zero_padding_factor', _DDS_SPECTRAL_ZERO_PADDING_FACTOR
        ),
        'show_filter_response': False,
        'show_phase_spectrum': False,
    }
    subdirectory = options.get(
        'output_subdirectory', 'mechanical_selection_inspection'
    )
    if (
        not subdirectory
        or Path(subdirectory).is_absolute()
        or len(Path(subdirectory).parts) != 1
        or subdirectory in ('.', '..')
    ):
        raise ValueError(
            'Inspection output_subdirectory must be one relative folder name.'
        )
    base = (
        Path(params['outdir_path_image'])
        / subdirectory
        / Path(infile_path).name.split('.')[0]
    )
    base.mkdir(parents=True, exist_ok=True)
    output_dirs = {key: base / key for key in DDS_IMAGE_TYPES}
    for directory in output_dirs.values():
        directory.mkdir(exist_ok=True)
    channel = str(
        waveform_metadata.get(
            'channel_name', waveform_metadata.get('channel', 'not_recorded')
        )
    )
    if channel == 'not_recorded':
        print(
            'Mechanical inspection: input metadata does not identify '
            'the channel; using the SAME input matrix as inversion.',
            flush=True,
        )
    raw_times = np.asarray(
        waveform_metadata['time_ax_acquisition'], dtype=float
    )
    _write_selection(
        base, infile_path, paired, raw_times, channel, window, params,
        channel_options,
    )
    print(
        f'Mechanical inspection: {len(indices)} exact selected waveforms, '
        f'channel={channel}, '
        f'UW indices [{indices[0]}, {indices[-1]}], synchronized times '
        f'[{times[0]:.6f}, {times[-1]:.6f}] s; '
        f'window={window} us. No additional signal filtering. Output: {base}',
        flush=True,
    )
    with _selected_record(
        data, indices, waveform_metadata, times, base, channel_options
    ) as handler, plt.rc_context():
        process_channel(
            handler, Path(infile_path), channel, options=channel_options,
            output_dirs=output_dirs,
            plotter=DataPlotter(settings=plot_settings),
            already_preprocessed=True, window_us=window,
            on_products=partial(
                plot_inspection_overview, paired=paired,
                output=base / 'stress_and_direct_arrivals',
            ),
        )
    return bool(options.get('only', False))
