"""Quick inspection of newly acquired UW data.

Edit USER CONFIGURATION and run:
    poetry run python visual_ispection_standard.py
"""

import matplotlib

from lab_uw.directory_manager import DirectoryManager


# ---------------- USER CONFIGURATION ----------------
base_dir = "/home/michele/Desktop/Dottorato/active_source_implementation"
machine_name = "big_biax"
experiment_name = "084"
data_type = "uw_data/data_tsv_files"

# IMPORTANT: replace these illustrative limits with those in the inversion.
# This single window controls every direct-arrival figure AND its FFT input.
direct_window_s_us = (10.0, 69.)
direct_window_p_us = (10.0, 69.)

direct_window_overrides_us = {
    "ch:1": direct_window_s_us,
    "ch:2": direct_window_p_us,
}

number_of_example_waveforms = 30   # first, middle, last; per file and channel
example_indices = None           # optional explicit indices, e.g. [0, 1200, 2400]
number_of_overlay_waveforms = 12

freq_min = 0.1                  # MHz; None for a low-pass filter
freq_max = 2.6                   # MHz; None for a high-pass filter
filter_order = 4
spectrum_max_mhz = 8.0           # plot limit; None displays the Nyquist range
show_filter_response = False      # optional dimensionless secondary axis
show_phase_spectrum = False
spectral_remove_mean = True
spectral_taper_fraction = 0.10     # total Tukey alpha, as in spectral_diagnostics.py
spectral_zero_padding_factor = 4  # interpolates FFT, without adding resolution

# Target workspace for numeric blocks, excluding input, examples and figures.
processing_memory_mb = 32
processing_block_rows = 128
map_max_columns = 1600
map_max_rows = 1024
cache_directory = None  # None uses a temporary folder beside the output images

# Unit of time_ax_acquisition as supplied by reader. Existing plots
# treated it as seconds. If the reader supplies microseconds, set "us" here.
# Explicit metadata['time_ax_acquisition_unit'], when present, takes priority.
acquisition_time_unit = "s"        # allowed values: "s", "ms", "us"

save_pdf = True
output_format = ".png"
dpi = 300
pdf_raster_dpi = 150

# Uncomment a category to compute and export its products.
image_types = (
    "full_record_examples",
    "direct_waveforms",
    "direct_amplitude_maps",
    "direct_spectrum_maps",
    # "direct_spectrum_distributions",
    "direct_spectrum_examples",
    # "direct_waveform_differences",
    # "direct_spectral_differences",
    # "direct_difference_spectra",
)
# ---------------- END USER CONFIGURATION ----------------


def main():
    """Export the configured products for each channel of each input."""
    matplotlib.use("Agg")
    from lab_uw.visualization.data import INSPECTION_PLOT_STYLE
    from lab_uw.workflows.inspection import inspect_experiment

    failures = inspect_experiment(
        DirectoryManager(base_dir=base_dir),
        machine_name,
        experiment_name,
        data_type,
        image_types=image_types,
        options={
            "windows_us": direct_window_overrides_us,
            "number_of_example_waveforms": number_of_example_waveforms,
            "example_indices": example_indices,
            "number_of_overlay_waveforms": number_of_overlay_waveforms,
            "freq_min": freq_min,
            "freq_max": freq_max,
            "filter_order": filter_order,
            "spectrum_max_mhz": spectrum_max_mhz,
            "show_filter_response": show_filter_response,
            "show_phase_spectrum": show_phase_spectrum,
            "spectral_remove_mean": spectral_remove_mean,
            "spectral_taper_fraction": spectral_taper_fraction,
            "spectral_zero_padding_factor": spectral_zero_padding_factor,
            "processing_memory_mb": processing_memory_mb,
            "processing_block_rows": processing_block_rows,
            "cache_directory": cache_directory,
            "acquisition_time_unit": acquisition_time_unit,
        },
        plot_settings={
            **INSPECTION_PLOT_STYLE,
            "processing_memory_mb": processing_memory_mb,
            "map_max_columns": map_max_columns,
            "map_max_rows": map_max_rows,
            "format": output_format,
            "dpi": dpi,
            "additional_formats": (".pdf",) if save_pdf else (),
            "pdf_raster_dpi": pdf_raster_dpi,
        },
    )
    if failures:
        raise SystemExit(
            f"Processing completed with {failures} failed file(s)/channel(s). "
            "See tracebacks above."
        )


if __name__ == "__main__":
    main()
