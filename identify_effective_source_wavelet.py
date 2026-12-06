"""Interactive entry point for effective reference-wavelet identification."""

import sys

import numpy as np


def pick_direct_arrival(
    observed_time: np.ndarray, waveform: np.ndarray,
) -> tuple[float, float]:
    """
    Lets the user pick two times: start and end of the direct arrival.

    Parameters
    ----------
    observed_time : np.ndarray
        1D array of time samples.
    waveform : np.ndarray
        Single 1D waveform.

    Returns
    -------
    (t_start_direct, t_end_direct) : (float, float)
        The two picked times in ascending order.
    """
    import matplotlib

    from lab_uw.visualization.interactive import InteractivePlotter

    print("Matplotlib backend:", matplotlib.get_backend())

    picks = InteractivePlotter().manual_pick_arrival_times(
        observed_time=observed_time,
        observed_waveform=waveform,
        start_time=0.0,
        outfile_path=None
    )
    if len(picks) < 2:
        sys.exit("Not enough picks made. Please re-run and pick at least 2 times.")
    a, b = sorted(picks)
    return a, b


def main():
    import matplotlib

    matplotlib.use("TkAgg", force=True)
    from lab_uw.workflows.wavelet import run_wavelet_workflow

    # ---------------- USER CONFIGURATION ----------------
    base_dir = "/home/michele/Desktop/Dottorato/active_source_implementation"
    machine_name = "on_bench"
    experiment_name = "STF_pfake500_s250_multichannel"
    data_type = "uw_data/data_tsv_files/only"
    wave_type = "_s"
    block_metadata_filename = "blocks_metadata.json"
    block_id = "on_bench_STF2"
    # Guess or define a margin, step_size
    search_margin = 1    # [mus] +/- interval search around the user pick
    step_size = 0.01     # [mus] increments step. At best should be the sampling frequency
    freqmin = 0.1
    freqmax = 6.0
    # ---------------- END USER CONFIGURATION ----------------

    run_wavelet_workflow(
        base_dir=base_dir,
        machine_name=machine_name,
        experiment_name=experiment_name,
        data_type=data_type,
        wave_type=wave_type,
        block_metadata_filename=block_metadata_filename,
        block_id=block_id,
        search_margin=search_margin,
        step_size=step_size,
        freqmin=freqmin,
        freqmax=freqmax,
        pick_arrival=pick_direct_arrival,
    )


if __name__ == "__main__":
    main()
