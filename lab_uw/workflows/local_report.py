"""Read the fields needed for a DDS run's final profile report."""

from lab_uw.data_io.adaptive_results import load_pickle_stream
from lab_uw.execution.selection import enabled
from lab_uw.visualization.profiles import plot_local_summary


_PROFILE_FIELDS = (
    "global_best_misfit", "acquisition_time_s", "shear_stress_MPa",
    "avg_gouge_velocity", "kinematic_velocity_m_s",
    "x_axis_cm", "velocity_profile", "damping_profile",
    "gouge_1_eta", "gouge_1_velocity", "gouge_1_damping",
    "gouge_1_thickness_cm",
    "gouge_2_eta", "gouge_2_velocity", "gouge_2_damping",
    "gouge_2_thickness_cm",
)


def write_local_summary(results_path, params):
    if not params.get("plot_local_summary", True):
        return
    if not params.get("run_local_inversion", True):
        print("Local inversion disabled: skipped local profile plots.")
        return

    rows = load_pickle_stream(results_path, fields=_PROFILE_FIELDS)
    if enabled(params) and not any(
        "global_best_misfit" not in row and "gouge_1_velocity" in row
        for row in rows
    ):
        print("Adaptive summary deferred: no completed local records yet.")
        return
    plot_local_summary(rows, results_path)
