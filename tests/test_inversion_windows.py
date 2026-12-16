import unittest

import numpy as np

from lab_uw.processing.windows import direct_misfit_interval


class InversionWindowTests(unittest.TestCase):
    def test_window_covers_search_range_but_not_full_record(self):
        time = np.arange(0.0, 30.0, 0.01)
        indices = direct_misfit_interval(
            time,
            arrival_min_us=10.0,
            arrival_max_us=11.0,
            stf_duration_us=2.0,
            padding_us=0.25,
        )
        selected = time[indices]
        self.assertGreaterEqual(selected[0], 9.75)
        self.assertLessEqual(selected[-1], 13.25)
        self.assertLess(indices.size, time.size // 4)

    def test_candidate_velocity_does_not_change_window(self):
        time = np.arange(0.0, 20.0, 0.02)
        kwargs = dict(
            arrival_min_us=7.0,
            arrival_max_us=8.0,
            stf_duration_us=1.5,
            padding_us=0.2,
        )
        first = direct_misfit_interval(time, **kwargs)
        second = direct_misfit_interval(time, **kwargs)
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()


def update(assembly_dict, mech_data):
    assembly_dict["idx_wave"] = mech_data.uw_idx


def predict(first, velocities, *, wave_type):
    assert first["idx_wave"] == 4
    assert velocities == [0.1, 0.2] and wave_type == "_p"
    return {"direct": (4.0, 5.0)}


def test_automatic_diagnostics_use_configured_global_packet():
    import pandas as pd

    from lab_uw.analysis.dds_inspection import _window
    from lab_uw.processing.windows import initial_gate_window

    paired = pd.DataFrame({"uw_idx": [4]})
    time = np.arange(0.0, 11.0)
    params = dict(
        velocity_initial_list=[0.1, 0.2],
        misfit_duration_us=3.0,
        local_misfit_duration_us=1.0,
        direct_window_padding_us=0.0,
    )
    assembly = {"wave_type": "_p"}

    callbacks = dict(update_assembly=update, predict_windows=predict)
    mask, _ = initial_gate_window(
        list(paired.itertuples(index=False)),
        time,
        params,
        assembly,
        {},
        **callbacks,
    )
    np.testing.assert_array_equal(time[mask], [4.0, 5.0, 6.0, 7.0, 8.0])
    assert _window(
        paired, {"time_ax_waveform": time}, params, assembly, {}, **callbacks
    ) == (4.0, 8.0)
    assert assembly == {"wave_type": "_p"}
