"""Contracts of the standalone objective module and its historical aliases."""
import pickle
import subprocess
import sys
import unittest
from pathlib import Path


NAMES = (
    "_waveform_interval_indices",
    "relative_waveform_objective",
    "fit_trace_scale",
    "fit_spectral_amplitude_scale",
    "compute_log_spectral_amplitude_misfit",
    "compute_combined_initial_model_misfit",
)


class ObjectiveImportTests(unittest.TestCase):
    def test_standalone_import_does_not_load_forward_graphics_or_data(self):
        # A new interpreter avoids contamination by earlier model tests.
        code = """
import sys
from lab_uw.inversion import objective
for prefix in (
    'lab_uw.forward_modeling', 'lab_uw.fd1d', 'lab_uw.simulation_setup',
    'lab_uw.data_io', 'lab_uw.visualization', 'matplotlib',
):
    assert not any(name == prefix or name.startswith(prefix + '.')
                   for name in sys.modules), prefix
assert callable(objective.relative_waveform_objective)
"""
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            check=True, capture_output=True, text=True,
        )

    def test_old_and_new_paths_export_the_same_function_objects(self):
        from lab_uw import forward_modeling
        from lab_uw.inversion import objective

        for name in NAMES:
            with self.subTest(name=name):
                self.assertIs(getattr(forward_modeling, name), getattr(objective, name))

    def test_historical_function_pickle_references_still_resolve(self):
        from lab_uw.inversion import objective

        for name in NAMES:
            with self.subTest(name=name):
                # GLOBAL references use the historical module/name pair.
                # These are trusted literals, not external checkpoint bytes.
                reference = f"clab_uw.forward_modeling\n{name}\n.".encode("ascii")
                self.assertIs(pickle.loads(reference), getattr(objective, name))


if __name__ == "__main__":
    unittest.main()
