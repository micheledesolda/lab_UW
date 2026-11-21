"""Contracts of the standalone objective module."""
import subprocess
import sys
import unittest
from pathlib import Path


class ObjectiveImportTests(unittest.TestCase):
    def test_standalone_import_does_not_load_forward_graphics_or_data(self):
        # A new interpreter avoids contamination by earlier model tests.
        code = """
import sys
from lab_uw.inversion import objective
for prefix in (
    'lab_uw.modeling',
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


if __name__ == "__main__":
    unittest.main()
