import numpy as np
import pandas as pd
import pytest

from lab_uw.mechanical_inspection import inspect_selected
from lab_uw.visualization import data as visualization_data


@pytest.mark.parametrize(
    "custom_hook", [True, False], ids=["override", "fallback"]
)
def test_script_path_releases_source_pages(tmp_path, monkeypatch, custom_hook):
    import visual_ispection_standard as inspection

    source = np.lib.format.open_memmap(
        tmp_path / "source.npy", mode="w+", dtype=float, shape=(6, 101)
    )
    source[:] = np.arange(source.size).reshape(source.shape)
    time = np.linspace(0, 5, 101)
    indices = [0, 2, 5]
    paired = pd.DataFrame(
        {
            "uw_idx": indices,
            "uw_time_s": [1.0, 2.0, 3.0],
            "time_s": [1.0, 2.0, 3.0],
        }
    )
    calls = []

    class CustomPlotter:
        @staticmethod
        def _release_mapped_pages(data):
            calls.append(("override", data))

    def fallback(data):
        calls.append(("fallback", data))

    def inspect(handler, *args, **kwargs):
        assert kwargs["already_preprocessed"]
        np.testing.assert_array_equal(handler.waveform_data, source[indices])

    monkeypatch.setattr(inspection, "process_channel", inspect)
    monkeypatch.setattr(inspection, "image_types", ())
    monkeypatch.setattr(visualization_data, "_release_mapped_pages", fallback)
    hook = "from visual_ispection_standard import TestPlotter as Plotter\n"
    if custom_hook:
        monkeypatch.setattr(
            inspection, "TestPlotter", CustomPlotter, raising=False
        )
    script = tmp_path / "custom_inspection.py"
    script.write_text(
        "import visual_ispection_standard as inspection\n"
        "def __getattr__(name):\n"
        "    return getattr(inspection, name)\n"
        + (hook if custom_hook else ""),
        encoding="utf-8",
    )

    assert inspect_selected(
        {},
        paired=paired,
        observed_waveform_data=source,
        waveform_metadata={
            "time_ax_waveform": time,
            "time_ax_acquisition": np.arange(len(source), dtype=float),
            "sampling_rate": time[1],
        },
        stf_handler=None,
        assembly_dict={},
        infile_path=tmp_path / "uw.tsv",
        params={
            "outdir_path_image": tmp_path,
            "mechanical_selection_inspection": {
                "enabled": True,
                "only": True,
                "script_path": script,
                "window_us": [1.0, 3.0],
                "processing_memory_mb": 0.001,
                "processing_block_rows": 1,
            },
        },
    )
    assert len(calls) == 1
    selected_hook, released = calls[0]
    assert selected_hook == ("override" if custom_hook else "fallback")
    assert released.shape == (6, 101)
    assert np.shares_memory(released, source)
