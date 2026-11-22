from pathlib import Path

import pytest

from lab_uw.data_io.paths import ProjectPaths


def test_list_files_preserves_order_and_uses_the_supplied_folder(tmp_path):
    paths = ProjectPaths.from_base(tmp_path)
    folder = paths.data_dir("test", "machine_1", "raw_data")
    paths.ensure_dirs(folder / "folder.tsv")
    for name in ("z.tsv", "a.TSV", "readme.txt"):
        (folder / name).touch()

    assert paths.list_files(folder) == [
        folder / "a.TSV", folder / "readme.txt", folder / "z.tsv",
    ]
    assert paths.list_files(folder, exts=[".tsv"]) == [
        folder / "a.TSV", folder / "z.tsv",
    ]
    assert paths.data_dir("test", "machine_1", folder) == folder
    with pytest.raises(FileNotFoundError, match="Directory not found"):
        paths.list_files(folder / "absent")


def test_output_roots_and_creation_order(tmp_path):
    paths = ProjectPaths.from_base(tmp_path)
    analysis = paths.analysis_root("test", "experiment_1")
    images = paths.images_root("test", "experiment_1")
    experiment = tmp_path / "experiments_test" / "experiment_1"
    assert analysis == experiment / "data_analysis"
    assert images == experiment / "standard_images"
    assert not experiment.exists()
    expected = [analysis / "velocity", analysis / "stress", images / "plots"]
    assert paths.ensure_dirs(*expected) == expected
    assert paths.ensure_dirs(*expected) == expected
    assert all(folder.is_dir() for folder in expected)
    occupied = analysis / "occupied"
    occupied.touch()
    with pytest.raises(FileExistsError):
        paths.ensure_dirs(occupied)


def test_base_precedence_resolves_relative_paths(tmp_path, monkeypatch):
    workdir = tmp_path / "working"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    monkeypatch.setenv("LAB_UW_BASE", "../environment")

    assert ProjectPaths.from_base(Path("../explicit")).base_dir == (
        tmp_path / "explicit"
    )
    assert ProjectPaths.from_base().base_dir == tmp_path / "environment"
    monkeypatch.setenv("LAB_UW_BASE", "")
    assert ProjectPaths.from_base().base_dir == tmp_path
    assert sorted(p.name for p in tmp_path.iterdir()) == ["working"]
