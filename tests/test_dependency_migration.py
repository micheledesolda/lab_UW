"""Pin split modules to their original callers and individual import statements."""

import json
import subprocess
from pathlib import Path

import pytest

CALLER = "lab_uw/modeling/example.py"
OLD = "lab_uw.data_io.original"
FIRST = "lab_uw.data_io.first"
SECOND = "lab_uw.data_io.second"
ORIGINAL = "from lab_uw.data_io.original import A, B\n"
SPLIT = (
    "from lab_uw.data_io.first import A\nfrom lab_uw.data_io.second import Renamed\n"
)
MOVES = (
    (
        "modeling/example",
        "<module>",
        "data_io.original",
        {"A": "data_io.first.A", "B": "data_io.second.Renamed"},
    ),
)
PREVIOUS = {
    (CALLER, "responsibility-cycle", OLD): 1,
    (CALLER, "import-direction", "<module>", OLD + ".A"): 1,
    (CALLER, "import-direction", "<module>", OLD + ".B"): 1,
}


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import allowances

    return allowances


def _original(source=ORIGINAL):
    return {
        CALLER: source,
        "lab_uw/data_io/original.py": "import lab_uw.modeling.example\n",
    }


def _current(source=SPLIT):
    return {
        CALLER: source,
        "lab_uw/data_io/first.py": "import lab_uw.modeling.example\n",
        "lab_uw/data_io/second.py": "",
    }


def _converted(gate):
    return gate.migrate_dependencies(PREVIOUS, _original(), _current(), MOVES)


def test_split_and_rename_replace_only_committed_findings(gate):
    pinned = _converted(gate)
    assert pinned.keys().isdisjoint(PREVIOUS)
    assert len(pinned) == 4
    effective = gate.dependency_allowances(pinned, _current("# moved\n" + SPLIT))
    measured, _ = gate.measure_architecture(_current())
    assert effective == {k: v for k, v in measured.items() if k[0] == CALLER}
    assert PREVIOUS.keys().isdisjoint(effective)


@pytest.mark.parametrize(
    "old",
    [
        ORIGINAL.replace("A, B", "A"),
        ORIGINAL + ORIGINAL,
        ORIGINAL.replace("A, B", "A as X, B"),
    ],
)
def test_original_partition_is_exact(gate, old):
    with pytest.raises(ValueError, match="original imports"):
        gate.migrate_dependencies(PREVIOUS, _original(old), _current(), MOVES)


@pytest.mark.parametrize("missing", list(PREVIOUS))
def test_no_migration_without_each_previous_allowance(gate, missing):
    incomplete = PREVIOUS.copy()
    del incomplete[missing]
    with pytest.raises(ValueError, match="allowance"):
        gate.migrate_dependencies(incomplete, _original(), _current(), MOVES)


@pytest.mark.parametrize(
    "source",
    [
        SPLIT.replace("import A", "import A, Extra"),
        SPLIT.replace("import A", "import A as X"),
        SPLIT.replace("import A", "import Other"),
        SPLIT.replace("Renamed", "B"),
        SPLIT.replace("lab_uw.data_io.first", "..data_io.first"),
        SPLIT.replace(
            "from lab_uw.data_io.first", "def local():\n    from lab_uw.data_io.first"
        ),
        SPLIT.replace(
            "from lab_uw.data_io.first import A", "import lab_uw.data_io.first.A"
        ),
        SPLIT + "from lab_uw.data_io.second import Renamed\n",
        SPLIT + "from lab_uw.data_io import first\n",
        SPLIT.replace("second", "first"),
        SPLIT.splitlines()[0],
    ],
)
def test_import_changes_fail_during_and_after_conversion(gate, source):
    changed = _current(source)
    with pytest.raises(ValueError, match="changed import"):
        gate.migrate_dependencies(PREVIOUS, _original(), changed, MOVES)
    with pytest.raises(ValueError, match="changed import"):
        gate.dependency_allowances(_converted(gate), changed)


def test_caller_transfer_or_simultaneous_old_and_new_paths_fail(gate):
    moved = _current("")
    moved["lab_uw/modeling/other.py"] = SPLIT
    with pytest.raises(ValueError, match="changed import"):
        gate.migrate_dependencies(PREVIOUS, _original(), moved, MOVES)
    with pytest.raises(ValueError, match="obsolete import"):
        gate.migrate_dependencies(
            PREVIOUS, _original(), _current(SPLIT + ORIGINAL), MOVES
        )


def test_removing_an_import_drops_both_rules(gate):
    moves = (
        ("modeling/example", "<module>", "data_io.original", {"A": None, "B": None}),
    )
    assert gate.migrate_dependencies(PREVIOUS, _original(), _current(""), moves) == {}


def test_against_git_revision_blocks_reinstatement_and_growth(
    gate, tmp_path, monkeypatch
):
    from check import _baseline

    monkeypatch.chdir(tmp_path)
    path = Path("tools/architecture-baseline.json")
    path.parent.mkdir()
    path.write_text(
        json.dumps({CALLER: [[*key[1:], v] for key, v in PREVIOUS.items()]})
    )
    for name, source in _original().items():
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text(source)
    subprocess.run(["git", "init", "-q"], check=True)
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(gate, "DEPENDENCY_BASE", revision)
    monkeypatch.setattr(gate, "DEPENDENCY_MOVES", MOVES)
    converted = _converted(gate)
    args = (path, _baseline, {}, _current())
    assert not gate.baseline_grew(revision, converted, *args)
    assert gate.baseline_grew("HEAD", converted | PREVIOUS, *args)
    larger = dict.fromkeys(converted, 2)
    assert gate.baseline_grew(revision, larger, *args)
    broad = {(CALLER, "responsibility-cycle", FIRST): 1}
    assert gate.baseline_grew(revision, converted | broad, *args)
