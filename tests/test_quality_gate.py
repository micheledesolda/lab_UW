"""Exercise the actual quality command in small independent repositories."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def check(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    (tmp_path / "pyproject.toml").write_bytes((ROOT / "pyproject.toml").read_bytes())
    (tmp_path / "tools").mkdir()
    checker = tmp_path / "tools/check.py"
    checker.write_bytes((ROOT / "tools/check.py").read_bytes())

    def run(source, baseline=None, *, cwd=tmp_path):
        (tmp_path / "unit.py").write_text(source)
        (tmp_path / "tools/quality-baseline.json").write_text(
            json.dumps(baseline or {})
        )
        return subprocess.run(
            [sys.executable, checker, "quality"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )

    return run


def test_new_compliant_function_passes(check):
    result = check("def identity(value: int) -> int:\n    return value\n")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        ("import sys  # noqa: F401\n", "F401"),
        ("import sys\nimport os\n\nprint(sys.argv, os.name)\n", "I001"),
        ("value=1\n", "format"),
        ("# fmt: off\nvalue=1\n# fmt: on\n", "format-directive"),
        ("# One module line.\n" * 401, "module-lines"),
        ("def long() -> None:\n" + "    pass\n" * 80, "function-lines"),
        (
            "def nested(value: int) -> int:\n"
            "    if value:\n"
            "        while value:\n"
            "            for index in range(value):\n"
            "                if index:\n"
            "                    return index\n"
            "    return 0\n",
            "control-depth",
        ),
        (
            "def branches(value: int) -> int:\n"
            + "".join(f"    if value == {n}:\n        return {n}\n" for n in range(10))
            + "    return -1\n",
            "C901",
        ),
    ],
)
def test_new_violation_fails(check, source, rule):
    result = check(source)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"unit.py: {rule}:" in result.stdout


def test_legacy_allowance_does_not_cover_growth_or_new_functions(check):
    baseline = {"unit.py": [["function-lines", "legacy", 81]]}
    legacy = "def legacy() -> None:\n" + "    pass\n" * 80
    assert check(legacy, baseline).returncode == 0
    longer = check(legacy + "    pass\n", baseline)
    assert longer.returncode == 1
    assert "legacy (82; baseline 81)" in longer.stdout
    new = check(legacy + "\n\n" + legacy.replace("legacy", "new_unit"), baseline)
    assert new.returncode == 1
    assert "new_unit (81; baseline 0)" in new.stdout


def _fingerprint(text):
    return sha256(text.encode()).hexdigest()[:20]


def test_format_allowance_belongs_to_the_qualified_function(check):
    bad = "    value=1\n    return value\n"
    good = "    value = 1\n    return value\n"
    baseline = {
        "unit.py": [
            ["format", "old", _fingerprint("-    value=1"), 1],
            ["format", "old", _fingerprint("+    value = 1"), 1],
        ]
    }
    old_debt = f"def old():\n{bad}\n\ndef new():\n{good}"
    assert check(old_debt, baseline).returncode == 0
    assert check("# Line shift only.\n" + old_debt, baseline).returncode == 0
    swapped = check(f"def old():\n{good}\n\ndef new():\n{bad}", baseline)
    assert swapped.returncode == 1
    assert "format: new:" in swapped.stdout


def test_import_allowance_covers_only_the_original_block(check):
    source = "import sys\nimport os\n\nprint(sys.argv, os.name)\n"
    message = "Import block is un-sorted or un-formatted"
    baseline = {
        "unit.py": [
            ["I001", "<module>", _fingerprint(f"{message}\nimport sys\nimport os"), 1]
        ]
    }
    assert check(source, baseline).returncode == 0
    assert check("# Line shift only.\n\n" + source, baseline).returncode == 0
    changed = check("import sys\nimport abc\n\nprint(sys.argv, abc.ABC)\n", baseline)
    assert changed.returncode == 1
    assert "unit.py: I001:" in changed.stdout


def test_external_config_and_working_directory_do_not_change_gate(check, tmp_path):
    subfolder = tmp_path / "subfolder"
    subfolder.mkdir()
    source = "import sys\nvalue=1\n"
    expected = check(source)
    (tmp_path / "ruff.toml").write_text(
        "[lint]\nselect = []\n[format]\nskip-magic-trailing-comma = true\n"
    )
    (subfolder / "ruff.toml").write_text("[lint]\nselect = []\n")
    actual = check(source, cwd=subfolder)
    assert expected.returncode == actual.returncode == 1
    assert expected.stdout == actual.stdout
    assert "unit.py: F401:" in actual.stdout
    assert "unit.py: format:" in actual.stdout
