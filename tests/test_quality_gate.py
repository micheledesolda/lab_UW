"""Exercise the actual quality command in small independent repositories."""

import json
import re
import subprocess
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def identities(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    from allowances import _identities

    return _identities


@pytest.fixture
def check(tmp_path):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    config = (ROOT / "pyproject.toml").read_text()
    config = re.sub(
        r"(?ms)^\[tool\.lab-uw\.quality\.rewritten-functions\]\n.*?(?=^\[|\Z)",
        "[tool.lab-uw.quality.rewritten-functions]\n\n",
        config,
    )
    (tmp_path / "pyproject.toml").write_text(config)
    (tmp_path / "tools").mkdir()
    for name in ("check.py", "architecture.py", "class_metrics.py", "allowances.py"):
        (tmp_path / "tools" / name).write_bytes((ROOT / "tools" / name).read_bytes())
    return partial(_run_check, tmp_path)


def _run_check(root, source, baseline=None, *, cwd=None, files=None, architecture=None):
    if source is not None:
        (root / "unit.py").write_text(source)
    for name, contents in (files or {}).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    for name, entries in (
        ("quality-baseline.json", baseline),
        ("architecture-baseline.json", architecture),
    ):
        (root / "tools" / name).write_text(json.dumps(entries or {}))
    return subprocess.run(
        [sys.executable, root / "tools/check.py", "quality"],
        cwd=cwd or root,
        capture_output=True,
        text=True,
        check=False,
    )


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


def test_legacy_allowance_does_not_cover_growth_or_new_functions(identities, check):
    legacy = "def legacy() -> None:\n" + "    pass\n" * 80
    baseline = {
        "unit.py": [
            ["function-lines", "legacy", identities("unit.py", legacy)["legacy"], 81]
        ]
    }
    assert check(legacy, baseline).returncode == 0
    changed = check(legacy.replace("pass", "return", 1), baseline)
    assert changed.returncode == 0, changed.stdout
    longer = check(legacy + "    pass\n", baseline)
    assert longer.returncode == 1
    assert "legacy (82; baseline 81)" in longer.stdout
    new = check(legacy + "\n\n" + legacy.replace("legacy", "new_unit"), baseline)
    assert new.returncode == 1
    assert "new_unit (81; baseline 0)" in new.stdout
    moved = check("", baseline, files={"other.py": legacy})
    assert "other.py: function-lines: legacy (81; baseline 0)" in moved.stdout


def test_diagnostic_edit_and_independent_structural_limits(identities, check):
    branches = "".join(f"    if x == {n}:\n        return {n}\n" for n in range(10))
    source = (
        "def legacy(x):\n"
        + branches
        + "    pass\n" * 60
        + '    raise ValueError("old")\n'
    )
    digest = identities("unit.py", source)["legacy"]
    baseline = {
        "unit.py": [
            ["function-lines", "legacy", digest, 82],
            ["C901", "legacy", digest, 11],
        ]
    }
    edited = source.replace("old", "new")
    assert check(edited, baseline).returncode == 0
    shorter = edited.replace("    pass\n" * 3, "    if x:\n        return x\n", 1)
    result = check(shorter, baseline)
    assert result.returncode == 1
    assert "C901: legacy (12; baseline 11)" in result.stdout
    assert "function-lines" not in result.stdout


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


def test_nested_function_in_method_fails(check):
    result = check(
        "class Reader:\n"
        "    def read(self):\n"
        "        async def sample():\n"
        "            return 1\n\n"
        "        return sample\n"
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "nested-definition: line 3: Reader.read.sample" in result.stdout


@pytest.mark.parametrize(
    "statement",
    [
        "from lab_uw.visualization.figure import draw",
        "from ..visualization.figure import draw",
    ],
)
def test_kernel_cannot_import_visualization_locally(check, statement):
    files = {
        "lab_uw/modeling/solver.py": (
            f"def solve():\n    {statement}\n\n    return draw\n"
        ),
        "lab_uw/visualization/figure.py": "def draw():\n    return 1\n",
    }
    result = check(None, files=files)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "solver.py: import-direction: line 2" in result.stdout


def test_cycle_and_valid_one_way_imports(check):
    files = {
        "lab_uw/configuration/control.py": (
            "from ..data_io import reader\n\nTOKEN = reader\n"
        ),
        "lab_uw/data_io/reader.py": "TOKEN = 1\n",
    }
    valid = check(None, files=files)
    assert valid.returncode == 0, valid.stdout + valid.stderr
    files["lab_uw/data_io/reader.py"] = (
        "def read():\n    from ..configuration import control\n\n    return control\n"
    )
    cycle = check(None, files=files)
    assert cycle.returncode == 1, cycle.stdout + cycle.stderr
    assert cycle.stdout.count(": responsibility-cycle:") == 2
    assert "import-direction" not in cycle.stdout


def test_legacy_nested_definition_is_scoped_and_line_independent(identities, check):
    source = "def old():\n    def inner():\n        return 1\n\n    return inner\n"
    baseline = {
        "unit.py": [
            [
                "nested-definition",
                "old.inner",
                identities("unit.py", source)["old.inner"],
                1,
            ]
        ]
    }
    accepted = check("# Shift.\n" + source, architecture=baseline)
    assert accepted.returncode == 0, accepted.stdout + accepted.stderr
    edited = check(
        source.replace("return inner", "return inner()"), architecture=baseline
    )
    assert edited.returncode == 0, edited.stdout
    result = check(source.replace("old", "new"), architecture=baseline)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "new.inner (1; baseline 0)" in result.stdout


def test_rewritten_method_cannot_use_its_nested_definition_exemption(
    identities, check, tmp_path
):
    config = tmp_path / "pyproject.toml"
    section = "[tool.lab-uw.quality.rewritten-functions]\n"
    config.write_text(
        config.read_text().replace(section, section + '"unit.py" = ["Worker.run"]\n')
    )
    source = (
        "class Worker:\n"
        "    def run(self):\n"
        "        def original():\n"
        "            return 1\n\n"
        "        return original\n"
    )
    baseline = {
        "unit.py": [
            [
                "nested-definition",
                "Worker.run.original",
                identities("unit.py", source)["Worker.run.original"],
                1,
            ]
        ]
    }
    result = check(source, architecture=baseline)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Worker.run.original (1; baseline 0)" in result.stdout
    clean = check("class Worker:\n    def run(self):\n        return 1\n")
    assert clean.returncode == 0, clean.stdout + clean.stderr


@pytest.mark.parametrize(
    ("source", "target"),
    [("modeling", "inversion"), ("data_io", "visualization")],
)
def test_one_way_architectural_dependency_is_forbidden(check, source, target):
    files = {
        f"lab_uw/{source}/consumer.py": (
            f"from ..{target}.provider import VALUE\n\nRESULT = VALUE\n"
        ),
        f"lab_uw/{target}/provider.py": "VALUE = 1\n",
    }
    result = check(None, files=files)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"lab_uw/{source}/consumer.py: import-direction:" in result.stdout
    assert "responsibility-cycle" not in result.stdout


@pytest.mark.parametrize(
    ("rule", "value", "source"),
    [
        ("function-lines", 81, "def subject():\n" + "    pass\n" * 80),
        (
            "C901",
            11,
            "def subject(value=0):\n"
            + "".join(f"    if value == {n}:\n        return {n}\n" for n in range(10))
            + "    return -1\n",
        ),
        (
            "control-depth",
            4,
            "def subject(value=0):\n"
            "    if value:\n"
            "        while value:\n"
            "            for index in range(value):\n"
            "                if index:\n"
            "                    return index\n"
            "    return 0\n",
        ),
    ],
)
def test_rewritten_function_cannot_inherit_structural_allowance(
    identities, check, tmp_path, rule, value, source
):
    baseline = {
        "unit.py": [[rule, "subject", identities("unit.py", source)["subject"], value]]
    }
    historical = check(source, baseline)
    assert historical.returncode == 0, historical.stdout + historical.stderr

    config = tmp_path / "pyproject.toml"
    section = "[tool.lab-uw.quality.rewritten-functions]\n"
    config.write_text(
        config.read_text().replace(section, section + '"unit.py" = ["subject"]\n')
    )
    rewritten = check(source, baseline)
    assert rewritten.returncode == 1, rewritten.stdout + rewritten.stderr
    assert f"unit.py: {rule}: subject ({value}; baseline 0)" in rewritten.stdout
    clean = check("def subject():\n    return 0\n", baseline)
    assert clean.returncode == 0, clean.stdout + clean.stderr
