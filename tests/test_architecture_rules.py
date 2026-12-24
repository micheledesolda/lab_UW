"""Check the architectural boundaries through the same command used in CI."""

import pytest
from test_quality_gate import check as check
from test_quality_gate import identities as identities


def _behavior(lines, name="Sample"):
    return (
        f"class {name}:\n"
        + "    # Inside.\n" * (lines - 3)
        + "    def read(self):\n        return 1\n"
    )


@pytest.mark.parametrize(
    ("body", "total", "allowed"),
    [
        ("", 400, True),
        ("", 401, False),
        (_behavior(299) + "\n\n" + _behavior(299, "Other"), 600, True),
        (_behavior(299) + "\n\n" + _behavior(299, "Other"), 601, False),
        (_behavior(600), 1200, True),
        (_behavior(599), 1200, False),
        (_behavior(601), 1201, False),
    ],
)
def test_module_boundaries(check, body, total, allowed):
    source = "# Outside.\n" * (total - len(body.splitlines())) + body
    result = check(source)
    assert result.returncode == int(not allowed), result.stdout + result.stderr
    assert ("module-lines:" in result.stdout) != allowed


@pytest.mark.parametrize(
    "header",
    [
        "from typing import Protocol as P\n\n\nclass Record(P):",
        "from enum import Enum\n\n\nclass Record(Enum):",
        "class Record(ValueError):",
        "from dataclasses import dataclass\n\n\n@dataclass\nclass Record:",
    ],
)
def test_accessories_do_not_raise_limits(check, header):
    body = header + "\n" + _behavior(405).partition("\n")[2]
    result = check(body)
    assert "module-lines:" in result.stdout
    mixed = check(_behavior(700) + "\n\nclass Issue(Exception):\n    pass\n")
    assert mixed.returncode == 0, mixed.stdout


@pytest.mark.parametrize("lines", [800, 801])
def test_length_review_is_advisory(check, lines):
    result = check(_behavior(lines))
    assert result.returncode == 0, result.stdout
    assert ("Review: unit.Sample" in result.stdout) == (lines > 800)


@pytest.mark.parametrize("fields", [24, 25])
def test_public_review_includes_distinct_inherited_names(check, fields):
    parent = "class Base:\n" + "".join(f"    value_{i}: int\n" for i in range(fields))
    source = (
        "from lab_uw.parent import Base as Parent\n\n\nclass Child(Parent):\n"
        "    value_0: int\n\n    @property\n    def data(self):\n"
        "        return 1\n\n    @data.setter\n    def data(self, value):\n"
        "        pass\n"
    )
    result = check(source, files={"lab_uw/parent.py": parent})
    assert result.returncode == 0, result.stdout
    assert ("Review: unit.Child" in result.stdout) == (fields == 25)
    if fields == 25:
        assert "2 direct, 24 inherited" in result.stdout


@pytest.mark.parametrize(
    "binding",
    [
        "    action = helper",
        "    action = staticmethod(helper)",
        "    action = classmethod(helper)",
        "    pass\n\n\nBox.action = helper",
        '    pass\n\n\nsetattr(Box, "action", helper)',
        "    action = staticmethod(lambda: 1)",
    ],
)
def test_external_function_binding_fails(check, binding):
    result = check(
        "from lab_uw.support import work as helper\n\n\nclass Box:\n" + binding + "\n",
        files={"lab_uw/support.py": "def work():\n    return 1\n"},
    )
    assert "external-method:" in result.stdout


def test_normal_bindings_pass(check):
    result = check(
        "def helper():\n    return 1\n\n\nclass Box:\n"
        "    default = helper()\n\n    @staticmethod\n    def action():\n"
        "        return helper()\n\n    alias = action\n\n\n"
        "box = Box()\nbox.callback = helper\n"
    )
    assert result.returncode == 0, result.stdout


def test_async_and_local_definitions_in_tests(check):
    result = check(
        None,
        files={
            "tests/test_unit.py": (
                "async def test_outer():\n    class Local:\n        pass\n\n"
                "    async def inner():\n        return Local\n\n    return inner\n"
            )
        },
    )
    assert result.stdout.count("nested-definition:") == 2, result.stdout


@pytest.mark.parametrize("package", ["execution", "workflows"])
def test_retiring_modules_and_imports(check, package):
    path = f"lab_uw/{package}/old.py"
    source = f"from ..{package} import old\n\nVALUE = old\n"
    files = {path: "", "lab_uw/data/sample.py": source}
    baseline = {
        path: [["retiring-module", f"lab_uw.{package}.old", 1]],
        "lab_uw/data/sample.py": [
            ["retiring-import", "<module>", f"lab_uw.{package}.old", 1]
        ],
    }
    historical = check(None, files=files, architecture=baseline)
    assert historical.returncode == 0, historical.stdout
    files[f"lab_uw/{package}/new/__init__.py"] = ""
    files["tests/test_use.py"] = (
        f"def read():\n    import lab_uw.{package} as old\n\n    return old\n"
    )
    result = check(None, files=files, architecture=baseline)
    assert "retiring-module:" in result.stdout
    assert "retiring-import:" in result.stdout


def test_exact_function_limits_pass(check):
    source = (
        "def example():\n"
        + "    pass\n" * 79
        + "\n\ndef branches(x):\n"
        + "".join(f"    if x == {i}:\n        return {i}\n" for i in range(9))
        + "    return -1\n\n\ndef loops(x):\n    for i in x:\n"
        "        if i:\n            while i:\n                i -= 1\n"
    )
    result = check(source)
    assert result.returncode == 0, result.stdout


def test_wrapper_alias_and_intermediate_binding(check):
    result = check(
        "from builtins import staticmethod as wrap\n\n\n"
        "def compute():\n    return 1\n\n\n"
        "callback = wrap(compute)\n\n\n"
        "class Box:\n    action = callback\n    other = wrap(compute)\n"
    )
    assert result.stdout.count("external-method:") == 2, result.stdout


DRIVER = "local_optimization_FWI_velocity_1D.py"
OLD_IMPORT = "from lab_uw.workflows.inspection import inspect_selected"
NEW_IMPORT = "from lab_uw.analysis.dds_inspection import inspect_selected"


def _driver(statement):
    return (
        "def process_uw_file():\n"
        "    start = 1\n"
        f"    {statement}\n\n"
        + "    # Padding.\n" * 76
        + "    return inspect_selected(start)\n"
    )


def test_driver_import_authorization_is_structural_only(check, identities):
    old = _driver(OLD_IMPORT)
    new = _driver(NEW_IMPORT)
    key = identities(DRIVER, old)["process_uw_file"]
    baseline = {DRIVER: [["function-lines", "process_uw_file", key, 81]]}
    accepted = check(None, baseline, files={DRIVER: new})
    assert accepted.returncode == 0, accepted.stdout
    historical = check(None, baseline, files={DRIVER: old})
    assert "retiring-import:" in historical.stdout
    assert "function-lines:" not in historical.stdout
    assert identities("other.py", old) != identities("other.py", new)
    assert identities(DRIVER, old.replace("process_uw_file", "other")) != identities(
        DRIVER, new.replace("process_uw_file", "other")
    )


@pytest.mark.parametrize(
    ("replacement", "unused", "growth"),
    [
        ("from lab_uw.analysis.other import inspect_selected", False, False),
        (NEW_IMPORT.replace("inspect_selected", "other"), True, False),
        (NEW_IMPORT + " as selected", True, False),
        (NEW_IMPORT.replace("from ", "from ."), False, False),
        (NEW_IMPORT + ", other", True, False),
        (NEW_IMPORT + "\n    import math", True, True),
        (NEW_IMPORT + "\n    start += 1", False, True),
    ],
)
def test_migration_cannot_hide_other_changes(
    check, identities, replacement, unused, growth
):
    key = identities(DRIVER, _driver(OLD_IMPORT))["process_uw_file"]
    baseline = {DRIVER: [["function-lines", "process_uw_file", key, 81]]}
    candidate = _driver(replacement)
    diagnostic = identities(DRIVER, candidate)["process_uw_file"]
    assert diagnostic != key
    result = check(None, baseline, files={DRIVER: candidate})
    assert result.returncode == int(unused or growth), result.stdout
    assert ("F401:" in result.stdout) == unused
    assert ("function-lines: process_uw_file" in result.stdout) == growth
    if growth:
        assert f"(82; baseline 81) [AST {diagnostic}]" in result.stdout


def test_import_must_keep_its_statement_position(identities):
    old = _driver(OLD_IMPORT)
    moved = (
        _driver(NEW_IMPORT)
        .replace("    start = 1\n", "")
        .replace(NEW_IMPORT, NEW_IMPORT + "\n    start = 1")
    )
    assert identities(DRIVER, old) != identities(DRIVER, moved)


def test_comments_and_formatting_preserve_identity_but_not_growth(check, identities):
    old = _driver(OLD_IMPORT)
    key = identities(DRIVER, old)["process_uw_file"]
    baseline = {DRIVER: [["function-lines", "process_uw_file", key, 81]]}
    new = _driver(NEW_IMPORT).replace("# Padding.", "# Explanation.")
    assert identities(DRIVER, new.replace("start = 1", "start=(1)")) == identities(
        DRIVER, old
    )
    assert check(None, baseline, files={DRIVER: new}).returncode == 0
    longer = new.replace("    return", "    # More.\n    return")
    result = check(None, baseline, files={DRIVER: longer})
    assert "process_uw_file (82; baseline 81)" in result.stdout


def test_same_size_logic_change_updates_identity_and_retains_line_limit(
    check, identities
):
    key = identities(DRIVER, _driver(OLD_IMPORT))["process_uw_file"]
    baseline = {DRIVER: [["function-lines", "process_uw_file", key, 81]]}
    changed = _driver(NEW_IMPORT).replace("start = 1", "start = 2")
    result = check(None, baseline, files={DRIVER: changed})
    assert identities(DRIVER, changed)["process_uw_file"] != key
    assert result.returncode == 0, result.stdout
