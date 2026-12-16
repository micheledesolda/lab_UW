"""Bind structural exceptions to source and migrate only from committed blobs."""

import ast
import hashlib
import io
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

from architecture import FUNCTIONS, _symbols, measure_architecture
from class_metrics import measure_classes

STRUCTURAL = {"function-lines", "C901", "control-depth", "nested-definition"}


def _start(node: ast.AST) -> int:
    return min([node.lineno, *(item.lineno for item in node.decorator_list)])


# Only this absolute, unaliased import in this function may change location.
# The historical spelling remains the identity in the structural baseline.
IMPORT_MIGRATIONS = {
    (
        "local_optimization_FWI_velocity_1D.py",
        "process_uw_file",
        "lab_uw.analysis.dds_inspection",
        "inspect_selected",
    ): "lab_uw.workflows.inspection",
}


def _normalize_imports(path, owner, node):
    """Normalize direct statements on a private parse, preserving AST order."""
    for stmt in node.body:
        if not isinstance(stmt, ast.ImportFrom) or stmt.level or len(stmt.names) != 1:
            continue
        symbol = stmt.names[0]
        if symbol.asname is None:
            key = (path, owner, stmt.module, symbol.name)
            stmt.module = IMPORT_MIGRATIONS.get(key, stmt.module)


def _syntax(value):
    """Keep ordered fields and literal types, omitting locations and empty metadata."""
    if isinstance(value, ast.AST):
        return type(value).__name__, tuple(
            (key, _syntax(field))
            for key, field in ast.iter_fields(value)
            if field is not None and field != []
        )
    if isinstance(value, list):
        return tuple(_syntax(item) for item in value)
    return value


def _identities(path, source):
    scopes = dict(_symbols(ast.parse(source)))
    result = {}
    for name, node in scopes.items():
        parent = name.rpartition(".")[0]
        if isinstance(scopes.get(parent), FUNCTIONS):
            result[name] = result[parent]
            continue
        if isinstance(node, FUNCTIONS):
            _normalize_imports(path, name, node)
        result[name] = hashlib.sha256(repr(_syntax(node)).encode()).hexdigest()[:20]
    return result


def seal(
    entries: dict, sources: dict, details: dict, *, legacy: bool = False
) -> Counter:
    """Keep location shifts harmless while denying rewrites the old allowance."""
    identities = {}
    result = Counter()
    for key, value in entries.items():
        path, rule, name, *_ = key
        if rule in STRUCTURAL:
            if path not in identities:
                source = sources.get(path, "")
                identities[path] = _identities(path, source)
            if name not in identities[path] and legacy:
                continue  # Retired legacy symbols have no transferable allowance.
            sealed = (*key, identities[path][name])
            details[sealed] = details.pop(key, name)
            key = sealed
        result[key] = value
    return result


def _committed_sources(revision):
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "-z", revision]
    )
    files = [n for n in names.decode().split("\0") if n.endswith((".py", ".pyi"))]
    if not files:
        return {}
    raw = subprocess.check_output(["git", "archive", revision, "--", *files])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        return {
            f.name: archive.extractfile(f).read().decode()
            for f in archive
            if f.isfile()
        }


def _legacy(previous, path, sources, limits):
    if path.name == "architecture-baseline.json":
        measured, _ = measure_architecture(sources)
        trees = {p: ast.parse(s) for p, s in sources.items()}
        measure_classes(trees, limits, measured, {})
        for key, value in measured.items():
            if key[1] in {
                "external-method",
                "retiring-import",
                "retiring-module",
                "nested-definition",
            }:
                previous.setdefault(key, value)
    return seal(previous, sources, {}, legacy=True)


def baseline_grew(against: str, entries: dict, path: Path, parse, limits: dict) -> bool:
    """Allow one schema conversion, using the old tree for all new categories."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{against}^{{commit}}"], text=True
    ).strip()
    if not subprocess.check_output(["git", "ls-tree", revision, "--", str(path)]):
        return False
    previous = parse(subprocess.check_output(["git", "show", f"{revision}:{path}"]))
    if any(len(k) == 3 and k[1] in STRUCTURAL for k in previous):
        previous = _legacy(previous, path, _committed_sources(revision), limits)
    growth = {k: v for k, v in entries.items() if v > previous.get(k, 0)}
    for key, value in sorted(growth.items()):
        print(f"Baseline increase: {' / '.join(key)} ({value})")
    return bool(growth)
