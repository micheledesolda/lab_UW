"""Measure static dependency and definition violations in repository sources."""

import ast
from collections import Counter, defaultdict
from importlib.util import resolve_name
from pathlib import PurePosixPath

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
KERNELS = {"modeling", "instrumentation", "inversion", "processing", "teeth_formula"}
APPLICATION = {"workflows", "execution", "validation", "analysis"}
UI_AND_IO = {"configuration", "data_io", "visualization"}

EXTERNAL_OWNERS = {
    "argparse": "configuration",
    "click": "configuration",
    "typer": "configuration",
    "h5py": "data_io",
    "matplotlib": "visualization",
    "tkinter": "visualization",
    "PyQt5": "visualization",
    "PyQt6": "visualization",
    "PySide2": "visualization",
    "PySide6": "visualization",
}


def _module(path: str) -> str:
    pieces = PurePosixPath(path).with_suffix("").parts
    return ".".join(pieces[:-1] if pieces[-1] == "__init__" else pieces)


def _owner(module: str) -> str:
    first, *parts = module.split(".")
    if first != "lab_uw":
        return first if first in {"validation", "data"} else "entrypoint"
    if not parts:
        return "library"
    return "modeling" if parts[0] == "instrumentation" else parts[0]


def _library(module: str) -> bool:
    return module == "lab_uw" or module.startswith("lab_uw.")


def _forbidden(source: str, target: str) -> bool:
    before, after = _owner(source), _owner(target)
    if _library(source) and not _library(target):
        return True
    if before == "entrypoint" and after == "entrypoint":
        return source != target
    if before in KERNELS and after in UI_AND_IO | APPLICATION:
        return True
    if before in KERNELS - {"inversion"} and after == "inversion":
        return True
    if before == "data_io" and after == "visualization":
        return True
    if before in {"data_io", "visualization"}:
        return after in APPLICATION
    return False


def _targets(node: ast.AST, package: str) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    base = node.module or ""
    if node.level:
        try:
            base = resolve_name("." * node.level + base, package)
        except ImportError:
            return []
    return [f"{base}.{alias.name}" for alias in node.names]


def _known_target(target: str, modules: set[str]) -> str | None:
    while target:
        if target in modules or target in {"data", "validation"}:
            return target
        target = target.rpartition(".")[0]
    return None


def _scan(node: ast.AST, package: str, scope: tuple, in_function: bool):
    if isinstance(node, (*FUNCTIONS, ast.ClassDef)):
        scope = (*scope, node.name)
        if isinstance(node, FUNCTIONS):
            if in_function:
                yield "nested-definition", ".".join(scope), node.lineno
            in_function = True
    for target in _targets(node, package):
        yield "import", (scope, target), node.lineno
    for child in ast.iter_child_nodes(node):
        yield from _scan(child, package, scope, in_function)


def _reachable(start: str, graph: dict[str, set[str]]) -> set[str]:
    visited = set()
    pending = [start]
    while pending:
        owner = pending.pop()
        if owner not in visited:
            visited.add(owner)
            pending.extend(graph[owner] - visited)
    return visited


def _record_cycles(edges, findings: Counter, details: dict) -> None:
    graph = defaultdict(set)
    for before, after in edges:
        graph[before].add(after)
    reach = {after: _reachable(after, graph) for _, after in edges}
    for (before, after), imports in edges.items():
        if before in reach[after]:
            for (path, target), line in imports.items():
                key = (path, "responsibility-cycle", target)
                findings[key] = 1
                details[key] = (
                    f"line {line}: {before} → {after} → … → {before} ({target})"
                )


def measure_architecture(sources: dict[str, str]) -> tuple[Counter, dict]:
    """Return per-symbol findings and concrete imports on responsibility cycles."""
    paths = {
        path: _module(path)
        for path in sources
        if path.startswith(("lab_uw/", "validation/")) or "/" not in path
    }
    modules = {
        ".".join(parts[:end])
        for module in paths.values()
        for parts in (module.split("."),)
        for end in range(1, len(parts) + 1)
    }
    findings, details = Counter(), {}
    edges = defaultdict(dict)
    for path, module in paths.items():
        package = (
            module
            if PurePosixPath(path).stem == "__init__"
            else module.rpartition(".")[0]
        )
        for kind, value, line in _scan(ast.parse(sources[path]), package, (), False):
            if kind == "nested-definition":
                key = (path, kind, value)
                findings[key] += 1
                details[key] = f"line {line}: {value}"
                continue
            scope, requested = value
            target = _known_target(requested, modules)
            external = EXTERNAL_OWNERS.get(requested.split(".")[0])
            forbidden = (
                target is not None
                and _forbidden(module, target)
                or external is not None
                and _owner(module) in KERNELS
            )
            if forbidden:
                key = (
                    path,
                    "import-direction",
                    ".".join(scope) or "<module>",
                    requested,
                )
                findings[key] += 1
                details[key] = f"line {line}: {module} → {requested}"
            if target is None or target == module:
                continue
            before, after = _owner(module), _owner(target)
            if before != after:
                edges[before, after][path, target] = line

    _record_cycles(edges, findings, details)
    return findings, details
