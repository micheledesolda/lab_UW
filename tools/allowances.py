"""Bind structural exceptions to source and migrate only from committed blobs."""

import ast
import hashlib
import io
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

from architecture import FUNCTIONS, _module, _scan, _symbols, measure_architecture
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
    """Attach AST fingerprints for diagnostics and historical baseline migration."""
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


def metric_key(key: tuple) -> tuple:
    """Ignore diagnostic fingerprints only for structural function metrics."""
    return key[:3] if key[1] in STRUCTURAL else key


def metric_limits(entries: dict) -> dict:
    """Reject ambiguous historical limits independently of AST versions."""
    limits = {}
    for key, value in entries.items():
        identity = metric_key(key)
        if identity in limits:
            raise ValueError(f"Duplicate baseline entry: {identity}")
        limits[identity] = value
    return limits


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


# One-time conversion, removable once CI bases include the migrated baseline.
# Each group lists the complete set of absolute, unaliased names at that site.
DEPENDENCY_BASE = "8ed0e9a1e5974a5ede20f003cc1441170b806206"
_CHANNEL = {"UltrasonicDataHandler": "data_io.ultrasonic.UltrasonicDataHandler"}
_BLOCK = {"BlockMetadataHandler": "data_io.block_metadata.BlockMetadataHandler"}
_MECHANICS = {"MechanicalDataHandler": "data_io.mechanical.MechanicalDataHandler"}
_DIFFERENCES = {
    "plot_acquisition_differences": (
        "visualization.inspection.plot_acquisition_differences"
    )
}
_SPECTRA = {
    "plot_spectral_comparison": "visualization.ultrasonic.plot_spectral_comparison"
}
DEPENDENCY_MOVES = (
    ("execution/local", "<module>", "data_io.data_io", _CHANNEL),
    ("modeling/modeler", "<module>", "data_io.data_io", _CHANNEL),
    ("workflows/continuation", "<module>", "data_io.data_io", _CHANNEL),
    ("workflows/ordinary_resume", "<module>", "data_io.data_io", _CHANNEL),
    ("workflows/dds", "<module>", "data_io.data_io", _BLOCK | _MECHANICS | _CHANNEL),
    ("workflows/wavelet", "<module>", "data_io.data_io", _BLOCK | _CHANNEL),
    (
        "workflows/acquisition_differences",
        "<module>",
        "visualization.data",
        _DIFFERENCES,
    ),
    (
        "workflows/source_gain_scan",
        "_plot_gain_scan_best_fits",
        "visualization.data",
        _SPECTRA,
    ),
    (
        "data_io/adaptive_results",
        "record_gate",
        "visualization.data",
        {"plot_adaptive_gate": "visualization.inspection.plot_adaptive_gate"},
    ),
    (
        "modeling/modeler",
        "<module>",
        "visualization.data",
        {"plot_spectral_comparison": None},
    ),
    (
        "workflows/wavelet",
        "run_wavelet_workflow",
        "visualization.data",
        {"DataPlotter": "visualization.ultrasonic.UltrasonicPlotter"},
    ),
)


def _bindings_for(path, source, module):
    """Include every spelling of a module import, preserving multiplicity."""
    package = _module(path)
    if not path.endswith("/__init__.py"):
        package = package.rpartition(".")[0]
    result = Counter()
    for kind, value, _ in _scan(ast.parse(source), package):
        if kind != "import":
            continue
        scope, target, alias, level = value
        if target == module or target.startswith(module + "."):
            result[scope, target, alias, level] += 1
    return result


def dependency_allowances(entries, sources):
    """Grant a pinned allowance only for the exact declared import."""
    result = {}
    for key, limit in entries.items():
        path, rule, *fields = key
        if rule == "responsibility-cycle" and len(fields) == 5:
            module, scope, symbol, alias, level = fields
            target = f"{module}.{symbol}"
            key = path, rule, module
        elif rule == "import-direction" and len(fields) == 4:
            scope, target, alias, level = fields
            module = target.rpartition(".")[0]
            key = path, rule, scope, target
        else:
            result[key] = limit
            continue
        expected = Counter({(scope, target, alias, level): 1})
        if limit != 1 or _bindings_for(path, sources.get(path, ""), module) != expected:
            raise ValueError(f"{path}: changed import for {target} in {scope}")
        result[key] = limit
    return result


def _replace_dependency(entries, measured, path, scope, old, mapping):
    cycle = (path, "responsibility-cycle", old)
    if measured[cycle] != 1 or entries.pop(cycle, 0) != 1:
        raise ValueError(f"{path}: missing cycle allowance for {old}")
    for symbol, destination in mapping.items():
        direction = (path, "import-direction", scope, f"{old}.{symbol}")
        if entries.pop(direction, 0) != measured[direction]:
            raise ValueError(f"{path}: inconsistent direction allowance for {symbol}")
        if destination is None:
            continue
        target = f"lab_uw.{destination}"
        module, _, name = target.rpartition(".")
        entries[path, "responsibility-cycle", module, scope, name, "", "0"] = 1
        if measured[direction]:
            entries[path, "import-direction", scope, target, "", "0"] = 1


def migrate_dependencies(previous, sources, current, moves):
    """Reconstruct the only permitted replacement from the committed imports."""
    measured, _ = measure_architecture(sources)
    result = previous.copy()
    for caller, scope, origin, mapping in moves:
        path = f"lab_uw/{caller}.py"
        old = f"lab_uw.{origin}"
        expected = Counter((scope, f"{old}.{name}", "", "0") for name in mapping)
        if _bindings_for(path, sources.get(path, ""), old) != expected:
            raise ValueError(f"{path}: unexpected original imports from {old}")
        if _bindings_for(path, current.get(path, ""), old):
            raise ValueError(f"{path}: obsolete import from {old}")
        _replace_dependency(result, measured, path, scope, old, mapping)
    dependency_allowances(result, current)
    return result


def _precedes_conversion(revision):
    """For pushes spanning introduction of the baseline, use its approved base."""
    return all(
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", a, b], capture_output=True
        ).returncode
        == 0
        for a, b in [(revision, DEPENDENCY_BASE), (DEPENDENCY_BASE, "HEAD")]
    )


def _experimental_binding(key):
    """Translate only pinned names whose data classes were renamed in card 03."""
    path, rule, *fields = key
    old_names = {
        "lab_uw.data_io.ultrasonic": "UltrasonicData",
        "lab_uw.data_io.mechanical": "MechanicalData",
        "lab_uw.data_io.block_metadata": "BlockMetadata",
    }
    if rule == "responsibility-cycle" and len(fields) == 5:
        name = old_names.get(fields[0])
        if name and fields[2] == name + "Handler":
            fields[2] = name
    if rule == "import-direction" and len(fields) == 4:
        module, _, symbol = fields[1].rpartition(".")
        name = old_names.get(module)
        if name and symbol == name + "Handler":
            fields[1] = f"{module}.{name}"
    return path, rule, *fields


def baseline_grew(
    against: str, entries: dict, path: Path, parse, limits: dict, sources: dict
) -> bool:
    """Allow one schema conversion, using the old tree for all new categories."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{against}^{{commit}}"], text=True
    ).strip()
    if not subprocess.check_output(["git", "ls-tree", revision, "--", str(path)]):
        if path.name != "architecture-baseline.json" or not _precedes_conversion(
            revision
        ):
            return False
        revision = DEPENDENCY_BASE
    previous = parse(subprocess.check_output(["git", "show", f"{revision}:{path}"]))
    if any(len(k) == 3 and k[1] in STRUCTURAL for k in previous):
        previous = _legacy(previous, path, _committed_sources(revision), limits)
    if revision == DEPENDENCY_BASE and path.name == "architecture-baseline.json":
        previous = migrate_dependencies(
            previous, _committed_sources(revision), sources, DEPENDENCY_MOVES
        )
    previous = {_experimental_binding(k): v for k, v in previous.items()} | previous
    growth = {k: v for k, v in entries.items() if v > previous.get(k, 0)}
    for key, value in sorted(growth.items()):
        print(f"Baseline increase: {' / '.join(key)} ({value})")
    return bool(growth)
