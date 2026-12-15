"""Run the repository quality, test and documentation checks."""

import argparse
import ast
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tokenize
import tomllib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from architecture import measure_architecture

ARCHITECTURE_BASELINE = Path("tools/architecture-baseline.json")
BASELINE = Path("tools/quality-baseline.json")
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = (*FUNCTIONS, ast.ClassDef)
CONTROL = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.TryStar,
    ast.With,
    ast.AsyncWith,
    ast.Match,
)


def _run(*command: str, findings: bool = False) -> str:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode not in ((0, 1) if findings else (0,)):
        raise ValueError(f"{command[0]} failed: {result.stderr or result.stdout}")
    return result.stdout


def _python_paths() -> list[str]:
    paths = _run("git", "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    return sorted(
        name
        for name in set(paths.split("\0"))
        if name.endswith((".py", ".pyi")) and Path(name).is_file()
    )


def _depth(node: ast.AST, depth: int = 0) -> int:
    if isinstance(node, SCOPES):
        return depth
    inner = depth + isinstance(node, CONTROL)
    levels = [inner]
    for child in ast.iter_child_nodes(node):
        # An elif is represented as an If within the preceding If's orelse.
        elif_clause = (
            isinstance(node, ast.If)
            and isinstance(child, ast.If)
            and child in node.orelse
            and child.col_offset == node.col_offset
        )
        levels.append(_depth(child, depth if elif_clause else inner))
    return max(levels)


def _symbols(
    node: ast.AST, prefix: str = "", names: Counter | None = None
) -> list[tuple[str, ast.AST]]:
    if names is None:
        names = Counter()
    found = []
    for child in ast.iter_child_nodes(node):
        scope = prefix
        if isinstance(child, SCOPES):
            qualified = f"{prefix}.{child.name}" if prefix else child.name
            names[qualified] += 1
            suffix = f"#{names[qualified]}" if names[qualified] > 1 else ""
            scope = qualified + suffix
            found.append((scope, child))
        found.extend(_symbols(child, scope, names))
    return found


def _start(node: ast.AST) -> int:
    return min([node.lineno, *(item.lineno for item in node.decorator_list)])


def _owner(symbols: list, row: int) -> str:
    owners = [name for name, node in symbols if _start(node) <= row <= node.end_lineno]
    return owners[-1] if owners else "<module>"


def _format_directives(path, source, symbols, findings, details):
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for token in tokens:
        if token.type != tokenize.COMMENT:
            continue
        if re.match(r"#\s*(fmt:\s*(off|skip)|yapf:\s*disable)\b", token.string):
            key = (path, "format-directive", _owner(symbols, token.start[0]))
            findings[key] += 1
            details[key] = "Formatter suppression"


def _function_metrics(node: ast.AST) -> dict[str, int]:
    return {
        "function-lines": node.end_lineno - _start(node) + 1,
        "control-depth": max((_depth(stmt) for stmt in node.body), default=0),
    }


def _structure(sources: dict, limits: dict, findings: Counter, details: dict) -> dict:
    symbols = {}
    for path, source in sources.items():
        symbols[path] = _symbols(ast.parse(source, filename=path))
        module_lines = len(source.splitlines())
        if module_lines > limits["module-lines"]:
            findings[path, "module-lines", "<module>"] = module_lines
        for name, node in symbols[path]:
            if not isinstance(node, FUNCTIONS):
                continue
            metrics = _function_metrics(node)
            findings.update(
                {
                    (path, metric, name): value
                    for metric, value in metrics.items()
                    if value > limits[metric]
                }
            )
        _format_directives(path, source, symbols[path], findings, details)
    return symbols


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _lint(ruff: tuple, sources: dict, symbols: dict, findings: Counter, details: dict):
    raw = _run(
        *ruff, "check", "--ignore-noqa", "--output-format=json", *sources, findings=True
    )
    functions = {
        path: [(name, node) for name, node in scopes if isinstance(node, FUNCTIONS)]
        for path, scopes in symbols.items()
    }
    for issue in json.loads(raw):
        path = Path(issue["filename"]).relative_to(Path.cwd()).as_posix()
        row = issue["location"]["row"]
        owner = _owner(functions[path], row)
        code, message = issue["code"], issue["message"]
        if code == "C901":
            value = int(re.search(r"\((\d+) > \d+\)$", message)[1])
            findings[path, code, owner] = value
            continue
        lines = sources[path].splitlines()
        content = lines[row - 1].strip() if row <= len(lines) else ""
        if code == "I001":
            end = issue["end_location"]
            last_row = end["row"] - (end["column"] == 1)
            content = "\n".join(lines[row - 1 : max(row, last_row)])
        key = (path, code, owner, _fingerprint(f"{message}\n{content}"))
        findings[key] += 1
        details[key] = f"line {row}: {message}"


def _read_hunk(header: str, stream) -> tuple[int, list[str]]:
    match = re.fullmatch(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@.*", header)
    if not match:
        raise ValueError(f"Unexpected Ruff diff header: {header}")
    start, removed, added = match.groups()
    old_count, new_count = int(removed or 1), int(added or 1)
    lines = []
    while old_count or new_count:
        line = next(stream, "")
        if line.startswith("\\ No newline"):
            continue
        if not line or line[0] not in " +-":
            raise ValueError(f"Unexpected Ruff diff line: {line!r}")
        old_count -= line[0] != "+"
        new_count -= line[0] != "-"
        if min(old_count, new_count) < 0:
            raise ValueError(f"Unexpected Ruff diff length: {header}")
        lines.append(line)
    return int(start) - (removed != "0"), lines


def _format_diffs(diff: str):
    """Yield each file's hunks, consuming headers using the hunk lengths."""
    stream = iter(diff.split("\n"))
    path, hunks = None, []
    for line in stream:
        if line.startswith("--- "):
            if path is not None:
                yield path, hunks
            path = Path(line[4:].split("\t", 1)[0]).as_posix()
            if not next(stream, "").startswith("+++ "):
                raise ValueError(f"Missing Ruff diff target: {path}")
            hunks = []
        elif line.startswith("@@"):
            hunks.append(_read_hunk(line, stream))
    if path is not None:
        yield path, hunks


def _format_edits(source: str, hunks: list) -> tuple[str, list]:
    """Recover the formatted source and the affected rows in either version."""
    original = source.split("\n")
    formatted, edits = [], []
    cursor = 0
    for start, lines in hunks:
        formatted.extend(original[cursor:start])
        cursor = start
        for line in lines:
            if line[0] == "-":
                edits.append((cursor + 1, line))
            elif line[0] == "+":
                edits.append((len(formatted) + 1, line))
            if line[0] != "+":
                cursor += 1
            if line[0] != "-":
                formatted.append(line[1:])
    formatted.extend(original[cursor:])
    return "\n".join(formatted), edits


def _format(
    ruff: tuple, sources: dict, symbols: dict, findings: Counter, details: dict
):
    diff = _run(*ruff, "format", "--diff", *sources, findings=True)
    for path, hunks in _format_diffs(diff):
        formatted, edits = _format_edits(sources[path], hunks)
        after = _symbols(ast.parse(formatted, filename=path))
        for row, line in edits:
            owner = _owner(after if line[0] == "+" else symbols[path], row)
            key = (path, "format", owner, _fingerprint(line))
            findings[key] += 1
            details[key] = f"{owner}: {line}"


def _ruff_command(config_path: Path, config: dict) -> tuple[str, ...]:
    executable = "ruff.exe" if os.name == "nt" else "ruff"
    ruff = (
        str(Path(sys.executable).with_name(executable)),
        "--config",
        str(config_path.resolve()),
    )
    pinned = config["tool"]["poetry"]["group"]["dev"]["dependencies"]["ruff"]
    actual = _run(*ruff, "--version").strip()
    if actual != f"ruff {pinned}":
        raise ValueError(
            f"Expected Ruff {pinned} in the Poetry environment, got {actual}."
        )
    return ruff


def _measure(limits: dict, ruff: tuple) -> tuple[Counter, dict]:
    paths = _python_paths()
    sources = {}
    for path in paths:
        with tokenize.open(path) as source:
            sources[path] = source.read()
    findings, details = Counter(), {}
    symbols = _structure(sources, limits, findings, details)
    _validate_rewritten(limits.get("rewritten-functions", {}), symbols)
    if sources:
        _lint(ruff, sources, symbols, findings, details)
        _format(ruff, sources, symbols, findings, details)
    architectural, locations = measure_architecture(sources)
    findings.update(architectural)
    details.update(locations)
    return findings, details


def _without_rewritten_exemptions(baseline: dict, rewritten: dict) -> dict:
    return {
        (path, rule, symbol, *suffix): value
        for (path, rule, symbol, *suffix), value in baseline.items()
        if not (
            rule in {"function-lines", "C901", "control-depth"}
            and symbol in rewritten.get(path, ())
            or rule == "nested-definition"
            and any(symbol.startswith(f"{name}.") for name in rewritten.get(path, ()))
        )
    }


def _validate_rewritten(rewritten: dict, symbols: dict) -> None:
    for path, names in rewritten.items():
        functions = {
            name for name, node in symbols.get(path, ()) if isinstance(node, FUNCTIONS)
        }
        missing = set(names) - functions
        if not names or missing:
            raise ValueError(
                f"{path}: invalid rewritten function list: {sorted(missing)}"
            )


def _baseline(data: str) -> dict:
    return {
        (path, *key): value
        for path, entries in json.loads(data).items()
        for *key, value in entries
    }


def _regressions(findings: dict, baseline: dict) -> list[tuple]:
    return [
        (key, value) for key, value in findings.items() if value > baseline.get(key, 0)
    ]


def _baseline_grew(against: str, baseline: dict, path: Path = BASELINE) -> bool:
    _run("git", "rev-parse", "--verify", f"{against}^{{commit}}")
    if not _run("git", "ls-tree", against, "--", str(path)):
        return False
    previous = _baseline(_run("git", "show", f"{against}:{path}"))
    growth = _regressions(baseline, previous)
    for key, value in sorted(growth):
        print(f"Baseline increase: {' / '.join(key)} ({value})")
    return bool(growth)


def _check_quality(against: str | None) -> int:
    config_path = Path("pyproject.toml").resolve()
    config = tomllib.loads(config_path.read_text())
    baseline = {}
    for path in (BASELINE, ARCHITECTURE_BASELINE):
        entries = _baseline(path.read_text())
        if against and _baseline_grew(against, entries, path):
            return 1
        baseline.update(entries)
    limits = config["tool"]["lab-uw"]["quality"]
    findings, details = _measure(limits, _ruff_command(config_path, config))
    baseline = _without_rewritten_exemptions(
        baseline, limits.get("rewritten-functions", {})
    )
    new = _regressions(findings, baseline)
    for key, value in sorted(new):
        path, rule, *scope = key
        detail = details.get(key, " ".join(scope))
        print(f"{path}: {rule}: {detail} ({value}; baseline {baseline.get(key, 0)})")
    print(f"Quality: {len(new)} new or increased findings; {len(findings)} measured.")
    return int(bool(new))


def _ordinary_checks(target: str, against: str | None) -> int:
    failed = []
    if target in {"all", "quality"}:
        failed.append(_check_quality(against))
    environment = {**os.environ, "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "1"}
    if target in {"all", "tests"}:
        failed.append(
            subprocess.call([sys.executable, "-m", "pytest"], env=environment)
        )
    if target in {"all", "docs"}:
        with TemporaryDirectory(prefix="lab-uw-docs-") as output:
            failed.append(
                subprocess.call(
                    [
                        sys.executable,
                        "-m",
                        "sphinx",
                        "-E",
                        "-a",
                        "-W",
                        "-b",
                        "html",
                        "docs",
                        output,
                    ],
                    env=environment,
                )
            )
    return int(any(failed))


def main() -> int:
    """Run the same checks from the repository root as in CI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target", nargs="?", choices=("all", "quality", "tests", "docs"), default="all"
    )
    parser.add_argument(
        "--against", help="Git revision against which baseline growth is checked"
    )
    args = parser.parse_args()
    try:
        os.chdir(Path(__file__).resolve().parents[1])
        return _ordinary_checks(args.target, args.against)
    except (OSError, ValueError, SyntaxError) as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
