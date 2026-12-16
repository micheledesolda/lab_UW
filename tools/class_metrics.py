"""Static class sizes, public interfaces and function bindings. Never load user code."""

import ast
import builtins
from collections import Counter
from pathlib import PurePosixPath

from architecture import FUNCTIONS, _module, _targets

ACCESSORS = {"property", "getter", "setter", "deleter", "cached_property"}
AUXILIARY = {
    "Protocol",
    "NamedTuple",
    "TypedDict",
    "Enum",
    "IntEnum",
    "StrEnum",
    "Flag",
    "IntFlag",
    "BaseException",
    "Exception",
}
ERRORS = {
    name
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
}


def _reference(node, bindings):
    """Expand ordinary names, qualified imports and parameterized bases."""
    if isinstance(node, ast.Name):
        return bindings.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return f"{_reference(node.value, bindings)}.{node.attr}"
    if isinstance(node, ast.Subscript):
        return _reference(node.value, bindings)
    return ""


def _bindings(path, tree):
    module = _module(path)
    package = (
        module if PurePosixPath(path).stem == "__init__" else module.rpartition(".")[0]
    )
    names = {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias, target in zip(node.names, _targets(node, package)):
                plain = isinstance(node, ast.Import) and not alias.asname
                target = target.split(".")[0] if plain else target
                names[alias.asname or alias.name.split(".")[0]] = target
        elif isinstance(node, (*FUNCTIONS, ast.ClassDef)):
            names[node.name] = f"{module}.{node.name}"
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = _unwrap(node.value, names)
            if isinstance(value, (ast.Name, ast.Attribute)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                names.update(
                    {
                        t.id: _reference(value, names)
                        for t in targets
                        if isinstance(t, ast.Name)
                    }
                )
    return names


def _decorators(node, bindings):
    return {
        _reference(d.func if isinstance(d, ast.Call) else d, bindings).split(".")[-1]
        for d in node.decorator_list
    }


def _operation(node, bindings):
    if not isinstance(node, FUNCTIONS) or node.name.startswith("__"):
        return False
    if _decorators(node, bindings) & (
        ACCESSORS | {"staticmethod", "abstractmethod", "overload"}
    ):
        return False
    statements = [s for s in node.body if not isinstance(s, (ast.Pass, ast.Expr))]
    if statements:
        return not all(isinstance(s, ast.Raise) for s in statements)
    return any(
        isinstance(s, ast.Expr) and not isinstance(s.value, ast.Constant)
        for s in node.body
    )


def _members(node):
    """Count explicitly declared public names once, including fields."""
    names = set()
    for stmt in node.body:
        if isinstance(stmt, (*FUNCTIONS, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return {name for name in names if not name.startswith("_")}


def _ancestors(key, bases):
    pending = list(bases[key])
    visited = {key}
    while pending:
        parent = pending.pop()
        if parent not in visited:
            visited.add(parent)
            pending.extend(bases.get(parent, ()))
    return visited - {key}


def _behavioral(node, bindings, ancestors):
    if "dataclass" in _decorators(node, bindings):
        return False
    if any(base.split(".")[-1] in AUXILIARY | ERRORS for base in ancestors):
        return False
    return any(_operation(method, bindings) for method in node.body)


def _class_index(trees, imports):
    classes = {}
    functions = set()
    bases = {}
    for path, tree in trees.items():
        for node in tree.body:
            if isinstance(node, FUNCTIONS):
                functions.add(f"{_module(path)}.{node.name}")
            if isinstance(node, ast.ClassDef):
                key = f"{_module(path)}.{node.name}"
                classes[key] = (path, node)
                bases[key] = {_reference(base, imports[path]) for base in node.bases}
                functions.update(
                    f"{key}.{n.name}" for n in node.body if isinstance(n, FUNCTIONS)
                )
    return classes, functions, bases


def _class_reviews(classes, bases, imports, limits):
    direct = {k: _members(node) for k, (_, node) in classes.items()}
    sizes = {}
    reviews = []
    for key, (path, node) in classes.items():
        parents = _ancestors(key, bases)
        inherited = set().union(*(direct.get(p, set()) for p in parents)) - direct[key]
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        size = node.end_lineno - start + 1
        if _behavioral(node, imports[path], parents):
            sizes.setdefault(path, []).append(size)
        if (
            size > limits["review-class-lines"]
            or len(direct[key]) + len(inherited) > limits["review-public-members"]
        ):
            reviews.append(
                f"{key}: {size} lines, {len(direct[key])} direct, "
                f"{len(inherited)} inherited public members"
            )
    return sizes, reviews


def _unwrap(value, names):
    wrappers = {
        "staticmethod",
        "classmethod",
        "builtins.staticmethod",
        "builtins.classmethod",
    }
    while (
        isinstance(value, ast.Call)
        and value.args
        and _reference(value.func, names) in wrappers
    ):
        value = value.args[0]
    return value


def _external_function(value, names, functions):
    """Recognize function references and explicit method descriptors."""
    original = value
    value = _unwrap(value, names)
    if isinstance(value, ast.Lambda):
        return ast.unparse(value)
    if not isinstance(value, (ast.Name, ast.Attribute)):
        return None
    ref = _reference(value, names)
    if ref in functions or (
        original is not value
        and (isinstance(value, ast.Attribute) or value.id in names)
    ):
        return ref
    return None


def _assignments(nodes):
    for stmt in nodes:
        if (
            isinstance(stmt, ast.Call)
            and isinstance(stmt.func, ast.Name)
            and stmt.func.id == "setattr"
            and len(stmt.args) == 3
        ):
            owner, name, value = stmt.args
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                yield (
                    ast.copy_location(
                        ast.Attribute(value=owner, attr=name.value, ctx=ast.Store()),
                        stmt,
                    ),
                    value,
                )
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                yield target, stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            yield stmt.target, stmt.value


def _method_bindings(tree, names, classes, functions):
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        yield from _class_bindings(node, names, functions)
    for target, value in _assignments(ast.walk(tree)):
        if not isinstance(target, ast.Attribute):
            continue
        if not isinstance(target.value, (ast.Name, ast.Attribute)):
            continue
        owner = _reference(target.value, names)
        ref = _external_function(value, names, functions)
        if owner in classes and ref:
            yield owner.split(".")[-1], target.attr, ref, target.lineno


def measure_classes(
    trees: dict, limits: dict, findings: Counter, details: dict
) -> tuple[dict, list]:
    """Return behavioral class spans and advisory reviews, recording bindings."""
    imports = {p: _bindings(p, t) for p, t in trees.items()}
    classes, functions, bases = _class_index(trees, imports)
    for path, tree in trees.items():
        for owner, member, target, line in _method_bindings(
            tree, imports[path], classes, functions
        ):
            key = (path, "external-method", f"{owner}.{member}", target)
            findings[key] += 1
            details[key] = f"line {line}: {owner}.{member} bound to {target}"
    return _class_reviews(classes, bases, imports, limits)


def module_limit(lines: int, sizes: list[int], limits: dict) -> int:
    """Only direct behavioral classes can raise the physical module allowance."""
    if len(sizes) > 1:
        return limits["multi-class-lines"]
    if sizes and 2 * sizes[0] >= lines:
        return limits["principal-class-lines"]
    return limits["module-lines"]


def _class_bindings(node, names, functions):
    local = dict(names)
    for stmt in node.body:
        if isinstance(stmt, FUNCTIONS):
            local.pop(stmt.name, None)
        for target, value in _assignments([stmt]):
            ref = _external_function(value, local, functions)
            if isinstance(target, ast.Name) and ref:
                yield node.name, target.id, ref, target.lineno
                local[target.id] = ref
