"""Trace lexical Python loader calls without importing any inspected code."""

import ast
from collections.abc import Iterator, Mapping
from typing import NamedTuple

from Scripts.import_edges import Context, module_names, statements

_IMPORT = "importlib.import_module"
_BUILTIN = "builtins.__import__"
_FILE = "importlib.util.spec_from_file_location"


class Load(NamedTuple):
    """Describe a loader call by path, one-based line and zero-based byte column.

    Targets are absolute requests, including external dependencies. An empty
    tuple requires separate review of the expression. File specifications
    alone do not prove execution. Guards describe syntax, not reachability.
    """

    path: str
    line: int
    column: int
    context: Context
    loader: str
    expression: str
    targets: tuple[str, ...]


def _aliases(node: ast.stmt, names: dict[str, str]) -> None:
    """Track import spellings within a suite, including aliases of loader modules."""
    if isinstance(node, ast.Import):
        for item in node.names:
            root = item.name.split(".")[0]
            names[item.asname or root] = item.name if item.asname else root
    if isinstance(node, ast.ImportFrom):
        for item in node.names:
            names[item.asname or item.name] = "." * node.level + f"{node.module}.{item.name}"


def _loader(node: ast.expr, names: dict[str, str]) -> str:
    """Expand a dotted function reference through its imported root."""
    if isinstance(node, ast.Name):
        return names.get(node.id, "")
    if isinstance(node, ast.Attribute):
        return f"{_loader(node.value, names)}.{node.attr}"
    return ""


def _calls(node: ast.AST, context: Context) -> Iterator[tuple[ast.Call, Context]]:
    """Visit expressions in one statement, leaving nested suites to the statement reader."""
    if isinstance(node, ast.Call):
        yield node, context
    if isinstance(node, ast.BoolOp):
        for index, operand in enumerate(node.values):
            yield from _calls(operand, context)
            if index + 1 < len(node.values):
                branch = "if" if isinstance(node.op, ast.And) else "unless"
                context = context._replace(guards=(*context.guards, f"{branch} {ast.unparse(operand)}"))
        return
    for field, value in ast.iter_fields(node):
        inner = context
        if isinstance(node, ast.IfExp) and field != "test":
            inner = context._replace(guards=(*context.guards, f"{field} of {ast.unparse(node.test)}"))
        if isinstance(node, ast.Lambda) and field == "body":
            inner = context._replace(functions=(*context.functions, "<lambda>"))
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ast.AST) and not isinstance(child, ast.stmt):
                yield from _calls(child, inner)


def _builtin_targets(call: ast.Call, name: str) -> tuple[str, ...]:
    """Resolve literal child requests and retain unsupported fromlists for explicit review."""
    if any(isinstance(arg, ast.Starred) for arg in call.args):
        return ()
    keys = {k.arg: k.value for k in call.keywords}
    members = call.args[3] if len(call.args) == 4 else keys.get("fromlist")
    if members is None:
        return (name,)
    if not isinstance(members, (ast.List, ast.Tuple)):
        return ()
    targets = []
    for item in members.elts:
        if not isinstance(item, ast.Constant) or not isinstance(item.value, str) or not item.value.isidentifier():
            return ()
        targets.append(f"{name}.{item.value}")
    return tuple(targets) or (name,)


def _target(call: ast.Call, loader: str) -> tuple[str, ...]:
    """Expand literal fromlist members and leave relative, computed and file loads unresolved."""
    if loader == _FILE or any(k.arg is None for k in call.keywords):
        return ()
    if loader == _BUILTIN and (len(call.args) >= 5 or any(k.arg == "level" for k in call.keywords)):
        return ()
    name = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "name"), None)
    if isinstance(name, ast.Constant) and isinstance(name.value, str) and name.value and not name.value.startswith("."):
        if loader == _BUILTIN:
            return _builtin_targets(call, name.value)
        return (name.value,)
    return ()


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _scope(node: ast.AST) -> Iterator[ast.stmt]:
    """Include control-flow suites in one namespace, stopping at nested definitions."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt):
            yield child
        if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)) and not isinstance(child, _SCOPES):
            yield from _scope(child)


def _sites(tree: ast.Module, path: str) -> Iterator[Load]:
    """Collect lexical alias candidates across branches and late imports, ignoring runtime rebinding."""
    contexts = dict(statements(tree))

    def visit(node: ast.AST, inherited: dict[str, str]) -> Iterator[Load]:
        """Keep function locals isolated and exclude class attributes from method lookup."""
        names = inherited.copy()
        body = list(_scope(node))
        for child in body:
            _aliases(child, names)
        for child in body:
            for call, context in _calls(child, contexts[child]):
                loader = _loader(call.func, names)
                if loader in (_IMPORT, _BUILTIN, _FILE):
                    yield Load(
                        path, call.lineno, call.col_offset, context, loader, ast.unparse(call), _target(call, loader)
                    )
            if isinstance(child, _SCOPES):
                yield from visit(child, inherited if isinstance(node, ast.ClassDef) else names)

    yield from visit(tree, {"__import__": _BUILTIN})


def _mutation(node: ast.AST) -> bool:
    """Detect explicit writes, deletion and mutating dictionary methods on MODULES."""
    if not isinstance(node, (ast.Subscript, ast.Attribute)):
        return False
    if not isinstance(node.value, ast.Name) or node.value.id != "MODULES":
        return False
    if isinstance(node, ast.Subscript):
        return not isinstance(node.ctx, ast.Load)
    return node.attr in {"clear", "pop", "popitem", "setdefault", "update", "__setitem__", "__delitem__", "__ior__"}


def _registry(tree: ast.Module, modules: Mapping[str, str], path: str) -> dict[str, str]:
    """Require one explicit classifier dictionary and a tracked implementation for each entry."""
    for node in ast.walk(tree):
        if _mutation(node) and isinstance(node, ast.expr):
            raise ValueError(f"{path}:{node.lineno}:{node.col_offset}: unsupported MODULES mutation")
    bindings = [
        n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "MODULES" and not isinstance(n.ctx, ast.Load)
    ]
    definitions = [
        n.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "MODULES"
    ]
    if (
        len(bindings) != 1
        or len(definitions) != 1
        or not isinstance(definitions[0], ast.Dict)
        or not definitions[0].keys
    ):
        raise ValueError(f"{path}: expected one nonempty literal MODULES dictionary")
    catalog: dict[str, str] = {}
    for key, value in zip(definitions[0].keys, definitions[0].values, strict=True):
        location = f"{path}:{value.lineno}:{value.col_offset}"
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str) or not key.value.strip():
            raise ValueError(f"{location}: invalid classifier name")
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str) or not value.value.isidentifier():
            raise ValueError(f"{location}: invalid classifier module")
        target = f"classifiers.{value.value}"
        if key.value in catalog or target in catalog.values():
            raise ValueError(f"{location}: duplicate registration {key.value!r} for {target}")
        if target not in modules or target == "classifiers.catalog":
            raise ValueError(f"{location}: unknown implementation {target}")
        catalog[key.value] = target
    return catalog


def registrations(sources: Mapping[str, bytes]) -> dict[str, str]:
    """Read ordered display names and absolute module requests without evaluating classifier code."""
    modules = module_names(sources)
    path = "classifiers/catalog.py"
    if path not in sources:
        raise ValueError(f"{path}: missing classifier catalog")
    return _registry(ast.parse(sources[path], filename=path), modules, path)


def dynamic_imports(sources: Mapping[str, bytes]) -> Iterator[Load]:
    """Yield lexical requests in deterministic traversal order and expand the known catalog dispatch.

    Recognize direct and imported names for import_module, __import__ and
    spec_from_file_location. Assignment aliases, indirect calls and runtime
    registry mutation are outside the lexical model. The catalog, when
    supplied, requires its complete tracked implementation set.
    """
    modules = module_names(sources)
    for path in modules.values():
        tree = ast.parse(sources[path], filename=path)
        if path != "classifiers/catalog.py":
            yield from _sites(tree, path)
            continue
        catalog = _registry(tree, modules, path)
        matches = 0
        for site in _sites(tree, path):
            if site.loader == _IMPORT and site.context.functions == ("module_for",):
                call = ast.parse(site.expression, mode="eval").body
                expected = ast.parse('f"classifiers.{MODULES[name]}"', mode="eval").body
                if (
                    isinstance(call, ast.Call)
                    and len(call.args) == 1
                    and not call.keywords
                    and ast.dump(call.args[0]) == ast.dump(expected)
                ):
                    matches += 1
                    site = site._replace(targets=tuple(catalog.values()))
            yield site
        if matches != 1:
            raise ValueError(f"{path}: expected one reviewed module_for dispatch")
