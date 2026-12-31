"""Build a conservative graph of tracked Python module requests without executing those modules."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple

from Scripts.dynamic_imports import dynamic_imports
from Scripts.import_edges import Context, local_modules, module_names, static_imports


class Request(NamedTuple):
    """Identify one potential local dependency, preserving location and lexical execution evidence.

    Line numbers start at one and UTF-8 byte columns at zero. The loader name
    distinguishes explicit imports from dynamic requests. A package prefix can
    occur alongside a more specific request at the same site.
    """

    source: str
    target: str
    line: int
    column: int
    context: Context
    loader: str

    @property
    def deferred(self) -> bool:
        """Indicate a function boundary without inferring when callers invoke it."""
        return bool(self.context.functions)


def local_requests(sources: Mapping[str, bytes]) -> Iterator[Request]:
    """Combine static imports and resolved loader targets under repository-root lookup.

    Include package initialization before submodules. Skip an initializer's
    own implicit prefix while retaining explicit self imports. External and
    unresolved requests have no known local destination. Consult the original
    readers for those records and for imported aliases.
    """
    modules = module_names(sources)
    names = {path: name for name, path in modules.items()}
    for edge in static_imports(sources):
        for target in edge.local:
            implicit = target != edge.module or edge.member is not None
            if target == edge.source and edge.path.endswith("/__init__.py") and implicit:
                continue
            yield Request(edge.source, target, edge.line, edge.column, edge.context, "static")
    for site in dynamic_imports(sources):
        source = names[site.path]
        for module in site.targets:
            for target in local_modules(module, modules):
                if source != target or module == target:
                    yield Request(source, target, site.line, site.column, site.context, site.loader)


def cycle_edges(requests: Iterable[Request]) -> dict[tuple[str, str], tuple[Request, ...]]:
    """Return every directed edge on a cycle, grouped with all its lexical occurrences.

    A request from A to B participates exactly when B can reach A. Walk once
    per distinct destination, including self loops. Avoid recursion and
    enumeration of simple cycles. Filter the input to analyze a subgraph.
    Empty or acyclic input yields an empty mapping.
    """
    outgoing: dict[str, set[str]] = defaultdict(set)
    incoming: dict[str, set[str]] = defaultdict(set)
    groups: dict[tuple[str, str], list[Request]] = defaultdict(list)
    for request in requests:
        source, target = request.source, request.target
        outgoing[source].add(target)
        incoming[target].add(source)
        groups[source, target].append(request)

    result = {}
    for target, parents in sorted(incoming.items()):
        reachable = {target}
        pending = [target]
        while pending:
            for child in outgoing[pending.pop()] - reachable:
                reachable.add(child)
                pending.append(child)
        for source in sorted(parents & reachable):
            result[source, target] = tuple(sorted(groups[source, target]))
    return result
