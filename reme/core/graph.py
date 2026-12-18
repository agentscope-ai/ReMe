"""Dependency ordering shared by startup and staged component replacement."""

import heapq

from .component import BaseComponent

_NodeKey = tuple[str, str]


def topological_order(
    components: dict[str, dict[str, BaseComponent]],
    replacement: tuple[_NodeKey, BaseComponent] | None = None,
) -> list[BaseComponent]:
    """Return components in dependency order via Kahn's algorithm; raise on missing dep or cycle."""
    nodes: dict[_NodeKey, BaseComponent] = {
        (ctype, name): comp for ctype, group in components.items() for name, comp in group.items()
    }
    if replacement is not None:
        nodes[replacement[0]] = replacement[1]
    in_degree, dependents = _build_dependency_graph(nodes)

    ready = [k for k, d in in_degree.items() if d == 0]
    heapq.heapify(ready)
    ordered: list[BaseComponent] = []
    while ready:
        key = heapq.heappop(ready)
        ordered.append(nodes[key])
        for downstream in dependents[key]:
            in_degree[downstream] -= 1
            if in_degree[downstream] == 0:
                heapq.heappush(ready, downstream)

    if len(ordered) != len(nodes):
        unresolved = [f"{k[0]}:{k[1]}" for k, d in in_degree.items() if d > 0]
        raise ValueError(f"Circular dependency detected among: {unresolved}")
    return ordered


def _build_dependency_graph(
    nodes: dict[_NodeKey, BaseComponent],
) -> tuple[dict[_NodeKey, int], dict[_NodeKey, list[_NodeKey]]]:
    """Compute in-degree and adjacency lists; raise if a required dep is missing."""
    in_degree: dict[_NodeKey, int] = dict.fromkeys(nodes, 0)
    dependents: dict[_NodeKey, list[_NodeKey]] = {k: [] for k in nodes}
    for key, comp in nodes.items():
        for dep in comp.dependencies:
            dep_key = (dep.ctype, dep.name)
            if dep_key in nodes:
                dependents[dep_key].append(key)
                in_degree[key] += 1
            elif not dep.optional:
                raise ValueError(
                    f"Component {key[0]}:{key[1]} depends on unregistered {dep.ctype}:{dep.name}",
                )
    return in_degree, dependents
