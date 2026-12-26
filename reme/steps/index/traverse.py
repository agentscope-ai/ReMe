"""Build a bounded, frontend-ready graph from indexed Markdown wikilinks."""

from collections import deque

from ...components.index.graph import BaseFileGraph
from ...core.dependencies import Ref
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema import FileNode, TraverseGraph, TraverseGraphEdge, TraverseGraphNode
from ...schema.file_path import RemePath
from .search import IndexQueryStep, require_indexes

_MAX_DESCRIPTION_CHARS = 200
EdgeKey = tuple[str, str, str | None]


def _build_graph(
    *,
    seeds: list[str],
    max_depth: int,
    direction: str,
    indexed_nodes: list[FileNode],
    node_depths: dict[str, int],
    edge_depths: dict[EdgeKey, int],
) -> TraverseGraph:
    """Materialize deterministic public graph schemas from traversal state."""
    node_by_path = {node.path: node for node in indexed_nodes}
    uris = {path: RemePath.from_relative(path) for path in node_depths}
    graph_nodes = []
    for path, node_depth in sorted(node_depths.items(), key=lambda item: (item[1], item[0])):
        node = node_by_path.get(path)
        graph_nodes.append(
            TraverseGraphNode(
                id=uris[path],
                path=uris[path],
                name=node.front_matter.name if node is not None else "",
                description=node.front_matter.description if node is not None else "",
                depth=node_depth,
                indexed=node is not None,
            ),
        )

    graph_edges = [
        TraverseGraphEdge(source=uris[source], target=uris[target], target_anchor=anchor, depth=edge_depth)
        for (source, target, anchor), edge_depth in sorted(
            edge_depths.items(),
            key=lambda item: (item[1], item[0][0], item[0][1], item[0][2] or ""),
        )
    ]
    return TraverseGraph(
        seeds=[uris[path] for path in seeds],
        depth=max_depth,
        direction=direction,
        nodes=graph_nodes,
        edges=graph_edges,
    )


def _render_answer(graph: TraverseGraph) -> str:
    """Render reached nodes and edges as a self-contained agent-readable summary."""
    seeds = ", ".join(map(str, graph.seeds))
    lines = [
        f"Traverse results (seeds={seeds}; depth={graph.depth}; direction={graph.direction})",
        "Nodes:",
    ]
    for node in graph.nodes:
        label = f" — {node.name}" if node.name else ""
        brief_description = " ".join(node.description.split())
        if len(brief_description) > _MAX_DESCRIPTION_CHARS:
            brief_description = f"{brief_description[: _MAX_DESCRIPTION_CHARS - 3].rstrip()}..."
        description = f": {brief_description}" if brief_description else ""
        availability = " (no indexed FileNode/frontmatter; file may still exist on disk)" if not node.indexed else ""
        lines.append(f"[{node.depth}] {node.path}{label}{description}{availability}")

    lines.append("Edges:")
    if graph.edges:
        for edge in graph.edges:
            anchor = f", anchor={edge.target_anchor}" if edge.target_anchor else ""
            lines.append(f"{edge.source} -> {edge.target} (depth={edge.depth}{anchor})")
    else:
        lines.append("(no edges reached within requested depth and direction)")
    return "\n".join(lines)


@R.register("traverse_step")
class TraverseStep(IndexQueryStep):
    """Return a readable bounded traversal answer and its structured graph in metadata."""

    operation = "traverse"
    file_graph = Ref(BaseFileGraph, ComponentEnum.FILE_GRAPH)

    async def execute(self):
        ctx = self.context
        index = self.file_graph
        if not await require_indexes(ctx.response, file_graph=index):
            return ctx.response
        raw = ctx.get("path")
        paths = [raw] if isinstance(raw, str) else raw
        if not isinstance(paths, list) or not paths:
            raise ValueError("path requires one or more file paths")
        roots = dict.fromkeys(RemePath.parse(path) for path in paths)
        scope = await self.query_scope(index)
        if any(not scope.allows(root) for root in roots):
            raise ValueError("Seed is outside the readable scope")
        depth, direction = ctx.get("depth", 1), ctx.get("direction", "both")
        if type(depth) is not int or depth < 0 or direction not in {"both", "forward", "backward"}:
            raise ValueError("Invalid traversal depth or direction")
        seeds = [root.relative for root in roots]
        if len(seeds) > 1000:
            raise ValueError("Too many seed paths")
        depths = dict.fromkeys(seeds, 0)
        edges = {}
        queue = deque(seeds)
        truncated = False
        while queue and not truncated:
            path = queue.popleft()
            next_depth = depths[path] + 1
            if next_depth > depth:
                continue
            links = []
            if direction in {"forward", "both"}:
                links.extend((link, link.target_path) for link in await index.get_outlinks(path, "all", readable=scope))
            if direction in {"backward", "both"}:
                links.extend((link, link.source_path) for link in await index.get_inlinks(path, "all", readable=scope))
            for link, neighbor in links:
                if not scope.allows(RemePath.from_relative(neighbor)):
                    continue
                edge = (link.source_path, link.target_path, link.target_anchor)
                if (len(depths) >= 1000 and neighbor not in depths) or (len(edges) >= 4000 and edge not in edges):
                    truncated = True
                    break
                edges.setdefault(edge, next_depth)
                if neighbor not in depths:
                    depths[neighbor] = next_depth
                    queue.append(neighbor)
        graph = _build_graph(
            seeds=seeds,
            max_depth=depth,
            direction=direction,
            indexed_nodes=await index.get_nodes(depths, readable=scope),
            node_depths=depths,
            edge_depths=edges,
        )
        ctx.response.answer = _render_answer(graph)
        ctx.response.metadata["graph"] = {**graph.model_dump(), "truncated": truncated}
        return ctx.response
