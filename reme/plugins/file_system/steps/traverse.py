"""Build a bounded, frontend-ready graph from indexed Markdown wikilinks."""

from collections import deque
from typing import Literal

from pydantic import Field

from reme.app import Ref, Request, register
from reme.core.schema.file_path import RemePath, RemeUri
from reme.plugins.file_system.schema import (
    FileNode,
    TraverseGraph,
    TraverseGraphEdge,
    TraverseGraphNode,
)

from ..components.index.graph import BaseFileGraph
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


class TraverseRequest(Request):
    path: RemeUri | list[RemeUri] = Field(
        description=(
            "Full remefs:// file URI or array of URIs, without anchors. All "
            "starts must be within the readable index scope. Up to 1000 distinct starts."
        ),
        json_schema_extra={
            "description_zh": "一个或多个完整的 remefs:// 文件路径，省略锚点。所有起点都须在可读的索引范围内，去重后最多 1000 个。"
        },
    )
    depth: int = Field(
        default=1,
        ge=0,
        description=(
            "Maximum links to follow from each start. Use 0 for the "
            "starts alone, 1 for direct links or 2 to include the next level."
        ),
        json_schema_extra={
            "description_zh": "从每个起点最多沿链接走几步。0 只列起点，1 查看直接关联，2 再向外查一层。"
        },
    )
    direction: Literal["both", "forward", "backward"] = Field(
        default="both",
        description="At each step, follow outgoing links (forward), incoming links (backward) or both.",
        json_schema_extra={
            "description_zh": "每一步都按此方向查找。forward 查当前笔记引用了谁，backward 查谁引用了它，both 两个方向都查。"
        },
    )


@register("traverse_step")
class TraverseStep(IndexQueryStep):
    """Return a readable bounded traversal answer and its structured graph in metadata."""

    input_model = TraverseRequest
    operation = "traverse"
    file_graph = Ref(BaseFileGraph)

    async def execute(self, ctx):
        self.ctx = ctx
        index = self.file_graph
        await require_indexes(file_graph=index)
        raw = ctx.request.path
        paths = raw if isinstance(raw, list) else [raw]
        if not isinstance(paths, list) or not paths:
            raise ValueError("path requires one or more file paths")
        roots = dict.fromkeys(RemePath.parse(path) for path in paths)
        scope = await self.query_scope(index)
        if any(not scope.allows(root) for root in roots):
            raise ValueError("Seed is outside the readable scope")
        depth, direction = ctx.request.depth, ctx.request.direction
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
        ctx.metadata["graph"] = {**graph.model_dump(), "truncated": truncated}
        return _render_answer(graph)
