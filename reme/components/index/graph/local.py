"""A directed file graph with one inverse posting list per target."""

from .base import BaseFileGraph
from ..markdown import file_links
from ....core.registry import R
from ....schema.file_node import FileNode


@R.register("local")
class LocalFileGraph(BaseFileGraph):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.nodes = {}
        self.incoming = {}

    def make_record(self, path, blob):
        fields, body = (blob.fields, blob.body)
        node = FileNode(
            path=path.relative,
            st_mtime=blob.mtime.timestamp() if blob.mtime else None,
            front_matter=fields,
            links=file_links(body, path.relative),
        )
        return {"version": blob.version, "node": node.model_dump(mode="json")}

    def record_path(self, record):
        return record["node"]["path"]

    def project(self, changes, *, replace):
        updates = {path: FileNode.model_validate(row["node"]) if row else None for path, row in changes.items()}
        if replace:
            self.nodes.clear()
            self.incoming.clear()
        for path, node in updates.items():
            if previous := self.nodes.pop(path, None):
                for target in {link.target_path for link in previous.links}:
                    del self.incoming[target][path]
                    if not self.incoming[target]:
                        del self.incoming[target]
            if node:
                self.nodes[path] = node
                for link in node.links:
                    self.incoming.setdefault(link.target_path, {}).setdefault(path, []).append(link)

    async def get_nodes(self, paths=None):
        return list(self.nodes.values()) if paths is None else [self.nodes[p] for p in paths if p in self.nodes]

    def _include(self, target, scope):
        return scope == "all" or (scope == "real") == (target in self.nodes)

    async def get_outlinks(self, path, scope="real"):
        node = self.nodes.get(path)
        return [link for link in node.links if self._include(link.target_path, scope)] if node else []

    async def get_inlinks(self, path, scope="real"):
        if not self._include(path, scope):
            return []
        return [link for links in self.incoming.get(path, {}).values() for link in links]
