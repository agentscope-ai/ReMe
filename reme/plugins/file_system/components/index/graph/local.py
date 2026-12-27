"""A directed file graph with reverse postings for literal paths and bare wiki names."""

from collections import defaultdict
from posixpath import basename

from reme.app import register
from reme.core.schema.file_path import RemePath
from reme.plugins.file_system.documents.markdown import LINK_PARSER, file_links
from reme.plugins.file_system.schema.file_link import FileLink
from reme.plugins.file_system.schema.file_node import FileNode

from .base import BaseFileGraph


@register("local")
class LocalFileGraph(BaseFileGraph):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.nodes = {}
        self.incoming = {}
        self.names = defaultdict(set)
        self.short_links = {}
        self.short_incoming = defaultdict(set)

    @property
    def header(self):
        return {**super().header, "link_parser": LINK_PARSER}

    def make_record(self, path, blob):
        short = []
        links = file_links(blob.body, path.relative, short_links=short)
        node = FileNode(
            path=path.relative,
            st_mtime=blob.mtime_ns / 10**9 if blob.mtime_ns is not None else None,
            front_matter=blob.fields,
            links=links,
        )
        return {
            "body_hash": blob.body_hash,
            "node": node.model_dump(mode="json"),
            "short": [link.model_dump() for link in short],
        }

    def update_record(self, path, blob, previous):
        if previous["body_hash"] != blob.body_hash:
            return self.make_record(path, blob)
        node = {
            **previous["node"],
            "st_mtime": blob.mtime_ns / 10**9 if blob.mtime_ns is not None else None,
            "front_matter": blob.fields.model_dump(mode="json"),
        }
        return {**previous, "node": node}

    def record_path(self, record):
        return record["node"]["path"]

    def prepare_record(self, row):
        if row is None:
            return None, []
        return FileNode.model_validate(row["node"]), [FileLink.model_validate(link) for link in row["short"]]

    def project(self, updates, *, replace):
        if replace:
            self.nodes.clear()
            self.incoming.clear()
            self.names.clear()
            self.short_links.clear()
            self.short_incoming.clear()
        for path, (node, short) in updates.items():
            previous = self.nodes.get(path)
            if previous and node and previous.links == node.links and self.short_links.get(path, []) == short:
                self.nodes[path] = node
                continue
            if previous:
                del self.nodes[path]
                self._remove(self.names, basename(path), path)
                for target in {link.target_path for link in previous.links}:
                    self._remove(self.incoming, target, path)
                for name in {basename(link.target_path) for link in self.short_links.pop(path, [])}:
                    self._remove(self.short_incoming, name, path)
            if node:
                self.nodes[path] = node
                self.names[basename(path)].add(path)
                for link in node.links:
                    self.incoming.setdefault(link.target_path, {}).setdefault(path, []).append(link)
                if short:
                    self.short_links[path] = short
                    for link in short:
                        self.short_incoming[basename(link.target_path)].add(path)

    @staticmethod
    def _remove(postings, key, path):
        entries = postings[key]
        if isinstance(entries, set):
            entries.remove(path)
        else:
            del entries[path]
        if not entries:
            del postings[key]

    @staticmethod
    def _can_read(path, readable):
        return readable is None or readable.allows(RemePath.from_relative(path))

    def resolve_name(self, local, readable):
        """Bind short names against the current visible nodes, including after a move."""
        if local in self.nodes and self._can_read(local, readable):
            return local
        candidates = (path for path in self.names.get(basename(local), ()) if self._can_read(path, readable))
        target = next(candidates, local)
        if next(candidates, None) is not None:
            return None
        return target

    async def get_nodes(self, paths=None, *, readable=None):
        result = []
        names = self.nodes if paths is None else paths
        for uri in await self.live_paths(names, scope=readable or self.source_scope):
            path = uri.relative
            if node := self.nodes.get(path):
                if readable is not None or path in self.short_links:
                    node = node.model_copy(update={"links": self._outlinks(node, "all", readable)})
                result.append(node)
        return result

    def _include(self, target, scope):
        return scope == "all" or (scope == "real") == (target in self.nodes)

    async def get_outlinks(self, path, scope="real", *, readable=None):
        if not await self.live_paths([path], scope=readable or self.source_scope):
            return []
        return self._outlinks(self.nodes[path], scope, readable)

    def _outlinks(self, node, scope, readable):
        path = node.path
        links = {(link.target_path, link.target_anchor): link for link in node.links}
        for short in self.short_links.get(path, ()):
            if target := self.resolve_name(short.target_path, readable):
                links[target, short.target_anchor] = short.model_copy(update={"target_path": target})
        return [
            link
            for link in links.values()
            if self._can_read(link.target_path, readable) and self._include(link.target_path, scope)
        ]

    async def get_inlinks(self, path, scope="real", *, readable=None):
        if not self._can_read(path, readable) or not self._include(path, scope):
            return []
        links = {
            (link.source_path, link.target_anchor): link
            for source, group in self.incoming.get(path, {}).items()
            if self._can_read(source, readable)
            for link in group
        }
        for source in sorted(self.short_incoming.get(basename(path), ())):
            if not self._can_read(source, readable):
                continue
            for short in self.short_links[source]:
                if basename(short.target_path) == basename(path):
                    if self.resolve_name(short.target_path, readable) == path:
                        links[source, short.target_anchor] = short.model_copy(update={"target_path": path})
        sources = dict.fromkeys(link.source_path for link in links.values())
        current = {p.relative for p in await self.live_paths(sources, scope=readable or self.source_scope)}
        return [link for link in links.values() if link.source_path in current]
