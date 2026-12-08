"""Local file catalog backend: in-memory dict persisted as compressed JSONL."""

import asyncio
import stat
from pathlib import Path, PureWindowsPath

from .base_file_catalog import BaseFileCatalog
from ...core.registry import R
from ...schema import FileNode
from ...utils.async_utils import complete_in_thread
from ...utils.files.file_watch import WatchRule, collect_existing, match_file
from ...utils.files.jsonl_zst import read_jsonl_zst, write_jsonl_zst


@R.register("local")
class LocalFileCatalog(BaseFileCatalog):
    """Dict-backed catalog persisted as JSONL."""

    def __init__(self, encoding: str = "utf-8", **kwargs):
        super().__init__(**kwargs)
        self.encoding = encoding
        self._nodes: dict[str, FileNode] = {}
        self._io_lock = asyncio.Lock()
        self.component_metadata_path.mkdir(parents=True, exist_ok=True)
        self._catalog_file = self.component_metadata_path / f"{self.name}.jsonl.zst"

    async def load(self) -> None:
        async with self._io_lock:
            try:
                await self._read_jsonl()
            except (FileNotFoundError, NotADirectoryError):
                return
            self.logger.debug(f"Loaded {len(self._nodes)} nodes from {self._catalog_file}")

    async def dump(self) -> None:
        async with self._io_lock:
            await self._write_jsonl()
            self.logger.info(f"Saved {len(self._nodes)} nodes to {self._catalog_file}")

    async def upsert(self, nodes: list[FileNode]) -> None:
        async with self._io_lock:
            for node in nodes:
                self._nodes[node.path] = node

    async def delete(self, path: str | list[str]) -> None:
        paths = [path] if isinstance(path, str) else path
        async with self._io_lock:
            for p in paths:
                self._nodes.pop(p, None)

    async def get_nodes(self, paths: list[str] | None = None) -> list[FileNode]:
        async with self._io_lock:
            if paths is None:
                return list(self._nodes.values())
            return [self._nodes[p] for p in paths if p in self._nodes]

    def _matches(self, path: str, rules: list[WatchRule]) -> bool:
        """Restrict catalog paths to the configured workspace scope."""
        relative = Path(path)
        if not path or relative.anchor or PureWindowsPath(path).anchor or ".." in relative.parts or "\\" in path:
            return False
        if relative.as_posix() != path or path.startswith("~"):
            return False
        absolute = self.workspace_path / relative
        return match_file(str(absolute), rules) and any(
            absolute.is_relative_to(rule.path) and absolute.resolve().is_relative_to(rule.path) for rule in rules
        )

    async def changes(self, limit: int = 20) -> list[str]:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        async with self._io_lock:
            return await complete_in_thread(self._changes, limit)

    def _changes(self, limit: int) -> list[str]:
        rules = self.watch_rules
        changes = []
        for source, mtime in collect_existing(rules, recursive=True).items():
            path = self.to_workspace_relative(source)
            if not self._matches(path, rules):
                continue
            node = self._nodes.get(path)
            if node is None or node.st_mtime != mtime:
                changes.append(path)
        return sorted(changes)[:limit]

    async def processed(self, paths: list[str]) -> bool:
        if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            raise ValueError("paths must be a list of strings")
        async with self._io_lock:
            return await complete_in_thread(self._processed, paths)

    def _processed(self, paths: list[str]) -> bool:
        if not paths:
            return True
        rules = self.watch_rules
        nodes = dict(self._nodes)
        try:
            for relative in dict.fromkeys(paths):
                path = self.workspace_path / relative
                if not self._matches(relative, rules):
                    return False
                source_stat = path.stat()
                if not stat.S_ISREG(source_stat.st_mode):
                    return False
                nodes[relative] = FileNode(path=relative, st_mtime=source_stat.st_mtime)
            # Publish in-memory state only after the atomic file replacement succeeds.
            write_jsonl_zst(self._catalog_file, (node.model_dump_json() for node in nodes.values()), self.encoding)
        except OSError as exc:
            self.logger.warning(f"Failed to mark catalog paths as processed: {exc}")
            return False
        self._nodes = nodes
        return True

    async def _read_jsonl(self) -> None:
        nodes: dict[str, FileNode] = {}
        for line in read_jsonl_zst(self._catalog_file, self.encoding, missing_ok=False):
            if stripped := line.strip():
                node = FileNode.model_validate_json(stripped)
                nodes[node.path] = node
        self._nodes = nodes

    async def _write_jsonl(self) -> None:
        write_jsonl_zst(self._catalog_file, (n.model_dump_json() for n in self._nodes.values()), self.encoding)
