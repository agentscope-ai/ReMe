"""Read an indivisible, oversized Inbox delivery through short-lived, exact Shell grants."""

import json
from shlex import quote

from reme.core.schema.file_path import PathGrant
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.components.inbox.batch import encoded_items
from reme.plugins.file_system import CallScope, ReadOnlyTree
from reme.plugins.file_system.schema.file_system import FileBlob


class PartLimit(FileSystemError):
    def __init__(self, message):
        super().__init__("limit_exceeded", message)


class InboxParts:
    def __init__(self, agent, run_id, items, long_lines):
        inbox = agent.inbox
        limits = agent.file_system.limits
        root = agent.workspace_dirs.workspace_path("resource_dir").child(f"inbox-{run_id}")
        blobs = {}
        self.paths = {}
        self.sources = {}
        self.items = []

        size = min(limits.display_bytes, limits.max_file_bytes, limits.max_total_read_bytes)
        page = min(inbox.batch_max_bytes, size)
        # Every part needs at least this much space for its command. Bound the
        # manifest before allocating chunks, even for tiny display limits.
        shortest = len(f"cat {quote(str(root.child('1.txt')))}".encode())
        pages = inbox.batch_max_bytes // shortest
        manifest = max(inbox.batch_max_bytes, pages * page)

        def split(data, size, paths, maximum):
            if size < 4 or not agent.tool("file-system.shell"):
                raise PartLimit("Oversized Inbox delivery requires Shell and a UTF-8 chunk budget")
            start = 0
            while start < len(data):
                if len(paths) >= maximum:
                    raise PartLimit("Inbox part list exceeds batch_max_bytes")
                end = min(start + size, len(data))
                while end < len(data) and data[end] & 0xC0 == 0x80:
                    end -= 1
                path = root.child(f"{len(blobs) + 1}.txt")
                blobs[path] = FileBlob.from_bytes(path, data[start:end])
                cmd = f"cat {quote(str(path))}"
                paths[cmd] = path
                yield {"cmd": cmd}
                start = end

        for item in items:
            line = long_lines.get(item["reme_shell"]["cmd"]) if long_lines else None
            if line is None:
                self.items.append(item)
                continue
            for command in split(line, size, self.sources, manifest // shortest):
                self.items.append(dict(item, reme_shell=command))

        data = encoded_items(self.items)
        if len(data) <= inbox.batch_max_bytes and len(self.items) <= inbox.batch_size:
            self.answer = {"items": self.items}
        else:
            commands = split(data, page, self.paths, pages)
            self.answer = {"parts": list(commands)}
            if len(json.dumps(self.answer, ensure_ascii=False).encode()) > inbox.batch_max_bytes:
                raise PartLimit("Inbox part list exceeds batch_max_bytes")
        if blobs:
            self.snapshot = ReadOnlyTree(agent.file_system.storage, root, blobs)

    def scope(self, cmd):
        path = self.paths.get(cmd) or self.sources[cmd]
        return CallScope(
            [PathGrant(path, recursive=False)],
            commands=["cat"],
            python_enabled=False,
            snapshot=self.snapshot,
        )
