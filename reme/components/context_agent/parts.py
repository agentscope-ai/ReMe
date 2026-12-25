"""Read an indivisible, oversized Inbox delivery through short-lived, exact Shell grants."""

import json
from shlex import quote

from ...schema.file_path import PathGrant
from ...schema.file_system import FileBlob, FileSystemError
from ..file_system import CallScope, ReadOnlyTree
from ..inbox.batch import encoded_items


class PartLimit(FileSystemError):
    def __init__(self, message):
        super().__init__("limit_exceeded", message)


class InboxParts:
    def __init__(self, agent, run_id, items, long_lines):
        inbox = agent.inbox
        limits = agent.file_system.limits
        root = agent.config.workspace_path("resource_dir").child(f"inbox-{run_id}")
        blobs = {}
        self.paths = {}
        self.sources = {}
        self.items = []

        def split(data, size, paths):
            if size < 4 or "shell" not in agent.job_tools:
                raise PartLimit("Oversized Inbox delivery requires Shell and a UTF-8 chunk budget")
            start = 0
            while start < len(data):
                end = min(start + size, len(data))
                while end < len(data) and data[end] & 0xC0 == 0x80:
                    end -= 1
                path = root.child(f"{len(blobs) + 1}.txt")
                blobs[path] = FileBlob(data[start:end], None, None)
                cmd = f"cat {quote(str(path))}"
                paths[cmd] = path
                yield {"cmd": cmd}
                start = end

        size = min(limits.display_bytes, limits.max_file_bytes, limits.max_total_read_bytes)
        for item in items:
            line = long_lines.get(item["reme_shell"]["cmd"]) if long_lines else None
            if line is None:
                self.items.append(item)
                continue
            commands = list(split(line, size, self.sources))
            for index, command in enumerate(commands, 1):
                self.items.append(dict(item, reme_shell=command, part=index, parts=len(commands)))

        data = encoded_items(self.items)
        if len(data) <= inbox.batch_max_bytes and len(self.items) <= inbox.batch_size:
            self.answer = {"items": self.items}
        else:
            commands = split(data, min(inbox.batch_max_bytes, size), self.paths)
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
