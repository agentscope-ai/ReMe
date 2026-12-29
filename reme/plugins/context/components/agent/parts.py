"""Expose oversized Inbox deliveries as temporary read-only files."""

import json
from shlex import quote

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.components.inbox.batch import encoded_items
from reme.plugins.file_system.schema import FileBlob


class PartLimit(FileSystemError):
    def __init__(self, message):
        super().__init__("limit_exceeded", message)


class InboxParts:
    def __init__(self, agent, run_id, items, long_lines):
        inbox = agent.inbox
        limits = agent.file_system.limits
        self.root = agent.workspace_dirs.workspace_path("resource_dir").child(f"inbox-{run_id}")
        self.blobs = {}
        self.sources = set()
        expanded = []

        size = min(limits.display_bytes, limits.max_file_bytes, limits.max_total_read_bytes)
        page = min(inbox.batch_max_bytes, size)
        # Every part needs at least this much space for its command. Bound the
        # manifest before allocating chunks, even for tiny display limits.
        shortest = len(f"cat {quote(str(self.root.child('1.txt')))}".encode())
        pages = inbox.batch_max_bytes // shortest
        manifest = max(inbox.batch_max_bytes, pages * page)

        def split(data, size, maximum):
            if size < 4:
                raise PartLimit("Oversized Inbox delivery requires a UTF-8 chunk budget")
            start = 0
            while start < len(data):
                if len(self.blobs) >= maximum:
                    raise PartLimit("Inbox part list exceeds batch_max_bytes")
                end = min(start + size, len(data))
                while end < len(data) and data[end] & 0xC0 == 0x80:
                    end -= 1
                path = self.root.child(f"{len(self.blobs) + 1}.txt")
                self.blobs[path] = FileBlob.from_bytes(path, data[start:end])
                yield {"cmd": f"cat {quote(str(path))}"}
                start = end

        for item in items:
            line = long_lines.get(item["reme_shell"]["cmd"]) if long_lines else None
            if line is None:
                expanded.append(item)
                continue
            self.sources.add(item["resource_path"])
            for command in split(line, size, manifest // shortest):
                expanded.append(dict(item, reme_shell=command))

        data = encoded_items(expanded)
        if len(data) <= inbox.batch_max_bytes and len(expanded) <= inbox.batch_size:
            self.answer = {"items": expanded}
        else:
            commands = split(data, page, len(self.blobs) + pages)
            self.answer = {"parts": list(commands)}
            if len(json.dumps(self.answer, ensure_ascii=False).encode()) > inbox.batch_max_bytes:
                raise PartLimit("Inbox part list exceeds batch_max_bytes")
