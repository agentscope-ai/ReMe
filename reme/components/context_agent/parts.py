"""Read an indivisible, oversized Inbox delivery through short-lived, exact Shell grants."""

import json
from shlex import quote

from ...schema.file_path import PathGrant
from ...schema.file_system import FileBlob, FileSystemError
from ..file_system import CallScope, ReadOnlyTree
from ..inbox.batch import encoded_items


class InboxParts:
    def __init__(self, agent, run_id, items):
        inbox = agent.inbox
        data = encoded_items(items)
        self.paths = {}
        self.pending = set()
        if len(data) <= inbox.batch_max_bytes and len(items) <= inbox.batch_size:
            self.answer = {"items": items}
            return

        limits = agent.file_system.limits
        size = min(inbox.batch_max_bytes, limits.display_bytes, limits.max_file_bytes, limits.max_total_read_bytes)
        if size < 4 or "shell" not in agent.job_tools:
            raise FileSystemError("limit_exceeded", "Oversized Inbox delivery requires Shell and a UTF-8 chunk budget")
        root = agent.config.workspace_path("resource_dir").child(f"inbox-{run_id}")
        blobs = {}
        start = 0
        while start < len(data):
            end = min(start + size, len(data))
            while end < len(data) and data[end] & 0xC0 == 0x80:
                end -= 1
            path = root.child(f"{len(blobs) + 1}.txt")
            blobs[path] = FileBlob(data[start:end], None, None)
            self.paths[f"cat {quote(str(path))}"] = path
            start = end
        self.answer = {"parts": [{"cmd": cmd} for cmd in self.paths]}
        if len(json.dumps(self.answer, ensure_ascii=False).encode()) > inbox.batch_max_bytes:
            raise FileSystemError("limit_exceeded", "Inbox part list exceeds batch_max_bytes")
        self.snapshot = ReadOnlyTree(agent.file_system.storage, root, blobs)
        self.pending = set(self.paths)

    def scope(self, cmd):
        return CallScope(
            [PathGrant(self.paths[cmd], recursive=False)],
            commands=["cat"],
            python_enabled=False,
            snapshot=self.snapshot,
        )
