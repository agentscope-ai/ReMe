"""Read versioned session evidence through an already authorized file view."""

import json
import shlex
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256

from ....schema.context import Session
from ....schema.file_path import PathGrant, RemePath
from ....schema.file_system import FileSystemError
from ...file_system import CallScope
from ...file_system.records import existing


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False, sort_keys=True).encode()


def intervals(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


@dataclass
class Transcript:
    session: Session
    path: RemePath
    meta: dict
    rows: list[dict]

    @cached_property
    def turns_by_start(self):
        return {turn["ranges"][0][0]: turn for turn in self._turns()}

    def _turns(self):
        lines = defaultdict(list)
        for n, row in enumerate(self.rows, 1):
            if row["session_id"] != self.session.session_id:
                raise ValueError("Session identity mismatch")
            lines[row["turn_id"]].append((n, n))
            if row.get("phase") == "final_answer" and row["role"] == "assistant":
                ranges = intervals(lines.pop(row["turn_id"]))
                first = self.rows[ranges[0][0] - 1]
                if first["role"] == "user":
                    yield {
                        "session_key": self.session.key,
                        "generation": self.meta["generation"],
                        "turn_id": row["turn_id"],
                        "ranges": ranges,
                        "working_directory": first["working_directory"],
                        "completed_at": row.get("timestamp"),
                    }

    def read_ranges(self, turn, max_bytes):
        """Split a turn only between stored messages, accounting for JSON escaping and UTF-8."""
        lines = []
        size = 0
        for start, end in turn["ranges"]:
            for number in range(start, end + 1):
                length = len(encode(self.rows[number - 1])) + 1
                if lines and size + length > max_bytes:
                    yield intervals(lines)
                    lines = []
                    size = 0
                lines.append((number, number))
                size += length
        if lines:
            yield intervals(lines)

    async def hint(self, files, turn, ranges):
        expression = ";".join(f"{a},{b}p" for a, b in ranges)
        result = {
            "harness": self.session.harness,
            "session_id": self.session.session_id,
            "resource_path": str(self.path),
            "generation": turn["generation"],
            "turn_id": turn["turn_id"],
            "ranges": ranges,
            "working_directory": turn["working_directory"],
            "reme_shell": {"cmd": f"sed -n '{expression}' {shlex.quote(str(self.path))}"},
        }
        root = self.path.parent.parent.child("images")
        images = {}
        for a, b in ranges:
            for row in self.rows[a - 1 : b]:
                for part in row["content"]:
                    if part["type"] == "data" and part.get("path"):
                        path = RemePath.parse(part["path"])
                        if path.parent == root and path not in images and await files.exists(path):
                            images[path] = {"path": str(path)}
        if images:
            result["reme_view_image"] = list(images.values())
        return result


async def check_generation(file_system, path, generation):
    """Check the authorized transcript without exposing its private metadata to Shell."""
    session = Session(path.parent.name, path.name.removesuffix(".jsonl"))
    meta_path = session.path(path.parent.parent, ".session.json")
    scope = CallScope([PathGrant(p, recursive=False) for p in (path, meta_path)])
    async with file_system.files(scope=scope) as files:
        info = await existing(files, meta_path)
        meta = json.loads(info.data) if info else {}
        raw = await files.exists(path)
        if not raw or not raw.version or raw.version != meta.get("version") or generation != meta.get("generation"):
            raise FileSystemError("source_expired", "The cited session source expired or changed")
        if (
            file_system.storage.capabilities.coarse_file_versions
            and sha256(await files.collect(path)).hexdigest() != meta["digest"]
        ):
            raise FileSystemError("source_expired", "The cited session contents changed")
        return raw.version


class ExpiredSession(ValueError):
    """The stored evidence no longer matches its session record."""


async def transcript(files, root, session: Session):
    path = session.path(root)
    info = await existing(files, session.path(root, ".session.json"))
    if not info:
        raise ExpiredSession("Missing session metadata")
    try:
        meta = json.loads(info.data)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ExpiredSession("Invalid session metadata") from exc
    if not isinstance(meta, dict) or not meta.get("generation") or not meta.get("version"):
        raise ExpiredSession("Invalid or retired session metadata")
    raw = await existing(files, path)
    if not raw or meta["version"] != raw.version or sha256(raw.data).hexdigest() != meta.get("digest"):
        raise ExpiredSession("Session changed or expired")
    return Transcript(session, path, meta, [json.loads(line) for line in raw.data.splitlines()])
