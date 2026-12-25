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


def decode_cursor(blob, session):
    progress = json.loads(blob.data)
    if (
        not isinstance(progress, dict)
        or not isinstance(progress.get("parser"), dict)
        or progress["parser"].get("session_id") != session.session_id
        or not isinstance(progress["root"], str)
        or not isinstance(progress["path"], str)
        or not progress["path"]
        or not isinstance(progress["cursor"], dict)
        or not progress["cursor"]
    ):
        raise ValueError("Invalid session cursor")
    return progress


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
                selected = lines.pop(row["turn_id"])
                ranges = intervals(selected)
                first = self.rows[ranges[0][0] - 1]
                if first["role"] == "user":
                    yield {
                        "session_key": self.session.key,
                        "generation": self.meta["generation"],
                        "turn_id": row["turn_id"],
                        "ranges": ranges,
                        "digest": sha256(encode([self.rows[i - 1] for i, _ in selected])).hexdigest(),
                        "working_directory": first["working_directory"],
                        "completed_at": row.get("timestamp"),
                    }

    def read_ranges(self, turn, max_bytes):
        """Keep ordinary ranges intact and isolate rows that need a chunked read."""
        lines = []
        size = 0
        for start, end in turn["ranges"]:
            for number in range(start, end + 1):
                line = encode(self.rows[number - 1]) + b"\n"
                if lines and size + len(line) > max_bytes:
                    yield intervals(lines), None
                    lines = []
                    size = 0
                if len(line) > max_bytes:
                    yield [[number, number]], line
                else:
                    lines.append((number, number))
                    size += len(line)
        if lines:
            yield intervals(lines), None

    async def hint(self, files, turn, ranges, image_digests=None):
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
        root = self.path.parent.child("images")
        images = {}
        for a, b in ranges:
            for row in self.rows[a - 1 : b]:
                for part in row["content"]:
                    if part["type"] != "data" or not part.get("path") or not part.get("sha256"):
                        continue
                    path = RemePath.parse(part["path"])
                    if path.parent != root or path in images:
                        continue
                    if image_digests is None:
                        if not await files.exists(path):
                            continue
                    else:
                        # Reopen only the original selection. Availability is checked when viewed.
                        if path not in image_digests:
                            continue
                        image_digests[path] = part["sha256"]
                    images[path] = {"path": str(path)}
        if images:
            result["reme_view_image"] = list(images.values())
        return result


class ExpiredSession(ValueError):
    """The stored evidence no longer matches its session record."""


class PendingAppend(ValueError):
    """The watcher has not yet committed the bytes after a verified prefix."""


async def _active_metadata(files, meta_path):
    info = await existing(files, meta_path)
    if not info:
        raise ExpiredSession("Missing session metadata")
    try:
        meta = json.loads(info.data)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ExpiredSession("Invalid session metadata") from exc
    if not isinstance(meta, dict) or not meta.get("generation") or not meta.get("version"):
        raise ExpiredSession("Invalid or retired session metadata")
    return meta, info.version


def matches_content(meta, data):
    return len(data) == meta.get("size") and sha256(data).hexdigest() == meta.get("digest")


async def matches_copy(files, info, meta):
    """Verify active files by version and check the bytes for coarse versions and pending cleanup."""
    if not info or not info.version or info.kind != "file" or info.size != meta.get("size"):
        return False
    if meta.get("version") and not files.capabilities(info.path).coarse_file_versions:
        return info.version == meta["version"]
    blob = await files.read_blob(info.path)
    return blob.version == info.version and matches_content(meta, blob.data)


async def _verified_blob(files, path, meta):
    raw = await existing(files, path)
    if not raw or not raw.version:
        raise ExpiredSession("Missing session transcript")
    size = meta.get("size")
    if isinstance(size, int) and 0 < size < len(raw.data) and matches_content(meta, memoryview(raw.data)[:size]):
        raise PendingAppend("Session append awaiting verification")
    if files.capabilities(path).coarse_file_versions:
        # SFTP revisions are instance-local. Always verify the bytes after a restart.
        meta["version"] = raw.version
    if raw.version != meta["version"] or not matches_content(meta, raw.data):
        raise ExpiredSession("Session changed or expired")
    return raw


def _decode(session, path, meta, raw):
    return Transcript(session, path, meta, [json.loads(line) for line in raw.data.splitlines()])


async def check_generation(file_system, path, generation, *, turns=()):
    """Return the verified bytes, without exposing the metadata to the caller's Shell."""
    meta_path = path.parent.child("meta.json")
    scope = CallScope([PathGrant(p, recursive=False) for p in (path, meta_path)])
    async with file_system.guard_resources(), file_system.files(scope=scope) as files:
        try:
            meta, _ = await _active_metadata(files, meta_path)
            if generation != meta["generation"]:
                raise ExpiredSession("Session changed or expired")
            raw = await _verified_blob(files, path, meta)
            if turns:
                session = Session(path.parent.parent.name, path.parent.name)
                source = _decode(session, path, meta, raw)
                if any(source.turns_by_start.get(turn["ranges"][0][0]) != turn for turn in turns):
                    raise ExpiredSession("Source turn changed")
            return raw
        except (ExpiredSession, PendingAppend) as exc:
            raise FileSystemError("source_expired", "The cited session source expired or changed") from exc


async def transcript(files, root, session: Session, *, versions=None):
    path = session.path(root)
    meta_path = session.path(root, "meta.json")
    meta, version = await _active_metadata(files, meta_path)
    raw = await _verified_blob(files, path, meta)
    if versions is not None:
        versions[str(path)] = raw.version
        versions[str(meta_path)] = version
    return _decode(session, path, meta, raw)
