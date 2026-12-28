"""Read versioned session evidence through an already authorized file view."""

import json
import shlex
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256

from reme.core.schema.file_path import PathGrant, RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.connector_harness.sessions.identity import Session
from reme.plugins.context.schema.inbox import ExpiredSession
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.runtime.records import existing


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
            turn_id = row["turn_id"]
            # A hidden notification can trigger assistant progress before the first visible request.
            if turn_id not in lines and row["role"] != "user":
                continue
            lines[turn_id].append((n, n))
            if row.get("phase") == "final_answer" and row["role"] == "assistant":
                selected = lines.pop(turn_id)
                ranges = intervals(selected)
                first = self.rows[ranges[0][0] - 1]
                yield {
                    "session_key": self.session.key,
                    "generation": self.meta["generation"],
                    "turn_id": turn_id,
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


class PendingAppend(ValueError):
    """The watcher has not yet committed the bytes after a verified prefix."""


async def _active_metadata(files, meta_path):
    info = await existing(files, meta_path)
    if not info:
        raise ExpiredSession("Missing session metadata")
    try:
        meta = json.loads(info.data)
    except (ValueError, RecursionError) as exc:
        raise ExpiredSession("Invalid session metadata") from exc
    if not isinstance(meta, dict) or not meta.get("generation") or not meta.get("change_token"):
        raise ExpiredSession("Invalid or retired session metadata")
    return meta, info.change_token


def matches_content(meta, data):
    return len(data) == meta.get("size") and sha256(data).hexdigest() == meta.get("digest")


async def verified_token(files, info, meta):
    """Return a deletion condition only for the transcript we actually verified."""
    if info.kind != "file" or info.size != meta.get("size"):
        return None
    token = meta.get("change_token") or meta.get("retired_token")
    if token and info.change_token is not None:
        return token if info.change_token == token else None
    blob = await files.read_blob(info.path)
    return blob.change_token if matches_content(meta, blob.data) else None


async def _verified_blob(files, path, meta):
    raw = await existing(files, path)
    if not raw or not raw.change_token:
        raise ExpiredSession("Missing session transcript")
    size = meta.get("size")
    if isinstance(size, int) and 0 < size < len(raw.data) and matches_content(meta, memoryview(raw.data)[:size]):
        raise PendingAppend("Session append awaiting verification")
    if raw.change_token != meta["change_token"] or not matches_content(meta, raw.data):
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


async def transcript(files, root, session: Session, *, tokens=None):
    path = session.path(root)
    meta_path = session.path(root, "meta.json")
    meta, token = await _active_metadata(files, meta_path)
    raw = await _verified_blob(files, path, meta)
    if tokens is not None:
        tokens[str(path)] = raw.change_token
        tokens[str(meta_path)] = token
    return _decode(session, path, meta, raw)
