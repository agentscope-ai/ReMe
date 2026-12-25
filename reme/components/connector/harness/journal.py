"""Commit visible messages and Inbox references before advancing a session cursor."""

import asyncio
import base64
import json
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from time import time
from uuid import uuid4

from ....schema.context import Session
from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError, WriteCondition
from ...file_system.records import existing, save
from .sessions import Transcript, encode


def excerpt(row, limit):
    """Keep both ends of the redacted message across text blocks, leaving attachments in place."""
    omitted = sum(len(part["text"]) for part in row["content"] if part["type"] == "text") - limit
    if omitted <= 0:
        return row

    head = (limit + 1) // 2
    tail = head + omitted
    offset = 0
    parts = []
    for part in row["content"]:
        if part["type"] != "text":
            parts.append(part)
            continue
        text = part["text"]
        end = offset + len(text)
        marker = f"\n…[已省略 {omitted} 个字符]…\n" if offset <= head < end else ""
        kept = text[: max(0, head - offset)] + marker + text[max(0, tail - offset) :]
        if kept:
            parts.append({**part, "text": kept})
        offset = end

    # Replays must still detect changes in the discarded middle of a message.
    return {**row, "content": parts, "omitted_chars": omitted, "message_sha256": sha256(encode(row)).hexdigest()}


async def store_image(files, root, part):
    from reme_engine import view_image_bytes

    data = part.pop("data")
    try:
        raw = base64.b64decode(data, validate=True)
        if len(raw) > min(files.call.limits.max_file_bytes, 10 << 20):
            raise ValueError("Attachment too large")
        media, ext = next(
            (
                (kind, suffix)
                for signature, kind, suffix in (
                    (b"\x89PNG\r\n\x1a\n", "image/png", "png"),
                    (b"\xff\xd8\xff", "image/jpeg", "jpg"),
                    (b"GIF8", "image/gif", "gif"),
                    (b"RIFF", "image/webp", "webp"),
                )
                if raw.startswith(signature)
            ),
            (None, None),
        )
        if not media:
            raise ValueError("Unsupported image")
        await asyncio.to_thread(view_image_bytes, raw, detail="high")
    except (AttributeError, TypeError, ValueError, OSError):
        part.update(missing=True)
        return
    path = root.child(sha256(raw).hexdigest() + "." + ext)
    previous = await existing(files, path)
    if previous is None:
        await save(files, path, raw, None)
    elif previous.data != raw:
        raise ValueError("Conflicting attachment")
    part.update(media_type=media, path=str(path))


@dataclass(frozen=True)
class SessionBatch:
    """One ordered slice of a session. Only the source interprets its cursor."""

    session_id: str
    path: str
    previous: dict | None
    cursor: dict
    records: Iterable[tuple[int, dict]]
    boundary: int = -1
    reset: bool = False


class Journal:
    def __init__(self, watcher):
        self.watcher = watcher
        self.fs = watcher.file_system
        self.root = str(watcher.root.resolve())
        self.resource = RemePath.from_relative(watcher.app_context.app_config.resource_dir)
        self.folder = self.resource.child(watcher.backend)
        self.images = self.resource.child("images")
        self.paths = {}
        self.cursors = {}
        self.baseline_path = self.folder.child("baseline.json")
        self.baseline = {}
        self.waiting_since_ns = None
        self.baseline_version = None

    @property
    def needs_baseline(self):
        return self.watcher.start_at == "end" and not self.cursors and not self.baseline_version

    async def restore(self, scope):
        async with self.fs.files(scope=scope) as files:
            await files.mkdir(self.folder, parents=True)
            await files.mkdir(self.images, parents=True)
            baseline = await existing(files, self.baseline_path)
            paths = [
                entry.path
                async for entry in files.iterdir(self.folder, maintenance=True)
                if entry.kind == "file" and entry.path.name.endswith(".cursor.json")
            ]
        for path in paths:
            async with self.fs.files(scope=scope) as files:
                record = json.loads(await files.collect(path))
            if record["root"] != self.root:
                raise ValueError("Session cursor belongs to another root")
            key = path.name.removesuffix(".cursor.json")
            self.paths[key] = record["path"]
            self.cursors[key] = record["cursor"]
        if baseline:
            checkpoint = json.loads(baseline.data)
            if checkpoint["root"] != self.root:
                raise ValueError("Session baseline belongs to another root")
            self.baseline_version = baseline.version
            self.baseline = checkpoint["sources"]
            self.waiting_since_ns = checkpoint["waiting_since_ns"]

    async def save_baseline(self, scope, sources, *, waiting_since_ns=None):
        # Even an empty first scan has a boundary. Save it before any delivery.
        async with self.fs.files(scope=scope) as files:
            data = encode({"root": self.root, "sources": sources, "waiting_since_ns": waiting_since_ns})
            version = self.baseline_version
            condition = WriteCondition("version", version) if version else WriteCondition("missing")
            self.baseline_version = (await files.write_bytes(self.baseline_path, data, condition=condition)).version
        self.baseline = sources
        self.waiting_since_ns = waiting_since_ns

    async def finish_baseline(self, scope):
        if self.baseline_version and self.cursors and not self.baseline:
            async with self.fs.files(scope=scope) as files:
                await files.unlink(self.baseline_path, version=self.baseline_version)
            self.baseline_version = None

    def _parse(self, batch, progress):
        # Parser state belongs to the committed cursor. A failed delivery always
        # replays the same input, even if the transcript write already succeeded.
        if batch.reset:
            progress.clear()
        state = progress.setdefault("parser", {"session_id": batch.session_id})
        messages = progress.pop("pending", [])
        boundary = progress.pop("boundary", batch.boundary)
        position = None
        for position, record in batch.records:
            row = self.watcher.parse(record, state)
            if state["session_id"] != batch.session_id:
                raise ValueError("Session changed inside one batch")
            if row:
                messages.append(row)
            if position <= boundary:
                # Carry only turns still open at the initial end of history.
                if not state.get("active"):
                    messages.clear()
                elif row and row.get("phase") == "final_answer":
                    messages = [m for m in messages if m["turn_id"] != row["turn_id"]]
        if position is None:
            raise ValueError("Expected a nonempty session batch")
        if position < boundary:
            progress.update(pending=messages, boundary=boundary)
            return []
        return messages

    async def _append(self, files, session, meta, messages):
        path = session.path(self.resource)
        raw = await existing(files, path)
        # An interrupted cleanup can leave the expired copy in place. Replace only
        # that exact file with the new generation, using its version for the write.
        retired = meta.pop("retired_version", None)
        data = raw.data if raw and not (retired and raw.version == retired) else b""
        # A crash may leave the latest append on disk without its metadata.
        # Only replay an uncommitted tail over the exact previous prefix.
        committed = meta.get("size", 0) if meta.get("version") else 0
        if meta.get("version"):
            if not raw or sha256(data[:committed]).hexdigest() != meta["digest"]:
                raise ValueError("Original transcript changed or disappeared")
        else:
            meta["generation"] = uuid4().hex
        prefix = data[:committed]
        rows = [json.loads(line) for line in prefix.splitlines()]
        known = {(row["turn_id"], row["message_id"]): row for row in rows}
        added = []
        for row in messages:
            key = row["turn_id"], row["message_id"]
            for part in row["content"]:
                if part["type"] == "data" and not part.get("missing"):
                    await store_image(files, self.images, part)
                    if key not in known and "path" in part:
                        meta.setdefault("images", {})[part["path"]] = time()
            if key in known:
                previous = known[key]
                if previous != row and previous.get("message_sha256") != sha256(encode(row)).hexdigest():
                    raise ValueError("Conflicting message identity")
                continue
            row = excerpt(row, self.watcher.max_message_chars)
            known[key] = row
            added.append(row)
        # Rebuild the tail from the original events. Matching message IDs alone
        # cannot establish that the pending bytes are complete and in order.
        replay = prefix + b"".join(encode(row) + b"\n" for row in added)
        if len(data) > committed and (not data.endswith(b"\n") or not replay.startswith(data)):
            raise ValueError("Unexpected transcript tail")
        if added:
            data = replay
            meta["version"] = await save(files, path, data, raw)
            rows.extend(added)
        elif raw:
            meta["version"] = raw.version
        meta.update(size=len(data), digest=sha256(data).hexdigest())
        return Transcript(session, path, meta, rows)

    async def _deliver(self, source, messages):
        completed = {r["turn_id"] for r in messages if r.get("phase") == "final_answer"}
        for turn in source.turns_by_start.values():
            if turn["turn_id"] not in completed:
                continue
            ref = {"harness": source.session.harness, "session_id": source.session.session_id, "ranges": turn["ranges"]}
            for inbox in self.watcher.recipients:
                await inbox.put(ref, generation=turn["generation"], source=source)

    async def commit(self, scope, batch: SessionBatch):
        session = Session(self.watcher.backend, batch.session_id)
        cursor_path = session.path(self.resource, ".cursor.json")
        meta_path = session.path(self.resource, ".session.json")
        async with self.fs.files(scope=scope) as files:
            previous = await existing(files, cursor_path)
            old = await existing(files, meta_path)
            meta = json.loads(old.data) if old else {}
            progress = json.loads(previous.data) if previous else {}
            for record in (meta, progress):
                if record and (record["root"], record["path"]) != (self.root, batch.path):
                    raise ValueError("Conflicting session owner")
            if progress.get("cursor") != batch.previous:
                raise ValueError("Session cursor moved")
            messages = self._parse(batch, progress)
            progress.update(root=self.root, path=batch.path, cursor=batch.cursor)
            meta.update(
                root=self.root, path=batch.path, cursor=batch.cursor, active=bool(progress["parser"].get("active"))
            )
            if messages:
                source = await self._append(files, session, meta, messages)
            await save(files, meta_path, meta, old)

        if messages:
            await self._deliver(source, messages)
        async with self.fs.files(scope=scope) as files:
            try:
                await save(files, cursor_path, progress, previous)
            except FileSystemError:
                if json.loads(await files.collect(cursor_path)) != progress:
                    raise
        self.paths[session.session_id] = batch.path
        self.cursors[session.session_id] = batch.cursor
