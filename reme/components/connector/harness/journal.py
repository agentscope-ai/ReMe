"""Commit one native file at a time. An Inbox failure leaves its cursor replayable."""

import asyncio
import base64
import json
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from time import time
from uuid import uuid4

from ....schema.context import Session
from ....schema.file_path import RemePath
from ....schema.file_system import FileSystemError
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


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.timestamp() if parsed.tzinfo else None
    except (ValueError, TypeError, OverflowError):
        return None


async def store_image(files, root, part):
    from reme_engine import view_image_bytes

    data = part.pop("data")
    try:
        if data.startswith("data:image/"):
            data = data.split(";base64,", 1)[-1]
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


class Journal:
    def __init__(self, watcher):
        self.watcher = watcher
        self.fs = watcher.file_system
        self.reader = watcher._reader
        self.root = str(watcher.root.resolve())
        self.resource = RemePath.from_relative(watcher.app_context.app_config.resource_dir)
        self.folder = self.resource.child(watcher.backend)
        self.images = self.resource.child("images")
        self.sessions = {}
        self.baseline_path = self.folder.child("baseline.json")
        self.baseline_version = None
        self.baseline = {}

    async def restore(self, scope):
        # Rust canonicalizes Windows roots with an extended path prefix. Keep its
        # checkpoint spelling separate from the Python-owned session records.
        native_root = json.loads(self.reader.checkpoint())["root"]
        cursors = {}
        async with self.fs.files(scope=scope) as files:
            await files.mkdir(self.folder, parents=True)
            await files.mkdir(self.images, parents=True)
            baseline = await existing(files, self.baseline_path)
            paths = [
                entry.path async for entry in files.iterdir(self.folder) if entry.path.name.endswith(".cursor.json")
            ]
        for path in paths:
            async with self.fs.files(scope=scope) as files:
                record = json.loads(await files.collect(path))
            if record["root"] != self.root:
                raise ValueError("Session cursor belongs to another root")
            relative = record["path"]
            cursors[relative] = record["cursor"]
            self.sessions[relative] = Session(self.watcher.backend, path.name.removesuffix(".cursor.json"))
        if cursors:
            self.reader.restore(encode({"root": native_root, "files": cursors, "resume_after": None}))

        # The initial scan can span several polls. Save its boundaries before committing
        # any file, including when the root was empty and logs appear during downtime.
        if baseline:
            checkpoint = json.loads(baseline.data)
            if checkpoint["root"] != native_root:
                raise ValueError("Session baseline belongs to another root")
            self.baseline_version = baseline.version
        elif not cursors and self.watcher.start_at == "end":
            await self.watcher._read_native(self.reader.baseline)
            data = self.reader.checkpoint()
            async with self.fs.files(scope=scope) as files:
                self.baseline_version = await save(files, self.baseline_path, data, None)
            checkpoint = json.loads(data)
            # Replay history to reconstruct turns still open at the boundary.
            self.reader.close()
            self.reader = self.watcher._reader = self.watcher.open_reader()
        else:
            return
        for path, cursor in checkpoint["files"].items():
            relative = Path(path).as_posix()
            if relative not in cursors and cursor["offset"]:
                self.baseline[relative] = cursor

    async def poll(self, scope):
        batch = await self.watcher._read_native(self.reader.poll)
        failures = len(batch.errors)
        offsets = {}
        for chunk in batch.chunks:
            if not chunk.end:
                # An empty or partial first record has no session identity yet.
                continue
            try:
                offsets[chunk.path] = await self.commit(chunk, scope)
                self.baseline.pop(chunk.path.as_posix(), None)
            except Exception as exc:
                failures += 1
                self.watcher.logger.warning(f"Paused {chunk.path}: {type(exc).__name__}: {exc}")
        self.reader.ack(batch, offsets)
        if self.baseline_version and self.sessions and not self.baseline:
            # Each remaining boundary now lives in its own session record.
            async with self.fs.files(scope=scope) as files:
                await files.unlink(self.baseline_path, version=self.baseline_version)
            self.baseline_version = None
        return {"files": len(offsets), "failed_files": failures, "has_more": batch.has_more}

    async def _history_boundary(self, chunk, meta):
        """Only skip history while the original end-of-log signature still matches."""
        initial = self.baseline.get(chunk.path.as_posix())
        if initial and "baseline" not in meta:
            meta.update(baseline=initial["offset"], baseline_signature=initial["signature"])
        boundary = meta.get("baseline", 0)
        if not boundary or chunk.start:
            return boundary
        # A file may be rewritten even before its first chunk has a durable cursor.
        try:
            if boundary <= chunk.end:
                if json.loads(chunk.cursor_at(boundary))["signature"] == meta.get("baseline_signature"):
                    return boundary
            elif initial and chunk.stamp.size >= boundary:
                # A scan budget may split a file before its first historical boundary.
                await self.watcher._read_native(lambda: self.reader.previous_record(chunk.path, encode(initial)))
                return boundary
        except ValueError:
            # The old offset is no longer a complete record or its signature changed.
            pass
        meta.pop("baseline_signature", None)
        return 0

    async def _parse(self, session, chunk, meta):
        """Replay from the last committed boundary when delivery was interrupted."""
        relative = chunk.path.as_posix()
        boundary = await self._history_boundary(chunk, meta)
        if chunk.reset:
            meta.pop("pending", None)
        field = "parser" if meta.get("offset") == chunk.start else "before"
        before = {} if chunk.reset else meta.get(field, {})
        state = deepcopy(before)
        state.setdefault("session_id", session.session_id)
        messages = meta.pop("pending", [])
        offset = chunk.start
        for line in chunk.data.splitlines(keepends=True):
            record = json.loads(line)
            row = self.watcher.parse(record, state)
            if state["session_id"] != session.session_id:
                raise ValueError("Session changed inside one log")
            offset += len(line)
            if row:
                messages.append(row)
            if offset <= boundary:
                if not state.get("active"):
                    messages.clear()
                elif row and row.get("phase") == "final_answer":
                    # Another turn is still open at the initial end-of-log boundary.
                    messages = [m for m in messages if m["turn_id"] != row["turn_id"]]
                continue
            if not state.get("ignore") and (row or record.get("type") in {"event_msg", "progress"}):
                meta["activity"] = max(meta.get("activity", 0), timestamp(record.get("timestamp")) or 0)
        meta.update(root=self.root, path=relative, parser=state, before=before, offset=offset, baseline=boundary)
        if offset < boundary:
            # A historical turn can straddle native poll boundaries.
            meta["pending"] = messages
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
        rows = [json.loads(line) for line in data.splitlines()]
        pending = {(r["turn_id"], r["message_id"]) for r in map(json.loads, data[committed:].splitlines())}
        known = {(row["turn_id"], row["message_id"]): row for row in rows}
        added = []
        for row in messages:
            key = row["turn_id"], row["message_id"]
            for part in row["content"]:
                if part["type"] == "data":
                    await store_image(files, self.images, part)
                    if (key not in known or key in pending) and "path" in part:
                        meta.setdefault("images", {})[part["path"]] = time()
            if key in known:
                pending.discard(key)
                previous = known[key]
                if previous != row and previous.get("message_sha256") != sha256(encode(row)).hexdigest():
                    raise ValueError("Conflicting message identity")
                continue
            row = excerpt(row, self.watcher.max_message_chars)
            known[key] = row
            added.append(row)
        if pending:
            raise ValueError("Unexpected transcript tail")
        if added:
            data += b"".join(encode(row) + b"\n" for row in added)
            meta["version"] = await save(files, path, data, raw)
            rows.extend(added)
        elif raw:
            meta["version"] = raw.version
        meta.update(size=len(data), digest=sha256(data).hexdigest())
        source = Transcript(session, path, meta, rows)
        directories = (t["working_directory"] for t in source.turns_by_start.values())
        meta.update(
            directories=list(dict.fromkeys(d for d in directories if d)),
            last_message=max((timestamp(r.get("timestamp")) or 0 for r in rows), default=0),
        )
        return source

    async def _deliver(self, source, messages):
        completed = {r["turn_id"] for r in messages if r.get("phase") == "final_answer"}
        for turn in source.turns_by_start.values():
            if turn["turn_id"] not in completed:
                continue
            ref = {"harness": source.session.harness, "session_id": source.session.session_id, "ranges": turn["ranges"]}
            for inbox in self.watcher.recipients:
                await inbox.put(ref, generation=turn["generation"], source=source)

    async def commit(self, chunk, scope):
        relative = chunk.path.as_posix()
        session = self.sessions.get(relative)
        if session is None or chunk.reset:
            first = json.loads(chunk.data.partition(b"\n")[0])
            key = (
                first.get("payload", {}).get("id") if first.get("type") == "session_meta" else first.get("sessionId")
            ) or (session.session_id if session else chunk.path.stem)
            session = Session(self.watcher.backend, key)
        cursor_path = session.path(self.resource, ".cursor.json")
        meta_path = session.path(self.resource, ".session.json")
        async with self.fs.files(scope=scope) as files:
            previous = await existing(files, cursor_path)
            old = await existing(files, meta_path)
            meta = json.loads(old.data) if old else {}
            cursor = json.loads(previous.data) if previous else {}
            for record in (meta, cursor):
                if record and (record["root"], record["path"]) != (self.root, relative):
                    raise ValueError("Conflicting session owner")
            if cursor and not chunk.reset and cursor["cursor"]["offset"] != chunk.start:
                raise ValueError("Session cursor moved")
            messages = await self._parse(session, chunk, meta)
            # Heartbeats update activity without rereading the entire transcript.
            meta.setdefault("directories", [])
            if messages:
                source = await self._append(files, session, meta, messages)
            await save(files, meta_path, meta, old)

        if messages:
            await self._deliver(source, messages)
        progress = {"root": self.root, "path": relative, "cursor": json.loads(chunk.cursor_at(chunk.end))}
        async with self.fs.files(scope=scope) as files:
            try:
                await save(files, cursor_path, progress, previous)
            except FileSystemError:
                if json.loads(await files.collect(cursor_path)) != progress:
                    raise
        self.sessions[relative] = session
        return chunk.end
