"""Persist message transcripts and deduplicate images within each session."""

import asyncio
import base64
import json
from dataclasses import dataclass
from hashlib import sha256
from time import time
from uuid import uuid4

from ....core.registry import R
from ....enumeration import ComponentEnum
from ....schema.context import Session
from ....schema.file_path import RemePath, validate_portable_filename
from ....schema.file_system import FileBlob, FileSystemError
from ...file_system import CallScope
from ...file_system.records import existing, save
from ..store import BaseResourceStore, retention_days
from .cleanup import HarnessCleanup
from .sessions import Transcript, decode_cursor, encode, matches_content

IMAGE_TYPES = (
    (b"\x89PNG\r\n\x1a\n", "image/png", "png"),
    (b"\xff\xd8\xff", "image/jpeg", "jpg"),
    (b"GIF8", "image/gif", "gif"),
    (b"RIFF", "image/webp", "webp"),
)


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


async def prepare_image(files, folder, part):
    from reme_engine import view_image_bytes

    data = part.pop("data")
    try:
        raw = base64.b64decode(data, validate=True)
        if len(raw) > min(files.call.limits.max_file_bytes, 10 << 20):
            raise ValueError("Attachment too large")
        for signature, media, ext in IMAGE_TYPES:
            if raw.startswith(signature):
                break
        else:
            raise ValueError("Unsupported image")
        await asyncio.to_thread(view_image_bytes, raw, detail="high")
    except (AttributeError, TypeError, ValueError, OSError):
        part.update(missing=True)
        return
    digest = sha256(raw).hexdigest()
    path = folder.child(digest + "." + ext)
    part.update(media_type=media, path=str(path), sha256=digest)
    return path, raw


async def new_messages(files, folder, rows, messages, max_message_chars):
    """Resolve attachments and compare full message identities before writing any files."""
    known = {(row["turn_id"], row["message_id"]): row for row in rows}
    added = []
    images = {}
    for row in messages:
        key = row["turn_id"], row["message_id"]
        for part in row["content"]:
            if part["type"] != "data" or part.get("missing"):
                continue
            image = await prepare_image(files, folder, part)
            if image and key not in known:
                path, data = image
                images[path] = data
        if key in known:
            previous = known[key]
            if previous != row and previous.get("message_sha256") != sha256(encode(row)).hexdigest():
                raise ValueError("Conflicting message identity")
            continue
        row = excerpt(row, max_message_chars)
        known[key] = row
        added.append(row)
    return added, images


def check_writes(files, *sizes):
    """Reject known limits before publishing any part of the batch."""
    call = files.call
    if any(size > call.limits.max_file_bytes for size in sizes):
        raise FileSystemError("limit_exceeded", "max_file_bytes exceeded")
    if sum(sizes) + call.counts["max_total_write_bytes"] > call.limits.max_total_write_bytes:
        raise FileSystemError("limit_exceeded", "max_total_write_bytes exceeded")


@dataclass
class PreparedAppend:
    source: Transcript
    previous: FileBlob | None
    data: bytes
    images: dict[RemePath, bytes]

    def preflight(self, files, old):
        """Reserve only a new transcript. An existing generation keeps its valid metadata."""
        meta = self.source.meta
        reservation = None
        if self.previous is None or (meta.get("creation") and not meta.get("version")):
            meta["creation"] = f"{self.source.session.key}/{meta['generation']}"
            reservation = encode(meta)
        # The new version token is available only after the transcript write.
        check_writes(
            files,
            len(reservation) if reservation and (not old or reservation != old.data) else 0,
            len(encode({**meta, "version": ""})),
            len(self.data) if not self.previous or self.previous.data != self.data else 0,
            *(len(data) for data in self.images.values()),
        )
        return reservation

    async def publish(self, files):
        if self.images:
            await files.mkdir(self.source.path.parent.child("images"), parents=True)
            for path, data in self.images.items():
                await save(files, path, data, None)
        self.source.meta["version"] = await save(files, self.source.path, self.data, self.previous)


@R.register("harness")
class HarnessStore(BaseResourceStore):
    def __init__(self, *, sources, session_ttl_days=90, image_ttl_days=7, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(sources, list) or not sources:
            raise ValueError("Expected a nonempty list of harness sources")
        for name in sources:
            validate_portable_filename(name)
        self.sources = tuple(dict.fromkeys(sources))
        self.session_ttl_days = retention_days(session_ttl_days)
        self.image_ttl_days = retention_days(image_ttl_days)

    @property
    def inboxes(self):
        from ...inbox import HarnessInbox

        boxes = self.app_context.components.get(ComponentEnum.INBOX, {}).values()
        return [box for box in boxes if isinstance(box, HarnessInbox) and box.file_system is self.file_system]

    def scope_for(self, sources, inboxes):
        for name in sources:
            if name not in self.sources:
                raise ValueError(f"Unknown source {name!r} for resource store {self.name!r}")
        paths = [self.resource.child(name) for name in sources]
        paths.extend(box.state_path for box in inboxes)
        return CallScope(paths, paths)

    @property
    def scope(self):
        return self.scope_for(self.sources, self.inboxes)

    async def checkpoints(self, scope, harness, *, include_uncommitted=False):
        """Only cleanup needs sessions that have not yet committed their first cursor."""
        root = self.resource.child(harness)
        async with self.file_system.files(scope=scope) as files:
            if not await files.exists(root):
                return
            folders = [entry.path async for entry in files.iterdir(root, maintenance=True) if entry.kind == "directory"]
        for folder in folders:
            async with self.file_system.files(scope=scope) as files:
                blob = await existing(files, folder.child("cursor.json"))
            if not blob and not include_uncommitted:
                continue
            try:
                session = Session(harness, folder.name)
                progress = decode_cursor(blob, session) if blob else None
            except (ValueError, KeyError, TypeError):
                # A subsequent commit checks the cursor again and cannot overwrite a damaged record.
                self.logger.warning(f"Skipping invalid session cursor in {folder}")
                continue
            yield session, progress

    async def cleanup(self, scope):
        async with self.file_system.guard_resources():
            return await HarnessCleanup(self, scope).run()

    async def prepare_append(self, files, session, meta, messages, max_message_chars):
        path = session.path(self.resource)
        raw = await existing(files, path)
        # An interrupted cleanup can leave the expired copy in place. Replace only
        # that exact file with the new generation, using its version for the write.
        retired = meta.pop("retired_version", None)
        data = raw.data if raw else b""
        if retired and raw:
            if raw.version != retired or not matches_content(meta, data):
                raise ValueError("Retired transcript changed")
            data = b""
        # A crash may leave the latest append on disk without its metadata.
        # Only replay an uncommitted tail over the exact previous prefix.
        if meta.get("version"):
            prefix = data[: meta["size"]]
            if not raw or not matches_content(meta, prefix):
                raise ValueError("Original transcript changed or disappeared")
        else:
            prefix = b""
            if meta.get("creation"):
                if meta["creation"] != f"{session.key}/{meta['generation']}":
                    raise ValueError("Conflicting session creation")
                if raw and not matches_content(meta, data):
                    raise ValueError("Uncommitted transcript changed")
            else:
                if raw and not retired:
                    raise ValueError("Refusing to adopt an existing transcript")
                meta.pop("images", None)
                meta["generation"] = uuid4().hex
        rows = [json.loads(line) for line in prefix.splitlines()]
        folder = path.parent.child("images")
        added, images = await new_messages(files, folder, rows, messages, max_message_chars)
        # Rebuild the tail from the original events. Matching message IDs alone
        # cannot establish that the pending bytes are complete and in order.
        replay = prefix + b"".join(encode(row) + b"\n" for row in added)
        if len(data) > len(prefix) and (not data.endswith(b"\n") or not replay.startswith(data)):
            raise ValueError("Unexpected transcript tail")
        if meta.get("creation") and not meta.get("version") and not matches_content(meta, replay[: meta["size"]]):
            raise ValueError("First collection no longer matches the original input")
        check_writes(files, len(replay))
        missing = {}
        if images:
            seen = meta.setdefault("images", {})
            for image_path, image_bytes in images.items():
                previous = await existing(files, image_path)
                if not previous:
                    missing[image_path] = image_bytes
                elif previous.data != image_bytes:
                    raise ValueError("Image contents changed")
                elif image_path.name not in seen:
                    # A matching file that predates collection may be read, never retired.
                    continue
                seen[image_path.name] = time()
        meta.update(size=len(replay), digest=sha256(replay).hexdigest())
        source = Transcript(session, path, meta, rows + added)
        return PreparedAppend(source, raw, replay, missing)
