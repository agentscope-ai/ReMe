"""Persist message transcripts and deduplicate images within each session."""

import asyncio
import base64
import json
from hashlib import sha256
from time import time
from uuid import uuid4

from ....core.registry import R
from ....enumeration import ComponentEnum
from ....schema.context import Session
from ....schema.file_path import validate_portable_filename
from ...file_system import CallScope
from ...file_system.records import existing, save
from ..store import BaseResourceStore, retention_days, save_image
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

    async def checkpoints(self, scope, harness):
        """Scan committed sessions for recovery and cleanup without holding a file view across yields."""
        root = self.resource.child(harness)
        async with self.file_system.files(scope=scope) as files:
            if not await files.exists(root):
                return
            folders = [entry.path async for entry in files.iterdir(root, maintenance=True) if entry.kind == "directory"]
        for folder in folders:
            async with self.file_system.files(scope=scope) as files:
                blob = await existing(files, folder.child("cursor.json"))
            if not blob:
                continue
            try:
                session = Session(harness, folder.name)
                progress = decode_cursor(blob, session)
            except (ValueError, KeyError, TypeError):
                # A subsequent commit checks the cursor again and cannot overwrite a damaged record.
                self.logger.warning(f"Skipping invalid session cursor in {folder}")
                continue
            yield session, progress

    async def cleanup(self, scope):
        async with self.file_system.guard_resources():
            return await HarnessCleanup(self, scope).run()

    async def append(self, files, session, meta, messages, max_message_chars):
        path = session.path(self.resource)
        raw = await existing(files, path)
        # An interrupted cleanup can leave the expired copy in place. Replace only
        # that exact file with the new generation, using its version for the write.
        retired = meta.pop("retired_version", None)
        data = raw.data if raw else b""
        if retired and raw and raw.version == retired and matches_content(meta, data):
            data = b""
        # A crash may leave the latest append on disk without its metadata.
        # Only replay an uncommitted tail over the exact previous prefix.
        if meta.get("version"):
            prefix = data[: meta["size"]]
            if not raw or not matches_content(meta, prefix):
                raise ValueError("Original transcript changed or disappeared")
        else:
            prefix = b""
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
        # Only new, verified messages may create or refresh attachments.
        if images:
            await files.mkdir(folder, parents=True)
            seen = meta.setdefault("images", {})
            for image_path, image_bytes in images.items():
                await save_image(files, image_path, image_bytes)
                seen[image_path.name] = time()
        if added:
            data = replay
            meta["version"] = await save(files, path, data, raw)
            rows.extend(added)
        elif raw:
            meta["version"] = raw.version
        meta.update(size=len(data), digest=sha256(data).hexdigest())
        return Transcript(session, path, meta, rows)
