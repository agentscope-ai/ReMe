"""Persist message transcripts and deduplicate images within each session."""

import asyncio
import base64
import json
from hashlib import sha256
from time import time
from uuid import uuid4

from pydantic import Field, field_validator

from reme.app import Ref, Settings, register
from reme.core.schema.file_system_error import FileSystemError
from reme.core.schema.file_path import validate_portable_filename
from reme.plugins.connector_harness.sessions.identity import Session
from reme.plugins.context.components.store import (
    BaseResourceStore,
    check_writes,
    publish_images,
)
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.runtime.records import existing, save

from ...sessions.transcript import Transcript, decode_cursor, encode, matches_content
from ..inbox import HarnessInbox
from .cleanup import HarnessCleanup

IMAGE_TYPES = (
    (b"\x89PNG\r\n\x1a\n", "image/png", "png"),
    (b"\xff\xd8\xff", "image/jpeg", "jpg"),
    (b"GIF8", "image/gif", "gif"),
    (b"RIFF", "image/webp", "webp"),
)


def excerpt(row, limit):
    """Keep both ends of the redacted message across text blocks, leaving attachments in place."""
    if limit is None:
        limit = 2000 if row["role"] == "user" else 1000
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


class HarnessSettings(Settings):
    sources: list[str] = Field(min_length=1)
    session_ttl_days: int | None = Field(default=90, gt=0, strict=True)
    image_ttl_days: int | None = Field(default=7, gt=0, strict=True)

    @field_validator("sources")
    @classmethod
    def valid_sources(cls, names):
        for name in names:
            validate_portable_filename(name)
        return list(dict.fromkeys(names))


@register("harness")
class HarnessStore(BaseResourceStore):
    inboxes = Ref(HarnessInbox, many=True)

    settings_model = HarnessSettings

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sources = tuple(self.settings.sources)
        self.session_ttl_days = self.settings.session_ttl_days
        self.image_ttl_days = self.settings.image_ttl_days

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
            try:
                session = Session(harness, folder.name)
                async with self.file_system.files(scope=scope) as files:
                    blob = await existing(files, folder.child("cursor.json"))
                if not blob and not include_uncommitted:
                    continue
                progress = decode_cursor(blob, session) if blob else None
            except (FileSystemError, ValueError, KeyError, TypeError, RecursionError):
                # A subsequent commit checks the cursor again and cannot overwrite a damaged record.
                self.logger.warning(f"Skipping invalid session cursor in {folder}")
                continue
            yield session, progress, blob

    async def cleanup(self, scope):
        async with self.file_system.guard_resources():
            return await HarnessCleanup(self, scope).run()

    async def append(self, files, session, meta, messages, max_message_chars, *, old):
        path = session.path(self.resource)
        raw = await existing(files, path)
        data = raw.data if raw else b""
        # A crash may leave the latest append on disk without its metadata.
        # Only replay an uncommitted tail over the exact previous prefix.
        if meta.get("change_token"):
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
                if raw:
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
        if meta.get("creation") and not meta.get("change_token") and not matches_content(meta, replay[: meta["size"]]):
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
        # Reserve new files before publication. An append must leave the committed
        # cursor, transcript digest and token untouched until replay succeeds.
        reservation = None
        if not meta.get("change_token"):
            meta["creation"] = f"{session.key}/{meta['generation']}"
            reservation = encode(meta)
        elif missing:
            committed = json.loads(old.data)
            owned = committed.setdefault("images", {})
            owned.update({path.name: seen[path.name] for path in missing})
            reservation = encode(committed)
        check_writes(
            files,
            len(reservation) if reservation and (not old or reservation != old.data) else 0,
            len(encode({**meta, "change_token": ""})),  # the storage token is not known yet
            len(replay) if not raw or raw.data != replay else 0,
            *(len(data) for data in missing.values()),
        )
        if missing:
            await files.mkdir(folder, parents=True)
        if reservation:
            old, created = await publish_images(
                files, path.parent.child("meta.json"), old, reservation, missing, field="images"
            )
            for image_path in missing:
                if image_path.name not in created:
                    seen.pop(image_path.name, None)
        meta["change_token"] = await save(files, path, replay, raw)
        return Transcript(session, path, meta, rows + added), old
