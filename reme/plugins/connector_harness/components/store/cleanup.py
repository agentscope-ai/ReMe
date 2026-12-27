"""Retire verified files one session at a time, preserving the durable read position."""

import json

from reme.plugins.context.components.store import cutoff_time
from reme.plugins.file_system.runtime.records import existing, save
from reme.plugins.file_system.schema.storage import WriteCondition

from ...sessions.transcript import encode, verified_token


class HarnessCleanup:
    def __init__(self, store, scope):
        self.store = store
        self.scope = scope
        self.sessions = cutoff_time(store.session_ttl_days)
        self.images = cutoff_time(store.image_ttl_days)
        self.retired = {}
        self.deleted = []

    def _files(self):
        return self.store.file_system.files(scope=self.scope)

    async def _discard_first(self, session, progress, meta, blob):
        """An interrupted first publication has no committed transcript to retire."""
        folder = session.folder(self.store.resource)
        path = folder.child("messages.jsonl")
        meta_path = folder.child("meta.json")
        async with self._files() as files:
            raw = await files.exists(path)
            expired = (
                self.sessions is not None and raw and raw.mtime_ns is not None and raw.mtime_ns < self.sessions * 10**9
            )
            if expired:
                token = await verified_token(files, raw, meta)
                if token is None:
                    return
                await files.unlink(path, expected_token=token)
                self.deleted.append(str(path))

        images = meta.get("images", {})
        cutoff = float("inf") if expired else self.images
        self.deleted.extend(await self.store.expire_images(self.scope, folder.child("images"), images, cutoff))
        async with self._files() as files:
            if images or raw and not expired:
                await save(files, meta_path, meta, blob)
            elif progress:
                owner = {key: progress[key] for key in ("root", "path", "cursor")}
                await save(files, meta_path, owner, blob)
            else:
                await files.unlink(meta_path, expected_token=blob.change_token)

    async def _retire(self, session, progress, checkpoint):
        folder = session.folder(self.store.resource)
        path = folder.child("messages.jsonl")
        meta_path = folder.child("meta.json")
        async with self._files() as files:
            blob = await existing(files, meta_path)
            if not blob:
                return
            try:
                meta = json.loads(blob.data)
                owner = {key: meta[key] for key in ("root", "path", "cursor")}
                if not meta.get("generation"):
                    return
                if progress and any(progress[key] != owner[key] for key in ("root", "path")):
                    return
            except (ValueError, KeyError, TypeError):
                self.store.logger.warning(f"Skipping invalid session records in {folder}")
                return
        if not progress and meta.get("pending_first") is not True:
            return
        if not progress or not meta.get("change_token"):
            if meta.get("creation") == f"{session.key}/{meta['generation']}":
                await self._discard_first(session, progress, meta, blob)
                return
        if not progress or progress["cursor"] != owner["cursor"]:
            return
        async with self._files() as files:
            raw = await files.exists(path)
            retired = meta.get("retired_token")
            token = await verified_token(files, raw, meta) if raw else None
            if raw and token is None:
                return
            if not retired:
                if not raw or not meta.get("change_token"):
                    return
                if self.sessions is not None and raw.mtime_ns is not None and raw.mtime_ns < self.sessions * 10**9:
                    retired = token

        # A failed image deletion must leave its owner intact, even if collection resumes first.
        images = meta.get("images", {})
        before = len(images)
        cutoff = float("inf") if retired else self.images
        self.deleted.extend(await self.store.expire_images(self.scope, folder.child("images"), images, cutoff))
        async with self._files() as files:
            if not retired:
                if len(images) != before:
                    await save(files, meta_path, meta, blob)
                return
            # Freeze the verified JSONL history before deleting its delivery evidence.
            # Future native resets must match this prefix before accepting new turns.
            if progress.get("processed"):
                progress["prefix"] = progress["processed"]
                for key in ("recent", "seen", "head"):
                    progress.pop(key, None)
                await save(files, folder.child("cursor.json"), progress, checkpoint)
            # Invalidate citations before removing the transcript.
            meta.pop("creation", None)
            meta.update(change_token=None, retired_token=retired)
            meta_token = await save(files, meta_path, meta, blob)
            if raw:
                await files.unlink(path, expected_token=token)
                self.deleted.append(str(path))
            self.retired[f"{session.key}/{meta['generation']}"] = (meta_path, meta_token, owner)

    async def _forget(self):
        if not self.retired:
            return
        # Keep the generation on disk until every inbox has acknowledged its removal.
        for box in self.store.inboxes:
            await box.forget_retired(self.retired.keys())
        for meta_path, token, owner in self.retired.values():
            async with self._files() as files:
                await files.write_bytes(meta_path, encode(owner), condition=WriteCondition.match(token))

    async def run(self):
        if self.sessions is None and self.images is None:
            return []
        boxes = self.store.inboxes
        protected = set()
        for box in boxes:
            protected.update(await box.pending_sessions())
        try:
            for harness in self.store.sources:
                checkpoints = self.store.checkpoints(self.scope, harness, include_uncommitted=True)
                async for session, progress, checkpoint in checkpoints:
                    if session.key in protected:
                        continue
                    if progress and (
                        progress["parser"].get("active") or progress.keys() & {"replay", "boundary", "reset_count"}
                    ):
                        continue
                    await self._retire(session, progress, checkpoint)
        finally:
            await self._forget()
        return self.deleted
