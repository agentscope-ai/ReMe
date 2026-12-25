"""Retire only verified Watcher copies, never arbitrary workspace files."""

import json
import re
from hashlib import sha256
from time import time

from ...components.connector.harness.sessions import matches_copy
from ...components.file_system import CallScope
from ...components.file_system.records import existing, save
from ...components.inbox import HarnessInbox
from ...core.registry import R
from ...schema.context import Session
from ..file_system._base import FileSystemStep, session_roots


def cutoff_time(days):
    if days is None:
        return None
    if type(days) is not int or days < 1:
        raise ValueError("Expected a positive retention period or null")
    return time() - days * 86400


def expired(info, cutoff):
    return info and info.version and info.mtime and info.mtime.timestamp() < cutoff


@R.register("cleanup_resource_step")
class CleanupResourceStep(FileSystemStep):
    config_keys = frozenset({"sources", "session_ttl_days", "image_ttl_days"})

    @classmethod
    def prepare_options(cls, context, options):
        options["sources"] = session_roots(context, options["sources"])
        return options

    def configured_scope(self, options):
        self.root = self.app_context.app_config.workspace_path("resource_dir")
        paths = [*options["sources"], self.root.child("images")]
        return CallScope(paths, paths)

    async def _entries(self, folder, suffix=""):
        path = self.root.child(folder)
        async with self.file_system.files(scope=self.scope) as files:
            if not await files.exists(path):
                return []
            return [
                entry
                async for entry in files.iterdir(path, maintenance=True)
                if entry.kind == "file" and entry.path.name.endswith(suffix)
            ]

    async def _retire(self, session, cutoff, protected):
        meta_path = session.path(self.root, ".session.json")
        async with self.file_system.files(scope=self.scope) as files:
            blob = await files.read_blob(meta_path)
            meta = json.loads(blob.data)
            for image, added in meta.get("images", {}).items():
                self.referenced[image] = max(self.referenced.get(image, 0), added)
            if not cutoff or not meta.get("generation") or meta["active"] or session.key in protected:
                return
            path = session.path(self.root)
            raw = await files.exists(path)
            if not expired(raw, cutoff):
                return
            # A retry after retirement may only unlink the exact version originally verified.
            if not meta.get("version") and raw.version != meta.get("retired_version"):
                return
            if not await matches_copy(files, raw, meta):
                return
            cursor = await existing(files, session.path(self.root, ".cursor.json"))
            if not cursor or json.loads(cursor.data)["cursor"] != meta["cursor"]:
                return
            meta.update(version=None, retired_version=raw.version)
            await save(files, meta_path, meta, blob)
            await files.unlink(path, version=raw.version)
            self.deleted.append(str(path))
            self.retired.add(f"{session.key}/{meta['generation']}")

    async def _images(self, cutoff):
        for entry in await self._entries("images"):
            path = entry.path
            if not expired(entry, cutoff) or self.referenced.get(str(path), 0) >= cutoff:
                continue
            if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|gif|webp)", path.name):
                continue
            async with self.file_system.files(scope=self.scope) as files:
                if sha256(await files.collect(path)).hexdigest() == path.name.split(".")[0]:
                    await files.unlink(path, version=entry.version)
                    self.deleted.append(str(path))

    async def execute(self):
        if not self.context.response.success:
            return
        sessions = cutoff_time(self.kwargs["session_ttl_days"])
        images = cutoff_time(self.kwargs["image_ttl_days"])
        if sessions is None and images is None:
            return
        self.scope = await self.request_scope()
        self.referenced, self.deleted = {}, []
        async with self.app_context.job_guard("context.resources"):
            boxes = [
                box
                for box in self.app_context.components["inbox"].values()
                if isinstance(box, HarnessInbox) and box.file_system is self.file_system
            ]
            self.retired = set()
            protected = set()
            for box in boxes:
                protected.update(await box.pending_sessions())
            for folder in self.kwargs["sources"]:
                harness = folder.name
                for entry in await self._entries(harness, ".session.json"):
                    session = Session(harness, entry.path.name.removesuffix(".session.json"))
                    await self._retire(session, sessions, protected)
            if self.retired:
                for box in boxes:
                    await box.forget_retired(self.retired)
            if images is not None:
                await self._images(images)
        self.context.response.answer = {"deleted": self.deleted}
