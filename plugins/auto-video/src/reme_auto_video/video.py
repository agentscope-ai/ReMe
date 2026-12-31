"""Continuous recording with bounded, cursor-based delivery to the standard message inbox."""

import asyncio
import json
from contextlib import aclosing
from contextvars import Context
from hashlib import sha256
from uuid import uuid4

from reme.plugins.context.components.agent import PluginContextAgent
from reme.plugins.context.components.connector import BaseMessageConnector
from reme.plugins.context.schema.message import Page
from reme.plugins.file_system.runtime.records import existing, save, writable


def folder(owner, source, sequence):
    root = owner.workspace_dirs.workspace_path("resource_dir").child(owner.name)
    return root.child(sha256(source.encode()).hexdigest()[:16]).child(str(sequence))


class VideoControl(PluginContextAgent.control_class):
    stop_capture = None

    async def switch(self, enabled):
        await super().switch(enabled)
        if not self.enabled and self.stop_capture:
            await self.stop_capture()


class VideoAgent(PluginContextAgent):
    control_class = VideoControl

    def tool_limits(self, run, full_name):
        if full_name != "file-system.view_image":
            return {"_allowed_paths": [run.path.parent, *run.input_paths()]}
        # Derive paths from the capture layout, never from a path supplied by a message.
        images = {}
        for item in run.inputs:
            directory = folder(self, item["source"], item["sequence"])
            for index, frame in enumerate(item["frames"]):
                images[directory.child(f"{index}.jpg")] = frame["sha256"]
        return {"_image_digests": images}


class VideoConnector(BaseMessageConnector):
    schedule: str

    def _init(self):
        super()._init()
        self.workers = {}
        self.errors = {}
        self.ready = {}

    async def _start(self):
        self.recipient.control.stop_capture = self.stop_all

    @property
    def sources(self):
        raise NotImplementedError

    def capture(self, source):
        raise NotImplementedError

    async def annotate(self, audio):
        return {}

    async def stop(self, source):
        worker = self.workers.get(source)
        if worker:
            if not worker.cancelling():
                worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            if self.workers.get(source) is not worker:
                return
            del self.workers[source]
        self.errors.pop(source, None)
        self.ready.pop(source, None)

    @property
    def active(self):
        if not self.recipient.control.enabled or self.app.schedules.blocked(self.schedule):
            return set()
        return self.sources

    async def stop_all(self):
        await asyncio.gather(*(self.stop(source) for source in self.workers))

    async def _close(self):
        self.recipient.control.stop_capture = None
        await self.stop_all()

    async def collect(self, scope):
        scope.require(self.store.state_path, write=True)
        active = self.active
        for source, worker in list(self.workers.items()):
            if source not in active or worker.done():
                await self.stop(source)
        for source in self.active - self.workers.keys():
            self.workers[source] = asyncio.create_task(self._watch(source), context=Context())
        if not self.ready:
            return {"created": 0}
        return await super().collect(scope)

    async def _watch(self, source):
        # A paused schedule will not call collect again to close an open device.
        async with asyncio.TaskGroup() as group:
            worker = group.create_task(self._record(source))
            while source in self.active and not worker.done():
                await asyncio.sleep(1)
            worker.cancel()

    async def _record(self, source):
        while source in self.active:
            try:
                state = await self.store.state()
                seq = state.get("cursors", {}).get(self.name, {}).get(source, 0)
                # Resume only the uncommitted tail, including interrupted transcription.
                while await self._finish(source, seq + 1):
                    seq += 1
                if source not in self.active:
                    return
                async with aclosing(self.capture(source)) as stream:
                    async for start, end, frames, audio in stream:
                        if source not in self.active:
                            return
                        seq += 1
                        await self._publish(source, seq, start, end, frames, audio)
                        await self._finish(source, seq)
                        if frames:
                            self.errors.pop(source, None)
            except Exception as exc:
                self.errors[source] = type(exc).__name__
                self.logger.warning(f"{self.name} capture failed ({type(exc).__name__}), retrying")
            await asyncio.sleep(5)

    async def _publish(self, source, seq, start, end, frames, audio):
        path = folder(self.recipient, source, seq)
        stage = path.parent.child(f".part-{uuid4().hex}")
        record = dict(source=source, sequence=seq, started_at=start.isoformat(), ended_at=end.isoformat(), frames=[])
        if not frames:
            record["status"] = "disconnected"
        async with self.store.file_system.files(scope=writable(path.parent)) as files:
            await files.mkdir(stage, parents=True)
            for index, (stamp, data) in enumerate(frames):
                name = f"{index}.jpg"
                await save(files, stage.child(name), data, None)
                record["frames"].append(
                    dict(path=str(path.child(name)), at=stamp.isoformat(), sha256=sha256(data).hexdigest())
                )
            if audio:
                await save(files, stage.child("audio.wav"), audio, None)
                record["audio"] = str(path.child("audio.wav"))
            await save(files, stage.child("segment.json"), record, None)
            await files.rename(stage, path)

    async def _finish(self, source, seq):
        path = folder(self.recipient, source, seq)
        manifest = path.child("segment.json")
        async with self.store.file_system.files(scope=writable(path)) as files:
            blob = await existing(files, manifest)
            if not blob:
                return None
            item = json.loads(blob.data)
            pending = "audio" in item and "transcript" not in item
            if pending:
                audio = await files.collect(path.child("audio.wav"))
        if pending:
            item["transcript"] = await self.annotate(audio)
            async with self.store.file_system.files(scope=writable(manifest)) as files:
                await save(files, manifest, item, blob)
        self.ready[source] = seq
        return item

    async def fetch(self, request):
        # Different rooms can finish transcription out of order.
        cursor = dict(request.cursor or {})
        items = []
        for source, latest in list(self.ready.items()):
            seq = cursor.get(source, 0) + 1
            if seq > latest:
                if self.ready.get(source) == latest:
                    del self.ready[source]
                continue
            manifest = folder(self.recipient, source, seq).child("segment.json")
            async with self.store.file_system.files(scope=writable(manifest)) as files:
                item = json.loads(await files.collect(manifest))
            items.append(dict(item, manifest=str(manifest)))
            cursor[source] = seq
            if len(items) >= request.limit:
                break
        return Page(items, cursor) if items else None
