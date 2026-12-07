"""Atomic resource publication and delivery for the two Harness Steps."""

import asyncio
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
import shutil
from threading import Event as ThreadEvent

from ._trace import completed_turn_ids
from ..base import BaseConnectorStep, resource_event
from .....schema import ApplicationConfig, ResourceMetadata
from .....schema.proactive_trace import SourceRef
from .....schema.resource_delivery import collection_resource_paths
from .....schema.resource_metadata import RESOURCE_METADATA_FILENAME
from .....utils.async_utils import finish_cleanup
from .....utils.files.file_sync import sync_directory
from .....utils.timezone_utils import resolve_timezone


class HarnessPackageStep(BaseConnectorStep):
    """Publish one immutable, independently deliverable package of a source batch."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cancelled = ThreadEvent()

    def _now(self):
        config = self.app_context.app_config if self.app_context else ApplicationConfig()
        return datetime.now(resolve_timezone(config.timezone))

    def _check_stopped(self):
        if self.cancelled.is_set() or self.context.stop_event is not None and self.context.stop_event.is_set():
            raise RuntimeError("Harness collection stopped")

    async def _offload(self, function, *args):
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self.cancelled.set()
            with suppress(Exception):
                await finish_cleanup(task)
            raise

    def _stage(self, index, batch, slot, target, now, description, rows, write_payloads):
        files = index.files
        self.require_paths(target)
        files.checked(target.parent).mkdir(parents=True, exist_ok=True)
        if files.checked(target).exists():
            raise FileExistsError(target)
        stage = Path(mkdtemp(prefix=".harness-", dir=target.parent))
        try:
            names = write_payloads(stage)
            entries = [{"path": name} for name in names]
            timestamps = [datetime.fromisoformat(row["timestamp"]) for row in rows]
            entries[0].update(
                harness=index.harness,
                first_event_at=min(timestamps).isoformat(),
                last_event_at=max(timestamps).isoformat(),
                working_directories=sorted({row["cwd"] for row in rows}),
                completed_turn_ids=sorted(completed_turn_ids(rows)),
            )
            metadata = ResourceMetadata(
                dataclass=type(self).__name__,
                source=self.source,
                description=description,
                created_at=now,
                modified_at=now,
                files=entries,
            )
            batch[slot] = {
                "resource": {
                    "path": target.relative_to(files.workspace).as_posix(),
                    "metadata": metadata.model_dump(mode="json"),
                },
                "stage": stage.name,
                "source_ref": self.source_ref.model_dump(mode="json"),
                **self.delivery_state(),
            }
            self._check_stopped()
            sync_directory(stage)
            sync_directory(stage.parent)
            files.write_json(index.pending_path, batch)
        except BaseException:
            # Replacement may have committed before fsync failed. Keep referenced or unreadable state recoverable.
            with suppress(OSError, ValueError):
                saved = files.read_json(index.pending_path, {"resource": None})
                if stage.relative_to(files.workspace).as_posix() not in collection_resource_paths(saved):
                    shutil.rmtree(files.checked(stage))
            raise

    def _publish(self, index, saved):
        files = index.files
        resource = saved["resource"]
        metadata = ResourceMetadata.model_validate(resource["metadata"])
        if metadata.source != self.source:
            raise ValueError("Unexpected Harness resource source")
        target = files.path(resource["path"])
        stage_name = saved.get("stage")
        if target.parent.parent != index.directory.with_name(self.source):
            raise ValueError("Harness resource is outside its source directory")
        if stage_name and (Path(stage_name).name != stage_name or not stage_name.startswith(".harness-")):
            raise ValueError("Invalid Harness staging directory")
        stage = files.checked(target.with_name(stage_name)) if stage_name else target
        directory = stage if stage.is_dir() else target
        manifest = files.checked(target / RESOURCE_METADATA_FILENAME)
        if stage_name and directory == stage and target.exists():
            raise FileExistsError(target)
        paths = [target / entry.path for entry in metadata.files]
        self.require_paths(target, *paths)
        for item in metadata.files:
            path = files.checked(directory / item.path)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError("Harness resource payload is missing or empty")
        existing = files.read_json(manifest, None)
        if existing is not None and existing != resource["metadata"]:
            raise ValueError("Harness resource conflicts with its saved manifest")
        # Old combined packages still finish their original Markdown-only notification.
        event = resource_event(
            files.workspace,
            target,
            metadata,
            [p for p in paths if stage_name or p.name != "dialogue.jsonl"],
            SourceRef.model_validate(saved["source_ref"]),
        )
        if stage_name:
            event = event.model_copy(update={"metadata": {**event.metadata, "harness": index.harness}})
        self._check_stopped()
        collection = directory / ".collection.json"
        if not collection.exists():
            self.write_collection(files, directory)
        receipt = directory / ".delivery.json"
        if saved.get("destination") or saved["runtime_names"]:
            state = files.read_json(receipt, None)
            if state is None:
                state = {
                    "connector_job": self.connector_job,
                    "runtime_names": saved["runtime_names"],
                    "destination": saved.get("destination"),
                    "delivered_to": saved.get("delivered_to", []),
                    "rejected": saved.get("rejected", {}),
                    "events": [event.model_dump(mode="json")],
                    "collected_at": files.read_json(collection, {})["collected_at"],
                }
                files.write_json(receipt, state)
            # Older collectors kept the remote target in pending.json between HTTP attempts.
            if not stage_name:
                recovered = {
                    key: saved[key] for key in ("target_path", "uploaded_path") if saved.get(key) and not state.get(key)
                }
                if recovered:
                    files.write_json(receipt, {**state, **recovered})
        if directory != target:
            directory.rename(target)
            sync_directory(target.parent)
        if existing is None:
            files.write_json(manifest, resource["metadata"])
        return target / RESOURCE_METADATA_FILENAME, event

    async def _deliver(self, index, manifest, event):
        self.package_changed(manifest.parent)
        if not await self.deliver_resource(manifest):
            return None
        receipt = await self._offload(index.files.read_json, manifest.with_name(".delivery.json"), {})
        return event.id, receipt.get("rejected", {})
