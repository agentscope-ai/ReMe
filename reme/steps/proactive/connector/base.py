"""Collect payloads off-loop and publish one complete resource package."""

import asyncio
from contextlib import suppress
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from threading import Event as ThreadEvent
from uuid import uuid4

from ....constants import DEFAULT_INBOX_ITEM_BYTES
from ....schema.resource_metadata import RESOURCE_METADATA_FILENAME
from ....schema.resource_delivery import ResourceUploadHandoff
from ....schema.proactive_agent import validate_runtime_names
from ....schema.proactive_runtime import validate_agent_name
from ....components.client.http_client import HttpClient
from ....components.proactive.manager import BaseAgentManager
from ....components.proactive.connector.controls import ConnectorControls
from ....schema.proactive_trace import SourceRef
from ....utils.proactive_overview import notify_overview
from ....enumeration import ComponentEnum
from ...base_step import BaseStep, Ref
from ...file_io import check_path_permission, resolve_path
from ....utils.files.path_lock import get_path_lock
from ....utils.files.workspace_files import WorkspaceFiles
from ....schema import ApplicationConfig, ResourceMetadata, Event
from ....utils.async_utils import finish_cleanup, complete_in_thread
from ....utils.files.file_sync import sync_directory, sync_file
from ....utils.timezone_utils import resolve_timezone


def resource_package_id(now: datetime) -> str:
    """Name a collection batch with local time and six UUID4 hex characters."""
    return f"{now:%H%M%S}_{uuid4().hex[:6]}"


# Control and delivery are files, not invocation-spanning Step fields.
def connector_control_path(step, connector_job):
    """Authorize the invocation before accessing component-owned controls."""
    controls = ConnectorControls(step.workspace_path, step.config_value("metadata_dir"))
    path = controls.path(connector_job)
    if not check_path_permission(
        step.workspace_path,
        path,
        step.context.get("_allowed_paths") if step.context else None,
    ):
        raise PermissionError("no permission to control this collection workflow")
    return controls.files, path


async def read_connector_control(step, connector_job):
    """Read the same control store used by ConnectorManager."""
    connector_control_path(step, connector_job)
    return await ConnectorControls(step.workspace_path, step.config_value("metadata_dir")).read(connector_job)


async def connector_enabled(step, connector_job):
    """Read the durable collection gate; absent gates default to enabled."""
    return (await read_connector_control(step, connector_job))["enabled"]


async def update_connector_control(step, connector_job, **changes):
    """Internal collector controls retain invocation path authorization."""
    connector_control_path(step, connector_job)
    return await ConnectorControls(step.workspace_path, step.config_value("metadata_dir")).update(
        connector_job,
        **changes,
    )


def resource_event(workspace, directory, metadata, paths, source_ref=None):
    """Create a stable standard Event for one published resource package."""
    relative = directory.relative_to(workspace).as_posix()
    return Event(
        id="resource-" + sha256(relative.encode()).hexdigest(),
        event_ts=metadata.created_at,
        source=metadata.source,
        description=metadata.description,
        completed_turn_ids=list(
            dict.fromkeys(turn for entry in metadata.files for turn in entry.completed_turn_ids),
        ),
        metadata={"source_ref": source_ref.model_dump(mode="json")} if source_ref else {},
        paths=list(
            dict.fromkeys(
                path.relative_to(workspace).as_posix() for path in [directory / RESOURCE_METADATA_FILENAME, *paths]
            ),
        ),
    )


class BaseConnectorStep(BaseStep):
    """Subclasses write all payloads in ``collect`` and return their file entries."""

    source: str = ""
    output_kind = "resource"
    description: str = ""
    _cancelled: ThreadEvent
    agent_manager = Ref(BaseAgentManager, ComponentEnum.AGENT_MANAGER)

    def __init__(self, connector_job, runtime_names=None, **kwargs):
        super().__init__(**kwargs)
        self._configured_runtime_names = (
            [] if runtime_names is None else validate_runtime_names(runtime_names, allow_empty=True)
        )
        self.runtime_names = self._configured_runtime_names
        self.connector_job = validate_agent_name(connector_job)
        self.source_ref = SourceRef(
            source_id=f"preset:{self.connector_job}",
            name=self.connector_job,
            trigger_type="event",
        )

    @property
    def remote_client(self) -> HttpClient | None:
        """An explicit job or Step reference opts this collector into remote publication."""
        name = self.kwargs.get("remote_client", (self.context or {}).get("remote_client"))
        if name is None:
            return None
        client = self.app_context.components.get(ComponentEnum.CLIENT, {}).get(name)
        if not isinstance(client, HttpClient):
            raise ValueError(f"Unknown HTTP client for connector: {name!r}")
        return client

    def delivery_state(self):
        """Freeze the destination before publishing to prevent cross-instance replay."""
        client = self.remote_client
        return {
            "destination": client.base_url if client else None,
            "runtime_names": self.runtime_names,
            "delivered_to": [],
        }

    async def load_control(self):
        """Capture recipients for one new collection batch; saved batches keep their own."""
        control = await read_connector_control(self, self.connector_job)
        self.runtime_names = control["outputs"].get(self.source, self._configured_runtime_names)
        config = self.app_context.app_config.jobs.get(self.connector_job) if self.app_context else None
        self.source_ref = SourceRef(
            source_id=f"preset:{self.connector_job}",
            name=control.get("name", (config.description if config else "") or self.connector_job),
            trigger_type="event",
        )
        return control["enabled"]

    def collect(self, directory: Path) -> list[dict]:
        """Write payloads into their final directory; raise if collection fails."""
        raise NotImplementedError

    def resource_target(self) -> tuple[Path, datetime]:
        """Validate the destination before collection or any external I/O."""
        config = self.app_context.app_config if self.app_context else ApplicationConfig()
        workspace = self.workspace_path.resolve()
        root, error = resolve_path(workspace, config.resource_dir)
        if error or root == workspace or (workspace / config.resource_dir).absolute() != root:
            raise ValueError(error or "resource_dir must stay inside the workspace without symlinks")
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", self.source):
            raise ValueError("resource source must be a lowercase directory name")
        now = datetime.now(resolve_timezone(config.timezone))
        target = root / self.source / now.date().isoformat() / resource_package_id(now)
        if not check_path_permission(workspace, target, self.context.get("_allowed_paths")):
            raise PermissionError("no permission to write this resource package")
        return target, now

    async def execute(self):
        if not await connector_enabled(self, self.connector_job):
            self.context.response.answer = {"skipped": "paused", "connector_job": self.connector_job}
            return self.context.response
        target, now = self.resource_target()
        root = target.parent.parent
        async with await get_path_lock(root):
            if not await self.load_control():
                self.context.response.answer = {"skipped": "paused", "connector_job": self.connector_job}
                return self.context.response
            if self.runtime_names and not self.remote_client:
                self.require_paths(root, WorkspaceFiles(self.workspace_path).path(self.config_value("reme_agent_dir")))
            if not await self.flush_deliveries(root):
                self.context.response.answer = {"skipped": "paused"}
                return self.context.response
            if not await connector_enabled(self, self.connector_job):
                self.context.response.answer = {"skipped": "paused", "connector_job": self.connector_job}
                return self.context.response
            response = await self._collect(target, now)
            if (self.remote_client or self.runtime_names) and self.context["resource"] is not None:
                await self.deliver_resource(target / RESOURCE_METADATA_FILENAME)
            return response

    def require_paths(self, *paths):
        """Enforce workspace and invocation permissions for resources and delivery state."""
        for path in paths:
            WorkspaceFiles(self.workspace_path).checked(path)
            if not check_path_permission(self.workspace_path, path, self.context.get("_allowed_paths")):
                raise PermissionError("no permission to access collector files")

    def event_payloads(self, metadata):
        """Choose the published payloads to include in the observation."""
        return [item.path for item in metadata.files]

    def package_changed(self, directory):
        """Publish source statistics only after the journal write completes."""
        manager = self.app_context.components.get("connector_manager", {}).get("default") if self.app_context else None
        if manager is not None:
            manager.package_changed(self.connector_job, directory)
        notify_overview(self)

    async def _collect(self, target, now):
        cancelled = self._cancelled = ThreadEvent()
        task = asyncio.create_task(asyncio.to_thread(self._collect_and_publish, target, now, cancelled))
        try:
            metadata = await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled.set()
            with suppress(Exception):
                await finish_cleanup(task)
            raise

        if metadata is None:
            self.context["resource"] = None
            self.context.response.success = True
            self.context.response.answer = {"skipped": "no_new_data"}
            return self.context.response
        self.package_changed(target)
        result = {"path": self.to_workspace_relative(target / RESOURCE_METADATA_FILENAME), "files": metadata["files"]}
        self.context["resource"] = result
        self.context.response.success = True
        self.context.response.answer = result
        self.context.response.metadata.update(result)
        return self.context.response

    def _collect_and_publish(self, target: Path, created_at: datetime, cancelled: ThreadEvent) -> dict | None:
        """Write resources in place, then atomically publish their manifest before event delivery."""
        store = WorkspaceFiles(self.workspace_path)
        store.checked(target.parent).mkdir(parents=True, exist_ok=True)
        store.checked(target).mkdir()
        published = False
        try:
            sync_directory(target.parent)
            files = self.collect(target)
            if cancelled.is_set() or (self.context.stop_event is not None and self.context.stop_event.is_set()):
                raise RuntimeError("Resource collection stopped before publication")
            if files == []:
                return None
            metadata = ResourceMetadata(
                dataclass=type(self).__name__,
                source=self.source,
                created_at=created_at,
                modified_at=datetime.now(created_at.tzinfo),
                description=self.kwargs.get("description", self.description),
                files=files,
            )
            for item in metadata.files:
                payload = store.checked(target / item.path)
                if not payload.is_file() or payload.stat().st_size == 0:
                    raise ValueError(f"Missing, empty, or symlinked resource payload: {item.path}")
                with payload.open("rb") as handle:
                    sync_file(handle.fileno())
            if cancelled.is_set() or (self.context.stop_event is not None and self.context.stop_event.is_set()):
                raise RuntimeError("Resource collection stopped before publication")
            result = metadata.model_dump(mode="json", exclude_none=True)
            self.write_collection(store, target)
            if self.remote_client or self.runtime_names:
                self.prepare_delivery(target, metadata)
            store.write_json(target / RESOURCE_METADATA_FILENAME, result)
            published = True
            return result
        finally:
            if not published:
                shutil.rmtree(store.checked(target))

    def write_collection(self, files, directory):
        """Record which job collected this package before publishing its manifest."""
        journal = {"connector_job": self.connector_job, "collected_at": datetime.now(timezone.utc).isoformat()}
        files.write(directory / ".collection.json", json.dumps(journal) + "\n", create_only=True)

    def prepare_delivery(self, directory, metadata):
        """Freeze recipients and Event content before publishing a manifest."""
        files = WorkspaceFiles(self.workspace_path)
        paths = [directory / name for name in self.event_payloads(metadata)]
        event = resource_event(files.workspace, directory, metadata, paths, self.source_ref)
        files.write_json(
            directory / ".delivery.json",
            {
                "connector_job": self.connector_job,
                **self.delivery_state(),
                "rejected": {},
                "events": [event.model_dump(mode="json")],
                "collected_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    async def upload_events(self, client, events, manifest, batch, save):
        """Persist the chosen receiver directory before either HTTP request can be retried."""
        files = WorkspaceFiles(self.workspace_path)
        package = manifest.parent
        suffix = package.relative_to(files.path(self.config_value("resource_dir")))
        if batch.get("upload_resource_dir") is None:
            info = await client.job_result("get_client_info")
            if info.get("resource_upload_handoffs") is not True:
                raise ValueError("Receiver must support resource upload handoffs")
            if not batch.get("target_path"):
                batch["target_path"] = (PurePosixPath(info["resource_dir"]) / suffix).as_posix()
            root = PurePosixPath(batch["target_path"])
            for _ in suffix.parts:
                root = root.parent
            batch["upload_resource_dir"] = root.as_posix()
            await save(batch)
        remaining = [
            name
            for name in batch["runtime_names"]
            if name not in batch["delivered_to"] and name not in batch.get("rejected", {})
        ]
        handoff = (
            ResourceUploadHandoff(
                resource_dir=batch["upload_resource_dir"],
                pending={event.id: remaining for event in events},
            )
            if batch["upload_resource_dir"] and remaining
            else None
        )
        if not batch.get("uploaded_path"):
            metadata = ResourceMetadata.model_validate_json(await complete_in_thread(files.read, manifest))
            self.require_paths(manifest, *(package / item.path for item in metadata.files))
            batch["uploaded_path"] = await client.upload_resource(
                batch["target_path"],
                package,
                metadata,
                handoff=handoff,
            )
            await save(batch)
        local = package.relative_to(files.workspace).as_posix()
        remote = PurePosixPath(batch["uploaded_path"])
        return [
            event.model_copy(
                update={"paths": [(remote / PurePosixPath(p).relative_to(local)).as_posix() for p in event.paths]},
            )
            for event in events
        ]

    async def deliver_batch(self, events, batch, save, manifest):
        """Retry only unresolved recipients and persist each completed handoff."""
        if not await connector_enabled(self, self.connector_job):
            return False
        targets = validate_runtime_names(batch["runtime_names"], allow_empty=True)
        rejected = batch.setdefault("rejected", {})
        delivered = batch.setdefault("delivered_to", [])
        pending = [name for name in targets if name not in delivered and name not in rejected]
        remote = self.remote_client
        if batch.get("destination") != (remote.base_url if remote else None):
            raise RuntimeError("Pending package belongs to a different ReMe destination")
        if remote and events:
            events = await self.upload_events(remote, events, manifest, batch, save)
        if events and pending:
            if any(len(event.model_dump_json().encode("utf-8")) + 1 > DEFAULT_INBOX_ITEM_BYTES for event in events):
                raise ValueError("Resource event exceeds the Inbox byte limit; delivery remains pending")
            if remote:
                result = await remote.job_result(
                    "manage_connector",
                    action="send",
                    runtime_names=pending,
                    events=[event.model_dump(mode="json") for event in events],
                )
            else:
                self.require_paths(WorkspaceFiles(self.workspace_path).path(self.config_value("reme_agent_dir")))
                result = await self.agent_manager.deliver_events(runtime_names=pending, events=events)
            accepted, refused, errors = result["deliveries"], result["rejected"], result["errors"]
            if sorted([*accepted, *refused, *errors]) != sorted(pending):
                raise RuntimeError("Expected exactly one delivery acknowledgement per recipient")
            delivered.extend(accepted)
            rejected.update(refused)
            if errors:
                batch["last_error"] = str(errors)[:2000]
            else:
                batch.pop("last_error", None)
            await save(batch)
            if errors:
                raise RuntimeError(f"Resource event delivery failed: {errors}")
        return True

    async def flush_deliveries(self, root):
        """Recover published batches before requesting new source data."""
        for manifest in sorted(root.glob(f"*/*/{RESOURCE_METADATA_FILENAME}")):
            try:
                batch = await self._read_delivery(manifest)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.logger.error(f"Invalid saved resource {manifest}: {exc}")
                continue
            if not await self._deliver_saved(manifest, batch):
                return False
        return True

    async def deliver_resource(self, manifest):
        """Validate a saved package and hand off its frozen observation."""
        return await self._deliver_saved(manifest, await self._read_delivery(manifest))

    async def _read_delivery(self, manifest):
        files = WorkspaceFiles(self.workspace_path)
        state_path = manifest.with_name(".delivery.json")
        self.require_paths(manifest, state_path)
        state = await asyncio.to_thread(files.read_json, state_path, None)
        if state is None:
            return None
        if state.get("connector_job") != self.connector_job:
            raise ValueError("Resource delivery belongs to another Connector Job")
        targets = validate_runtime_names(state["runtime_names"], allow_empty=True)
        if (not state.get("destination") or state.get("uploaded_path")) and all(
            name in state["delivered_to"] or name in state.get("rejected", {}) for name in targets
        ):
            return None
        metadata = ResourceMetadata.model_validate_json(await asyncio.to_thread(files.read, manifest))
        if metadata.source != self.source:
            raise ValueError("Resource source does not match this collector")
        for item in metadata.files:
            path = files.checked(manifest.parent / item.path)
            self.require_paths(path)
            if not path.is_file():
                raise ValueError("Published resource payload is missing")
        events = [Event.model_validate(value) for value in state["events"]]
        return state, events

    async def _deliver_saved(self, manifest, batch):
        if batch is None:
            return True
        state, events = batch
        files = WorkspaceFiles(self.workspace_path)

        async def save(value):
            await complete_in_thread(files.write_json, manifest.with_name(".delivery.json"), value)
            self.package_changed(manifest.parent)

        return await self.deliver_batch(events, state, save, manifest)
