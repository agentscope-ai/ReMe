"""Incremental execution traces with provider-owned parsers and cursors."""

import os
from pathlib import Path
from typing import NamedTuple

from ._dialogue_index import BaseDialogueIndex
from ._package import HarnessPackageStep, dialogue_filename, dialogue_groups
from ._trace import completed_turn_ids
from ..base import connector_enabled, resource_package_id
from .....constants import DEFAULT_INBOX_ITEM_BYTES
from .....schema import Event
from .....utils.files.file_sync import sync_file
from .....utils.files.path_lock import get_path_lock
from .....utils.files.workspace_files import WorkspaceFiles


class HarnessBatch(NamedTuple):
    """Invocation-local handoff. The package and its retry state live on disk."""

    index: BaseDialogueIndex
    batch_id: str
    harness: str
    description: str
    trace_delivery_error: Exception | None


class BaseHarnessConnectorStep(HarnessPackageStep):
    """Advance one native cursor and hand a durable trace to the Markdown Step."""

    index_class: type[BaseDialogueIndex]
    source_root: Path
    dialogue_source: str
    output_kind = "trace"

    def __init__(self, max_scan_bytes=32 * 1024 * 1024, **kwargs):
        super().__init__(**kwargs)
        if type(max_scan_bytes) is not int or max_scan_bytes < 1:
            raise ValueError("max_scan_bytes must be a positive integer")
        self.max_scan_bytes = max_scan_bytes

    def _index(self):
        """Return a source adapter with load, scan and commit over opaque cursors."""
        files = WorkspaceFiles(self.workspace_path)
        return self.index_class(
            files,
            files.path(self.config_value("resource_dir")) / self.dialogue_source,
            self.source_root,
            self._check_stopped,
        )

    def _authorize(self):
        files = WorkspaceFiles(self.workspace_path)
        directory = files.path(self.config_value("resource_dir"))
        if directory == self.workspace_path:
            raise ValueError("resource_dir must be a workspace subdirectory")
        self.require_paths(directory)
        return files.checked(directory / self.dialogue_source)

    async def initialize(self):
        """Establish a baseline without replaying existing source history."""
        if not await connector_enabled(self, self.connector_job):
            self.context.response.answer = {"skipped": "paused"}
            return self.context.response
        async with await get_path_lock(self._authorize()):
            if not await connector_enabled(self, self.connector_job):
                self.context.response.answer = {"skipped": "paused"}
                return self.context.response
            state = await self._offload(lambda: self._index().load(self._now()))
        self.context.response.answer = {"indexed_files": len(state["files"])}
        return self.context.response

    def _events_fit(self, index, rows, images, now, batch_id):
        """Bound routed traces and readable dialogue with their own images and QA identities."""
        for source, description in (
            (
                self.source,
                self.prompt_format("trace_description", harness=self.get_prompt("harness")),
            ),
            (self.dialogue_source, self.get_prompt("description")),
        ):
            if source == self.source:
                if not self.runtime_names:
                    continue
                groups = {None: rows}
            else:
                groups = dialogue_groups(row for row in rows if row["role"] in {"user", "assistant"})
            target = index.directory.with_name(source) / now.date().isoformat() / batch_id
            for cwd, event_rows in groups.items():
                filename = "dialogue.jsonl" if cwd is None else dialogue_filename(cwd)
                image_names = (
                    images
                    if cwd is None
                    else dict.fromkeys(name for row in event_rows for name in row.get("image_paths", []))
                )
                metadata = {"source_ref": self.source_ref.model_dump(mode="json"), "harness": index.harness}
                if cwd is not None:
                    metadata["working_directory"] = cwd
                event = Event(
                    id="resource-" + "0" * 64,
                    event_ts=now,
                    source=source,
                    description=description,
                    paths=[
                        (target / name).relative_to(index.files.workspace).as_posix()
                        for name in ("metadata.json", filename, *image_names)
                    ],
                    completed_turn_ids=sorted(completed_turn_ids(event_rows)),
                    metadata=metadata,
                )
                if len(event.model_dump_json().encode("utf-8")) + 1 > DEFAULT_INBOX_ITEM_BYTES:
                    return False
        return True

    def _prepare(self, index):
        now = self._now()
        state = index.load(now)
        pending = index.files.read_json(index.pending_path, None)
        if pending is not None:
            return pending
        batch_id = resource_package_id(now)
        scan = index.scan(
            state,
            self.max_scan_bytes,
            self.max_file_bytes(),
            package_fits=lambda rows, images: self._events_fit(index, rows, images, now, batch_id),
        )
        batch = {
            "id": batch_id,
            "trace": None,
            **{key: scan[key] for key in ("updates", "message_ids", "next_path", "scanned_bytes", "errors")},
            "dialogue_messages": sum(row["role"] in {"assistant", "user"} for row in scan["messages"]),
        }
        if not scan["messages"]:
            index.commit(state, batch)
            return batch

        def write_trace(stage):
            index.files.write_jsonl(stage / "dialogue.jsonl", scan["messages"])
            for name, data in scan["images"].items():
                self._check_stopped()
                path = index.files.checked(stage / name)
                with path.open("xb") as stream:
                    os.chmod(path, 0o600)
                    stream.write(data)
                    stream.flush()
                    sync_file(stream.fileno())
            return ["dialogue.jsonl", *scan["images"]]

        relative = Path(now.date().isoformat()) / batch["id"]
        destination = index.files.checked(index.directory / relative)
        if destination.exists():
            raise FileExistsError(destination)
        target = index.directory.with_name(self.source) / relative
        self._stage(
            index,
            batch,
            "trace",
            target,
            now,
            self.prompt_format("trace_description", harness=self.get_prompt("harness")),
            scan["messages"],
            write_trace,
        )
        return batch

    async def execute(self):
        self.context.data.pop("harness_batch", None)
        if not await connector_enabled(self, self.connector_job):
            self.context.response.answer = {"skipped": "paused"}
            return self.context.response
        async with await get_path_lock(self._authorize()):
            if not await self.load_control():
                self.context.response.answer = {"skipped": "paused"}
                return self.context.response
            index = self._index()
            batch = await self._offload(self._prepare, index)
            result = None
            delivery_error = None
            if batch.get("trace"):
                published = await self._offload(self._publish, index, batch["trace"])
                try:
                    result = await self._deliver(index, *published)
                except Exception as exc:
                    # The JSONL is durable. Its remote outage should not stop this batch's Markdown.
                    if not batch["dialogue_messages"]:
                        raise
                    delivery_error = exc
                else:
                    if result is None:
                        self.context.response.answer = {"skipped": "paused"}
                        return self.context.response
            if batch["trace"]:
                self.context["harness_batch"] = HarnessBatch(
                    index,
                    batch["id"],
                    self.get_prompt("harness"),
                    self.get_prompt("description"),
                    delivery_error,
                )
            self.context.response.success = not batch["errors"] and delivery_error is None
            self.context.response.answer = {
                "event_ids": [],
                "dialogue_messages": batch["dialogue_messages"],
                "scanned_bytes": batch["scanned_bytes"],
                "errors": batch["errors"],
            }
            if result and (batch["trace"]["runtime_names"] or batch["trace"].get("destination")):
                self.context.response.answer["trace_event_ids"] = result[0]
                if result[1]:
                    self.context.response.answer["trace_rejected"] = result[1]
        return self.context.response
