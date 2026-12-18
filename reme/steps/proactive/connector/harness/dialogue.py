"""Produce a portable Markdown package from the preceding Step's durable JSONL."""

from datetime import datetime
from itertools import groupby
import os
from pathlib import Path
import shutil

from ._package import HarnessPackageStep, dialogue_filename, dialogue_groups
from ._trace import completed_turn_ids
from ....file_io._path import IMAGE_SUFFIXES
from .....core.registry import R
from .....schema import ResourceMetadata
from .....utils.files.file_sync import sync_file
from .....utils.files.path_lock import get_path_lock
from .....utils.timezone_utils import resolve_timezone


@R.register("harness_dialogue_step")
class HarnessDialogueStep(HarnessPackageStep):
    """Render and deliver only visible dialogue from the previous Step's JSONL."""

    output_kind = "dialogue"

    def __init__(self, source, **kwargs):
        super().__init__(**kwargs)
        self.source = source

    def render_dialogue(self, messages, harness, harness_id):
        """Render localized headings while preserving message text and evidence references."""
        role_keys = {None: "user", "commentary": "commentary", "final_answer": "final_answer"}
        zone = resolve_timezone(self.config_value("timezone"))
        sections = [f"---\nharness: {harness_id}\n---", self.prompt_format("title", harness=harness)]
        for cwd, directory_messages in groupby(messages, key=lambda row: row["cwd"]):
            sections.append(self.prompt_format("directory", cwd=cwd))
            for session_id, session_messages in groupby(directory_messages, key=lambda row: row["session_id"]):
                sections.append(self.prompt_format("session", session_id=session_id))
                for turn_id, turn_messages in groupby(session_messages, key=lambda row: row["turn_id"]):
                    sections.append(self.prompt_format("turn", turn_id=turn_id))
                    for row in turn_messages:
                        timestamp = datetime.fromisoformat(row["timestamp"]).astimezone(zone)
                        role = self.prompt_format(role_keys[row.get("phase")], harness=harness)
                        sections.append(
                            self.prompt_format("message", role=role, timestamp=timestamp, message_id=row["message_id"]),
                        )
                        if row["content"]:
                            sections.append(row["content"].rstrip("\n"))
                        images = row.get("image_paths", ())
                        for filename in images:
                            number = Path(filename).stem.rsplit("-", 1)[-1]
                            sections.append(self.prompt_format("image", number=number, filename=filename))
                        if missing := row["image_attachments"] - len(images):
                            sections.append(self.prompt_format("missing_images", count=missing))
        return "\n\n".join(sections) + "\n"

    def _project(self, index, batch, harness, description):
        trace = batch["trace"]["resource"]
        metadata = ResourceMetadata.model_validate(trace["metadata"])
        directory = index.files.path(trace["path"])
        if directory.parent.parent != index.directory.with_name(f"{index.harness}_trace"):
            raise ValueError("Unexpected trace package directory")
        self.require_paths(directory, directory / "dialogue.jsonl")
        rows = [
            row for row in index.files.iter_jsonl(directory / "dialogue.jsonl") if row["role"] in {"user", "assistant"}
        ]
        if len(rows) != batch["dialogue_messages"] or any(row["harness"] != index.harness for row in rows):
            raise ValueError("Trace no longer contains the expected dialogue messages")
        images = list(dict.fromkeys(name for row in rows for name in row.get("image_paths", [])))
        available = {entry.path for entry in metadata.files if Path(entry.path).suffix.lower() in IMAGE_SUFFIXES}
        if not set(images) <= available:
            raise ValueError("Dialogue image is missing from the trace manifest")
        target = index.directory / directory.parent.name / batch["id"]

        groups = dialogue_groups(rows)
        payload_metadata = {}
        for cwd, messages in groups.items():
            name = dialogue_filename(cwd)
            timestamps = [datetime.fromisoformat(row["timestamp"]) for row in messages]
            payload_metadata[name] = {
                "working_directory": cwd,
                "harness": index.harness,
                "images": list(dict.fromkeys(name for row in messages for name in row.get("image_paths", []))),
                "completed_turn_ids": sorted(completed_turn_ids(messages)),
                "first_event_at": min(timestamps).isoformat(),
                "last_event_at": max(timestamps).isoformat(),
            }

        def write_markdown(stage):
            for messages, name in zip(groups.values(), payload_metadata, strict=True):
                index.files.write(stage / name, self.render_dialogue(messages, harness, index.harness))
            for name in images:
                self._check_stopped()
                path = index.files.checked(directory / name)
                self.require_paths(path)
                with path.open("rb") as source, index.files.checked(stage / name).open("xb") as output:
                    os.chmod(output.name, 0o600)
                    shutil.copyfileobj(source, output)
                    output.flush()
                    sync_file(output.fileno())
            return [*payload_metadata, *images]

        self._stage(
            index,
            batch,
            "dialogue",
            target,
            metadata.created_at,
            description,
            rows,
            write_markdown,
            payload_metadata,
        )

    async def execute(self):
        handoff = self.context.get("harness_batch")
        if handoff is None:
            return self.context.response
        index, batch_id, harness, description, trace_delivery_error = handoff
        if index.directory.name != self.source:
            raise ValueError("Dialogue Step does not match the preceding trace source")
        self.require_paths(index.directory)
        async with await get_path_lock(index.directory):
            if not await self.load_control():
                self.context.response.answer = {"skipped": "paused"}
                return self.context.response
            batch = await self._offload(index.files.read_json, index.pending_path, None)
            if batch is None or batch["id"] != batch_id:
                # Another invocation already finished the same handoff.
                return self.context.response
            if batch["dialogue_messages"] and "dialogue" not in batch:
                await self._offload(self._project, index, batch, harness, description)
            saved = batch.get("dialogue")
            if saved:
                published = await self._offload(self._publish, index, saved)
                result = await self._deliver(index, *published)
                if result is None:
                    self.context.response.answer = {"skipped": "paused"}
                    return self.context.response
                self.context.response.answer["event_ids"] = result[0]
                if result[1]:
                    self.context.response.answer["rejected"] = result[1]

            if trace_delivery_error is not None:
                raise trace_delivery_error

            def commit():
                index.commit(index.load(self._now()), batch)
                index.files.remove(index.pending_path)

            await self._offload(commit)
        return self.context.response
