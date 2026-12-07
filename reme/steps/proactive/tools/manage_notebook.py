"""One conversational tool for Todo, Idea and project discovery."""

from datetime import datetime, timezone

from ..base import BaseAgentStep
from ....utils.files.path_lock import get_path_lock
from ....core.registry import R
from ....schema import Idea, Todo, TodoProgress
from ....schema.notebook import NOTEBOOK_REQUEST, NotebookProjectsRequest, TodoRequest
from ....utils.files.project_store import ProjectStore
from ....utils.async_utils import complete_in_thread


@R.register("manage_notebook_step")
class ManageNotebookStep(BaseAgentStep):
    """Keep invocation state local; the filesystem owns all durable records."""

    async def execute(self):
        request = NOTEBOOK_REQUEST.validate_python(self.parameters())
        store = ProjectStore(
            self.workspace_path,
            self.config_value("project_dir"),
            self.config_value("metadata_dir"),
            guard=self.require_paths,
        )
        async with await get_path_lock(store.root):
            self.context.response.answer = await complete_in_thread(self.handle_request, request, store)
        return self.context.response

    def handle_request(self, request, store):
        """Validate and publish against the current project source files."""
        store.load()
        if isinstance(request, NotebookProjectsRequest):
            return self._list_projects(request, store)
        project = self.context.get("_project_name")
        if project and "project" not in request.model_fields_set and request.action in {"create", "list"}:
            request.project = store.directory(project).name
        if request.action == "list":
            return self.list_records(store, request, project=project)
        if request.action == "get":
            return store.get(request.kind, request.id).model_dump(mode="json", exclude_none=True)
        original = store.get(request.kind, request.id) if request.id else None
        record = self.change_record(original, request, store)
        if record != original:
            store.put(record)
        return record.model_dump(mode="json", exclude_none=True)

    @staticmethod
    def records_in_scope(store, kind, scope):
        """Select current records by their persisted closure state."""
        return [
            record
            for record in reversed(list(store.records[kind].values()))
            if scope == "all" or (record.closed_at is not None) == (scope == "archive")
        ]

    def list_records(self, store, request, *, project=None):
        """Return bounded summaries; get returns the complete progress history."""
        records = self.records_in_scope(store, request.kind, request.scope)
        by_creation = request.order == "created" if isinstance(request, TodoRequest) else request.scope == "active"
        if request.scope == "archive":
            records = sorted(records, key=lambda record: record.closed_at, reverse=True)
        elif by_creation:
            records = sorted(
                records,
                key=lambda record: (record.created_at is not None, record.created_at),
                reverse=True,
            )
        elif request.scope == "active":
            records = sorted(records, key=lambda record: (record.due_date is None, record.due_date))
        items = []
        for record in records:
            if (
                project or "project" in request.model_fields_set
            ) and record.project.casefold() != request.project.casefold():
                continue
            if isinstance(request, TodoRequest):
                if "status" in request.model_fields_set and record.status != request.status:
                    continue
                if "source_idea" in request.model_fields_set and record.source_idea != request.source_idea:
                    continue
            text = record.project + "\n" + record.text
            if isinstance(record, Todo):
                text += "\n" + "\n".join(progress.text for progress in record.progress)
                if record.close_note:
                    text += "\n" + record.close_note
            if request.query.casefold() not in text.casefold():
                continue
            value = record.model_dump(mode="json", exclude_none=True)
            if isinstance(record, Todo):
                value["progress_count"] = len(value["progress"])
                value["progress"] = value["progress"][-1:]
            items.append(value)
        return {
            "items": items[request.offset : request.offset + request.limit],
            "total": len(items),
            "offset": request.offset,
            "limit": request.limit,
        }

    def change_record(self, original, request, store):
        """Apply the typed Todo or Idea business operation."""
        if isinstance(request, TodoRequest):
            return self._change_todo(original, request, store)
        return self._change_idea(original, request)

    def _list_projects(self, request, store):
        """Source directories discover projects even before their first record."""
        items = []
        for project in store.projects():
            item = {"project": project}
            for kind, field in (("todo", "todo_count"), ("idea", "idea_count")):
                item[field] = sum(
                    record.project == project for record in self.records_in_scope(store, kind, request.scope)
                )
            items.append(item)
        return {"items": items, "total": len(items)}

    def _change_todo(self, original, request, store):
        fields = {"project", "text", "status", "due_date", "source_idea", "close_note"}
        changes = request.model_dump(include=fields, exclude_unset=True)
        if original is None and self.context.get("_project_name") and not request.source_idea:
            changes.setdefault("project", request.project)
        if request.source_idea:
            idea = store.get("idea", request.source_idea)
            if request.action == "create":
                changes.setdefault("project", idea.project)
                changes.setdefault("text", idea.text)
        record = (
            Todo(created_at=datetime.now(timezone.utc), **changes)
            if original is None
            else Todo.model_validate({**original.model_dump(), **changes})
        )
        self._update_progress(record.progress, request)
        if record.status == "closed":
            record.closed_at = record.closed_at or datetime.now(timezone.utc)
        else:
            record.closed_at = None
            record.close_note = None
        return record

    def _update_progress(self, progress, request):
        match = request.progress_match
        index = None
        if match is not None:
            matches = [i for i, note in enumerate(progress) if note == match]
            if len(matches) != 1:
                raise ValueError("Expected exactly one matching progress entry; read the Todo before trying again")
            index = matches[0]
            if request.progress_text is None:
                del progress[index]
                return
        if request.progress_text is None:
            return
        time = request.progress_time or (match.time if match else None)
        values = {"time": time} if time is not None else {}
        note = TodoProgress(text=request.progress_text, **values)
        if index is None:
            progress.append(note)
        else:
            progress[index] = note

    def _change_idea(self, original, request):
        changes = request.model_dump(include={"project", "text"}, exclude_unset=True)
        if original is None:
            if self.context.get("_project_name"):
                changes.setdefault("project", request.project)
            return Idea(created_at=datetime.now(timezone.utc), **changes)
        if request.action == "update":
            return Idea.model_validate({**original.model_dump(), **changes})
        record = original.model_copy()
        if request.action == "archive":
            record.closed_at = record.closed_at or datetime.now(timezone.utc)
        else:
            record.closed_at = None
        return record
