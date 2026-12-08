"""One conversational tool for project discovery, Todos and Ideas."""

from contextlib import AsyncExitStack
from datetime import datetime, timezone
import heapq

from ..base import BaseAgentStep
from ....utils.async_utils import complete_in_thread
from ....utils.files.path_lock import get_path_lock
from ....core.registry import R
from ....schema import Idea, Todo, TodoProgress
from ....schema.notebook import NOTEBOOK_REQUEST, NotebookProjectsRequest, TodoRequest
from ._notebook_store import NotebookStore


@R.register("manage_notebook_step")
class ManageNotebookStep(BaseAgentStep):
    """Business rules stay in the Step; project files own all durable records."""

    kind = ""
    automatic_fields = frozenset()
    store: NotebookStore | None = None

    async def execute(self):
        request = NOTEBOOK_REQUEST.validate_python(self.parameters())
        self.store = NotebookStore(
            self.workspace_path,
            self.config_value("project_dir"),
            self.context.get("_allowed_paths"),
        )
        if not isinstance(request, NotebookProjectsRequest):
            self.kind = "todos" if request.kind == "todo" else "ideas"
            self.automatic_fields = frozenset({"progress_text", "progress_time", "progress_match", "status"})
            self._check_automatic_request(request)
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(await get_path_lock(self.store.root))
            paths = await complete_in_thread(self.store.lock_paths, getattr(request, "project", None))
            for path in paths:
                await stack.enter_async_context(await get_path_lock(path))
            self.context.response.answer = await complete_in_thread(self._execute_request, request)
        return self.context.response

    def _check_automatic_request(self, request):
        if not self.context.get("_automatic_notebook") or request.action in {"list", "get"}:
            return
        fields = request.model_fields_set - {"action", "id", "kind"}
        if request.kind != "todo" or request.action != "update" or not fields <= self.automatic_fields:
            raise PermissionError("Automatic notebook tools can only update supported fields")
        if "status" in fields and request.status != "in_progress":
            raise PermissionError("Automatic Todo updates can only set the status to in_progress")

    def _execute_request(self, request):
        with self.store.lease(write=request.action not in {"get", "list", "list_projects"}):
            if isinstance(request, NotebookProjectsRequest):
                return self._list_projects(request)
            if request.action == "list":
                return self._list_records(request)
            original = self.store.get(self.kind, request.id) if request.id else None
            if request.action == "get":
                return original.model_dump(mode="json", exclude_none=True)
            if self.context.get("_automatic_notebook") and original is not None and original.closed_at is not None:
                raise PermissionError("Automatic notebook updates require an active record")
            record = (
                self._change_todo(original, request)
                if isinstance(request, TodoRequest)
                else self._change_idea(original, request)
            )
            if record != original:
                self.store.put(self.kind, record, original)
            return record.model_dump(mode="json", exclude_none=True)

    @staticmethod
    def _sort_key(record, request):
        if request.scope == "archive":
            return (record.closed_at.timestamp(),)
        if isinstance(record, Todo) and request.order == "due":
            return (-record.due_date.toordinal() if record.due_date else float("-inf"),)
        return (record.created_at.timestamp() if record.created_at else float("-inf"),)

    def _list_records(self, request):
        """Count every match but retain only the requested prefix for global pagination."""
        project = request.project if "project" in request.model_fields_set else None
        total, page = 0, []
        capacity = request.offset + request.limit
        for record in self.store.records(self.kind, scope=request.scope, project=project):
            if isinstance(record, Todo):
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
            total += 1
            entry = (self._sort_key(record, request), total, record)
            if len(page) < capacity:
                heapq.heappush(page, entry)
            else:
                heapq.heappushpop(page, entry)
        items = []
        for _, _, record in sorted(page, reverse=True)[request.offset :]:
            value = record.model_dump(mode="json", exclude_none=True)
            if isinstance(record, Todo):
                value["progress_count"] = len(value["progress"])
                value["progress"] = value["progress"][-1:]
            items.append(value)
        return {"items": items, "total": total, "offset": request.offset, "limit": request.limit}

    def _list_projects(self, request):
        projects = {name: {"project": name, "todo_count": 0, "idea_count": 0} for name in self.store.projects()}
        for kind, field in (("todos", "todo_count"), ("ideas", "idea_count")):
            for record in self.store.records(kind, scope=request.scope):
                projects[record.project][field] += 1
        return {"items": list(projects.values()), "total": len(projects)}

    def _change_todo(self, original, request):
        fields = {"project", "text", "status", "due_date", "source_idea", "close_note"}
        changes = request.model_dump(include=fields, exclude_unset=True)
        if request.source_idea:
            idea = self.store.get("ideas", request.source_idea)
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
        if request.progress_text is None or (
            self.context.get("_automatic_notebook")
            and any(note.text == request.progress_text for i, note in enumerate(progress) if i != index)
        ):
            return
        time = request.progress_time or (match.time if match else None)
        values = {"time": time} if time is not None else {}
        note = TodoProgress(text=request.progress_text, **values)
        if index is None:
            progress.append(note)
        else:
            progress[index] = note

    @staticmethod
    def _change_idea(original, request):
        changes = request.model_dump(include={"project", "text"}, exclude_unset=True)
        if original is None:
            return Idea(created_at=datetime.now(timezone.utc), **changes)
        if request.action == "update":
            return Idea.model_validate({**original.model_dump(), **changes})
        record = original.model_copy()
        record.closed_at = (record.closed_at or datetime.now(timezone.utc)) if request.action == "archive" else None
        return record
