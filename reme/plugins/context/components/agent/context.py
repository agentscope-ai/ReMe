"""Prepare and execute a single batch with narrowly scoped tools."""

import asyncio
from abc import abstractmethod
from dataclasses import replace
from functools import cached_property

from pydantic import Field, field_validator

from reme_app import Ref, Settings
from reme_app.components.agent_wrapper import BaseAgentWrapper
from reme_app.utils import PromptHandler
from reme.core.tools import input_file_limits
from reme.core.schema.file_path import RemePath
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.schema.inbox import AgentSettings
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.documents.summary import SUMMARY, summary_identity
from reme.plugins.file_system.runtime.records import existing, save, writable

from ..inbox.batch import BatchSettings
from ..skill_catalog.base import BaseSkillCatalog, skill_paths
from .base import BaseAgent
from .control import AgentControl
from .parts import PartLimit
from .remy import RemyAgent
from .run import ContextRun

_MAX_ATTEMPTS = 3


async def _ensure_summary(files, path: RemePath):
    await files.mkdir(path.parent, parents=True)
    entry = await files.exists(path)
    if entry is None:
        try:
            await save(files, path, b"", None)
            return
        except FileSystemError as exc:
            if exc.code != "already_exists":
                raise
            entry = await files.stat(path)
    if entry.kind != "file":
        raise FileSystemError("is_directory", f"Expected a summary file: {path}")


class ContextAgentSettings(Settings):
    inbox: BatchSettings = Field(default_factory=BatchSettings)
    skills: list[str] = Field(default_factory=list)
    job_tools: list[str]

    @field_validator("skills")
    @classmethod
    def valid_skills(cls, value):
        skill_paths(value)
        return value


class ContextAgent(BaseAgent):
    """Run a batch with an inherited role and a replaceable task template."""

    control_class = AgentControl
    control_model = AgentSettings
    agent_wrapper = Ref(BaseAgentWrapper)
    skill_catalog = Ref(BaseSkillCatalog)
    personal = Ref(RemyAgent, optional=True)

    settings_model = ContextAgentSettings

    def _init(self):
        super()._init()
        self.active = None
        self._runner = None
        self.batch_lock = asyncio.Lock()
        self.skills = skill_paths(self.settings.skills)

    @property
    def job_tools(self):
        jobs = self.app.config.jobs
        return [name for name in self.agent_wrapper.job_tools if jobs[name].enabled]

    @cached_property
    def prompt(self):
        return PromptHandler.for_class(type(self), self.app.config.language)

    @property
    def uses_harness(self):
        return self.inbox.uses_harness

    @property
    def system_prompt(self) -> str:
        return self.agent_wrapper.base_system_prompt

    def tool(self, full_name):
        """Match the granted Job and its owner before sharing batch data."""
        name = self.app.registry.job_name(full_name)
        return self.app.job_manager.jobs[name] if name in self.job_tools else None

    def tool_limits(self, run, full_name):
        """Additional restrictions for a tool in this batch."""
        return {}

    def create_inbox(self):
        return self.inbox_class(
            root=self.root,
            file_system=self.file_system,
            wake=self.wake,
            control=self.control,
            settings=self.settings.inbox,
        )

    async def _start(self):
        if self.skill_catalog.file_system is not self.file_system:
            raise ValueError(f"{self.name} and its Skill catalog must use the same file system")
        self.control = self.control_class(self.root, self.file_system, self.control_model)
        await super()._start()
        await self.control.load()

    def task_path(self, project_name: str | None = None) -> RemePath:
        return self.root.child("TASK.md")

    async def manage_task(self, action: str, *, task: str | None = None, project_name: str | None = None) -> dict:
        """Read, replace or remove the override. Without a file, use the current packaged task."""
        path = self.task_path(project_name)
        scope = CallScope([path]) if action == "get_task" else writable(path)
        async with self.file_system.files(scope=scope) as files:
            previous = await existing(files, path)
            if action == "get_task" and previous is not None:
                return {"source": "workspace", "task": previous.data.decode()}
            if action == "update_task":
                if not task or not task.strip():
                    raise ValueError("Expected a non-empty task")
                await files.mkdir(path.parent, parents=True)
                await save(files, path, task.encode(), previous)
                return {"source": "workspace", "task": task}
            if action == "reset_task" and previous is not None:
                await files.unlink(path, expected_token=previous.change_token)
        return {"source": "default", "task": self.prompt.get_prompt("task")}

    async def _close(self):
        task = self._runner
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    @abstractmethod
    def memory_dir(self, item) -> RemePath | None:
        """Resolve the memory target before a snapshot is taken."""

    async def _batch_scope(self, path, items, allowed):
        limits = await self.file_system.resolve_allowed_paths(allowed)
        scope = writable(path).restrict(limits)
        scope.require(path, write=True)
        if limits is not None and self.uses_harness:
            sources = CallScope(limits)
            for item in items:
                sources.require(item["resource_path"])
        return scope

    async def snapshot(self):
        return await self.inbox.snapshot(self.memory_dir)

    def deliveries(self, refs):
        return self.inbox.deliveries(refs)

    async def prepare(self, directory, batch, allowed):
        refs = [delivery.ref for delivery in batch if delivery.ref is not None]
        inputs = [item for delivery in batch for item in delivery.items]
        path = directory.child(SUMMARY)
        scope = await self._batch_scope(path, inputs, allowed)
        location = summary_identity(self.workspace_dirs, path)
        if location is None:
            raise ValueError(f"Invalid memory directory: {directory}")
        _, identity = location
        settings = await self.manage_task("get_task", project_name=identity.get("project_name"))
        query = self.prompt.render_template(settings["task"], path=str(path), memory_dir=str(directory), **identity)
        skills = await self.skill_catalog.select(self.skills)
        long_lines = {cmd: line for row in batch for cmd, line in (row.long_lines or {}).items()}
        run = ContextRun(self, refs, path, query, allowed, inputs, skills, long_lines)
        if run.files and (limits := input_file_limits(self, allowed)) is not None:
            access = CallScope(await self.file_system.resolve_allowed_paths(limits))
            for source in run.input_paths():
                access.require(source)
        async with self.file_system.files(scope=scope) as files:
            await _ensure_summary(files, path)
        return run

    async def _reply(self, run):
        injected = {"_context_agent": self.name, "_context_run_id": run.run_id}
        if run.allowed is not None:
            injected["_allowed_paths"] = run.allowed
        return await self.agent_wrapper.reply(run.query, injected_job_kwargs=injected)

    async def _execute(self, run):
        # Share one budget across model calls and acknowledgement. Once the
        # model finishes, retry only the acknowledgement to avoid replaying writes.
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            run.validate()
            try:
                if not run.model_completed:
                    reply = await self._reply(run)
                    run.validate()
                    status = reply["status"]
                    if status == "failed" and attempt < _MAX_ATTEMPTS:
                        raise RuntimeError(reply.get("error") or "Agent failed")
                    if status != "completed":
                        return status
                    # The prompt guides reading. Completion acknowledges the whole batch.
                    run.model_completed = True
                if run.refs:
                    async with run.verified():
                        await self.inbox.ack(run.refs)
                return "completed"
            except PermissionError:
                raise
            except Exception as exc:
                if attempt == _MAX_ATTEMPTS:
                    raise
                self.logger.warning(f"{self.name} attempt {attempt}/{_MAX_ATTEMPTS} failed: {exc}")
                if not run.model_completed:
                    # A new run ID invalidates callbacks from the failed attempt.
                    self.active = run = replace(run)

    def is_current(self):
        return self.app.loaded_component(self.component_type, self.name) is self

    async def _drain(self, groups, allowed):
        status = "skipped"
        failed = False
        blocked = None
        deferred = set()
        for directory, refs in groups.items():
            async for batch in self.inbox.batches(self.deliveries(refs)):
                # Project edits share this guard only until the batch has its target.
                # Never hold it during a model call, or add arrivals to this snapshot.
                async with self.batch_lock:
                    if not self.is_current() or not self.control.enabled:
                        return "disabled"
                    if self.uses_harness:
                        batch = [row for row in batch if row.ref["item"]["session_key"] not in deferred]
                        current = [row for row in batch if self.memory_dir(row.ref["item"]) == directory]
                        if len(current) != len(batch):
                            self.inbox.wake()
                        if not current:
                            continue
                        batch = current
                    try:
                        self.active = await self.prepare(directory, batch, allowed)
                    except PartLimit as exc:
                        # Do not send an unreadable manifest to the model or starve later sessions.
                        if self.uses_harness:
                            deferred.update(row.ref["item"]["session_key"] for row in batch)
                        blocked = exc
                        continue
                try:
                    status = await self._execute(self.active)
                except (PermissionError, FileSystemError):
                    raise
                except Exception as exc:
                    # A provider can raise instead of returning a failed reply.
                    # Keep the original error, but do not retry a completed model call.
                    self.active.validate()
                    if self.active.model_completed:
                        raise
                    blocked = exc
                    break
                finally:
                    self.active = None
                if status == "failed":
                    # Leave this directory in order, but give independent targets their turn.
                    failed = True
                    break
                if status != "completed":
                    return status
        if blocked:
            raise blocked
        return "failed" if failed else status

    async def run(self, allowed=None):
        """Claim a finite snapshot. Incoming deliveries belong to the next invocation."""
        async with self.batch_lock:
            if not self.is_current():
                raise PermissionError("Context Agent was replaced")
            control = self.control
            if not control.enabled or control.running:
                return "skipped"
            groups = await self.snapshot()
            if not groups or not control.enabled:
                return "skipped"
            task = asyncio.create_task(self._drain(groups, allowed))
            self._runner = control.running = task
        try:
            return await task
        except asyncio.CancelledError:
            if control.stopping is not task or asyncio.current_task().cancelling():
                raise
            return "disabled"
        finally:
            if self._runner is task:
                self._runner = None
            if control.running is task:
                control.running = None
            if control.stopping is task:
                control.stopping = None
                if control.enabled and self.is_current():
                    self.inbox.wake()
