"""Prepare and execute a single batch with narrowly scoped tools."""

import asyncio
from abc import abstractmethod
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from uuid import uuid4

from ...core.component import BaseComponent
from ...core.job_scope import agent_tools
from ...enumeration import ComponentEnum
from ...schema.file_path import PathGrant, RemePath
from ...schema.python_execution import READ_METHODS
from ...utils.prompt import PromptHandler
from ...utils.timezone import resolve_timezone
from ..agent.agent_wrapper import BaseAgentWrapper
from ..file_system import CallScope
from ..file_system.records import existing, save, writable
from . import overviews

_MAX_ATTEMPTS = 3


@dataclass(eq=False)
class ContextRun:
    """One batch, its target and the evidence authorized for its tools."""

    agent: "ContextAgent"
    refs: list
    path: RemePath
    identity: dict
    items: list
    allowed: list | None
    inputs: list

    def __post_init__(self):
        self.run_id = uuid4().hex
        self.opened = False
        self.versions = {}
        evidence = self.items if self.agent.uses_harness else ()
        self.commands = {item["reme_shell"]["cmd"]: item for item in evidence}
        self.image_scope = CallScope(
            [
                PathGrant(image["path"], recursive=False)
                for item in evidence
                for image in item.get("reme_view_image", [])
            ]
        )

    @staticmethod
    def current(step) -> "ContextRun | None":
        name = step.context.get("_context_agent")
        if name is None:
            return None
        # Native SDK callbacks can arrive on a different thread. A name alone must
        # never let a delayed callback from an old run attach to a newer batch.
        agent = step.app_context.components.get(ComponentEnum.CONTEXT_AGENT, {}).get(name)
        run = agent.active if agent else None
        if run is None or run.run_id != step.context.get("_context_run_id"):
            raise PermissionError("Inactive context task")
        run.validate()
        return run

    def validate(self):
        agent = self.agent
        if not agent.inbox.control.enabled or agent.active is not self or not agent.is_current():
            raise PermissionError("Inactive context task")

    async def read(self):
        self.validate()
        versions = {}
        options = {"versions": versions} if self.agent.uses_harness else {}
        items = await self.agent.inbox.read(self.refs, **options)
        if items != self.items:
            raise PermissionError("Input evidence changed")
        self.validate()
        self.versions = versions
        return deepcopy(self.inputs)

    def scope(self, step):
        if step.operation == "view_image":
            return self.image_scope if self.opened else CallScope()
        target = self.path.parent
        if step.operation == "shell":
            cmd = step.context["cmd"]
            if self.opened and cmd in self.commands:
                return CallScope([self.commands[cmd]["resource_path"]], commands=["sed"], python_enabled=False)
            return CallScope([target], python_enabled=False)
        if step.operation == "python":
            return CallScope([target], ops=READ_METHODS)
        if not self.opened:
            return CallScope([target])
        if step.operation == "apply_patch":
            return CallScope([target], [target], patch_body_only=True)
        if step.operation == "update_frontmatter":
            return CallScope([target], [target])
        return CallScope([target])


class ContextAgent(BaseComponent):
    """Run a batch. Each concrete agent owns its target and complete task template."""

    component_type = ComponentEnum.CONTEXT_AGENT
    rebuild_on_dependency_change = True
    match_project = None

    def __init__(
        self,
        *,
        agent_wrapper=None,
        skills=(),
        job_tools=(),
        personal_agent_id=None,
        name=None,
        backend="",
        app_context=None,
    ):
        from ..inbox import BatchInbox, ReMeInbox

        super().__init__(name=name, backend=backend, app_context=app_context)
        self.active = None
        if not agent_wrapper:
            raise ValueError("Expected agent_wrapper")
        self.inbox = self.bind(self.name, BatchInbox, optional=False)
        self.agent_wrapper = self.bind(agent_wrapper, BaseAgentWrapper, optional=False)
        self.personal = self.bind(personal_agent_id, ReMeInbox, optional=False)
        self.job_tools = list(job_tools)
        if "read_inbox" not in self.job_tools:
            raise ValueError("Context Agent job_tools must include read_inbox")
        self.config = self.app_context.app_config
        self.prompt = PromptHandler.for_class(type(self), self.config.language)
        if not isinstance(skills, (list, tuple)) or not all(isinstance(name, str) for name in skills):
            raise TypeError("skills must be a list of skill names")
        self.skills = tuple(self.prompt.load_skill(name) for name in dict.fromkeys(skills))

    @property
    def private_job(self):
        return self.app_context.jobs["read_inbox"]

    @property
    def file_system(self):
        return self.inbox.file_system

    async def _start(self):
        from ..inbox import HarnessInbox

        self.uses_harness = isinstance(self.inbox, HarnessInbox)

    def task_path(self, project_name: str | None = None) -> RemePath:
        return self.inbox.root.child("TASK.md")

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
                await files.unlink(path, version=previous.version)
        return {"source": "default", "task": self.prompt.get_prompt("task")}

    async def _close(self):
        if self.active:
            task = self.inbox.control.running
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    @abstractmethod
    def target(self, items) -> tuple[RemePath, dict]:
        """Return the overview path and the identity fields protected by the runtime."""

    async def _batch_scope(self, path, items, allowed):
        limits = await self.file_system.map_workspace_paths(allowed)
        scope = writable(path).restrict(limits)
        scope.require(path, write=True)
        if limits is not None and self.uses_harness:
            sources = CallScope(limits)
            for item in items:
                sources.require(item["resource_path"])
        return scope

    async def prepare_inputs(self, items):
        """Freeze any extra observations once per batch. Only the original items are acknowledged."""
        return items

    async def prepare(self, allowed):
        if self.active:
            return None
        refs, items = await self.inbox.take_batch(match_project=self.match_project)
        if not self.inbox.control.enabled or self.inbox.control.running:
            return None
        inputs = await self.prepare_inputs(items)
        if not inputs:
            return None
        path, identity = self.target(items)
        scope = await self._batch_scope(path, items, allowed)
        async with self.file_system.files(scope=scope) as files:
            identity = await overviews.prepare(files, path, identity, items)
        return ContextRun(self, refs, path, identity, items, allowed, inputs)

    def current_time(self) -> datetime:
        return datetime.now(resolve_timezone(self.config.timezone))

    async def _reply(self, run, query):
        injected = {"_context_agent": self.name, "_context_run_id": run.run_id}
        if run.allowed is not None:
            injected["_allowed_paths"] = run.allowed
        token = agent_tools.set(self)
        try:
            return await self.agent_wrapper.reply(query, injected_job_kwargs=injected)
        finally:
            agent_tools.reset(token)

    async def _execute(self, run):
        settings = await self.manage_task("get_task", project_name=run.identity.get("project_name"))
        # A workspace task replaces the entire user query. Render it once per batch
        # so paths and timestamps stay out of the reusable system prompt.
        task = self.prompt.render_template(
            settings["task"], path=str(run.path), current_time=self.current_time().isoformat(timespec="seconds")
        )
        # Share one budget across model calls and acknowledgement. Once the
        # model finishes, retry only the acknowledgement to avoid replaying writes.
        query = task
        completed = False
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            run.validate()
            try:
                if not completed:
                    reply = await self._reply(run, query)
                    run.validate()
                    status = reply["status"]
                    if status == "failed" and attempt < _MAX_ATTEMPTS:
                        raise RuntimeError(reply.get("error") or "Agent failed")
                    if status != "completed":
                        return status
                    if not run.opened:
                        # Remind the next session if a custom task omitted the required read.
                        query = f"{task}\n\nreme_read_inbox()\n{self.private_job.description}"
                        raise ValueError(f"{self.name} completed without a successful reme_read_inbox() call")
                    completed = True
                if run.refs:
                    await self.inbox.ack(run.refs)
                return "completed"
            except PermissionError:
                raise
            except Exception as exc:
                if attempt == _MAX_ATTEMPTS:
                    raise
                self.logger.warning(f"{self.name} attempt {attempt}/{_MAX_ATTEMPTS} failed: {exc}")
                if not completed:
                    # Keep the inputs, but never inherit a read or a callback from a failed attempt.
                    self.active = run = replace(run)

    def is_current(self):
        return self.app_context.components[self.component_type].get(self.name) is self

    async def run(self, allowed=None):
        """Prepare and claim the batch before letting another invocation or replacement proceed."""
        async with self.app_context.component_guard(self.component_type, self.name):
            if not self.is_current():
                raise PermissionError("Context Agent was replaced")
            run = await self.prepare(allowed)
            if run is None:
                return "skipped"
            control = self.inbox.control
            if not control.enabled:
                return "disabled"
            self.active = run
            control.running = asyncio.create_task(self._execute(run))
        try:
            return await control.running
        except asyncio.CancelledError:
            if control.enabled or asyncio.current_task().cancelling():
                raise
            return "disabled"
        finally:
            self.active = control.running = None
