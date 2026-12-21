"""Prepare and execute a single batch with narrowly scoped tools."""

import asyncio
from copy import deepcopy
from uuid import uuid4

from ...core.component import BaseComponent
from ...core.job_scope import agent_tools
from ...core.registry import R
from ...enumeration import ComponentEnum
from ...schema.file_path import PathGrant, RemePath
from ...schema.python_execution import READ_METHODS
from ...utils.prompt import PromptHandler
from ..agent.agent_wrapper import BaseAgentWrapper
from ..file_system import CallScope
from ..file_system.records import existing, save, writable
from . import overviews
from .tools import ContextTools


class ContextRun:
    """One batch, its target and the evidence authorized for its tools."""

    def __init__(self, agent, refs, path, identity, items, allowed, inputs):
        self.inputs = inputs
        self.agent, self.refs, self.allowed = agent, refs, allowed
        self.path, self.identity, self.items = path, identity, items
        self.run_id = uuid4().hex
        self.opened = False
        self.versions = {}
        evidence = items if agent.uses_harness else ()
        self.commands = {item["reme_shell"]["cmd"]: item for item in evidence}
        self.image_scope = CallScope(
            [
                PathGrant(image["path"], recursive=False)
                for item in evidence
                for image in item.get("reme_view_image", [])
            ]
        )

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
        self.opened = True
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


@R.register("base")
class ContextAgent(BaseComponent):
    component_type = ComponentEnum.CONTEXT_AGENT
    rebuild_on_dependency_change = True
    kind = "session"
    match_project = None
    require_read = False

    def __init__(
        self,
        *,
        agent_wrapper=None,
        skills=(),
        job_tools=(),
        topic_name=None,
        personal_agent_id=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.active = None
        self.inbox = None
        if self.match_project and self.app_context is None:
            return
        from ..inbox import BatchInbox, ReMeInbox

        if not agent_wrapper:
            raise ValueError("Expected agent_wrapper")
        self.inbox = self.bind(self.name, BatchInbox, optional=False)
        self.agent_wrapper = self.bind(agent_wrapper, BaseAgentWrapper, optional=False)
        self.personal = self.bind(personal_agent_id, ReMeInbox, optional=False)
        self.job_tools = list(job_tools)
        self.config = self.app_context.app_config
        self.prompt = PromptHandler.for_class(type(self), self.config.language)
        self.topic = topic_name
        if topic_name:
            if self.match_project:
                raise ValueError("Project agents cannot also select a topic")
            self.kind = "global" if topic_name == "global" else "topic"
        if not isinstance(skills, (list, tuple)) or not all(isinstance(name, str) for name in skills):
            raise TypeError("skills must be a list of skill names")
        self.skills = tuple(self.prompt.load_skill(name) for name in dict.fromkeys(skills))

    @property
    def file_system(self):
        return self.inbox.file_system

    async def _start(self):
        from ..inbox import HarnessInbox

        if self.inbox:
            self.uses_harness = isinstance(self.inbox, HarnessInbox)
            self.task_path = self.inbox.root.child("TASK.md")

    async def get_task(self) -> tuple[str, str]:
        """Resolve the task on each batch so only explicit overrides survive upgrades."""
        async with self.file_system.files(scope=CallScope([self.task_path])) as files:
            override = await existing(files, self.task_path)
        if override is not None:
            return override.data.decode(), "workspace"
        return self.prompt.get_prompt(f"task_{self.kind}"), "default"

    async def set_task(self, task: str | None):
        """Replace the workspace override, or remove it to resume using the packaged task."""
        async with self.file_system.files(scope=writable(self.task_path)) as files:
            previous = await existing(files, self.task_path)
            if task is not None:
                await save(files, self.task_path, task.encode(), previous)
            elif previous is not None:
                await files.unlink(self.task_path, version=previous.version)

    async def _close(self):
        if self.active:
            task = self.inbox.control.running
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def target(self, items):
        if self.topic:
            root = RemePath.from_relative(self.config.global_dir)
            if self.kind == "topic":
                root = root.child(self.topic)
            return root.child("OVERVIEW.md"), {"topic_name": self.topic}

        keys = {(i["harness"], i["session_id"]) for i in items}
        if len(keys) != 1:
            raise ValueError("Auto Memory requires a single session")
        path = RemePath.from_relative(self.config.auto_memory_dir).join(keys.pop()).child("OVERVIEW.md")
        return path, overviews.identity(self.config, path)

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
        """Freeze any extra observations once per attempt. Only the original items are acknowledged."""
        return items

    async def prepare(self, allowed):
        if self.active:
            return None
        refs = await self.inbox.take(match_project=self.match_project)
        if not self.inbox.control.enabled or self.inbox.control.running:
            return None
        items = await self.inbox.read(refs) if refs else []
        inputs = await self.prepare_inputs(items)
        if not inputs:
            return None
        path, identity = self.target(items)
        scope = await self._batch_scope(path, items, allowed)
        async with self.file_system.files(scope=scope) as files:
            identity = await overviews.prepare(files, path, identity, items)
        return ContextRun(self, refs, path, identity, items, allowed, inputs)

    def instructions(self, path, task):
        batch = self.prompt.prompt_format(
            "batch_instructions",
            path=path,
            transcript=self.uses_harness,
            messages=not self.uses_harness,
            session_notes=self.kind == "session",
            global_notes=self.kind == "global",
            project_notes=self.kind == "project",
        )
        return "\n\n".join(filter(None, (task, *self.skills, batch)))

    async def reply(self, run, **options):
        task, _ = await self.get_task()
        query = self.instructions(run.path, task)
        run.validate()
        injected = {"_context_agent": self.name, "_context_run_id": run.run_id}
        if run.allowed is not None:
            injected["_allowed_paths"] = run.allowed
        token = agent_tools.set(ContextTools(self))
        try:
            return await self.agent_wrapper.reply(
                query,
                job_tools=self.job_tools,
                native_tools=False,
                injected_job_kwargs=injected,
                **options,
            )
        finally:
            agent_tools.reset(token)

    async def _execute(self, run):
        reply = await self.reply(run)
        if reply["status"] == "completed":
            run.validate()
            if self.require_read and not run.opened:
                raise ValueError(f"{self.name} completed without reading its batch")
            if run.refs:
                await self.inbox.ack(run.refs)
        return reply["status"]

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
