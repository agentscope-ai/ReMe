"""Prepare and execute a single batch with narrowly scoped tools."""

import asyncio
from abc import abstractmethod
from contextlib import asynccontextmanager, contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cached_property
from uuid import uuid4

from pydantic import Field, field_validator

from reme.app import Ref, Settings
from reme.core.component import BaseComponent
from reme.core.prompt import PromptHandler
from reme.plugins.context.components.inbox.batch import BatchInbox
from reme.plugins.context.schema.inbox import AgentSettings, ExpiredSession
from reme.plugins.file_system import CallScope, ReadOnlyTree
from reme.plugins.file_system.documents.summary import SUMMARY, summary_identity
from reme.plugins.file_system.runtime.records import existing, save, writable
from reme.schema.file_path import PathGrant, PathRestrictions, RemePath
from reme.schema.file_system import FileSystemError

from ...runtime.parts import InboxParts, PartLimit
from ...runtime.tools import agent_tools
from ..agent_wrapper import BaseAgentWrapper
from ..catalog import SKILL_ROOT, Skill, SkillCatalog, skill_paths
from ..inbox import ReMeInbox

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


@dataclass(eq=False)
class ContextRun:
    """One batch, its target and the evidence authorized for its tools."""

    agent: "ContextAgent"
    refs: list
    path: RemePath
    query: str
    items: list
    allowed: list | None
    inputs: list
    skills: tuple[Skill, ...]
    long_lines: dict[str, bytes]

    def __post_init__(self):
        self.run_id = uuid4().hex
        self.inbox_read = False
        self.model_completed = False
        self.parts = InboxParts(self.agent, self.run_id, self.inputs, self.long_lines)
        self.tokens = {}
        blobs = {skill.path: skill.blob for skill in self.skills}
        self.skill_files = ReadOnlyTree(self.agent.file_system.storage, SKILL_ROOT, blobs) if blobs else None
        self.skill_paths = tuple(PathGrant(path, recursive=False) for path in blobs)
        evidence = self.parts.items if self.agent.uses_harness else ()
        self.commands = {item["reme_shell"]["cmd"]: item for item in evidence}
        self._pending_reads = self.parts.paths.keys() | self.commands.keys()
        self.image_digests = {
            RemePath.parse(image["path"]): None for item in evidence for image in item.get("reme_view_image", [])
        }
        self.viewed_images = {}
        self.image_failed = False

    @property
    def opened(self):
        """The batch listing is available, so its sources and images may be read."""
        return self.inbox_read and self._pending_reads.isdisjoint(self.parts.paths)

    @property
    def read_complete(self):
        """All required text has been returned in this attempt."""
        return self.inbox_read and not self._pending_reads

    def record_read(self, cmd, result):
        self.validate()
        if result.exit_code == 0 and result.stdout and not result.truncated:
            self._pending_reads.discard(cmd)

    async def shell_scope(self, cmd, scope):
        """Use the exact verified bytes for one permitted batch read."""
        if cmd not in self.commands:
            return scope
        item = self.commands[cmd]
        if cmd in self.parts.sources:
            scope.require(self.parts.sources[cmd])
            path = RemePath.parse(item["resource_path"])
        else:
            path = scope.require(item["resource_path"])
        blob = await self.agent.inbox.verified_blob(path, item, self.refs)
        self.validate()
        if cmd in self.parts.sources:
            # Long lines already use read-only chunks from this batch.
            return scope
        view = ReadOnlyTree(self.agent.file_system.storage, path.parent, {path: blob})
        return scope.intersect(CallScope([PathGrant(path, recursive=False)], snapshot=view))

    def validate(self):
        agent = self.agent
        control = agent.inbox.control
        if not control.enabled or control.stopping is not None or agent.active is not self or not agent.is_current():
            raise PermissionError("Inactive context task")
        if self.image_failed:
            raise PermissionError("Input image unavailable")

    async def _check_inputs(self, **options):
        self.validate()
        try:
            if self.agent.uses_harness:
                options["image_digests"] = self.image_digests
            items = await self.agent.inbox.read(self.refs, **options)
        except ExpiredSession as exc:
            raise PermissionError("Input evidence expired") from exc
        if items != self.items:
            raise PermissionError("Input evidence changed")
        self.validate()

    async def _check_images(self, call):
        # Replacing an attachment changes neither the transcript nor its metadata.
        if not self.viewed_images:
            return
        scope = CallScope([PathGrant(path, recursive=False) for path in self.viewed_images])
        async with self.agent.file_system.files(scope=scope, parent=call) as files:
            for path, digest in self.viewed_images.items():
                try:
                    await files.read_image(path, digest)
                except FileSystemError as exc:
                    if exc.code in ("source_expired", "not_found", "is_directory", "invalid_path"):
                        self.image_failed = True
                        raise PermissionError("Input image changed or expired") from exc
                    raise

    async def _refresh(self):
        # Do not read between a watcher's transcript and metadata commits.
        async with self.agent.file_system.guard_resources():
            tokens = {}
            await self._check_inputs(tokens=tokens)
            self.tokens = tokens

    async def prepare_write(self, scope):
        """Resolve the selected turns before executing the tool, without locking it."""
        if not self.agent.uses_harness:
            return scope
        await self._refresh()
        return replace(scope, write_guard=self.verified)

    @asynccontextmanager
    async def verified(self, call=None):
        """Hold the resource guard only for actual publication or acknowledgement."""
        self.validate()
        if not self.agent.uses_harness:
            yield
            return
        if call is None:
            await self._refresh()
        async with self.agent.file_system.guard_resources():
            # A new token may be a harmless append. Coarse tokens always need a reread.
            if not await self.agent.inbox.unchanged(self.tokens, call):
                await self._check_inputs(call=call)
            await self._check_images(call)
            self.validate()
            yield

    async def read(self):
        if self.agent.uses_harness:
            await self._refresh()
        else:
            await self._check_inputs()
        return deepcopy(self.parts.answer)

    def grant(self, file_system, operation, request, configured):
        """Narrow the configured file permissions to the current evidence and target."""
        if file_system is not self.agent.file_system:
            raise PermissionError("Wrong file system for this run")
        return configured.intersect(self._scope(operation, request, configured))

    def with_skills(self, scope, roots):
        if not self.skill_paths or not roots:
            return scope
        allowed = [PathGrant(path) for path in roots]
        paths = [grant for grant in self.skill_paths if any(root.covers(grant.path) for root in allowed)]
        return replace(scope, read_paths=(*scope.read_paths, *paths))

    @contextmanager
    def viewing_image(self, path, digest):
        """Keep a receipt only for an authorized image that was read successfully."""
        try:
            yield
        except FileSystemError:
            self.image_failed = True
            raise
        self.validate()
        self.viewed_images[path] = digest

    def _scope(self, operation, request, configured):
        if operation == "view_image":
            if self.opened:
                path = RemePath.parse(request.path)
                if digest := self.image_digests.get(path):
                    return CallScope([PathGrant(path, recursive=False)], image_digest=digest)
            return CallScope()
        target = self.path.parent
        writes = [target] if self.read_complete else []
        if operation == "shell":
            cmd = request.cmd
            if self.inbox_read and cmd in self.parts.paths:
                return self.parts.scope(cmd)
            if self.opened and cmd in self.commands:
                source = self.commands[cmd]["resource_path"]
                if cmd in self.parts.sources:
                    # The caller must already be allowed to read the original.
                    if not configured.allows(source) or "sed" not in configured.commands:
                        return CallScope()
                    return self.parts.scope(cmd)
                return CallScope([source], commands=["sed"], python_enabled=False)
            return CallScope([target, *self.skill_paths], writes, summary=self.path, snapshot=self.skill_files)
        if operation in ("python", "apply_patch"):
            return CallScope([target], writes, summary=self.path)
        if operation == "update_frontmatter":
            return CallScope([target], writes)
        return CallScope([target])


class ContextAgentSettings(Settings):
    skills: list[str] = Field(default_factory=list)
    job_tools: list[str]

    @field_validator("skills")
    @classmethod
    def valid_skills(cls, value):
        skill_paths(value)
        return value


class ContextAgent(BaseComponent):
    """Run a batch with an inherited role and a replaceable task template."""

    component_type = "context_agent"
    control_model = AgentSettings
    inbox = Ref(BatchInbox)
    agent_wrapper = Ref(BaseAgentWrapper)
    skill_catalog = Ref(SkillCatalog)
    personal = Ref(ReMeInbox, optional=True)

    settings_model = ContextAgentSettings

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.active = None
        self._runner = None
        self.batch_lock = asyncio.Lock()
        self.skills = skill_paths(self.settings.skills)

    @property
    def config(self):
        return self.app.settings

    @property
    def job_tools(self):
        jobs = self.app.config.jobs
        return [name for name in dict.fromkeys(self.settings.job_tools) if jobs[name].enabled]

    @cached_property
    def prompt(self):
        return PromptHandler.for_class(type(self), self.config.language)

    @property
    def uses_harness(self):
        return self.inbox.uses_harness

    @property
    def system_prompt(self) -> str:
        """A subclass can replace the background role in its module's YAML."""
        return self.prompt.get_prompt("system_prompt")

    def tool(self, full_name):
        """Match a granted tool by its owner, even when another plugin uses the same short name."""
        manager = self.app.job_manager
        name = manager.aliases.get(full_name)
        return manager.jobs[name] if name in self.job_tools else None

    @property
    def file_system(self):
        return self.inbox.file_system

    async def _start(self):
        from .plugin import PluginContextAgent

        if self.inbox.plugin_owned != isinstance(self, PluginContextAgent):
            raise ValueError(f"{self.name} changed inbox namespace; restart the application")
        if self.skill_catalog.file_system is not self.file_system:
            raise ValueError(f"{self.name} and its Skill catalog must use the same file system")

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
        limits = await self.file_system.map_workspace_paths(allowed)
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

    async def _batch_skills(self, allowed):
        if not self.skills:
            return ()
        shell = self.tool("file-system.shell")
        step = shell.config.steps[0] if shell else None
        if (
            not step
            or step["backend"].split(".")[-1] != "fs_shell_step"
            or step.get("refs", {}).get("file_system", "default").split(".")[-1] != self.file_system.name
        ):
            raise ValueError(f"{self.name} needs Shell on its file system to read Skills")
        options = step.get("settings", {})
        commands = options.get("commands")
        if "cat" not in self.file_system.command_names or commands is not None and "cat" not in commands:
            raise ValueError(f"{self.name} needs the Shell cat command to read Skills")
        limits = PathRestrictions.combine(
            options.get("allowed_paths"),
            (self.agent_wrapper.kwargs.get("injected_job_kwargs") or {}).get("_allowed_paths"),
            allowed,
        )
        roots = CallScope([PathGrant(path) for path in options.get("skill_roots", ())])
        scope = roots.restrict(await self.file_system.map_workspace_paths(limits))
        for path in self.skills:
            scope.require(path)
        return await self.skill_catalog.select(self.skills)

    async def prepare(self, directory, batch, allowed):
        refs = [delivery.ref for delivery in batch if delivery.ref is not None]
        inputs = [item for delivery in batch for item in delivery.items]
        items = inputs if self.uses_harness else [ref["item"] for ref in refs]
        path = directory.child(SUMMARY)
        scope = await self._batch_scope(path, items, allowed)
        location = summary_identity(self.config, path)
        if location is None:
            raise ValueError(f"Invalid memory directory: {directory}")
        _, identity = location
        settings = await self.manage_task("get_task", project_name=identity.get("project_name"))
        query = self.prompt.render_template(settings["task"], path=str(path), memory_dir=str(directory), **identity)
        skills = await self._batch_skills(allowed)
        async with self.file_system.files(scope=scope) as files:
            await _ensure_summary(files, path)
        long_lines = {cmd: line for row in batch for cmd, line in (row.long_lines or {}).items()}
        return ContextRun(self, refs, path, query, items, allowed, inputs, skills, long_lines)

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
        # Share one budget across model calls and acknowledgement. Once the
        # model finishes, retry only the acknowledgement to avoid replaying writes.
        query = run.query
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            run.validate()
            try:
                if not run.model_completed:
                    reply = await self._reply(run, query)
                    run.validate()
                    status = reply["status"]
                    if status == "failed" and attempt < _MAX_ATTEMPTS:
                        raise RuntimeError(reply.get("error") or "Agent failed")
                    if status != "completed":
                        return status
                    if not run.read_complete:
                        # Reinforce the required read on the next attempt.
                        query = f"{run.query}\n\n{self.tool('context-agent.read_inbox').description}"
                        raise ValueError(f"{self.name} completed without reading all read_inbox inputs")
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
                    # Keep the inputs, but never inherit a read or a callback from a failed attempt.
                    self.active = run = replace(run)

    def is_current(self):
        return self.app.graph.items.get((self.component_type, self.name)) is self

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
                    if not self.is_current() or not self.inbox.control.enabled:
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
            control = self.inbox.control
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
