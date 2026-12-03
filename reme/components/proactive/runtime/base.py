"""Lifecycle, sessions and execution protection shared by Agent Runtimes."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime

from ...base import BaseComponent
from ...agent_wrapper import BaseAgentWrapper
from ._live_turn import LiveTurns
from ._sessions import RuntimeSessions
from ._skills import RuntimeSkills
from ....enumeration import ComponentEnum
from ....schema.proactive_runtime import AgentRuntimeBinding, validate_agent_name
from ....utils.prompt import PromptHandler
from ....utils.async_utils import complete_in_thread, finish_cleanup
from ....utils.files.workspace_files import WorkspaceFiles
from ....utils.timezone_utils import resolve_timezone


class BaseAgentRuntime(BaseComponent):
    """Own state and reliable operations; Jobs own model execution and scheduling."""

    component_type = ComponentEnum.AGENT_RUNTIME

    def __init__(
        self,
        agent_wrapper="default",
        skills=(),
        job_tools=(),
        injected_job_kwargs=None,
        effort=None,
        sandbox="workspace-write",
        sandbox_network_access=None,
        approval_mode="deny_all",
        prompt_dict=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        validate_agent_name(self.name)
        self.agent_wrapper = (
            self.bind(agent_wrapper, BaseAgentWrapper, optional=False)
            if isinstance(agent_wrapper, str)
            else agent_wrapper
        )
        self.binding = AgentRuntimeBinding(
            skills=skills,
            job_tools=job_tools,
            injected_job_kwargs=injected_job_kwargs or {},
            effort=effort,
            sandbox=sandbox,
            sandbox_network_access=sandbox_network_access,
            approval_mode=approval_mode,
            prompt_dict=prompt_dict or {},
        )
        language = self.app_context.app_config.language if self.app_context else ""
        self.prompt = PromptHandler(language=language)
        for cls in reversed(type(self).__mro__):
            self.prompt.load_prompt_by_class(cls)
        self.prompt.load_prompt_dict(self.binding.prompt_dict)
        self.files = WorkspaceFiles(self.workspace_path)
        root = self.app_context.app_config.reme_agent_dir if self.app_context else "reme_agents"
        self.directory = self.files.path(f"{root}/{self.name}")
        self.skills = RuntimeSkills(self)
        self.sessions = RuntimeSessions(self)
        self.live_turns = LiveTurns()
        self.execution_lock = asyncio.Lock()
        self.tasks = set()
        self.worker = None
        self.activity = None
        self.error = None
        self.last_started_at = None
        self.last_completed_at = None
        self.closed = True
        self.inbox = None
        self.outbox = None

    def reasoning_options(self):
        """Keep a Runtime's reasoning effort on normal turns and restricted forks."""
        return {"effort": self.binding.effort} if self.binding.effort is not None else {}

    def session_options(self, *, now=None):
        """Render a fresh session binding without retaining invocation-owned resources."""
        options = self.binding.model_dump(exclude={"skills", "prompt_dict"}, exclude_none=True)
        options.update(
            skills=[skill.model_dump() for skill in self.skills.references()],
            injected_job_kwargs={**self.binding.injected_job_kwargs, "_agent_name": self.name},
        )
        if (role := self.session_system_prompt(now=now)) is not None:
            options["system_prompt"] = role
        return options

    def session_system_prompt(self, *, now=None, job_tools=None):
        """Render the role for the tools available to this invocation."""
        if self.prompt.has_prompt("system_prompt"):
            now = now or self.now()
            tools = self.binding.job_tools if job_tools is None else job_tools
            prompt = self.prompt.prompt_format(
                "system_prompt",
                workspace_dir=self.workspace_path,
                app_timezone=self.app_context.app_config.timezone if self.app_context else str(now.tzinfo),
                now=now.isoformat(),
                memory_path=getattr(self, "memory_path", ""),
                **{f"tool_{name}": True for name in tools},
            )
            return self.agent_wrapper.get_session_system_prompt(prompt)
        return None

    def now(self):
        """Return application-local time using the configured timezone rules."""
        timezone = self.app_context.app_config.timezone if self.app_context else None
        return datetime.now(resolve_timezone(timezone))

    @property
    def current_tasks(self):
        """Include every owned active worker and queued invocation."""
        return self.tasks | ({self.worker} if self.worker is not None else set())

    @asynccontextmanager
    async def track(self):
        """Register this invocation so deletion and shutdown can join it."""
        self._check_open()
        task = asyncio.current_task()
        nested = task in self.tasks
        self.tasks.add(task)
        try:
            yield
        finally:
            if not nested:
                self.tasks.discard(task)

    @asynccontextmanager
    async def execution(self):
        """Hold the Runtime's serial execution lease for one invocation."""
        async with self.track(), self.execution_lock:
            self._check_open()
            yield

    def _check_open(self):
        if self.closed:
            raise RuntimeError("Agent Runtime is closed")

    async def start_children(self):
        """Start owned Inbox and Outbox resources with rollback on failure."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.inbox.agent_name = self.outbox.agent_name = self.name
        self.outbox.inbox = self.inbox
        try:
            await self.inbox.start()
            await complete_in_thread(self.skills.recover)
            await self.outbox.start()
        except BaseException:
            await asyncio.gather(self.outbox.close(), self.inbox.close(), return_exceptions=True)
            raise
        self.closed = False

    async def stop_work(self):
        """Cancel and join active and waiting invocations without closing shared dependencies."""
        current = asyncio.current_task()
        tasks = self.current_tasks - {current}
        for task in tasks:
            task.cancel()
        if tasks:
            await finish_cleanup(asyncio.gather(*tasks, return_exceptions=True))
        self.worker = None

    async def _close(self):
        self.closed = True
        await self.stop_work()
        self.live_turns.clear()
        try:
            identifier = self.sessions.active_session_id
            if identifier is None:
                try:
                    session = await self.sessions.current()
                    identifier = session.session_id if session else None
                except (OSError, ValueError) as exc:
                    self.logger.error(f"Cannot read session reference during shutdown: {exc}")
            if identifier is not None:
                await self.agent_wrapper.release_session(identifier)
        finally:
            errors = []
            try:
                await complete_in_thread(self.skills.close)
            except Exception as exc:
                errors.append(exc)
            for child in (self.outbox, self.inbox):
                if child is not None:
                    try:
                        await child.close()
                    except Exception as exc:
                        errors.append(exc)
            if errors:
                raise ExceptionGroup("Could not close Runtime resources", errors)

    async def current_session(self):
        """Read the primary session reference without creating a session."""
        return await self.sessions.current()

    async def ensure_session(self, options=None, *, new=False):
        """Prepare a primary session using the role's execution binding."""
        async with self.sessions.lock:
            return await self.sessions.ensure(options, new=new)

    async def snapshot(self):
        """Read queue counts and the latest durable receipt without claiming."""
        return await self.inbox.snapshot()
