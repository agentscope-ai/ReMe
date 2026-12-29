"""Application-owned Codex process, concurrent sessions, and local job tools."""

from __future__ import annotations

import asyncio
import re
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, nullcontext, suppress
from contextvars import Context
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

from ...core.agent_environment import agent_environment
from ...core.agent_sessions import SessionOwner
from ...core.agent_tools import BoundTool, tool_content
from ...core.registry import register
from ...schema.agent import TokenUsage
from ...utils.concurrency import finish_cleanup
from .base import BaseCodexAppServer, ServerSettings
from .client import client_config, connect
from .tool_config import bind_dynamic_tools, job_tools_only_config, saved_dynamic_tools

if TYPE_CHECKING:
    from openai_codex import AsyncCodex, AsyncThread, AsyncTurnHandle, CodexConfig


@dataclass
class _ThreadState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0
    revision: int = 0
    declarations: list[dict] | None = None
    jobs: dict[str, BoundTool] = field(default_factory=dict)
    turn_id: str | None = None
    callbacks: set[asyncio.Task] = field(default_factory=set)
    completion: asyncio.Future[None] | None = None
    operation_started: bool = False
    token_usage: TokenUsage | None = None
    pending: AsyncThread | None = None
    pending_has_history: bool = False
    pending_instructions: str | None = None
    pending_native_tools: bool = False
    ephemeral: bool = False
    ephemeral_owner: str | None = None
    turn_options: dict[str, Any] = field(default_factory=dict)


class SdkSettings(ServerSettings):
    auth_mode: Literal["auto", "api_key", "oauth"] = "auto"
    api_key: str = ""
    base_url: str = ""
    supports_websockets: bool = False
    codex_bin: str | None = None
    config_overrides: tuple[str, ...] = ()
    model_catalog: dict[str, Any] | None = None
    cwd: str | Path | None = None
    experimental_api: bool = True


@register("sdk")
class SdkCodexAppServer(BaseCodexAppServer):
    """Share one SDK client across wrappers in the same application."""

    settings_model = SdkSettings

    def _init(self) -> None:
        self._context_server: SdkCodexAppServer | None = None
        self._codex: AsyncCodex | None = None
        self._notifications: asyncio.Task | None = None
        self._client_lock = asyncio.Lock()
        self._threads: dict[str, _ThreadState] = {}
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._failed = False

    def for_context(self) -> SdkCodexAppServer:
        # project_doc_max_bytes only disables repository instructions. Codex reads
        # both home files at process scope, independently of the thread settings.
        names = ("AGENTS.override.md", "AGENTS.md")
        if not any((self.session_path / name).is_file() for name in names):
            return self
        home = self.session_path / f"{self.paths.app_name}-context"
        if any((home / name).is_file() for name in names):
            raise ValueError(f"Isolated agent calls require a Codex home without AGENTS instructions: {home}")
        if self._context_server is None:
            self._context_server = SdkCodexAppServer(settings=self.settings.model_copy(update={"codex_home": home}))
            self._context_server.app = self.app
            self._owned.append(self._context_server)
        return self._context_server

    async def release_session(self, session_id: str) -> None:
        """Unsubscribe a superseded empty thread without deleting any session files."""
        state = self._threads.get(session_id)
        if state is not None and state.pending is not None:
            async with self.thread(session_id):
                state.pending = None
                state.pending_instructions = None

    async def _check_owner(self, session_id: str):
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
            raise ValueError("Invalid Codex session ID")
        owner = SessionOwner(self)
        state = self._threads.get(session_id)
        if state and state.ephemeral:
            if state.ephemeral_owner != owner.key:
                raise PermissionError("Agent session is not owned by this caller")
        else:
            await owner.check(session_id)

    async def get_session_path(self, session_id: str) -> Path | None:
        """The SDK may still be writing a fresh thread's metadata."""
        await self._check_owner(session_id)
        await self.start()
        self._active += 1
        self._idle.clear()
        try:
            return await self._read_session_path(session_id)
        finally:
            self._active -= 1
            if not self._active:
                self._idle.set()

    async def _read_session_path(self, session_id: str) -> Path | None:
        """Resolve a rollout while the caller owns the server lifecycle."""
        if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", session_id):
            raise ValueError("Invalid Codex session ID")
        state = self._threads.get(session_id)
        if state and state.ephemeral:
            return None
        codex = await self._get_client()
        thread = (await codex._client.thread_read(session_id)).thread
        if not thread.path:
            return None
        path = Path(thread.path).resolve()
        if not path.is_relative_to(self.session_path.resolve()):
            raise ValueError("Codex session path is outside its configured home")
        return path

    def _client_config(self) -> CodexConfig:
        return client_config(self.settings, self.paths, self.session_path, agent_environment(self.app))

    async def _get_client(self) -> AsyncCodex:

        async with self._client_lock:
            if self._failed:
                if self._active > 1:
                    raise RuntimeError("Codex disconnected; wait for its active requests to finish before reconnecting")
                await self._close_client()
                self._clear_threads()
                self._failed = False
            if self._codex is None:
                codex = await connect(self._client_config(), self.settings, self._attach_tool_handler)
                self._codex = codex
                # The shared notification reader must not retain the first caller's context.
                self._notifications = asyncio.create_task(self._watch_notifications(codex), context=Context())
            return self._codex

    async def _watch_notifications(self, codex: AsyncCodex) -> None:
        """Route SDK status events to the operation that owns each conversation."""
        from openai_codex.generated.v2_all import ThreadStatusChangedNotification

        try:
            while self._codex is codex:
                event = await codex._client.next_notification()  # pylint: disable=protected-access
                if not isinstance(event.payload, ThreadStatusChangedNotification):
                    continue
                state = self._threads.get(event.payload.thread_id)
                if state is None or state.completion is None or state.completion.done():
                    continue
                if event.payload.status.root.type == "active":
                    state.operation_started = True
                elif state.operation_started:
                    state.completion.set_result(None)
        except Exception as exc:
            if self._codex is codex:
                self._failed = True
            for state in self._threads.values():
                if state.completion is not None and not state.completion.done():
                    state.completion.set_exception(exc)

    async def _close_client(self) -> None:
        codex, self._codex = self._codex, None
        try:
            if codex is not None:
                await codex.close()
        finally:
            if self._notifications is not None:
                self._notifications.cancel()
                with suppress(asyncio.CancelledError):
                    await self._notifications
                self._notifications = None

    def _attach_tool_handler(self, codex):
        # The SDK reads server requests on its transport thread. Execute Jobs on
        # the owning event loop; preserve the SDK's handling of all other methods.
        loop = asyncio.get_running_loop()
        sync = codex._client._sync
        previous = sync._approval_handler

        def dispatch(method, params):
            if method != "item/tool/call":
                return previous(method, params)
            return asyncio.run_coroutine_threadsafe(self._tool_call(codex, params), loop).result()

        sync._approval_handler = dispatch

    async def _tool_call(self, codex, params):
        """Never authorize a callback by thread ID alone, including during turn/start."""
        try:
            state = self._threads.get(params.get("threadId"))
            if (
                codex is not self._codex
                or state is None
                or not state.turn_id
                or state.turn_id != params.get("turnId")
                or state.completion is None
                or state.completion.done()
            ):
                raise ValueError("No active Codex turn for this tool call")
            job = state.jobs[params["tool"]]
            task = asyncio.current_task()
            assert task is not None
            state.callbacks.add(task)
            try:
                result = await job.invoke(params["arguments"])
            except asyncio.CancelledError:
                # The synchronous SDK reader must receive a reply to resume reading.
                raise ValueError("Codex turn cancelled") from None
            finally:
                state.callbacks.discard(task)
            if not result.success:
                raise ValueError(tool_content(result)[0])
            value, images = tool_content(result)
            items = [{"type": "inputText", "text": value}] if value is not None else []
            items.extend({"type": "inputImage", "imageUrl": item["image_url"]} for item in images)
            return {"success": True, "contentItems": items}
        except Exception as exc:
            return {"success": False, "contentItems": [{"type": "inputText", "text": str(exc)}]}

    def _clear_threads(self):
        self._threads.clear()

    @staticmethod
    async def _loaded_threads(codex):
        """Read all pages of the server's loaded thread IDs."""
        from openai_codex.generated.v2_all import ThreadLoadedListResponse

        loaded: set[str] = set()
        cursor = None
        while True:
            page = await codex._client.request(  # pylint: disable=protected-access
                "thread/loaded/list",
                {"cursor": cursor},
                response_model=ThreadLoadedListResponse,
            )
            loaded.update(page.data)
            cursor = page.next_cursor
            if not cursor:
                break
        return loaded

    async def _prune_threads(self, codex: AsyncCodex) -> None:
        """Drop idle metadata once the server confirms the thread has unloaded."""
        candidates = {key: (state, state.revision) for key, state in self._threads.items() if not state.users}
        if not candidates:
            return
        try:
            loaded = await self._loaded_threads(codex)
        except Exception as exc:
            self.logger.warning(f"Failed to list loaded Codex threads: {exc}")
            return
        for key, (state, revision) in candidates.items():
            if key not in loaded and not state.users and state.revision == revision and self._threads.get(key) is state:
                self._threads.pop(key)

    async def wait_idle(self, thread: AsyncThread) -> None:
        """Keep the thread lock through turn cancellation."""
        state = self._threads[thread.id]
        if state.completion is not None:
            await asyncio.shield(state.completion)
            state.completion = None
        async with asyncio.timeout(30):
            while (await thread.read()).thread.status.root.type == "active":
                await asyncio.sleep(0.05)

    @asynccontextmanager
    async def _operation(self, thread: AsyncThread) -> AsyncIterator[None]:
        """Track a shielded dispatch; clear its barrier if the SDK rejects the request."""
        state = self._threads[thread.id]
        state.operation_started = False
        state.completion = asyncio.get_running_loop().create_future()
        state.completion.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
        try:
            yield
        except BaseException:
            state.completion.cancel()
            state.completion = None
            raise

    async def token_usage(self, thread_id: str) -> TokenUsage:
        """Read the pre-turn baseline under the conversation lease, recovering it after restart."""
        from .rollout_records import read_token_usage

        state = self._threads[thread_id]
        if state.token_usage is None:
            path = await self._read_session_path(thread_id)
            state.token_usage = await asyncio.to_thread(read_token_usage, path, thread_id) if path else TokenUsage()
        return state.token_usage

    def update_token_usage(self, thread_id: str, total: TokenUsage) -> TokenUsage:
        """Keep cumulative provider counters monotonic across wrappers and duplicate notifications."""
        state = self._threads[thread_id]
        previous = state.token_usage or TokenUsage()
        state.token_usage = TokenUsage(
            input_tokens=max(previous.input_tokens, total.input_tokens),
            output_tokens=max(previous.output_tokens, total.output_tokens),
        )
        return state.token_usage

    @asynccontextmanager
    async def turn(
        self, thread: AsyncThread, inputs: Any, *, output_schema: dict[str, Any] | None = None
    ) -> AsyncIterator[AsyncTurnHandle]:
        """Grant callbacks only after dispatch, then revoke them before interrupting."""
        state = self._threads[thread.id]
        # Keep the handle even if finish_cleanup propagates cancellation after dispatch.
        dispatched: AsyncTurnHandle | None = None

        async def dispatch() -> AsyncTurnHandle:
            nonlocal dispatched
            async with self._operation(thread):
                dispatched = await thread.turn(inputs, **{**state.turn_options, "output_schema": output_schema})
                state.pending = None
                state.pending_instructions = None
                return dispatched

        try:
            turn = await finish_cleanup(dispatch())
            state.turn_id = turn.id
            try:
                yield turn
            finally:
                state.turn_id = None
                for task in state.callbacks:
                    task.cancel()
        except BaseException:
            if dispatched is not None:
                try:
                    await finish_cleanup(dispatched.interrupt())
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    self.logger.warning(f"Failed to interrupt Codex turn {dispatched.id}: {exc}")
            raise

    @asynccontextmanager
    async def _fork_source(self, thread_id: str) -> AsyncIterator[_ThreadState]:
        """Pin the source state while native fork captures a snapshot, without blocking its turn."""
        source = self._threads.setdefault(thread_id, _ThreadState())
        source.users += 1
        source.revision += 1
        try:
            yield source
        finally:
            source.users -= 1

    @staticmethod
    async def _unsubscribe(codex, thread_id):
        """Release this client's native thread subscription."""
        from openai_codex.generated.v2_all import ThreadUnsubscribeResponse

        await codex._client.request(  # pylint: disable=protected-access
            "thread/unsubscribe",
            {"threadId": thread_id},
            response_model=ThreadUnsubscribeResponse,
        )

    async def _check_tools(self, thread_id, state, declarations):
        # Codex pins dynamic tools at thread creation. Rebinding different jobs
        # would leave the model calling tools that the dispatcher cannot serve.
        # Live threads can be ephemeral. After a restart, use Codex's own header.
        original = state.declarations
        if original is None:
            path = await self._read_session_path(thread_id)
            if path is None:
                raise ValueError("Cannot verify Codex tools without session metadata")
            original = await asyncio.to_thread(saved_dynamic_tools, path, thread_id)
        if original != declarations:
            raise ValueError("Codex session tools differ from the current configuration. Start a new session.")

    @staticmethod
    async def _new_thread(codex, options, declarations):
        if not declarations:
            return await codex.thread_start(**options)
        from openai_codex import AsyncThread
        from openai_codex._approval_mode import _approval_mode_settings
        from openai_codex._sandbox import _sandbox_mode
        from openai_codex.generated.v2_all import ThreadStartParams, ThreadStartResponse

        options = dict(options)
        options["approval_policy"], options["approvals_reviewer"] = _approval_mode_settings(
            options.pop("approval_mode", None)
        )
        options["sandbox"] = _sandbox_mode(options.get("sandbox"))
        params = ThreadStartParams.model_validate(options).model_dump(mode="json", by_alias=True, exclude_none=True)
        params["dynamicTools"] = declarations
        result = await codex._client.request("thread/start", params, response_model=ThreadStartResponse)
        return AsyncThread(codex, result.thread.id)

    @staticmethod
    async def _resume(codex, thread_id, options):
        """Retry only native setup errors that precede submission of a turn."""
        from openai_codex import InvalidRequestError

        deadline = monotonic() + 3
        options = {"include_turns": False, **options}
        transient = {
            f"thread {thread_id} is closing; retry thread/resume after the thread is closed",
            f"invalid paginated history lineage for {thread_id}: missing source rollout",
        }
        while True:
            try:
                return await codex.thread_resume(thread_id, **options)
            except InvalidRequestError as exc:
                if exc.code != -32600 or exc.message not in transient or monotonic() >= deadline:
                    raise
                await asyncio.sleep(0.1)

    @asynccontextmanager
    async def thread(
        self,
        thread_id: str = "",
        *,
        fork: bool = False,
        options: dict[str, Any] | None = None,
        native_tools: bool = True,
        turn_options: dict[str, Any] | None = None,
        jobs: Sequence[BoundTool] | None = None,
        keep_empty: bool = False,
    ) -> AsyncIterator[AsyncThread]:
        """Serialize one conversation while allowing independent conversations to run concurrently."""
        from openai_codex import TransportClosedError

        if thread_id:
            await self._check_owner(thread_id)
        declarations = None
        bound_jobs: dict[str, BoundTool] = {}
        if jobs is not None:
            self.validate_job_tools(jobs)
            declarations, bound_jobs = bind_dynamic_tools(jobs)

        await self.start()
        self._active += 1
        self._idle.clear()
        state = None
        thread = None
        codex = None
        try:
            started = monotonic()
            codex = await self._get_client()
            await self._prune_threads(codex)
            state = self._threads.setdefault(thread_id, _ThreadState()) if thread_id and not fork else _ThreadState()
            state.users += 1
            state.revision += 1
            async with state.lock:
                async with self._fork_source(thread_id) if fork else nullcontext(None) as source:
                    options = deepcopy(options or {})
                    if not native_tools and state.pending is None:
                        options["config"] = await job_tools_only_config(
                            codex,
                            self.session_path,
                            self.settings.codex_bin,
                            options.get("cwd"),
                            options.get("config") or {},
                        )
                    prepared_turn_options = dict(state.turn_options)
                    prepared_turn_options.update(turn_options or {})
                    acquired = monotonic()
                    if thread_id and declarations is not None:
                        await self._check_tools(thread_id, source or state, declarations)
                    bound = monotonic()
                    if source is not None:
                        # An empty live thread can be ephemeral and have no rollout to fork.
                        # Start the child with the parent's instructions in that case.
                        if source.pending is not None and not source.pending_has_history:
                            options.pop("include_turns", None)
                            options["base_instructions"] = source.pending_instructions
                            thread = await self._new_thread(codex, options, declarations)
                            state.token_usage = TokenUsage()
                        else:
                            state.token_usage = await self.token_usage(thread_id)
                            thread = await codex.thread_fork(thread_id, **options)
                            state.pending_has_history = True
                    elif state.pending is not None:
                        # Reusing a live handle skips thread/resume, so it cannot apply a new native tool policy.
                        if jobs is not None and state.pending_native_tools != native_tools:
                            raise ValueError("Cannot change native_tools on a live Codex thread. Start a new session.")
                        thread = state.pending
                    elif thread_id:
                        thread = await self._resume(codex, thread_id, options)
                    else:
                        thread = await self._new_thread(codex, options, declarations)
                        state.token_usage = TokenUsage()
                    if not thread_id or fork:
                        state.ephemeral = bool(options.get("ephemeral"))
                    if keep_empty and (not thread_id or fork):
                        # Ephemeral forks have no rollout to resume after an unsubscribe.
                        state.pending = thread
                        state.pending_native_tools = native_tools
                        state.pending_instructions = options.get("base_instructions")
                    if jobs is not None:
                        state.declarations = declarations
                    state.turn_options = prepared_turn_options
                self._threads[thread.id] = state
                if thread_id and not fork:
                    await self.wait_idle(thread)
                self.logger.debug(
                    f"Codex thread={thread.id} acquire_ms={(acquired - started) * 1000:.0f} "
                    f"tools_ms={(bound - acquired) * 1000:.0f} open_ms={(monotonic() - bound) * 1000:.0f}",
                )
                try:
                    if not thread_id or fork:
                        owner = SessionOwner(self)
                        if state.ephemeral:
                            state.ephemeral_owner = owner.key
                        else:
                            try:
                                await owner.check(thread.id, create=True)
                            except BaseException:
                                # A failed ownership claim must not leave a pending subscription.
                                state.pending = None
                                raise
                    state.jobs = bound_jobs
                    yield thread
                    if keep_empty and state.pending is thread and not state.ephemeral:
                        # Flush the native rollout before returning an explicitly created session.
                        await thread.read(include_turns=True)
                finally:
                    state.jobs = {}
                    # Interrupt acknowledgement alone does not mean that tool execution stopped.
                    error = sys.exception()
                    if error is not None and state.pending is None:
                        # A paused/closed consumer can miss usage emitted by native completion.
                        # Recover from the persisted rollout before the next turn starts.
                        state.token_usage = None

                    async def cleanup():
                        try:
                            async with asyncio.timeout(30 if error is not None else None):
                                await self.wait_idle(thread)
                        except Exception as exc:
                            if isinstance(exc, TransportClosedError) and self._codex is codex:
                                self._failed = True
                            if error is None:
                                raise
                            self.logger.warning(f"Failed to wait for Codex thread {thread.id}: {exc}")
                        else:
                            try:
                                if state.pending is None:
                                    await self._unsubscribe(codex, thread.id)
                            except Exception as exc:
                                self.logger.warning(f"Failed to unsubscribe Codex thread {thread.id}: {exc}")

                    await finish_cleanup(cleanup())
        except TransportClosedError:
            if codex is not None and self._codex is codex:
                self._failed = True
            raise
        finally:
            if state is not None:
                state.users -= 1
            self._active -= 1
            if not self._active:
                self._idle.set()

    async def _close(self) -> None:
        await self._idle.wait()
        try:
            await self._close_client()
        finally:
            self._codex = None
            # BaseComponent releases the owned child after this hook.
            self._context_server = None
            self._failed = False
            self._clear_threads()
