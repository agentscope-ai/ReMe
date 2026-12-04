"""Application-owned Codex process, concurrent sessions, and local job tools."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext, suppress
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from time import monotonic
from typing import Any, TYPE_CHECKING

from .base_codex_app_server import BaseCodexAppServer
from ...core.registry import R
from ...constants import normalize_connect_host
from ...utils.async_utils import complete_in_thread, finish_cleanup
from ...schema import SessionMessage, SessionSnapshot, SessionStatus, TokenUsage

if TYPE_CHECKING:
    from openai_codex import AsyncCodex, AsyncThread, CodexConfig


@dataclass
class _ThreadState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    append_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    appends: dict[str, SessionMessage] = field(default_factory=dict)
    users: int = 0
    revision: int = 0
    binding: dict[str, Any] | None = None
    token: str | None = None
    completion: asyncio.Future[None] | None = None
    operation_started: bool = False
    token_usage: TokenUsage | None = None
    pending: AsyncThread | None = None
    pending_has_history: bool = False
    history_observed: bool = False
    initializing: bool = False
    ephemeral: bool = False
    turn_options: dict[str, Any] = field(default_factory=dict)


@R.register("sdk")
class SdkCodexAppServer(BaseCodexAppServer):
    """Share one SDK client across wrappers with the same account and launch settings."""

    def __init__(
        self,
        auth_mode: str = "auto",
        api_key: str = "",
        base_url: str = "",
        supports_websockets: bool = False,
        codex_home: str | Path | None = None,
        codex_bin: str | None = None,
        config_overrides: list[str] | tuple[str, ...] = (),
        model_catalog: dict[str, Any] | None = None,
        cwd: str | Path | None = None,
        experimental_api: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(codex_home=codex_home, **kwargs)
        if auth_mode not in {"auto", "api_key", "oauth"}:
            raise ValueError("auth_mode must be one of: auto, api_key, oauth")
        self._auth_mode = auth_mode
        self._api_key = api_key
        self._base_url = base_url
        self._supports_websockets = supports_websockets
        self._codex_bin = codex_bin
        self._config_overrides = tuple(config_overrides)
        self._model_catalog = model_catalog
        self._cwd = cwd
        self._experimental_api = experimental_api
        self._history_store = None
        self._codex: AsyncCodex | None = None
        self._notifications: asyncio.Task | None = None
        self._client_lock = asyncio.Lock()
        self._threads: dict[str, _ThreadState] = {}
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._failed = False
        self._http_url: str | None = None

    def bind_history_store(self, store):
        """Attach a deployment-owned checkpoint store before Application startup."""
        if self.is_started:
            raise RuntimeError("Bind the Codex history store before startup")
        self._history_store = store

    async def _start(self):
        if self._history_store is not None:
            restored = await complete_in_thread(self._history_store.start)
            if restored:
                await self._reindex_restored_threads(restored)
                await complete_in_thread(self._history_store.finish_restore)
                self.logger.info(f"Restored native Codex history indexes for {len(restored)} sessions")

    async def _reindex_restored_threads(self, restored):
        """Resume without inference to rebuild Codex's paginated turn and item indexes."""
        codex = await self._get_client()
        # Persisted jobs belong to the previous process. Normal leases rebind tools before inference.
        config = {"mcp_servers": {"reme_jobs": {"url": "http://127.0.0.1", "enabled": False}}}
        for identifier, archived in restored:
            if archived:
                await codex.thread_unarchive(identifier)
            await self._resume(codex, identifier, {"config": config})
            if archived:
                # Archive owns the native shutdown. Keep the resumed thread loaded until it runs.
                await codex.thread_archive(identifier)
            else:
                await self._unsubscribe(codex, identifier)

    async def confirm_history(self, session_id, *, message_id=None, turn_id=None, creating=False):
        if self._history_store is None:
            return
        state = self._threads.get(session_id)
        if state is not None and state.ephemeral:
            return
        path = await self.get_session_path(session_id)
        if creating and (path is None or not path.exists()):
            # Paginated thread/read flushes its metadata even on servers without turns/list.
            from openai_codex.errors import MethodNotFoundError

            codex = await self._get_client()
            try:
                await codex._client.thread_read(session_id, include_turns=True)  # pylint: disable=protected-access
            except MethodNotFoundError as error:
                if error.message != "list_turns is not supported yet":
                    raise
            path = await self.get_session_path(session_id)
        if path is None:
            raise RuntimeError(f"Missing native rollout for checkpoint: {session_id}")
        await complete_in_thread(self._history_store.confirm, path, session_id, message_id=message_id, turn_id=turn_id)

    def _session_file_path(self, thread: Any) -> Path | None:
        """Validate a native path without requiring its file to exist yet."""
        if not (raw_path := getattr(thread, "path", None)):
            return None
        path = Path(raw_path).resolve()
        if not path.is_relative_to(self.session_path.resolve()):
            raise ValueError("Codex session path is outside its configured home")
        return path

    @asynccontextmanager
    async def _session_client(self) -> AsyncIterator[AsyncCodex]:
        """Keep status/history RPCs under lifecycle ownership without taking the turn lock."""
        await self.start()
        self._active += 1
        self._idle.clear()
        try:
            yield await self._get_client()
        finally:
            self._active -= 1
            if not self._active:
                self._idle.set()

    async def release_session(self, session_id: str) -> None:
        """Unsubscribe a superseded empty thread without deleting any session files."""
        state = self._threads.get(session_id)
        if state is not None and state.pending is not None:
            async with self.thread(session_id):
                state.pending = None

    async def get_session_status(self, session_id: str) -> SessionStatus:
        """Inspect a thread without resuming it or waiting for an active turn."""
        from ._session_history import session_status, validate_identifier

        validate_identifier(session_id)
        async with self._session_client() as codex:
            thread = await self._read_thread(codex, session_id)
            return session_status(thread) if thread is not None else self._initial_status(session_id)

    def _initial_status(self, session_id):
        completion = self._threads[session_id].completion
        return SessionStatus(
            session_id=session_id,
            status="active" if completion is not None and not completion.done() else "idle",
        )

    @staticmethod
    async def _read_native_thread(codex, session_id, include_turns):
        """A completed first turn can briefly be invisible to native thread/read."""
        from openai_codex import InvalidRequestError
        from ...schema.agent_session import SessionHistoryUnavailable

        not_ready = (
            f"thread {session_id} is not materialized yet; includeTurns is unavailable before first user message"
        )
        deadline = monotonic() + 3
        while True:
            try:
                response = await codex._client.thread_read(  # pylint: disable=protected-access
                    session_id,
                    include_turns=include_turns,
                )
                return response.thread
            except InvalidRequestError as exc:
                if not include_turns or exc.code != -32600 or exc.message != not_ready:
                    raise
                if monotonic() >= deadline:
                    raise SessionHistoryUnavailable(session_id, exc.message) from exc
                await asyncio.sleep(0.1)

    async def _read_thread(self, codex, session_id, *, include_turns=False):
        """A newly started thread can be observed before its first metadata write completes."""
        from openai_codex import InternalRpcError, InvalidRequestError
        from ...schema.agent_session import SessionHistoryUnavailable

        state = self._threads.get(session_id)
        try:
            thread = await self._read_native_thread(codex, session_id, include_turns)
            if state and include_turns and getattr(thread, "turns", None):
                state.history_observed = True
            return thread
        except (InvalidRequestError, InternalRpcError) as exc:
            fresh = state and state.initializing and not (state.history_observed or state.pending_has_history)
            message = exc.message
            if isinstance(exc, InvalidRequestError):
                unavailable = (
                    exc.code == -32600
                    and message == f"invalid paginated history lineage for {session_id}: missing source rollout"
                )
            else:
                if fresh and "rollout at " in message and message.endswith(" is empty"):
                    return None
                unavailable = (
                    exc.code == -32603
                    and "failed to read session metadata " in message
                    and message.endswith(f"-{session_id}.jsonl: No such file or directory (os error 2)")
                )
            if not unavailable:
                raise
            if fresh:
                return None
            raise SessionHistoryUnavailable(session_id, message) from exc

    @asynccontextmanager
    async def append_lease(self, session_id: str) -> AsyncIterator[dict[str, SessionMessage]]:
        """Own pending append receipts without taking the generation lock."""
        from ._session_history import validate_identifier

        validate_identifier(session_id)
        async with self._session_client():
            state = self._threads.setdefault(session_id, _ThreadState())
            state.users += 1
            state.revision += 1
            try:
                async with state.append_lock:
                    yield state.appends
            finally:
                state.users -= 1

    async def inject_items(self, session_id: str, items: list[dict[str, Any]]) -> None:
        """Use the native queue for active turns; this call starts no model turn."""
        from ._session_history import validate_identifier
        from openai_codex.generated.v2_all import ThreadInjectItemsResponse

        validate_identifier(session_id)
        async with self._session_client() as codex:
            await codex._client.request(  # pylint: disable=protected-access
                "thread/inject_items",
                {"threadId": session_id, "items": items},
                response_model=ThreadInjectItemsResponse,
            )

    async def get_session_path(self, session_id: str) -> Path | None:
        """Read only native metadata; the reported file may not have been created yet."""
        from ._session_history import validate_identifier

        validate_identifier(session_id)
        async with self._session_client() as codex:
            thread = await self._read_thread(codex, session_id)
            return self._session_file_path(thread) if thread is not None else None

    async def session_exists(self, session_id: str) -> bool:
        """Distinguish a live empty thread from missing durable native history."""
        state = self._threads.get(session_id)
        if state is not None and (state.pending is not None or state.initializing):
            return True
        try:
            path = await self.get_session_path(session_id)
        except Exception as exc:
            missing = (
                "thread not found",
                "thread not loaded",
                "no rollout found",
                "session not found",
                "unknown thread",
            )
            if isinstance(exc, FileNotFoundError) or any(text in str(exc).lower() for text in missing):
                return False
            raise
        return path is not None and await asyncio.to_thread(path.is_file)

    async def read_session(self, session_id: str) -> SessionSnapshot:
        """Project public native history."""
        from . import _session_history as history

        history.validate_identifier(session_id)
        async with self._session_client() as codex:
            state = self._threads.get(session_id)
            thread = await self._read_thread(
                codex,
                session_id,
                # Ephemeral threads retain model context but reject includeTurns in native thread/read.
                include_turns=state is None
                or (not state.ephemeral and (state.pending is None or state.pending_has_history)),
            )
            if thread is None:
                return SessionSnapshot(session_id=session_id, state=self._initial_status(session_id))
            snapshot = history.session_snapshot(thread)
            session_file = self._session_file_path(thread)
            snapshot.path = str(session_file) if session_file is not None else None
            return snapshot

    def _client_config(self) -> CodexConfig:
        from openai_codex import CodexConfig

        environment = dict(self.app_context.app_config.environment) if self.app_context else {}
        environment["CODEX_HOME"] = str(self.session_path)
        # Release unsubscribed threads promptly so the next turn can bind its own tools.
        overrides = ["thread_unload_delay_secs=0", *self._config_overrides]
        api_login = self._auth_mode != "oauth" and bool(self._api_key)
        if self._auth_mode == "api_key" and not api_login:
            raise ValueError("auth_mode='api_key' requires a non-empty API key")
        self.session_path.mkdir(parents=True, exist_ok=True)
        if self._model_catalog is not None:
            if any(option.partition("=")[0].strip() == "model_catalog_json" for option in overrides):
                raise ValueError("Configure either model_catalog or config_overrides.model_catalog_json, not both")
            catalog_path = self.session_path / "reme-model-catalog.json"
            catalog_path.write_text(json.dumps(self._model_catalog, ensure_ascii=False), encoding="utf-8")
            overrides.append(f"model_catalog_json={json.dumps(str(catalog_path))}")
        if api_login and not any(
            option.partition("=")[0].strip() == "cli_auth_credentials_store" for option in overrides
        ):
            overrides.append('cli_auth_credentials_store="ephemeral"')
        if api_login and self._base_url:
            # Custom endpoints must not inherit the built-in OpenAI provider's WebSocket capability.
            overrides = [
                'model_provider="reme"',
                'model_providers.reme.name="ReMe API"',
                f"model_providers.reme.base_url={json.dumps(self._base_url)}",
                'model_providers.reme.wire_api="responses"',
                "model_providers.reme.requires_openai_auth=true",
                f"model_providers.reme.supports_websockets={json.dumps(self._supports_websockets)}",
                *overrides,
            ]
        overrides.append(f"forced_login_method={json.dumps('api' if api_login else 'chatgpt')}")
        cwd = Path(self._cwd).expanduser() if self._cwd else self.workspace_path
        if not cwd.is_absolute():
            cwd = self.workspace_path / cwd
        return CodexConfig(
            codex_bin=self._codex_bin,
            config_overrides=tuple(overrides),
            cwd=str(cwd),
            env=environment,
            client_name="reme",
            client_title="ReMe",
            experimental_api=self._experimental_api,
        )

    async def _get_client(self) -> AsyncCodex:
        from openai_codex import AsyncCodex

        async with self._client_lock:
            if self._failed:
                if self._active > 1:
                    raise RuntimeError("Codex disconnected; wait for its active requests to finish before reconnecting")
                await self._close_client()
                self._threads.clear()
                self.jobs_mcp.scopes.clear()
                self._failed = False
            if self._codex is None:
                codex = AsyncCodex(self._client_config())
                try:
                    if self._auth_mode != "oauth" and self._api_key:
                        await codex.login_api_key(self._api_key)
                    elif (await codex.account()).account is None:
                        raise RuntimeError(f"No ChatGPT OAuth login found in CODEX_HOME: {self.session_path}")
                except BaseException:
                    await codex.close()
                    raise
                self._codex = codex
                self._notifications = asyncio.create_task(self._watch_notifications(codex))
            return self._codex

    async def _watch_notifications(self, codex: AsyncCodex) -> None:
        """Route SDK status events to the operation that owns each conversation."""
        try:
            while self._codex is codex:
                event = await codex._client.next_notification()  # pylint: disable=protected-access
                if event.method != "thread/status/changed":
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

    async def _mcp_url(self) -> str:
        from ..service.http_service import HttpService

        service = self.app_context.service if self.app_context else None
        if (
            isinstance(service, HttpService)
            and service.service is not None
            and any(getattr(route, "endpoint", None) is self.jobs_mcp for route in service.service.routes)
        ):
            if self._http_url is None:
                host = normalize_connect_host(service.host)
                # Background jobs can run before uvicorn finishes binding the main listener.
                async with asyncio.timeout(30):
                    while True:
                        try:
                            _, writer = await asyncio.open_connection(host, service.port)
                        except OSError:
                            await asyncio.sleep(0.01)
                        else:
                            writer.close()
                            await writer.wait_closed()
                            break
                authority = f"[{host}]" if ":" in host else host
                self._http_url = f"http://{authority}:{service.port}{self.jobs_mcp.path}"
            return self._http_url
        return await self.jobs_mcp.listen()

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
        """Revoke idle tool bindings only after the server confirms their threads unloaded."""
        candidates = {
            key: (state, state.revision)
            for key, state in self._threads.items()
            if not state.users and not state.appends
        }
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
                self.jobs_mcp.scopes.pop(state.token, None)

    async def wait_idle(self, thread: AsyncThread) -> None:
        """Keep the thread lock through cancellation or asynchronous compaction."""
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
        except Exception:
            state.completion.cancel()
            state.completion = None
            raise

    async def token_usage(self, thread_id: str) -> TokenUsage:
        """Read the pre-turn baseline under the conversation lease, recovering it after restart."""
        from ._session_history import read_token_usage

        state = self._threads[thread_id]
        if state.token_usage is None:
            codex = await self._get_client()
            view = (await codex._client.thread_read(thread_id)).thread  # pylint: disable=protected-access
            state.token_usage = await asyncio.to_thread(read_token_usage, view, self.session_path)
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

    async def turn(self, thread: AsyncThread, inputs: Any, *, output_schema: dict[str, Any] | None = None):
        """Start a normal SDK turn with completion tracking owned by this server."""
        turn = None

        async def dispatch():
            nonlocal turn
            state = self._threads[thread.id]
            async with self._operation(thread):
                turn = await thread.turn(inputs, **{**state.turn_options, "output_schema": output_schema})
                state.pending = None

        try:
            await finish_cleanup(dispatch())
        except asyncio.CancelledError:
            if turn is not None:
                try:
                    await finish_cleanup(turn.interrupt())
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    self.logger.warning(f"Failed to interrupt Codex turn {turn.id}: {exc}")
            raise
        return turn

    async def compact(self, thread: AsyncThread) -> None:
        """Enqueue native compaction; the thread lease waits for its completion event."""

        async def dispatch():
            async with self._operation(thread):
                await thread.compact()

        self._threads[thread.id].token_usage = None
        await finish_cleanup(dispatch())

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

    async def _bind_tools(
        self,
        codex,
        thread_id,
        state,
        options,
        jobs,
        injected,
        startup_timeout,
        tool_timeout,
        capability_instructions,
    ):
        """Prepare transport credentials without committing the thread's effective settings."""
        self.validate_job_tools(jobs)
        if jobs is None:
            return options, state.binding, state.token
        injected = json.loads(json.dumps(injected or {}))
        config = dict(options.get("config") or {})
        sandbox = options.get("sandbox")
        previous = state.binding or {}
        workspace_write = {k: v for k, v in config.items() if k.partition(".")[0] == "sandbox_workspace_write"}
        if sandbox is None and not workspace_write:
            workspace_write = previous.get("workspace_write", {})
        binding = {
            "jobs": [job.name for job in jobs],
            "injected": injected,
            "instructions": capability_instructions,
            "sandbox": sandbox or previous.get("sandbox"),
            "workspace_write": workspace_write,
        }
        # A loaded thread can ignore resume overrides. Rebind its sandbox with its tools
        # before inference, so the turn inherits Codex's complete filesystem and network policy.
        if thread_id and previous != binding and (previous or sandbox or workspace_write):
            if state.pending is not None and not state.ephemeral:
                # Unsubscribing lets Codex persist an empty durable thread before it is resumed.
                async def release_pending():
                    await self._unsubscribe(codex, thread_id)
                    state.pending = None

                await finish_cleanup(release_pending())
            deadline = monotonic() + 3
            while state.pending is not None or thread_id in await self._loaded_threads(codex):
                if state.pending is not None or monotonic() >= deadline:
                    raise ValueError(
                        "Tool bindings, capability instructions and sandbox cannot change on a loaded thread",
                    )
                await asyncio.sleep(0.1)
            self.jobs_mcp.scopes.pop(state.token, None)
            state.binding = state.token = None
        servers = dict(config.get("mcp_servers") or {})
        if "reme_jobs" in servers:
            raise ValueError("mcp_servers.reme_jobs is reserved for ReMe job tools")
        servers["reme_jobs"] = {"url": "http://127.0.0.1", "enabled": False}
        token = state.token
        if jobs:
            url = await self._mcp_url()
            if token is None:
                token = self.jobs_mcp.register(jobs, injected)
            servers["reme_jobs"] = {
                "url": url,
                "http_headers": {"Authorization": f"Bearer {token}"},
                "required": True,
                "enabled_tools": [job.name for job in jobs],
                "tools": {job.name: {"approval_mode": "approve"} for job in jobs},
                "startup_timeout_sec": startup_timeout,
                "tool_timeout_sec": tool_timeout,
            }
        return {**options, "config": {**config, "mcp_servers": servers}}, binding, token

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
        turn_options: dict[str, Any] | None = None,
        jobs: list[Any] | None = None,
        capability_instructions: str = "",
        injected: dict[str, Any] | None = None,
        mcp_startup_timeout: float = 30,
        mcp_tool_timeout: float = 300,
        keep_empty: bool = False,
    ) -> AsyncIterator[AsyncThread]:
        """Serialize one conversation while allowing independent conversations to run concurrently."""
        from openai_codex import TransportClosedError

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
                    if source and source.binding and options.get("sandbox") is None:
                        # An empty source may require thread_start, which has no native parent to inherit from.
                        options["sandbox"] = source.binding["sandbox"]
                        options["config"] = {**source.binding["workspace_write"], **(options.get("config") or {})}
                    prepared_turn_options = dict(state.turn_options)
                    prepared_turn_options.update(turn_options or {})
                    acquired = monotonic()
                    options, binding, token = await self._bind_tools(
                        codex,
                        "" if fork else thread_id,
                        state,
                        options,
                        jobs,
                        injected,
                        mcp_startup_timeout,
                        mcp_tool_timeout,
                        capability_instructions,
                    )
                    bound = monotonic()
                    try:
                        if fork:
                            # Native fork requires a rollout, which an unstarted live thread may not have yet.
                            source_path = (
                                await self.get_session_path(thread_id)
                                if source.pending is not None and not source.pending_has_history
                                else None
                            )
                            empty = (
                                source.pending is not None
                                and not source.pending_has_history
                                and (source_path is None or not await asyncio.to_thread(source_path.exists))
                            )
                            if empty:
                                options.pop("include_turns", None)
                                thread = await codex.thread_start(**options)
                                state.initializing = True
                                state.token_usage = TokenUsage()
                            else:
                                state.token_usage = await self.token_usage(thread_id)
                                thread = await codex.thread_fork(thread_id, **options)
                                state.pending_has_history = True
                        elif state.pending is not None:
                            thread = state.pending
                        elif thread_id:
                            thread = await self._resume(codex, thread_id, options)
                        else:
                            thread = await codex.thread_start(**options)
                            state.initializing = True
                            state.token_usage = TokenUsage()
                        if not thread_id or fork:
                            state.ephemeral = bool(options.get("ephemeral"))
                        if keep_empty and (not thread_id or fork):
                            # Ephemeral forks have no rollout to resume after an unsubscribe.
                            state.pending = thread
                    except BaseException:
                        if token != state.token:
                            self.jobs_mcp.scopes.pop(token, None)
                        raise
                    state.turn_options = prepared_turn_options
                    state.binding, state.token = binding, token
                self._threads[thread.id] = state
                if thread_id and not fork:
                    await self.wait_idle(thread)
                self.logger.debug(
                    f"Codex thread={thread.id} acquire_ms={(acquired - started) * 1000:.0f} "
                    f"tools_ms={(bound - acquired) * 1000:.0f} open_ms={(monotonic() - bound) * 1000:.0f}",
                )
                try:
                    yield thread
                finally:
                    if state.pending is None:
                        state.initializing = False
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
            self._failed = False
            self._http_url = None
            self._threads.clear()
            if self._history_store is not None:
                await complete_in_thread(self._history_store.close)
            await self.jobs_mcp.close()
