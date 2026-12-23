"""Application-owned Codex process, concurrent sessions, and local job tools."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext, suppress
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any

from ....core.job_scope import invoke_tool, tool_name
from ....core.registry import R
from ....schema import SessionMessage, SessionSnapshot, SessionStatus, TokenUsage
from ....utils.concurrency import finish_cleanup
from ..environment import agent_environment
from .base import BaseCodexAppServer
from .tool_config import dynamic_tools, reme_only_config, saved_dynamic_tools

if TYPE_CHECKING:
    from openai_codex import AsyncCodex, AsyncThread, CodexConfig


@dataclass
class _ThreadState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    append_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    appends: dict[str, SessionMessage] = field(default_factory=dict)
    users: int = 0
    revision: int = 0
    declarations: list[dict] | None = None
    jobs: dict[str, Any] = field(default_factory=dict)
    injected: dict[str, Any] = field(default_factory=dict)
    completion: asyncio.Future[None] | None = None
    operation_started: bool = False
    token_usage: TokenUsage | None = None
    pending: AsyncThread | None = None
    pending_has_history: bool = False
    pending_instructions: str | None = None
    pending_native_tools: bool = False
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
        self._context_server: SdkCodexAppServer | None = None
        self._restored_threads: tuple[tuple[str, bool, bool], ...] = ()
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
        home = self.session_path / "reme-context"
        if any((home / name).is_file() for name in names):
            raise ValueError(f"Context Agent requires a Codex home without AGENTS instructions: {home}")
        if self._context_server is None:
            self._context_server = SdkCodexAppServer(
                app_context=self.app_context,
                auth_mode=self._auth_mode,
                api_key=self._api_key,
                base_url=self._base_url,
                supports_websockets=self._supports_websockets,
                codex_home=home,
                codex_bin=self._codex_bin,
                config_overrides=self._config_overrides,
                model_catalog=self._model_catalog,
                cwd=self._cwd,
                experimental_api=self._experimental_api,
            )
            self._owned.append(self._context_server)
        return self._context_server

    def rebuild_history_on_start(self, threads):
        """Rebuild derived indexes for restored local history before exposing sessions."""
        if self.is_started:
            raise RuntimeError("Schedule Codex history reconstruction before startup")
        self._restored_threads = tuple(threads)

    async def _start(self):
        if self._restored_threads:
            try:
                await self._reindex_restored_threads(self._restored_threads)
            except BaseException:
                await finish_cleanup(self._close_client())
                raise
            self.logger.info(f"Restored native Codex history indexes for {len(self._restored_threads)} sessions")
            self._restored_threads = ()

    async def _reindex_restored_threads(self, restored):
        """Resume without inference to rebuild Codex's paginated turn and item indexes."""
        codex = await self._get_client()
        # Persisted jobs belong to the previous process. Normal leases rebind tools before inference.
        config = {}
        for identifier, archived, restore_archive in restored:
            if archived:
                await codex.thread_unarchive(identifier)
            await self._resume(codex, identifier, {"config": config})
            if restore_archive:
                # Archive owns the native shutdown. Keep the resumed thread loaded until it runs.
                await codex.thread_archive(identifier)
            else:
                await self._unsubscribe(codex, identifier)

    async def _materialize_session(self, codex, thread):
        """Flush the local rollout of an explicitly created native session."""
        from openai_codex.errors import MethodNotFoundError

        path = self._session_file_path(thread)
        if path is not None and path.exists():
            return
        try:
            await self._read_native_thread(codex, thread.id, include_turns=True)
        except MethodNotFoundError as error:
            if error.message != "list_turns is not supported yet":
                raise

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
                state.pending_instructions = None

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

        from ....schema.agent_session import SessionHistoryUnavailable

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

        from ....schema.agent_session import SessionHistoryUnavailable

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
        from openai_codex.generated.v2_all import ThreadInjectItemsResponse

        from ._session_history import validate_identifier

        validate_identifier(session_id)
        async with self._session_client() as codex:
            await codex._client.request(  # pylint: disable=protected-access
                "thread/inject_items",
                {"threadId": session_id, "items": items},
                response_model=ThreadInjectItemsResponse,
            )
            if items and (state := self._threads.get(session_id)) and state.pending is not None:
                state.pending_has_history = True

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

        environment = agent_environment(self.app_context)
        environment["CODEX_HOME"] = str(self.session_path)
        # Release idle native threads promptly while retaining their durable history.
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
                self._clear_threads()
                self._failed = False
            if self._codex is None:
                codex = AsyncCodex(self._client_config())
                self._attach_tool_handler(codex)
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

    def _attach_tool_handler(self, codex):
        # The SDK reads server requests on its transport thread. Execute Jobs on
        # the owning event loop; preserve the SDK's handling of all other methods.
        loop = asyncio.get_running_loop()
        sync = codex._client._sync
        previous = sync._approval_handler

        def dispatch(method, params):
            if method != "item/tool/call":
                return previous(method, params)
            return asyncio.run_coroutine_threadsafe(self._tool_call(params), loop).result()

        sync._approval_handler = dispatch

    async def _tool_call(self, params):

        try:
            state = self._threads[params["threadId"]]
            job = state.jobs[params["tool"]]
            result = await invoke_tool(
                job, params["arguments"], state.injected, {item.name for item in state.jobs.values()}
            )
            if not result.success:
                raise ValueError(str(result.answer))
            value, images = result.tool_content(job.result_kind)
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
                state.pending_instructions = None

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

    async def _check_tools(self, thread_id, state, declarations):
        # Codex pins dynamic tools at thread creation. Rebinding different jobs
        # would leave the model calling tools that the dispatcher cannot serve.
        # Live threads can be ephemeral. After a restart, use Codex's own header.
        original = state.declarations
        if original is None:
            path = await self.get_session_path(thread_id)
            if path is None:
                raise ValueError("Cannot verify Codex tools without session metadata")
            original = await asyncio.to_thread(saved_dynamic_tools, path, thread_id)
        if original != declarations:
            raise ValueError("Codex session tools differ from the current configuration. Start a new session.")

    @staticmethod
    async def _new_thread(codex, options, declarations):
        if not declarations:
            return await codex.thread_start(**options)
        from openai_codex.api import AsyncThread, _approval_mode_settings, _sandbox_mode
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
        jobs: list[Any] | None = None,
        injected: dict[str, Any] | None = None,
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
                    if not native_tools and state.pending is None:
                        options["config"] = await reme_only_config(
                            codex, self.session_path, self._codex_bin, options.get("cwd"), options.get("config") or {}
                        )
                    prepared_turn_options = dict(state.turn_options)
                    prepared_turn_options.update(turn_options or {})
                    acquired = monotonic()
                    self.validate_job_tools(jobs)
                    declarations = None
                    if jobs is not None:
                        declarations = dynamic_tools(jobs, injected or {})
                        if thread_id:
                            await self._check_tools(thread_id, source or state, declarations)
                    bound = monotonic()
                    if fork:
                        # An empty live thread can be ephemeral and have no rollout to fork.
                        # Start the child with the parent's instructions in that case.
                        if source.pending is not None and not source.pending_has_history and not source.appends:
                            options.pop("include_turns", None)
                            options["base_instructions"] = source.pending_instructions
                            thread = await self._new_thread(codex, options, declarations)
                            state.initializing = True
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
                        state.initializing = True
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
                        state.jobs = {tool_name(job.name): job for job in jobs}
                        state.injected = deepcopy(injected or {})
                    state.turn_options = prepared_turn_options
                self._threads[thread.id] = state
                if thread_id and not fork:
                    await self.wait_idle(thread)
                self.logger.debug(
                    f"Codex thread={thread.id} acquire_ms={(acquired - started) * 1000:.0f} "
                    f"tools_ms={(bound - acquired) * 1000:.0f} open_ms={(monotonic() - bound) * 1000:.0f}",
                )
                try:
                    yield thread
                    if keep_empty and state.pending is thread and not state.ephemeral:
                        await self._materialize_session(codex, thread)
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
            self._clear_threads()
