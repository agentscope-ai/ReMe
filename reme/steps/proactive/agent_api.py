"""Service Job adapters and request-owned conversation subscriptions."""

import asyncio
from itertools import islice
from contextlib import aclosing
from time import monotonic

from .base import BaseAgentStep
from .chat.agent import BaseChatAgentStep
from ...schema.agent_session import SessionHistoryUnavailable
from ...components.proactive.outbox import NotificationOutbox
from ...components.proactive.runtime._requests import ForegroundRequestUnavailable
from ...constants import CHAT_AGENT_NAME, PROACTIVE_MESSAGE_ID_PREFIX
from ...core.registry import R
from ...enumeration import ChunkEnum
from ...schema import StreamChunk, SessionSnapshot, SessionStatus
from ...schema.agent_inbox import NotificationRef
from ...schema.agent_view import (
    AgentView,
    AgentSessionView,
    AgentSnapshot,
    AgentUpdate,
    AgentHeartbeat,
    AgentHistoryUnavailable,
    CreateChatSessionRequest,
    ClientActivity,
    AgentRequest,
    AgentSessionRequest,
    AskAgentRequest,
    CancelAgentTurnRequest,
    AgentInboxRequest,
    ListTaskRemindersRequest,
    AgentReminderRequest,
    TaskDocumentRequest,
)
from ...schema.proactive_runtime import validate_agent_name
from ...schema.proactive_trace import merge_traces
from ...utils.agent_transcript import TranscriptProjector, project_messages
from ...utils.async_utils import complete_in_thread
from ...utils.files.path_lock import get_path_lock


class AgentViews:
    """Compose views from resource owners; subscriptions never own model calls."""

    def __init__(self, step):
        self.manager = step.agent_manager
        self.chat = step.agent_runtime

    async def runtime(self, name):
        """Resolve Remy separately from Manager-owned background identities."""
        return self.chat if name == CHAT_AGENT_NAME else await self.manager.resolve(name)

    async def view(self, name, *, runtime=None, definition=None):
        """Compose a public Agent view from each resource owner."""
        agent, _ = await self._inspect(name, runtime or await self.runtime(name), definition)
        return agent

    async def _inspect(self, name, runtime, definition=None, *, history=False, task_session=None):
        if name == CHAT_AGENT_NAME:
            config, agent_type = {}, "chat"
            running = runtime.busy or runtime.notification_worker is not None
            document = {"memory_path": runtime.to_workspace_relative(runtime.memory_path)}
            facts = {
                "error": runtime.error,
                "last_started_at": runtime.last_started_at.isoformat() if runtime.last_started_at else None,
                "last_completed_at": runtime.last_completed_at.isoformat() if runtime.last_completed_at else None,
                "retry_at": runtime.retry_at.isoformat() if runtime.retry_at else None,
            }
        else:
            facts = await runtime.status(definition)
            config = facts["config"]
            agent_type = config["agent_type"]
            running = facts["running"]
            document = {"task_path": facts["task_path"]}
        session_id, snapshot, status, error = None, None, "idle", facts.get("error")
        run_id = facts.get("run_id")
        if runtime.outbox.issues:
            await runtime.outbox.entries()
            error = "; ".join(filter(None, [error, *runtime.outbox.issues.values()]))[:2000]
        try:
            if name != CHAT_AGENT_NAME and history:
                run_id, session_id = task_session or (None, None)
            elif not run_id:
                session = await runtime.current_session()
                session_id = session.session_id if session else None
            else:
                session_id = facts["session_id"]
            if session_id is not None:
                if not await runtime.agent_wrapper.session_exists(session_id):
                    status = "not_loaded"
                    if history:
                        if name == CHAT_AGENT_NAME:
                            raise SessionHistoryUnavailable(session_id, "The current agent cannot open this session")
                        snapshot = SessionSnapshot(
                            session_id=session_id,
                            state=SessionStatus(session_id=session_id, status=status),
                        )
                elif history:
                    snapshot = await runtime.agent_wrapper.read_session(session_id)
                    status = snapshot.state.status
                else:
                    status = (await runtime.agent_wrapper.get_session_status(session_id)).status
        except Exception as exc:
            if history and (session_id is not None or isinstance(exc, SessionHistoryUnavailable)):
                raise
            status, error = "error", str(exc)
        if not history or name == CHAT_AGENT_NAME:
            if running:
                status = "active"
            elif error:
                status = "error"
        return (
            AgentView(
                agent_name=name,
                agent_type=agent_type,
                enabled=config.get("enabled", getattr(runtime, "enabled", True)),
                schedule=config.get("schedule"),
                min_trigger_interval_seconds=config.get("min_trigger_interval_seconds", 0),
                notify_windows=config.get("notify_windows", []),
                status=status,
                session_id=session_id,
                run_id=run_id,
                directory=runtime.to_workspace_relative(runtime.directory),
                pending_events=facts.get("pending_events", 0),
                in_flight_events=facts.get("in_flight_events", 0),
                last_started_at=facts.get("last_started_at"),
                last_completed_at=facts.get("last_completed_at"),
                next_trigger_at=facts.get("next_trigger_at"),
                retry_at=facts.get("retry_at"),
                waiting_reason=facts.get("waiting_reason"),
                waiting_until=facts.get("waiting_until"),
                error=error,
                **document,
            ),
            snapshot,
        )

    async def list(self):
        """Page persisted references without opening a native session."""
        definitions, runtimes, issues = await self.manager.discover()
        items = [(await self.view(CHAT_AGENT_NAME)).model_dump(mode="json")]
        names = sorted(set(definitions) | set(issues))

        async def item(name):
            try:
                if name in issues:
                    raise ValueError(issues[name])
                agent = await self.view(name, runtime=runtimes[name], definition=definitions[name])
            except (OSError, ValueError, RuntimeError) as exc:
                try:
                    validate_agent_name(name)
                    directory = self.manager.files.checked(self.manager.registry.directory / name)
                except ValueError:
                    self.manager.logger.error(f"Invalid task directory {name!r}: {exc}")
                    return None
                agent = AgentView(
                    agent_name=name,
                    agent_type="event",
                    status="error",
                    error=str(exc),
                    directory=self.manager.to_workspace_relative(directory),
                    task_path=self.manager.to_workspace_relative(directory / "TASK.md"),
                )
            return agent.model_dump(mode="json")

        for offset in range(0, len(names), 4):
            batch = await asyncio.gather(*(item(name) for name in names[offset : offset + 4]))
            items.extend(value for value in batch if value is not None)
        return {"items": items, "total": len(items)}

    async def native(self, name, run_id=None):
        """Read the complete transcript for the displayed session."""
        runtime = await self.runtime(name)
        latest = selected = None
        if name != CHAT_AGENT_NAME:
            latest = await runtime.inbox.session_for_run()
            selected = latest
            if run_id is not None and (latest is None or latest[0] != run_id):
                selected = await runtime.inbox.session_for_run(run_id)
        agent, snapshot = await self._inspect(name, runtime, history=True, task_session=selected)
        return {
            "agent": agent.model_dump(mode="json"),
            "session_id": agent.session_id,
            "snapshot": snapshot.model_dump(mode="json") if snapshot else None,
            "latest_task_run_id": latest[0] if latest else None,
        }

    def project(self, runtime, value):
        """Merge native history, live output and portable execution activity."""
        current = runtime.live_turns.overlay(runtime.name, value)
        activities = {}
        candidates = [self.chat, *self.manager.runtimes.values()] if runtime.name == CHAT_AGENT_NAME else [runtime]
        for owner in candidates:
            activity = owner.activity
            if activity is None:
                continue
            if owner is not runtime and owner.worker is None and not owner.execution_lock.locked():
                continue
            if owner is runtime and activity.session_id != current["session_id"] and activity.source != "task":
                continue
            activities[owner.name] = ClientActivity(
                session_id=activity.session_id,
                turn_id=activity.turn_id,
                source=activity.source,
                phase=(
                    "working"
                    if activity.source == "task" and activity.phase == "completed" and owner.active_run is not None
                    else activity.phase
                ),
                tool=activity.tool,
                started_at=activity.started_at.isoformat() if activity.started_at else None,
            )
        return AgentSessionView(
            agent=current["agent"],
            messages=project_messages(
                current["session_id"] or "",
                (current["snapshot"] or {}).get("messages", []),
                notifications=runtime.name == CHAT_AGENT_NAME,
            ),
            activities=activities,
            latest_task_run_id=current["latest_task_run_id"],
        ).model_dump(mode="json")

    async def read(self, name, run_id=None):
        """Return an isolated read-only projection."""
        return self.project(await self.runtime(name), await self.native(name, run_id))

    async def events(self, name, interval=None, heartbeat=15, *, run_id=None):
        """Own a cancellable subscription without starting model execution."""
        runtime = await self.runtime(name)
        wake, listeners = asyncio.Event(), set()
        previous, value, unavailable = {}, None, None
        refresh = None
        last_read, last_emit, epoch = 0, monotonic(), -1
        try:
            while not runtime.closed and not self.manager.closed:
                wake.clear()
                for owner in [runtime, *self.manager.runtimes.values()]:
                    if owner.live_turns not in listeners:
                        owner.live_turns.listeners.add(wake)
                        listeners.add(owner.live_turns)
                if epoch != runtime.live_turns.epoch:
                    if refresh is not None:
                        refresh.cancel()
                        await asyncio.gather(refresh, return_exceptions=True)
                        refresh = None
                    value, unavailable = None, None
                    epoch, last_read = runtime.live_turns.epoch, 0
                if refresh is not None and refresh.done():
                    try:
                        value, unavailable = refresh.result(), None
                        run_id = value["agent"]["run_id"]
                    except SessionHistoryUnavailable as exc:
                        value = None
                        unavailable = AgentHistoryUnavailable(session_id=exc.session_id).model_dump(mode="json")
                    refresh = None
                    last_read = monotonic()
                busy = runtime.activity is not None and runtime.activity.phase not in {
                    "completed",
                    "failed",
                }
                cadence = interval if interval is not None else (1 if busy or runtime.live_turns.turns else 5)
                next_poll = last_read + cadence if last_read else 0
                if refresh is None and monotonic() >= next_poll:
                    selected_run = run_id
                    refresh = asyncio.create_task(
                        runtime.live_turns.history(
                            lambda: self.native(name, selected_run),
                            min(cadence, 1),
                            run_id=selected_run,
                        ),
                    )
                    refresh.add_done_callback(lambda _: wake.set())
                current = self.project(runtime, value) if value is not None else None
                if unavailable and (unavailable != previous or monotonic() - last_emit >= heartbeat):
                    previous, last_emit = unavailable, monotonic()
                    yield unavailable
                elif current is not None and current != previous:
                    old = {message["id"]: message for message in previous.get("messages", [])}
                    ids = [message["id"] for message in current["messages"]]
                    replace = (
                        "agent" not in previous
                        or previous["agent"]["session_id"] != current["agent"]["session_id"]
                        or previous["agent"]["run_id"] != current["agent"]["run_id"]
                        or list(old) != ids[: len(old)]
                    )
                    if replace:
                        yield AgentSnapshot.model_validate(current).model_dump(mode="json")
                    else:
                        changed = [message for message in current["messages"] if message != old.get(message["id"])]
                        yield AgentUpdate.model_validate({**current, "messages": changed}).model_dump(mode="json")
                    previous, last_emit = current, monotonic()
                elif monotonic() - last_emit >= heartbeat:
                    yield AgentHeartbeat().model_dump(mode="json")
                    last_emit = monotonic()
                try:
                    deadline = last_emit + heartbeat
                    if refresh is None:
                        deadline = min(deadline, next_poll)
                    await asyncio.wait_for(wake.wait(), timeout=max(0, deadline - monotonic()))
                except TimeoutError:
                    pass
        finally:
            for listener in listeners:
                listener.listeners.discard(wake)
            if refresh is not None:
                refresh.cancel()
                await asyncio.gather(refresh, return_exceptions=True)

    @staticmethod
    def _chat_message_ids(deliveries):
        values = {}
        for delivery in deliveries:
            if delivery.status in {"sent", "acknowledged"}:
                for identifier in delivery.notification_ids:
                    values.setdefault(identifier, []).append(PROACTIVE_MESSAGE_ID_PREFIX + delivery.message_id)
        return values

    async def reminder(self, reference, *, inbox, chat_message_ids, delivery=None):
        """Join canonical content with sender delivery and receiver processing facts."""
        _, state, receipt = inbox.get(reference.id, (None, None, None))
        item = await self.chat.reminder_item(reference)
        if delivery is None:
            delivery = await NotificationOutbox.read_reference(
                self.manager.files,
                self.manager.registry.directory / reference.source_agent,
                reference.id,
                self.chat.name,
            )
        item["read_at"] = receipt.consume_ts.isoformat() if receipt else None
        item["created_at"] = reference.created_at.isoformat()
        item["delivered_at"] = delivery.delivered_at.isoformat() if delivery and delivery.delivered_at else None
        item["delivery"] = delivery.model_dump(mode="json") if delivery else None
        item["remy_processing"] = {
            "state": state,
            "processed_at": receipt.consume_ts.isoformat() if receipt else None,
        }
        item["trace"] = {
            **merge_traces([reference.trace]),
            "record_paths": [reference.record_path] if reference.record_path else [],
        }
        item["chat_message_ids"] = chat_message_ids.get(reference.id, [])
        item.pop("notification_id", None)
        return item

    async def reminders(self, *, agent_name=None, state="all", offset=0, limit=20):
        """Page reminder views without consuming or claiming references."""
        inbox = await self.chat.inbox.entries()
        if agent_name is None:
            deliveries = [(reference, None) for reference, _, _ in inbox.values()]
        else:
            runtime = await self.manager.resolve(agent_name)
            deliveries = [(row.notification, row) for row in await runtime.outbox.entries()]
        candidates = []
        for ref, delivery in deliveries:
            status = inbox.get(ref.id, (None, "pending", None))[1]
            if state in {"all", status}:
                candidates.append((ref, delivery, status))
        candidates.sort(key=lambda row: (row[0].created_at, row[0].record_path or row[0].id), reverse=True)
        # Keep the total and offsets defined over readable records, including after external edits.
        async with self.chat.reminder_validity_lock:
            valid, errors = await complete_in_thread(self._readable_reminders, candidates)
        total = len(valid)
        chat_ids = self._chat_message_ids(await self.chat.outbox.entries()) if offset < total else {}
        rows = []
        for ref, delivery, status in islice(valid, offset, None):
            if len(rows) == limit:
                break
            try:
                item = await self.reminder(ref, inbox=inbox, delivery=delivery, chat_message_ids=chat_ids)
                rows.append({**item, "state": status})
            except (OSError, ValueError) as exc:
                total -= 1
                errors.append(str(exc))
        if errors:
            self.chat.error = "; ".join(errors)[:2000]
        return {"items": rows, "total": total, "offset": offset, "limit": limit}

    def _readable_reminders(self, candidates):
        """Revalidate only changed source files before materializing one page."""
        files = self.manager.files
        cache = self.chat.reminder_validity
        valid, errors = [], []
        for ref, delivery, status in candidates:
            key = (ref.id, ref.record_path, ref.source_agent, delivery is None)
            try:
                paths = [files.path(ref.record_path)] if ref.record_path else []
                sender = None
                if delivery is None:
                    sender = NotificationOutbox.retained_path(
                        files,
                        self.manager.registry.directory / ref.source_agent,
                        ref.id,
                        self.chat.name,
                    )
                    paths.append(sender)
                version = tuple(files.version(path) for path in paths)
                if cache.get(key) != version:
                    if ref.record_path and self.chat.inbox.material(ref)[0] is None:
                        raise ValueError("Source record no longer requests a reminder")
                    if sender is not None:
                        NotificationOutbox.read_retained(files, sender)
                    if key in cache or len(cache) < 4096:
                        cache[key] = version
                valid.append((ref, delivery, status))
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
        return valid, errors

    async def read_reminder(self, agent_name, identifier):
        """Resolve a source path or delivered Chat message to retained references."""
        inbox = await self.chat.inbox.entries()
        chat_deliveries = await self.chat.outbox.entries()
        chat_message_ids = self._chat_message_ids(chat_deliveries)
        if identifier.startswith(PROACTIVE_MESSAGE_ID_PREFIX) and agent_name == CHAT_AGENT_NAME:
            native_id = identifier[len(PROACTIVE_MESSAGE_ID_PREFIX) :]
            delivery = next(
                (
                    row
                    for row in chat_deliveries
                    if row.message_id == native_id and row.status in {"sent", "acknowledged"}
                ),
                None,
            )
            if delivery is None:
                raise ValueError("Chat reminder has no retained source messages")
            references = [inbox.get(value, (None, None, None))[0] for value in delivery.notification_ids]
            if any(reference is None for reference in references):
                raise ValueError("Chat reminder source reference is unavailable")
            return {
                "id": identifier,
                "message": {
                    "id": identifier,
                    "session_id": delivery.session_id,
                    "content": delivery.content,
                    "delivered_at": delivery.delivered_at.isoformat() if delivery.delivered_at else None,
                },
                "trace": {
                    **merge_traces(reference.trace for reference in references),
                    "record_paths": [reference.record_path for reference in references if reference.record_path],
                },
                "items": [
                    await self.reminder(reference, inbox=inbox, chat_message_ids=chat_message_ids)
                    for reference in references
                ],
            }
        delivery = None
        if agent_name == CHAT_AGENT_NAME:
            reference = (inbox.get(identifier) or inbox.get(NotificationRef.identity(identifier), (None, None, None)))[
                0
            ]
        else:
            runtime = await self.manager.resolve(agent_name)
            delivery = next(
                (
                    row
                    for row in await runtime.outbox.entries()
                    if identifier in {row.notification.id, row.notification.record_path}
                ),
                None,
            )
            reference = delivery.notification if delivery else None
        if reference is None:
            raise ValueError("Message not found in this mailbox")
        return await self.reminder(reference, inbox=inbox, delivery=delivery, chat_message_ids=chat_message_ids)


class _AgentViewStep(BaseAgentStep):
    def request(self, schema=AgentRequest):
        """Validate a facade request before accessing runtime resources."""
        request = schema.model_validate(self.parameters())
        self.require_paths(self.workspace_path)
        return request

    @property
    def views(self):
        """Compose request-scoped service views over the configured owners."""
        return AgentViews(self)


@R.register("agent_list_step")
class AgentListStep(_AgentViewStep):
    """List the independently owned Chat and task Agent views."""

    async def execute(self):
        if self.parameters():
            raise ValueError("list_agents accepts no arguments")
        self.require_paths(self.workspace_path)
        self.context.response.answer = await self.views.list()
        return self.context.response


@R.register("list_chat_sessions_step")
class ListChatSessionsStep(_AgentViewStep):
    """Read Remy session references without initializing a conversation."""

    async def execute(self):
        values = self.parameters()
        if set(values) - {"offset", "limit"}:
            raise ValueError("Session listing accepts only offset and limit")
        self.require_paths(self.workspace_path)
        self.context.response.answer = await self.agent_runtime.sessions.list(**values)
        return self.context.response


@R.register("agent_session_step")
class AgentSessionStep(_AgentViewStep):
    """Read the current public conversation snapshot."""

    async def execute(self):
        request = self.request(AgentSessionRequest)
        self.context.response.answer = await self.views.read(request.agent_name, request.run_id)
        return self.context.response


@R.register("task_document_step")
class TaskDocumentStep(_AgentViewStep):
    """Edit the original task document using optimistic file versions."""

    async def execute(self):
        request = self.request(TaskDocumentRequest)
        runtime = await self.agent_manager.resolve(request.agent_name)
        self.require_paths(runtime.task_path)
        path = runtime.to_workspace_relative(runtime.task_path)
        if request.action == "read":
            async with await get_path_lock(runtime.task_path):
                await self.dispatch_steps(["load_step"], path=path)
        else:
            await self.dispatch_steps(
                ["save_step"],
                path=path,
                content=request.content,
                expected_mtime=request.expected_mtime,
            )
        response = self.context.response
        if response.success:
            response.answer = {
                "path": path,
                "mtime": response.metadata["mtime"],
                **({"content": response.answer} if request.action == "read" else {}),
            }
        return response


@R.register("watch_agent_session_step")
class WatchAgentSessionStep(_AgentViewStep):
    """Stream request-owned conversation snapshots and updates."""

    async def execute(self):
        request = self.request(AgentSessionRequest)
        async with aclosing(self.views.events(request.agent_name, run_id=request.run_id)) as events:
            async for event in events:
                await self.context.add_stream_chunk(StreamChunk(chunk_type=ChunkEnum.DATA, chunk=event))
        return self.context.response


@R.register("ask_agent_step")
class AskAgentStep(_AgentViewStep):
    """Route foreground turns and read-only task questions through their execution owners."""

    async def _recover_turn(self, request):
        """Recover an acknowledged native turn after a process restart or receipt eviction."""
        runtime = await self.agent_manager.resolve(request.agent_name)
        _, session_id = await runtime.inbox.session_for_run(request.run_id)
        snapshot = await runtime.agent_wrapper.read_session(session_id)
        messages = [m for m in snapshot.messages if m.turn_id == request.resume_turn_id]
        if any(m.role == "user" and m.content == request.query for m in messages):
            for message in project_messages(session_id, messages):
                if message.role == "assistant" and message.completed:
                    message.outcome = message.outcome or ("failed" if message.error else "completed")
                    await self.context.add_stream_chunk(
                        StreamChunk(chunk_type=ChunkEnum.DATA, chunk=message.model_dump(mode="json")),
                    )
                    return self.context.response
        raise ForegroundRequestUnavailable("The task has no completed reply matching this question and turn.")

    async def execute(self):
        request = self.request(AskAgentRequest)
        if not request.query.strip():
            raise ValueError("query must not be blank")
        if request.request_id is not None:
            runtime = self.agent_runtime
            if runtime.closed:
                raise RuntimeError("Chat Runtime is closed")
            worker = self.copy(agent_runtime=runtime, agent_manager=self.agent_manager)
            allowed_paths = self.context.get("_allowed_paths")

            async def run(publish):
                result = await worker(
                    agent_name=request.agent_name,
                    query=request.query,
                    run_id=request.run_id,
                    _on_chunk=publish,
                    _allowed_paths=allowed_paths,
                )
                if not result.success and result.metadata.get("status") not in {"waiting", "interrupted"}:
                    raise RuntimeError(
                        worker.context.stream_error
                        or result.metadata.get("error")
                        or result.answer
                        or "Agent reply failed",
                    )

            try:
                receipt = runtime.requests.attach(
                    (request.agent_name, request.request_id),
                    (request.run_id, request.query),
                    resume=request.resume,
                    run=run,
                )
            except ForegroundRequestUnavailable:
                if request.resume_turn_id is None:
                    raise
                return await self._recover_turn(request)
            await self.context.add_stream_chunk(
                StreamChunk(chunk_type=ChunkEnum.REPLY_START, chunk={"request_id": request.request_id}),
            )
            await receipt.relay(self.context.add_stream_chunk)
            return self.context.response
        projector = TranscriptProjector()
        emit = self.context.get("_on_chunk") or self.context.add_stream_chunk

        async def publish(chunk):
            projector.update(chunk)
            if projector.error:
                self.context.stream_error = projector.error
            if request.agent_name == CHAT_AGENT_NAME and chunk.chunk_type not in {
                ChunkEnum.REPLY_START,
                ChunkEnum.REPLY_END,
                ChunkEnum.ERROR,
            }:
                return
            await emit(
                StreamChunk(chunk_type=ChunkEnum.DATA, chunk=projector.message().model_dump(mode="json")),
            )

        if request.agent_name == CHAT_AGENT_NAME:
            response = await self.run_job(
                "run_chat_agent",
                agent_name=request.agent_name,
                query=request.query,
                response=self.context.response,
                _on_chunk=publish,
            )
            response.success = response.success and self.context.stream_error is None
            return response
        reply = await self.query_reply(request.agent_name, request.query, run_id=request.run_id, on_chunk=publish)
        self.context.response.success = reply["status"] == "completed" and self.context.stream_error is None
        self.context.response.answer = reply["result"]
        self.context.response.metadata.update(reply, agent_name=request.agent_name)
        return self.context.response


@R.register("cancel_agent_turn_step")
class CancelAgentTurnStep(_AgentViewStep):
    """Stop only the identified request, including a queued turn."""

    async def execute(self):
        request = self.request(CancelAgentTurnRequest)
        await self.agent_runtime.requests.cancel((request.agent_name, request.request_id))
        self.context.response.answer = {"request_id": request.request_id}
        return self.context.response


@R.register("agent_new_session_step")
class AgentNewSessionStep(_AgentViewStep, BaseChatAgentStep):
    """Start a fresh Remy conversation using its formal Chat binding."""

    async def execute(self):
        request = self.request(CreateChatSessionRequest)
        await self.new_session(expected_session_id=request.expected_session_id)
        self.context.response.answer = await self.views.read(CHAT_AGENT_NAME)
        return self.context.response


@R.register("list_task_reminders_step")
class ListTaskRemindersStep(_AgentViewStep):
    """Read reminders produced by one background task."""

    async def execute(self):
        request = self.request(ListTaskRemindersRequest)
        self.context.response.answer = await self.views.reminders(**request.model_dump())
        return self.context.response


@R.register("agent_reminder_step")
class AgentReminderStep(_AgentViewStep):
    """Read source provenance without acknowledging a reminder."""

    async def execute(self):
        request = self.request(AgentReminderRequest)
        self.context.response.answer = await self.views.read_reminder(request.agent_name, request.message_id)
        return self.context.response


@R.register("agent_inbox_step")
class AgentInboxStep(_AgentViewStep):
    """Expose typed input views without consuming a queue."""

    async def execute(self):
        request = self.request(AgentInboxRequest)
        values = request.model_dump()
        name = values.pop("agent_name")
        if name == CHAT_AGENT_NAME:
            answer = await self.views.reminders(**values)
        else:
            runtime = await self.agent_manager.resolve(name)
            answer = await runtime.inbox.read(**values)
            answer["items"] = [
                {
                    "event": row["item"],
                    "agent_name": name,
                    "state": row["state"],
                    "consume_ts": row["consume_ts"],
                    "received_at": row["received_at"],
                    "source_refs": [row["source_ref"]],
                    "run_id": row["run_id"],
                }
                for row in answer["items"]
            ]
        self.context.response.answer = answer
        return self.context.response
