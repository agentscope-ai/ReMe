"""One event- or time-triggered Agent Runtime and its reliable commit boundary."""

import asyncio
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from .base import BaseAgentRuntime
from ..inbox import EventInbox
from ..outbox import NotificationOutbox
from ....utils.proactive_overview import notify_overview
from ....core.registry import R
from ....schema.agent_inbox import NotificationRef
from ....schema.proactive_agent import (
    EventBatch,
    IntervalOverride,
    ProactiveRuntimeConfig,
    ProactiveRuntimeDefinition,
    default_notification_windows,
)
from ....utils.async_utils import complete_in_thread
from ....utils.cron_utils import next_cron_time
from ....utils.files.path_lock import get_path_lock
from ....utils.proactive_record import is_date_directory, is_round_record, split_record
from ....schema.proactive_agent import ProactiveRecordDecision
from ....schema.proactive_trace import InputTrace
from ....schema.proactive_trace import SourceRef
from ....schema.auto_project import MemoryTarget, match_project
from ....utils.timezone_utils import resolve_timezone


@R.register("proactive")
class ProactiveAgentRuntime(BaseAgentRuntime):
    """Hold per-task state; a Job executes each round under execution()."""

    def __init__(
        self,
        agent_type,
        notification_target="Remy",
        enabled=True,
        schedule=None,
        first_delay_minutes=0,
        interval_minutes=None,
        min_trigger_interval_seconds=0,
        event_trigger=None,
        max_batch_events=20,
        notify_windows=None,
        initial_task=None,
        max_local_search_calls=10,
        recent_history_hours=24,
        memory_scope=None,
        projects=...,
        **kwargs,
    ):
        kwargs.setdefault("skills", ["proactive-record"])
        super().__init__(**kwargs)
        if initial_task is not None and (not isinstance(initial_task, str) or not initial_task.strip()):
            raise ValueError("initial_task must not be blank")
        self.initial_task = initial_task
        self.initial_config = ProactiveRuntimeConfig(
            **self.binding.model_dump(),
            agent_name=self.name,
            agent_type=agent_type,
            enabled=enabled,
            schedule=schedule,
            first_delay_minutes=first_delay_minutes,
            interval_minutes=interval_minutes,
            min_trigger_interval_seconds=min_trigger_interval_seconds,
            event_trigger=event_trigger,
            max_batch_events=max_batch_events,
            notify_windows=default_notification_windows() if notify_windows is None else notify_windows,
            max_local_search_calls=max_local_search_calls,
            recent_history_hours=recent_history_hours,
            memory_scope=memory_scope,
            projects={} if projects is ... else projects,
        )
        self.binding.job_tools = self.initial_config.job_tools
        self.skills.references()
        self.notification_target = (
            self.bind(notification_target, BaseAgentRuntime, optional=False)
            if isinstance(notification_target, str)
            else notification_target
        )
        self.schedule = None
        self.schedule_lock = asyncio.Lock()
        self.retry_at = None
        self.retry_items = None
        self.event_batch = EventBatch(event_ids=[])
        self.markdown_run = None
        self.memory_target = None
        self.retry_delay = 0
        self.delivery_error = None
        self.retiring = False
        self._handoffs = {}
        self.active_run = None
        self.last_run = None
        self._run_finished = None
        self._questions = asyncio.Lock()

    def begin_run(self, batch):
        """Expose the claimed attempt before preparing any native session."""
        self._run_finished = asyncio.get_running_loop().create_future()
        self.active_run = {
            **self.input_trace(batch).model_dump(mode="json"),
            "phase": "working",
            "turn_id": batch["token"],
            "started_at": self.last_started_at.isoformat(),
            "project_name": self.memory_target.project_name if self.memory_target else None,
        }

    def input_trace(self, batch):
        """Preserve every input and source in a batched execution."""
        refs = {}
        for item in batch["items"]:
            ref = SourceRef.model_validate(batch["source_refs"][item["id"]])
            refs[ref.source_id] = ref
        return InputTrace(
            run_id=batch["token"],
            event_ids=[item["id"] for item in batch["items"]],
            source_refs=list(refs.values()),
        )

    def finish_run(self, outcome, error=None):
        """Keep the latest attempt in memory; successful receipts survive restart."""
        if self.active_run is None:
            return
        self.last_run = {
            **self.active_run,
            "phase": outcome,
            "completed_at": self.now().isoformat(),
            "error": error[:2000] if error else None,
        }
        self.active_run = None
        self._run_finished.set_result(self.last_run)
        self._run_finished = None
        self.live_turns.notify()
        notify_overview(
            self,
            "run_completed" if outcome == "completed" else "run_failed",
            identity=self.last_run["run_id"],
            agent_name=self.name,
            run_id=self.last_run["run_id"],
            event_ids=self.last_run["event_ids"],
            paths=self.last_run.get("record_paths", []),
        )

    @asynccontextmanager
    async def query_session(self, run_id=None, *, wait_timeout=None):
        """Pin the target before queuing and serialize successive questions about this task."""
        async with self.track():
            active = self.active_run
            finished = self._run_finished if active and run_id in (None, active["run_id"]) else None
            if finished is not None:
                run_id, session_id = active["run_id"], None
            else:
                if (
                    run_id
                    and self.last_run
                    and self.last_run["run_id"] == run_id
                    and self.last_run["phase"] != "completed"
                ):
                    raise ValueError(f"Task run {run_id} {self.last_run['phase']}: {self.last_run['error']}")
                session = await self.inbox.session_for_run(run_id)
                if session is None:
                    raise ValueError("No completed task run yet")
                run_id, session_id = session

            deadline = asyncio.timeout(wait_timeout)
            try:
                async with deadline, self._questions:
                    if finished is not None:
                        result = await asyncio.shield(finished)
                        if result["phase"] != "completed":
                            raise ValueError(f"Task run {run_id} {result['phase']}: {result['error']}")
                        session_id = result["session_id"]
                    deadline.reschedule(None)
                    self._check_open()
                    yield session_id
            except TimeoutError:
                if deadline.expired():
                    raise TimeoutError(
                        f"Still waiting to ask about task run {run_id}. Check the task status.",
                    ) from None
                raise

    def _check_open(self):
        super()._check_open()
        if self.retiring:
            raise RuntimeError("Proactive Runtime is retiring")

    @property
    def config_path(self):
        """Locate this task's durable runtime definition."""
        return self.files.checked(self.directory / "config.json")

    @property
    def task_path(self):
        """Locate the original user-editable task requirements."""
        return self.files.checked(self.directory / "TASK.md")

    @property
    def event_batch_path(self):
        """Keep trigger selection separate from successful input receipts."""
        return self.files.checked(self.directory / "event_batch.json")

    def _read_event_batch(self):
        """Validate stored selection before either scheduling or retrying it."""
        return EventBatch.model_validate(self.files.read_json(self.event_batch_path, {"event_ids": []}))

    @property
    def daily_directory(self):
        """Locate the shared file-native daily record root."""
        name = self.app_context.app_config.daily_dir if self.app_context else "daily"
        return self.files.path(name)

    async def _start(self):
        value = await asyncio.to_thread(self.files.read_json, self.config_path, None)
        if value is not None:
            definition = ProactiveRuntimeDefinition.model_validate(value)
            self.check_definition(definition)
        await self.initialize_task()
        if value is None:
            definition = ProactiveRuntimeDefinition(**self.initial_config.model_dump(), created_at=self.now())
            await complete_in_thread(self.files.write_json, self.config_path, definition.model_dump(mode="json"))
        self.inbox = EventInbox(
            name=f"{self.name}_inbox",
            directory=self.to_workspace_relative(self.directory / "inbox"),
            claim_max_items=self.initial_config.max_batch_events,
            app_context=self.app_context,
        )
        self.outbox = NotificationOutbox(
            name=f"{self.name}_outbox",
            directory=self.to_workspace_relative(NotificationOutbox.directory_for(self.directory)),
            target=self.notification_target,
            app_context=self.app_context,
        )
        await self.start_children()
        self.event_batch = await asyncio.to_thread(self._read_event_batch)
        for receipt in await self.inbox.receipts():
            if receipt.metadata.get("notification"):
                self._handoffs[receipt.metadata["notification"]["id"]] = receipt
                await self.inbox.retain(receipt.item_ids)

    async def definition(self, *, include_deleted=False):
        """Read the definition and reject changes to immutable runtime wiring."""
        value = await asyncio.to_thread(self.files.read_json, self.config_path, None)
        if value is None:
            raise ValueError(f"Task definition is missing: {self.name}")
        definition = ProactiveRuntimeDefinition.model_validate(value)
        self.check_definition(definition)
        if (definition.deleted_at is not None or self.retiring) and not include_deleted:
            from ..manager.base import TaskNotFoundError

            raise TaskNotFoundError(f"Task is deleted: {self.name}")
        return definition

    def check_definition(self, definition):
        """Reject edits to identity, input type or session capabilities while live."""
        if definition.wiring() != self.initial_config.wiring():
            raise ValueError("Persisted task definition conflicts with immutable Runtime wiring")

    async def status(self, definition=None):
        """Read operational settings and state without resolving this Runtime again."""
        definition = definition or await self.definition()
        snapshot = await self.inbox.snapshot()
        receipt = snapshot["receipt"]
        run = self.active_run or self.last_run or (receipt.metadata if receipt else {})
        next_trigger = (
            self.interval_trigger(definition, snapshot)
            if definition.agent_type == "interval"
            else self.next_trigger(definition)
        )
        reason, until = self.waiting_state(definition, snapshot)
        return {
            "agent_name": self.name,
            "config": definition.model_dump(mode="json"),
            "run_id": run.get("run_id"),
            "project_name": run.get("project_name"),
            "session_id": run.get("session_id"),
            "task_path": self.to_workspace_relative(self.task_path),
            "running": self.worker is not None or self.execution_lock.locked(),
            "pending_events": snapshot["pending_count"],
            "pending_turns": snapshot["pending_turns"],
            "in_flight_events": snapshot["in_flight_count"],
            "last_started_at": self.last_started_at.isoformat() if self.last_started_at else None,
            "last_completed_at": receipt.consume_ts.isoformat() if receipt else None,
            "next_trigger_at": next_trigger.isoformat() if next_trigger else None,
            "error": self.error or self.delivery_error,
            "retry_at": self.retry_at.isoformat() if self.retry_at else None,
            "waiting_reason": reason,
            "waiting_until": until.isoformat() if until else None,
        }

    def waiting_state(self, definition, snapshot):
        """The scheduler and every public view use the same eligibility decision."""
        reason, until = None, None
        now = self.now()
        if self.closed or self.retiring:
            reason = "stopped"
        elif self.worker is not None or self.execution_lock.locked():
            reason = "execution_wait" if self.activity and self.activity.phase == "waiting" else None
        elif definition.agent_type == "interval" and self.interval_completed(snapshot["receipt"]):
            reason = "completed"
        elif not definition.enabled:
            reason = "paused"
        elif self.retry_at is not None and self.retry_at.timestamp() > now.timestamp():
            reason, until = "retry_backoff", self.retry_at
        elif not snapshot["pending_count"]:
            if definition.agent_type == "time":
                reason, until = "waiting_schedule", self.next_trigger(definition)
            elif definition.agent_type == "interval":
                reason, until = "waiting_schedule", self.interval_trigger(definition, snapshot)
            else:
                reason = "waiting_input"
        elif definition.agent_type == "event" and definition.event_trigger is not None:
            remaining = self.selected_event_ids(snapshot)
            policy = definition.event_trigger
            receipt = snapshot["receipt"]
            anchor = receipt.consume_ts if receipt else datetime.fromisoformat(snapshot["oldest_received_at"])
            deadline = anchor + timedelta(hours=policy.max_interval_hours)
            if not remaining and snapshot["pending_turns"] <= policy.pending_turns_threshold and now <= deadline:
                reason, until = "waiting_batch", deadline
        elif definition.agent_type == "event" and snapshot["receipt"] is not None:
            deadline = snapshot["receipt"].consume_ts + timedelta(seconds=definition.min_trigger_interval_seconds)
            if deadline.timestamp() > now.timestamp():
                reason, until = "cooldown", deadline
        return reason, until

    def selected_event_ids(self, snapshot):
        """Resume only the trigger's durable selection that is still pending."""
        pending = set(snapshot["pending_ids"])
        return [key for key in self.event_batch.event_ids if key in pending]

    async def select_events(self):
        """Freeze inputs before claiming; project retries also admit new arrivals."""
        self.event_batch = await asyncio.to_thread(self._read_event_batch)
        snapshot = await self.inbox.snapshot()
        selected = self.selected_event_ids(snapshot)
        project = self.initial_config.memory_scope == "project"
        if project and selected and not self.event_batch.project_names:
            raise ValueError("Project batch is missing frozen routing")
        if snapshot["pending_ids"] and (project or not selected):
            routing = {}
            if project:
                definition = await self.definition()
                frozen = set(selected)
                routing = {
                    item["id"]: (
                        self.event_batch.project_names[item["id"]]
                        if item["id"] in frozen
                        else match_project(item["metadata"].get("working_directory"), definition.projects)
                    )
                    for item in await self.inbox.pending_events()
                    if item["id"] in snapshot["pending_ids"]
                }
            batch = EventBatch(event_ids=snapshot["pending_ids"], project_names=routing)
            if batch != self.event_batch:
                await complete_in_thread(self.files.write_json, self.event_batch_path, batch.model_dump())
            self.event_batch = batch
            selected = batch.event_ids
        return selected

    async def claim_events(self, definition, *, item_ids=None):
        """Claim one destination without acknowledging any other project's input."""
        selected = None
        self.memory_target = None
        if definition.memory_scope == "project":
            selected = await self.select_events()
            if item_ids is not None:
                allowed = set(item_ids)
                selected = [key for key in selected if key in allowed]
            while selected:
                name = self.event_batch.project_names[selected[0]]
                identifiers = [key for key in selected if self.event_batch.project_names[key] == name]
                batch = await self.inbox.claim(limit=definition.max_batch_events, item_ids=identifiers)
                if batch is None:
                    return None
                if name is not None:
                    self.memory_target = MemoryTarget(scope="project", project_name=name)
                    return batch
                try:
                    await self.inbox.ack(batch["token"], metadata={"skipped": "unmatched_project"})
                finally:
                    await self.inbox.nack(batch["token"])
                pending = await self.inbox.pending_ids()
                selected = [key for key in selected if key in pending]
            return None
        if definition.event_trigger is not None and self.retry_items is None:
            selected = await self.select_events()
        if definition.memory_scope is not None:
            self.memory_target = MemoryTarget(scope=definition.memory_scope)
        return await self.inbox.claim(
            limit=definition.max_batch_events if definition.agent_type == "event" else 1,
            item_ids=self.retry_items or selected,
        )

    async def initialize_task(self, initial_task=None):
        """Create missing task requirements without rewriting user-owned content."""
        content = self.initial_task if initial_task is None else initial_task
        if content is None:
            content = self.prompt.get_prompt("default_task")
        if not content.strip():
            raise ValueError("Task description must not be blank")
        await complete_in_thread(self.files.write, self.task_path, content, create_only=True)

    def owns_record(self, relative):
        """Accept this task's daily record namespace."""
        path = self.files.path(relative)
        return (
            path.parent.parent == self.daily_directory
            and is_date_directory(path.parent)
            and is_round_record(path, self.name)
        )

    def has_record_registration(self, path):
        """Reserve a record path even when its delivery file is damaged."""
        reference_id = NotificationRef.identity(self.to_workspace_relative(path))
        return self.outbox.reference_path(reference_id).exists()

    async def receipt_record_paths(self):
        """Keep committed record names reserved after a file is moved."""
        return frozenset(
            path for receipt in await self.inbox.receipts() for path in receipt.metadata.get("record_paths", [])
        )

    async def append(self, events, *, source_ref=None):
        """Persist an idempotent batch, optionally waiting for pending capacity."""
        definition = await self.definition()
        if definition.agent_type != "event":
            from ..manager.base import TimeTriggeredTaskDeliveryError

            raise TimeTriggeredTaskDeliveryError(f"Time-triggered task cannot receive observations: {self.name}")
        if definition.memory_scope == "project":
            events = [
                event for event in events if match_project(event.metadata.get("working_directory"), definition.projects)
            ]
        return await self.inbox.append(events, wait=False, source_ref=source_ref)

    async def discard_round_record(self, record, batch):
        """Remove only an unchanged draft without a durable input receipt."""
        # A hard exit before receipt commit may leave an orphan; never remove a later external edit.
        if record is None or record.path is None or record.written is None:
            return
        try:
            if not await self.inbox.has_receipt(item["id"] for item in batch["items"]):
                async with await get_path_lock(record.path):
                    await complete_in_thread(record.discard)
        except (OSError, ValueError, RuntimeError) as exc:
            self.logger.warning(f"Could not clean up failed round record {record.path}: {exc}")

    async def commit_round(self, batch, reminder, session_id, record):
        """The durable input receipt precedes asynchronous reminder transport."""
        if reminder is not None and record is None:
            raise ValueError("A reminder requires a round record")
        reference = None
        delivery = None
        is_interval = self.initial_config.agent_type == "interval"
        interval = {}
        async with (
            self.schedule_lock if is_interval else nullcontext(),
            await get_path_lock(record.path) if record is not None else nullcontext(),
        ):
            if is_interval:
                if self.active_run:
                    self.active_run["phase"] = "committing"
                definition = await self.definition()
                control = self.active_run.get("interval_control") if self.active_run else None
                delay = definition.interval_minutes
                if delay is not None and control:
                    delay = control["delay_minutes"]
                if delay is None and reminder is None:
                    raise ValueError("Completing an interval task requires a final reminder")
                interval["interval_next_at"] = (
                    self.interval_after(self.now(), delay).isoformat() if delay is not None else None
                )
            if record is not None:
                await asyncio.to_thread(record.check_version, record.path)
            if reminder is not None:
                if not self.owns_record(reminder.id) or self.files.path(reminder.id) != record.path:
                    raise ValueError("Reminder does not identify this round's record")
                decision = ProactiveRecordDecision.parse(split_record(self.files.read(record.path))[0])
                if decision.reminder(reminder.id) != reminder:
                    raise ValueError("Reminder changed before commit")
                reference = NotificationRef.from_record(
                    self.name,
                    reminder.id,
                    self.now(),
                    trace=self.input_trace(batch),
                    required=bool(interval) and interval["interval_next_at"] is None,
                )
            record_paths = (
                [self.to_workspace_relative(record.path)] if record is not None and record.written is not None else []
            )
            notification_requested = reference is not None or bool(
                self.active_run and self.active_run.get("notification_requested"),
            )
            metadata = {
                "session_id": session_id,
                "project_name": self.memory_target.project_name if self.memory_target else None,
                "notification": reference.model_dump(mode="json") if reference else None,
                "notification_requested": notification_requested,
                **self.input_trace(batch).model_dump(mode="json"),
                "record_paths": record_paths,
                "started_at": self.last_started_at.isoformat() if self.last_started_at else None,
                **interval,
            }
            if self.markdown_run is not None:
                metadata["markdown_check"] = await asyncio.to_thread(
                    self.markdown_run.require_valid,
                    allow_missing_record=record is not None and record.written is None,
                )
            await self.inbox.ack(batch["token"], metadata=metadata, retain=reference is not None)
            self.live_turns.invalidate_history()
            if self.active_run is not None:
                self.active_run.update(
                    session_id=session_id,
                    record_paths=record_paths,
                    notification_requested=notification_requested,
                )
            if record_paths:
                notify_overview(
                    self,
                    "record_committed",
                    identity=batch["token"],
                    agent_name=self.name,
                    run_id=batch["token"],
                    event_ids=metadata["event_ids"],
                    paths=record_paths,
                )
            if reference is not None:
                self._handoffs[reference.id] = (await self.inbox.snapshot())["receipt"]
            self.retry_items = None
            self.last_completed_at = self.now()
            if reference is not None:
                try:
                    delivery = await self.outbox.prepare_reference(reference)
                except (OSError, ValueError) as exc:
                    self.delivery_error = str(exc)
            if delivery is not None:
                try:
                    await self.outbox.deliver(delivery.id)
                    await self.inbox.retain([item["id"] for item in batch["items"]], release=True)
                    self._handoffs.pop(reference.id, None)
                    self.delivery_error = None
                except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                    self.delivery_error = str(exc)
        return {
            "agent_name": self.name,
            "processed": len(batch["items"]),
            "notifications": [reminder.model_dump(mode="json")] if reminder else [],
            **(
                {"project_name": self.memory_target.project_name}
                if self.memory_target is not None and self.memory_target.scope == "project"
                else {}
            ),
        }

    async def recover_handoffs(self):
        """Retry committed results independently of model execution and input capacity."""
        errors = []
        for receipt in list(self._handoffs.values()):
            value = receipt.metadata.get("notification")
            if value is None:
                continue
            await self.inbox.retain(receipt.item_ids)
            try:
                reference = NotificationRef.model_validate(value)
                if (
                    reference.source_agent != self.name
                    or reference.record_path is None
                    or not self.owns_record(reference.record_path)
                ):
                    raise ValueError("Invalid retained reminder reference")
                delivery = await self.outbox.prepare_reference(reference)
                if delivery.status != "delivered":
                    path = self.files.path(reference.record_path)
                    async with await get_path_lock(path):
                        decision = ProactiveRecordDecision.parse(split_record(self.files.read(path))[0])
                        if decision.reminder(reference.record_path) is None:
                            raise ValueError("Committed reminder no longer requests delivery")
                        await self.outbox.deliver(delivery.id)
                await self.inbox.retain(receipt.item_ids, release=True)
                self._handoffs.pop(reference.id, None)
            except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                errors.append(str(exc))
        for delivery in await self.outbox.pending():
            if delivery.notification.record_path is None:
                try:
                    await self.outbox.deliver(delivery.id)
                except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                    errors.append(str(exc))
        self.delivery_error = "; ".join(errors)[:2000] or None
        self.live_turns.notify()

    def next_trigger(self, definition):
        """Cache the next occurrence for the current enabled schedule expression."""
        if not definition.enabled or definition.agent_type != "time":
            self.schedule = None
            return None
        key = (definition.schedule, self.app_context.app_config.timezone if self.app_context else None)
        if self.schedule is None or self.schedule[0] != key:
            self.schedule = (key, self._next_cron_time(definition.schedule, self.now()))
        return self.schedule[1]

    @staticmethod
    def interval_after(now, minutes):
        """Use elapsed minutes across timezone changes."""
        return now.astimezone(timezone.utc) + timedelta(minutes=minutes)

    @staticmethod
    def interval_completed(receipt):
        """A committed terminal round has no next occurrence."""
        return receipt is not None and receipt.metadata.get("interval_next_at", False) is None

    def interval_trigger(self, definition, snapshot):
        """Project the one unconsumed occurrence from configuration and round receipts."""
        receipt = snapshot["receipt"]
        if not definition.enabled or snapshot["pending_count"] or self.interval_completed(receipt):
            return None
        override = definition.interval_override
        if override and override.after_run_id == (receipt.metadata.get("run_id") if receipt else None):
            trigger = override.trigger_at
        elif receipt:
            next_at = receipt.metadata.get("interval_next_at")
            if not isinstance(next_at, str):
                raise ValueError("Interval receipt is missing its next trigger")
            trigger = datetime.fromisoformat(next_at)
        else:
            trigger = self.interval_after(definition.created_at, definition.first_delay_minutes)
        return trigger.astimezone(self.now().tzinfo)

    async def manual_interval_override(self, definition, delay):
        """Anchor a user-selected wakeup to this unclaimed occurrence."""
        if definition.agent_type != "interval":
            raise ValueError("Only interval tasks can be rescheduled by delay")
        snapshot = await self.inbox.snapshot()
        receipt = snapshot["receipt"]
        if (
            self.worker is not None
            or self.execution_lock.locked()
            or snapshot["pending_count"]
            or self.interval_completed(receipt)
        ):
            raise ValueError("Only a waiting interval task can be rescheduled")
        return IntervalOverride(
            trigger_at=self.interval_after(self.now(), delay),
            after_run_id=receipt.metadata["run_id"] if receipt else None,
        )

    def _next_cron_time(self, expression, now):
        from croniter import CroniterBadDateError

        timezone_name = self.app_context.app_config.timezone if self.app_context else None
        try:
            return next_cron_time(expression, now.astimezone(resolve_timezone(timezone_name)))
        except CroniterBadDateError:
            return None

    def scheduled(self, definition, now):
        """Return a due occurrence without advancing it before queue admission."""
        scheduled = self.next_trigger(definition)
        return scheduled if scheduled is not None and scheduled.timestamp() <= now.timestamp() else None

    def advance_schedule(self, definition, now):
        """Advance only after the planned Event has been durably accepted."""
        self.schedule = (self.schedule[0], self._next_cron_time(definition.schedule, now))

    def failed_round(self, error, retry_seconds=5):
        """Record an execution failure and capped exponential retry time."""
        self.error = str(error)[:2000]
        self.retry_delay = min(max(300, retry_seconds), self.retry_delay * 2 if self.retry_delay else retry_seconds)
        self.retry_at = self.now().astimezone(timezone.utc) + timedelta(seconds=self.retry_delay)

    def completed_round(self):
        """Clear execution backoff after a successful round."""
        self.error = self.retry_at = None
        self.retry_delay = 0
