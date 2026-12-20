"""Match native Claude transcript entries to pending append receipts."""

from datetime import datetime, timezone

from .....constants import PROACTIVE_MESSAGE_ID_PREFIX
from .....schema import SessionMessage
from .....utils.concurrency import finish_cleanup
from ..session_append import SessionAppendRejected, check_guard, check_identity
from . import session_history
from .sessions import AppendRecord, input_frame, native_id


async def prepare(
    wrapper,
    session_id,
    runtime,
    content,
    message_id,
    role,
    delivery,
    expected_turn_id,
    expected_revision,
):
    identifier = f"{PROACTIVE_MESSAGE_ID_PREFIX}{message_id}"
    pending = runtime.appends.get(identifier, content, role)
    if pending is not None:
        return pending, None
    if runtime.data is None:
        runtime.data = await wrapper._sessions.load(session_id, wrapper._session_defaults())
    data = runtime.data
    entries = await wrapper._sessions.entries(session_id, data, wrapper.kwargs.get("session_store"))
    if entries is None and not runtime.running:
        raise FileNotFoundError(f"Claude session not found: {session_id}")
    record = next((item for item in data.appends if item.message.id == identifier), None)
    if record is not None:
        check_identity(record.message, content, role)
        native = next((entry for entry in entries or [] if entry.get("uuid") == record.native_id), None)
        if native is not None:
            message = session_history.accepted_message(native, record)
            record.accepted = True
            await wrapper._sessions.save(session_id, data)
            return None, message
        if record.accepted:
            raise RuntimeError("Accepted Claude message is missing from native history")
    if data.waiting or runtime.state == "requires_action":
        if record is None:
            raise SessionAppendRejected("Session must be idle before appending")
        raise RuntimeError("Session must be idle before appending")
    if record is None:
        snapshot = await wrapper.read_session(session_id)
        check_guard(snapshot, expected_turn_id, expected_revision)
        record = AppendRecord(
            native_id=native_id(session_id, f"append:{message_id}"),
            message=SessionMessage(
                id=identifier,
                role=role,
                content=content,
                source="proactive",
                created_at=datetime.now(timezone.utc).isoformat(),
                delivery=delivery,
                origin_session_id=session_id,
                turn_id=snapshot.last_turn_id,
            ),
        )
        data.appends.append(record)
    frames(session_id, data, record)
    await wrapper._sessions.save(session_id, data)
    return runtime.appends.add(record.message, record), None


def frames(session_id, data, record):
    frames = [input_frame(session_id, record.native_id, record.message.content, record.message.role)]
    if record.message.role == "assistant":
        identifier = native_id(session_id, f"flush:{record.native_id}")
        if identifier not in data.hidden_ids:
            data.hidden_ids.append(identifier)
        frames.append(input_frame(session_id, identifier, ""))
    return frames


async def submit(wrapper, session_id, runtime, pending):
    # The CLI merges adjacent queued user frames. Finish one append's
    # assistant/flush or user batch before admitting the next native batch.
    if pending.submitted or any(item.submitted for item in runtime.appends.pending.values()):
        return
    pending.submitted = True
    messages = frames(session_id, runtime.data, pending.payload)

    async def inputs():
        for frame in messages:
            yield frame

    await finish_cleanup(runtime.client.query(inputs()))
    wrapper.logger.info(f"Claude append session={session_id} message={pending.message.id} result=submitted")


async def commit(wrapper, session_id, runtime):
    if not runtime.appends.pending:
        return
    async with runtime.appends.lock:
        entries = await wrapper._sessions.entries(session_id, runtime.data, wrapper.kwargs.get("session_store"))
        ready = []
        for pending in runtime.appends.pending.values():
            record = pending.payload
            entry = next((entry for entry in entries or [] if entry.get("uuid") == record.native_id), None)
            if entry is not None:
                ready.append(session_history.accepted_message(entry, record))
                record.accepted = True
        await wrapper._sessions.save(session_id, runtime.data)
        for message in ready:
            runtime.appends.resolve(message)
            wrapper.logger.info(f"Claude append session={session_id} message={message.id} result=persisted")
