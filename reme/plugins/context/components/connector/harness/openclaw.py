"""Read each OpenClaw agent's SQLite transcript events in session sequence order."""

import re
from contextlib import closing

from reme_app import register

from .base import InvalidRecord, blocks, content, decode_event, message
from .base_sqlite import BaseSQLiteWatcher


@register("openclaw")
class OpenClawWatcher(BaseSQLiteWatcher):
    pattern = "*/agent/openclaw-agent.sqlite"
    # The ID lives inside a possibly compressed or oversized payload. Decode
    # it only inside the per-session error boundary.
    sessions_sql = """
        SELECT s.session_id, e.seq, CASE WHEN typeof(e.created_at) IN ('real', 'integer') THEN e.created_at END
        FROM session_windows s
        JOIN transcript_events e ON e.session_id = s.session_id
            AND e.seq = (SELECT MAX(seq) FROM transcript_events WHERE session_id = s.session_id)
        WHERE s.spawned_by IS NULL AND s.session_key NOT LIKE '%:subagent:%'
            AND s.session_key NOT LIKE '%:cron:%'
    """
    message_key = "id"
    positions_sql = """
        SELECT seq, message_role FROM transcript_events
        WHERE session_id = ?1 AND seq <= ?2 AND message_role IN ('user', 'assistant')
        ORDER BY seq DESC LIMIT ?3
    """
    records_sql = """
        SELECT seq AS position, created_at AS stamp, event_json, event_zstd, event_utf8_bytes
        FROM transcript_events
        WHERE session_id = ?1 AND seq >= ?2
        ORDER BY seq LIMIT ?3
    """

    def session_id(self, path, native_id):
        agent = path.partition("/")[0]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", agent):
            raise ValueError("Invalid OpenClaw agent directory")
        return f"{agent}.{native_id}"

    def historical_ids(self, db, native_id, end):
        # The role column can be NULL. Use the event itself, including compressed messages.
        query = """SELECT event_json, event_zstd, event_utf8_bytes FROM transcript_events
               WHERE session_id = ? AND seq <= ?"""
        with closing(db.execute(query, (native_id, end))) as rows:
            for row in rows:
                record, _ = self._decode(row)
                if isinstance(record, dict) and record.get("type") == "message":
                    uid = record.get("id")
                    if isinstance(uid, str) and uid:
                        yield uid

    def decode(self, row):
        raw = row["event_json"]
        if raw is None:
            data = row["event_zstd"]
            if data is None:
                # The archive owns this payload. Never pair across a missing event.
                return None, 0
            import zstandard

            size = row["event_utf8_bytes"]
            if not isinstance(data, bytes):
                return InvalidRecord("invalid compressed payload"), 0
            if len(data) > 4 << 20 or isinstance(size, int) and size > 4 << 20:
                raise ValueError("Invalid compressed event size")
            if not isinstance(size, int) or size <= 0 or not data:
                return InvalidRecord("invalid compressed event"), len(data)
            try:
                with zstandard.ZstdDecompressor(max_window_size=4096).stream_reader(data) as stream:
                    raw = stream.read(size + 1)
            except zstandard.ZstdError:
                return InvalidRecord("invalid compressed event"), size
            if len(raw) != size:
                return InvalidRecord("mismatched event length"), size
        elif isinstance(raw, str):
            size = len(raw.encode())
        else:
            return InvalidRecord("invalid event text"), 0
        return decode_event(raw), size

    def parse(self, record, state):
        if record is None:
            state["active"] = False
            return None
        kind = record.get("type")
        if record.get("appendMode") == "side":
            return None
        if kind == "session":
            state.update(cwd=record.get("cwd"), active=False)
        if kind in ("reset", "leaf"):
            state["active"] = False
        if kind != "message":
            return None
        data = record.get("message")
        if not isinstance(data, dict) or not isinstance(record.get("id"), str):
            return InvalidRecord("invalid OpenClaw message")
        role = data.get("role")
        if role not in ("user", "assistant"):
            return None
        identity = record["id"]
        when = record.get("timestamp")
        raw = data.get("content")
        if role == "user":
            provenance = data.get("provenance")
            if isinstance(provenance, dict) and provenance.get("kind") in ("internal_system", "inter_session"):
                return None
            if not state.get("active"):
                state.update(turn_id=identity, sequence=0)
            return message(state, role, content(raw), when, identity=identity)

        reason = data.get("stopReason")
        if reason in ("aborted", "error", "length"):
            state["active"] = False
            return None
        tools = any(part.get("type") in ("toolCall", "toolUse", "functionCall") for part in blocks(raw))
        phase = "final_answer" if reason == "stop" and not tools else "commentary"
        return message(state, role, content(raw), when, identity=identity, phase=phase)
