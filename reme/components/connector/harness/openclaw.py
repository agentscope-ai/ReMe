"""Read each OpenClaw agent's SQLite transcript events in session sequence order."""

import json
import re

from ....core.registry import R
from .base import blocks, content, message
from .base_sqlite import BaseSQLiteWatcher


@R.register("openclaw")
class OpenClawWatcher(BaseSQLiteWatcher):
    pattern = "*/agent/openclaw-agent.sqlite"
    # The ID lives inside a possibly compressed or oversized payload. Decode
    # it only inside the per-session error boundary.
    sessions_sql = """
        SELECT s.session_id, e.seq, e.created_at, NULL AS message_uid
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

    def decode(self, row):
        raw = row["event_json"]
        if raw is None:
            data = row["event_zstd"]
            if data is None:
                # The archive owns this payload. Never pair across a missing event.
                return None, 0
            import zstandard

            size = row["event_utf8_bytes"]
            if not size or not 0 < size <= 4 << 20 or not data or len(data) > 4 << 20:
                raise ValueError("Invalid compressed event size")
            with zstandard.ZstdDecompressor(max_window_size=4096).stream_reader(data) as stream:
                raw = stream.read(size + 1)
            if len(raw) != size:
                raise ValueError("Mismatched event length")
        else:
            size = len(raw.encode())
        return json.loads(raw), size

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
        data = record["message"]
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
