"""Hermes SessionDB. Only visible user and assistant content enters the transcript."""

from contextlib import closing
from datetime import datetime, timezone

from reme.app import register

from .base import InvalidRecord, blocks, content, decode_json, message
from .base_sqlite import BaseSQLiteWatcher
from .hermes_skills import skill_request


@register("hermes")
class HermesWatcher(BaseSQLiteWatcher):
    pattern = "state.db"
    sessions_sql = """
        SELECT s.id, m.id, CASE WHEN typeof(m.timestamp) IN ('real', 'integer') THEN m.timestamp END
        FROM sessions s
        JOIN messages m ON m.id = (SELECT MAX(id) FROM messages WHERE session_id = s.id)
        WHERE NOT s.hidden AND s.source NOT IN ('cron', 'subagent')
            AND CASE WHEN json_valid(s.model_config) THEN json_extract(s.model_config, '$._delegate_from') END IS NULL
    """
    message_key = "message_uid"
    positions_sql = """
        SELECT id, role FROM messages
        WHERE session_id = ?1 AND id <= ?2 AND role IN ('user', 'assistant')
        ORDER BY id DESC LIMIT ?3
    """
    # Compaction leaves the original in place. Read a carried message once at its
    # original position so the existing cutoff and open-turn parser still apply.
    records_sql = """
        WITH carried AS (
            SELECT message_uid, min(id) AS original, max(id) AS copy
            FROM messages
            WHERE session_id = ?1 AND message_uid <> ''
            GROUP BY message_uid
            HAVING min(id) = min(CASE WHEN NOT active THEN id END)
               AND max(id) = max(CASE WHEN active THEN id END)
        )
        SELECT position, stamp, message_uid, withdrawn,
               CASE WHEN position IS NOT copy THEN visible_role END AS visible_role,
               CASE WHEN position IS NOT copy AND visible_role IN ('user', 'assistant') THEN content END AS content,
               CASE WHEN visible_role IN ('user', 'assistant') AND position IN (original, copy)
                    THEN old_role IS NOT visible_role OR old_stamp IS NOT stamp OR old_content IS NOT content
                    ELSE 0 END AS conflict,
               tool_calls NOT IN ('', '[]', 'null') AS uses_tools, finish_reason, cwd
        FROM (
            SELECT p.id AS position, m.timestamp AS stamp, m.message_uid, m.content,
                   m.tool_calls, m.finish_reason, s.cwd, c.original, c.copy,
                   NOT m.active AND NOT m.compacted AS withdrawn,
                   old.role AS old_role, old.timestamp AS old_stamp, old.content AS old_content,
                   CASE WHEN (m.active OR m.compacted)
                        AND NOT m._compressed_summary AND coalesce(m.display_kind, '') IN ('', 'steer')
                        AND NOT CASE WHEN json_valid(m.display_metadata)
                            THEN coalesce(json_extract(m.display_metadata, '$.model_only'), 0) ELSE 0 END
                        THEN m.role END AS visible_role
            FROM messages p JOIN sessions s ON s.id = p.session_id
            LEFT JOIN carried c ON c.message_uid = p.message_uid
            LEFT JOIN messages old ON old.id = c.original
            JOIN messages m ON m.id = CASE WHEN p.id = c.original THEN c.copy ELSE p.id END
            WHERE p.session_id = ?1 AND p.id >= ?2
        )
        ORDER BY position LIMIT ?3
    """

    def historical_ids(self, db, native_id, end):
        # No message content is needed, including for compacted or withdrawn rows.
        query = """SELECT message_uid FROM messages
               WHERE session_id = ? AND id <= ? AND role IN ('user', 'assistant') AND message_uid <> ''"""
        with closing(db.execute(query, (native_id, end))) as rows:
            for (uid,) in rows:
                if isinstance(uid, str):
                    yield uid

    def decode(self, row):
        if row["conflict"]:
            raise ValueError("Conflicting message identity")
        for value in row:
            if isinstance(value, bytes):
                return InvalidRecord("unexpected Hermes blob"), len(value)
        raw = row["content"]
        return row, len(raw.encode()) if isinstance(raw, str) else 0

    def message_fields(self, record):
        if record["withdrawn"]:
            return None
        # cwd is joined from the mutable session, not part of the original message.
        return {key: record[key] for key in record.keys() if key not in ("cwd", "withdrawn")}

    def parse(self, record, state):
        if record["withdrawn"]:
            state["active"] = False
            return None
        role = record["visible_role"]
        if role not in ("user", "assistant"):
            return None
        raw = record["content"]
        prefix = "\0json:"
        try:
            if isinstance(raw, str) and raw.startswith(prefix):
                raw = decode_json(raw[len(prefix) :])
            when = datetime.fromtimestamp(record["stamp"], timezone.utc).isoformat()
        except (ValueError, TypeError, OverflowError, OSError, RecursionError):
            return InvalidRecord("invalid message content or timestamp")
        identity = record["message_uid"] or str(record["position"])
        if role == "user":
            if not state.get("active"):
                state.update(turn_id=identity, cwd=record["cwd"], sequence=0)
            return message(state, role, content(skill_request(raw)), when, identity=identity)

        reason = record["finish_reason"]
        if reason not in (None, "stop", "end_turn", "completed", "tool_calls", "tool_use"):
            state["active"] = False
            return None
        tools = (
            record["uses_tools"]
            or reason in ("tool_calls", "tool_use")
            or any(part.get("type") in ("tool_use", "tool_call", "function_call") for part in blocks(raw))
        )
        parts = content(raw)
        if not parts and reason is None:
            return None
        phase = "commentary" if tools else "final_answer"
        return message(state, role, parts, when, identity=identity, phase=phase)
