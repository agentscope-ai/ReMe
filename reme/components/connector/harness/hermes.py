"""Hermes SessionDB. Only visible user and assistant content enters the transcript."""

import json
from datetime import datetime, timezone

from ....core.registry import R
from .base import blocks, content, message
from .base_sqlite import BaseSQLiteWatcher


@R.register("hermes")
class HermesWatcher(BaseSQLiteWatcher):
    pattern = "state.db"
    sessions_sql = """
        SELECT s.id, m.id, m.timestamp FROM sessions s
        JOIN messages m ON m.id = (SELECT MAX(id) FROM messages WHERE session_id = s.id)
        WHERE NOT s.hidden AND s.source NOT IN ('cron', 'subagent')
            AND CASE WHEN json_valid(s.model_config) THEN json_extract(s.model_config, '$._delegate_from') END IS NULL
    """
    message_key = "message_uid"
    last_message_sql = """
        SELECT MAX(id) FROM messages WHERE session_id = ?1 AND id <= ?2 AND role = ?3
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
        SELECT p.id AS position, m.timestamp AS stamp, m.message_uid,
               CASE WHEN p.id IS NOT c.copy AND (m.active OR m.compacted)
                    AND NOT m._compressed_summary AND coalesce(m.display_kind, '') IN ('', 'steer')
                    AND NOT CASE WHEN json_valid(m.display_metadata)
                        THEN coalesce(json_extract(m.display_metadata, '$.model_only'), 0) ELSE 0 END
                    THEN m.role END AS visible_role,
               CASE WHEN m.role IN ('user', 'assistant') THEN m.content END AS content,
               CASE WHEN p.id IN (c.original, c.copy) THEN
                    old.role IS NOT m.role OR old.timestamp IS NOT m.timestamp OR old.content IS NOT m.content
               ELSE 0 END AS conflict,
               m.tool_calls NOT IN ('', '[]', 'null') AS uses_tools, m.finish_reason, s.cwd
        FROM messages p JOIN sessions s ON s.id = p.session_id
        LEFT JOIN carried c ON c.message_uid = p.message_uid
        LEFT JOIN messages old ON old.id = c.original
        JOIN messages m ON m.id = CASE WHEN p.id = c.original THEN c.copy ELSE p.id END
        WHERE p.session_id = ?1 AND p.id >= ?2
        ORDER BY p.id LIMIT ?3
    """

    def decode(self, row):
        if row["conflict"]:
            raise ValueError("Conflicting message identity")
        raw = row["content"]
        return row, len(raw.encode()) if isinstance(raw, str) else 0

    def parse(self, record, state):
        role = record["visible_role"]
        if role not in ("user", "assistant"):
            return None
        raw = record["content"]
        prefix = "\0json:"
        if isinstance(raw, str) and raw.startswith(prefix):
            raw = json.loads(raw[len(prefix) :])
        identity = record["message_uid"] or str(record["position"])
        when = datetime.fromtimestamp(record["stamp"], timezone.utc).isoformat()
        if role == "user":
            if not state.get("active"):
                state.update(turn_id=identity, cwd=record["cwd"], sequence=0)
            return message(state, role, content(raw), when, identity=identity)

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
