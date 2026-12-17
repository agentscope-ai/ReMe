"""Unify Codex response and event representations without retaining tool output."""

from hashlib import sha256

from ....core.registry import R
from .base import BaseHarnessAgentWatcher, content, message
from .sessions import encode


def duplicate(state, channel, identity, role, phase, parts):
    """Match one occurrence per channel, with native IDs taking precedence over text."""
    ids = state.setdefault("message_ids", {})
    projections = state.setdefault("projections", {})
    if identity and identity in ids:
        key, index = ids[identity]
        projections[key][index][channel] = True
        return True

    key = sha256(encode([role, phase, parts])).hexdigest()
    matches = projections.setdefault(key, [])
    for index, entry in enumerate(matches):
        if channel in entry or (identity and entry["id"]):
            continue
        entry[channel] = True
        if identity:
            entry["id"] = identity
            ids[identity] = [key, index]
        return True

    if identity:
        ids[identity] = [key, len(matches)]
    matches.append({"id": identity, channel: True})
    return False


@R.register("codex")
class CodexWatcher(BaseHarnessAgentWatcher):
    pattern = "*/*/*/rollout-*.jsonl"

    def parse(self, record, state):
        kind = record.get("type")
        data = record.get("payload", {})
        if kind == "session_meta":
            source = data.get("source")
            state.update(
                session_id=data["id"], cwd=data.get("cwd"), ignore=isinstance(source, dict) and "subagent" in source
            )
        if state.get("ignore"):
            return None
        if kind == "turn_context":
            state["cwd"] = data.get("cwd", state.get("cwd"))
        turn = data.get("turn_id")
        if turn and state.get("turn_id") != turn:
            state.update(turn_id=turn, sequence=0, active=False, projections={}, message_ids={})
            state.pop("prompt", None)
        when = record.get("timestamp")
        event = data.get("type")
        if kind == "event_msg" and event == "turn_aborted":
            state["active"] = False
            state.pop("prompt", None)
        if kind == "response_item" and event == "message":
            item = data
            role = item.get("role")
        elif kind == "event_msg" and event == "item_completed":
            item = data["item"]
            role = {"UserMessage": "user", "AgentMessage": "assistant"}.get(item.get("type"))
        elif kind == "event_msg" and event == "user_message":
            role = "user"
            item = {
                "id": data.get("id") or data.get("message_id"),
                "content": [
                    {"type": "text", "text": data.get("message")},
                    *({"type": "image", "image_url": url} for url in data.get("images") or []),
                ],
            }
        elif kind == "event_msg" and event == "task_complete":
            return message(
                state, "assistant", content(data.get("last_agent_message") or ""), when, phase="final_answer"
            )
        else:
            return None
        if role not in ("user", "assistant") or role == "assistant" and not state.get("active"):
            return None
        phase = item.get("phase")
        if role == "assistant" and phase not in ("commentary", "final_answer"):
            return None
        parts = content(item.get("content", []))
        if not parts or not state.get("turn_id"):
            return None
        identity = item.get("id") or item.get("message_id")
        if duplicate(state, event, identity, role, phase, parts):
            return None
        return message(state, role, parts, when, phase=phase, identity=identity)
