"""Unify Codex response and event representations without retaining tool output."""

from hashlib import sha256

from ....core.registry import R
from .base import content, message
from .base_jsonl import BaseJsonlWatcher
from .sessions import encode

_AUTOMATIC_CONTEXT = ("agents_md.instructions", "environments.environment_context")


def duplicate(state, channel, identity, role, phase, parts):
    """Match one occurrence per channel, with native IDs taking precedence over text."""
    ids = state.setdefault("message_ids", {})
    projections = state.setdefault("projections", {})
    if identity and identity in ids:
        key, index = ids[identity]
        projections[key][index][channel] = True
        return True

    # user_message flattens text and carries images separately. Compare that
    # projection without changing the recorded block order of the original.
    layout = None
    if role == "user":
        if channel != "user_message":
            layout = [len(p["text"]) if p["type"] == "text" else None for p in parts]
        parts = ["".join(p.get("text", "") for p in parts), [p for p in parts if p["type"] != "text"]]
    key = sha256(encode([role, phase, parts])).hexdigest()
    matches = projections.setdefault(key, [])
    for index, entry in enumerate(matches):
        # Codex assigns separate IDs to the response and event copies of a user message.
        if channel in entry or (role != "user" and identity and entry["id"]):
            continue
        if layout and entry.get("layout") not in (None, layout):
            continue
        if layout:
            entry["layout"] = layout
        entry[channel] = True
        if identity:
            entry["id"] = identity
            ids[identity] = [key, index]
        return True

    if identity:
        ids[identity] = [key, len(matches)]
    matches.append({"id": identity, channel: True, "layout": layout})
    return False


@R.register("codex")
class CodexWatcher(BaseJsonlWatcher):
    pattern = "*/*/*/rollout-*.jsonl"

    def session_id(self, first, fallback):
        if first.get("type") == "session_meta":
            return first["payload"]["id"]
        return fallback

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
        event = data.get("type")
        turn = data.get("turn_id")
        if turn and state.get("turn_id") != turn:
            # Delayed events (including aborts) belong to their own task.
            user_item = event == "item_completed" and data["item"].get("type") == "UserMessage"
            if kind != "turn_context" and event not in ("task_started", "user_message") and not user_item:
                return None
            state.update(turn_id=turn, sequence=0, active=False, projections={}, message_ids={})
        if kind == "turn_context":
            state["cwd"] = data.get("cwd", state.get("cwd"))
        when = record.get("timestamp")
        if kind == "event_msg" and event == "turn_aborted":
            state["active"] = False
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
                    *({"type": "local_image"} for _ in data.get("local_images") or []),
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
        # An asynchronous question can carry final_answer while the turn keeps running.
        if role == "assistant" and phase == "final_answer" and item.get("delivery") == "async":
            phase = "commentary"
        if role == "assistant" and phase not in ("commentary", "final_answer"):
            return None
        raw = item.get("content", [])
        if role == "user" and kind == "response_item":
            # Codex uses the user role for automatic context too. Only drop
            # explicitly marked parts, never infer their source from the text.
            metadata = item.get("internal_chat_message_metadata_passthrough") or {}
            kinds = metadata.get("content_item_kinds") if isinstance(metadata, dict) else None
            if isinstance(kinds, list) and isinstance(raw, list) and len(kinds) == len(raw):
                raw = [part for part, origin in zip(raw, kinds) if origin not in _AUTOMATIC_CONTEXT]
        parts = content(raw)
        if not parts or not state.get("turn_id"):
            return None
        identity = item.get("id") or item.get("message_id")
        if duplicate(state, event, identity, role, phase, parts):
            return None
        return message(state, role, parts, when, phase=phase, identity=identity)
