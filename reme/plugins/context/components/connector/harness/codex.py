"""Unify Codex response and event representations without retaining tool output."""

import re
from hashlib import sha256

from reme_app import register
from reme.plugins.context.components.resource_store.harness.transcript import encode

from .base import InvalidRecord, blocks, content, message
from .base_jsonl import BaseJsonlWatcher
from .jsonl_replay import defer_parts

_AUTOMATIC_CONTEXT = ("agents_md.instructions", "environments.environment_context")
_HIDDEN_INPUT = ("skills.selected_skill_instructions", "multi_agent.subagent_notification")


def _user_parts(item):
    raw = item.get("content", [])
    metadata = item.get("internal_chat_message_metadata_passthrough") or {}
    kinds = metadata.get("content_item_kinds") if isinstance(metadata, dict) else None
    if not isinstance(kinds, list) or not isinstance(raw, list) or len(kinds) != len(raw):
        raw = blocks(raw)
        kinds = [None] * len(raw)
    for i, (block, origin) in enumerate(zip(raw, kinds)):
        if not isinstance(block, dict) or origin in _AUTOMATIC_CONTEXT or origin == "images.wrapper":
            continue
        path = block.get("path") if block.get("type") == "local_image" else None
        if (
            origin in ("user.image", "images.image")
            and 0 < i < len(raw) - 1
            and kinds[i - 1] == kinds[i + 1] == "images.wrapper"
            and block.get("type") == "input_image"
            and isinstance(raw[i - 1], dict)
            and isinstance(raw[i - 1].get("text"), str)
            and isinstance(raw[i + 1], dict)
            and raw[i + 1].get("text") == "</image>"
        ):
            match = re.fullmatch(r'<image(?: name=\[Image #\d+\])? path="(.+)">', raw[i - 1].get("text", ""))
            if match:
                path = match[1]
        yield block, origin, path


def _project(item, role):
    if role != "user":
        parts = content(item.get("content", []))
        return parts, parts
    # Match the inline image to the local-image event using the path only
    # inside the projection digest. Never open it or add it to the transcript.
    parts, projection = [], []
    for block, origin, path in _user_parts(item):
        group = content([block])
        if origin in _HIDDEN_INPUT:
            # Count the native message for replay and allow the parent to reply.
            # Only visible input can match a user event or start a transcript range.
            parts.extend({"hidden_digest": sha256(encode(part)).hexdigest()} for part in group)
            continue
        parts.extend(group)
        if path and group:
            projection.append({"type": "local_image", "path": path})
        else:
            projection.extend(group)
    return parts, projection


def _event_item(data):
    if data["type"] == "item_completed":
        return data["item"]
    if data["type"] == "user_message":
        return {
            "id": data.get("id") or data.get("message_id"),
            "content": [
                {"type": "text", "text": data.get("message")},
                *({"type": "image", "image_url": url} for url in data.get("images") or []),
                *({"type": "local_image", "path": path} for path in data.get("local_images") or []),
            ],
        }
    return data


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
        media = [p for p in parts if p["type"] != "text"]
        if channel != "user_message":
            layout = [len(p["text"]) if p["type"] == "text" else None for p in parts]
            # A flat event has all inline images before all local paths. Only
            # structured copies retain how the two kinds were interleaved.
            if len(media) > 1 and "ungrouped_remaining" not in state:
                grouped = sorted(media, key=lambda p: p["type"] == "local_image")
                if grouped != media:
                    layout.append([p["type"] for p in media])
                    media = grouped
        parts = ["".join(p.get("text", "") for p in parts), media]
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


@register("codex")
class CodexWatcher(BaseJsonlWatcher):
    pattern = "*/*/*/rollout-*.jsonl"

    def session_id(self, first, fallback):
        if first.get("type") == "session_meta":
            return first["payload"]["id"]
        return fallback

    def parser_state(self, batch, progress):
        state = super().parser_state(batch, progress)
        # Existing cursors may have counted both copies. On reset, reproduce
        # exactly that prefix before grouping new inputs. Message counts
        # survive changes to unrelated metadata when a log is exported.
        processed = progress.get("processed", {}).get("count", 0)
        prior = progress.get("reset_count", processed)
        boundary = (batch.previous or {}).get("image_grouping_start", prior)
        start = batch.cursor.setdefault("image_grouping_start", boundary)
        if type(start) is not int or start < 0:
            raise ValueError("Invalid Codex image grouping boundary")
        replayed = progress.get("replay", {}).get("count", processed)
        # Zero keeps the current turn's keys until the projections are cleared.
        if replayed < start or (start and replayed == start and state.get("projections")):
            state["ungrouped_remaining"] = start - replayed
        elif not state.get("projections"):
            state.pop("ungrouped_remaining", None)
        return state

    def parse_record(self, record, state):
        remaining = state.get("ungrouped_remaining", 0)
        row = super().parse_record(record, state)
        if remaining:
            # A gap interrupts the turn but does not consume a message.
            if row is not None and not isinstance(row, InvalidRecord):
                remaining -= 1
            state["ungrouped_remaining"] = remaining
        return row

    def interrupt_turn(self, state):
        interrupted = state.get("turn_id") if state.get("active") else state.get("interrupted")
        super().interrupt_turn(state)
        if interrupted:
            state["interrupted"] = interrupted

    @staticmethod
    def record_content(record, role):
        return _project(_event_item(record["payload"]), role)[0]

    def parse(self, record, state):
        kind = record.get("type")
        data = record.get("payload", {})
        if not isinstance(data, dict):
            return InvalidRecord("invalid Codex payload")
        if kind == "session_meta":
            if not isinstance(data.get("id"), str) or not data["id"]:
                return InvalidRecord("invalid Codex session ID")
            source = data.get("source")
            state.update(
                session_id=data["id"], cwd=data.get("cwd"), ignore=isinstance(source, dict) and "subagent" in source
            )
        if state.get("ignore"):
            return None
        event = data.get("type")
        turn = data.get("turn_id")
        if event == "item_completed" and (
            not isinstance(data.get("item"), dict) or not isinstance(data["item"].get("type"), str)
        ):
            return InvalidRecord("invalid Codex item")
        if event == "user_message" and any(
            data.get(key) is not None and not isinstance(data[key], list) for key in ("images", "local_images")
        ):
            return InvalidRecord("invalid Codex image list")
        if turn is not None and not isinstance(turn, str):
            return InvalidRecord("invalid Codex turn ID")
        if turn:
            if turn == state.get("interrupted"):
                return None
            changed = state.get("turn_id") != turn
            user_item = event == "item_completed" and data["item"].get("type") == "UserMessage"
            starts = event in ("task_started", "user_message") or user_item
            # Delayed events (including aborts) belong to their own task.
            if changed and kind != "turn_context" and not starts:
                return None
            # Replaying a closed turn must generate the same sequence IDs.
            if changed or (starts and not state.get("active")):
                if state.get("ungrouped_remaining") == 0:
                    del state["ungrouped_remaining"]
                state.update(turn_id=turn, sequence=0, active=False, projections={}, message_ids={})
        if kind == "turn_context":
            state["cwd"] = data.get("cwd", state.get("cwd"))
        when = record.get("timestamp")
        if kind == "event_msg" and event == "turn_aborted":
            state["active"] = False
        if kind == "response_item" and event == "message":
            item = data
            role = item.get("role")
        elif kind == "event_msg" and event in ("item_completed", "user_message"):
            item = _event_item(data)
            role = (
                "user"
                if event == "user_message"
                else {"UserMessage": "user", "AgentMessage": "assistant"}.get(item.get("type"))
            )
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
        parts, projection = _project(item, role)
        if not parts or not state.get("turn_id"):
            return None
        identity = item.get("id") or item.get("message_id")
        if identity is not None and not isinstance(identity, str):
            return InvalidRecord("invalid Codex message ID")
        if duplicate(state, event, identity, role, phase, projection):
            return None
        return message(state, role, defer_parts(record, parts), when, phase=phase, identity=identity)
