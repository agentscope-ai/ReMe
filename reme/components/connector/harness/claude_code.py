"""Correlate Claude Code messages with their originating user turns."""

from ....core.registry import R
from .base import blocks, content, message
from .base_jsonl import BaseJsonlWatcher
from .jsonl_replay import defer_parts


def related_turn(turns, parent, reply_id):
    """Route through the parent chain, including tool-only records with no visible text."""
    if parent:
        for turn in turns.values():
            if parent == turn["turn_id"] or parent in turn["links"]:
                return turn
    if reply_id:
        for turn in turns.values():
            if reply_id in turn["blocks"]:
                return turn
    if not parent and len(turns) == 1:
        return next(iter(turns.values()))
    return None


def generated_prompt(record, raw):
    """Local commands and task notifications can be logged with the user role."""
    origin = record.get("origin")
    if isinstance(origin, dict) and origin.get("kind") == "human":
        return False
    if record.get("rowSource") == "local" or record.get("turnOrigin") == "task_notification":
        return True
    if isinstance(origin, dict) and origin.get("kind") == "task-notification":
        return True
    # Older logs omit the origin on the local command envelope.
    return isinstance(raw, str) and raw.startswith("<command-name>") and "<command-message>" in raw


@R.register("claude_code")
class ClaudeCodeWatcher(BaseJsonlWatcher):
    pattern = "*/*.jsonl"

    @staticmethod
    def record_content(record, role):
        return content((record.get("message") or {}).get("content", []))

    def parse(self, record, state):
        if record.get("isSidechain"):
            return None
        data = record.get("message") or {}
        raw = data.get("content", [])
        turns = state.setdefault("open_turns", {})
        uuid = record.get("uuid")
        parent = record.get("parentUuid")
        kind = record.get("type")
        reply_id = data.get("id")
        hidden = record.get("isMeta") or kind == "user" and generated_prompt(record, raw)
        parts = defer_parts(record, content(raw)) if not hidden and kind in ("user", "assistant") else []
        when = record.get("timestamp")
        if kind == "user" and parts:
            if not uuid or uuid in turns:
                return None
            # A parent still being processed may receive several user messages
            # before a single end_turn, including text alongside a tool result.
            mixed = any(part.get("type") == "tool_result" for part in blocks(raw))
            if parent or mixed or record.get("promptSource") == "queued":
                turn = related_turn(turns, parent, None)
                if turn is not None:
                    if uuid in turn["links"]:
                        return None
                    turn["links"][uuid] = True
                    return message(turn, "user", parts, when, identity=uuid)
                if mixed:
                    return None
            state.update(session_id=record.get("sessionId", state["session_id"]), active=True)
            turn = turns[uuid] = {
                "session_id": state["session_id"],
                "turn_id": uuid,
                "cwd": record.get("cwd"),
                "sequence": 0,
                "links": {},
                "blocks": {},
            }
            return message(turn, "user", parts, when, identity=uuid)

        if not parent and kind != "assistant":
            return None
        turn = related_turn(turns, parent, reply_id)
        if turn is None:
            return None
        if uuid:
            turn["links"][uuid] = True
        if kind != "assistant" or record.get("isMeta"):
            return None

        key = reply_id or "reply"
        fragments = turn["blocks"].setdefault(key, {})
        if parts:
            index = record.get("apiBlockIndex")
            fragments[f"{uuid}:{index}"] = [index, parts]
        reason = data.get("stop_reason")
        if any(part.get("type") == "tool_use" for part in blocks(raw)):
            reason = "tool_use"
        if reason not in ("end_turn", "tool_use"):
            return None
        del turn["blocks"][key]
        ordered = list(fragments.values())
        if all(isinstance(i, int) for i, _ in ordered):
            ordered.sort(key=lambda item: item[0])
        row = message(
            turn,
            "assistant",
            [part for _, group in ordered for part in group],
            when,
            phase="final_answer" if reason == "end_turn" else "commentary",
            identity=uuid or reply_id,
        )
        if reason == "end_turn":
            del turns[turn["turn_id"]]
            state["active"] = bool(turns)
        return row
