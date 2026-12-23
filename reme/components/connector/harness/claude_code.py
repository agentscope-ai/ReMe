"""Correlate Claude Code messages with their originating user turns."""

from ....core.registry import R
from .base import BaseHarnessAgentWatcher, content, message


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
class ClaudeCodeWatcher(BaseHarnessAgentWatcher):
    pattern = "*/*.jsonl"

    def parse(self, record, state):
        if record.get("isSidechain"):
            return None
        data = record.get("message") or {}
        raw = data.get("content", [])
        turns = state.setdefault("open_turns", {})
        uuid = record.get("uuid")
        parent = record.get("parentUuid")
        kind = record.get("type")
        if kind == "user" and generated_prompt(record, raw):
            # Replies can point to a hidden notification. Never guess its parent.
            if uuid and parent and (turn := related_turn(turns, parent, None)):
                turn["links"][uuid] = True
            return None

        parts = content(raw) if not record.get("isMeta") else []
        when = record.get("timestamp")
        tool_result = isinstance(raw, list) and any(part.get("type") == "tool_result" for part in raw)
        if kind == "user" and parts and not tool_result:
            if not uuid or uuid in turns:
                return None
            # A queued follow-up can share a single end_turn with earlier prompts.
            if record.get("promptSource") == "queued" and parent:
                turn = related_turn(turns, parent, None)
                if turn is not None:
                    if uuid in turn["links"]:
                        return None
                    turn["links"][uuid] = True
                    return message(turn, "user", parts, when, identity=uuid)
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

        reply_id = data.get("id")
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
            fragments[str(record.get("apiBlockIndex", uuid))] = parts
        reason = data.get("stop_reason")
        if reason not in ("end_turn", "tool_use"):
            return None
        del turn["blocks"][key]
        indices = sorted(fragments, key=int) if all(i.isdecimal() for i in fragments) else fragments
        row = message(
            turn,
            "assistant",
            [part for i in indices for part in fragments[i]],
            when,
            phase="final_answer" if reason == "end_turn" else "commentary",
            identity=reply_id or uuid,
        )
        if not turn["active"]:
            del turns[turn["turn_id"]]
            state["active"] = bool(turns)
        return row
