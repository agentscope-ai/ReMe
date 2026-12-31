"""Correlate Claude Code messages with their originating user turns."""

from reme_app import register

from .base import InvalidRecord, blocks, content, message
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


def generated_prompt(record):
    """Local commands and task notifications can be logged with the user role."""
    origin = record.get("origin")
    kind = origin.get("kind") if isinstance(origin, dict) else None
    if kind == "human":
        return False
    if record.get("turnOrigin") == "task_notification" or kind == "task-notification":
        return True
    if record.get("rowSource") != "local":
        return False
    # Claude -p marks the submitted prompt as local too. Only the request owns
    # the turn's prompt ID. Companion Skill instructions stay hidden via isMeta.
    prompt = record.get("promptId")
    return not (
        origin is None
        and record.get("entrypoint") == "sdk-cli"
        and record.get("turnOrigin") == "sdk"
        and not record.get("turnCompanion")
        and isinstance(prompt, str)
        and prompt
        and prompt == record.get("turnPromptId")
    )


def user_message(turn, parts, record):
    row = message(turn, "user", parts, record.get("timestamp"), identity=record["uuid"])
    if record.get("turnOrigin") == "sdk":
        # A CLI request may have been submitted by a program.
        row["turn_origin"] = "sdk"
    return row


@register("claude_code")
class ClaudeCodeWatcher(BaseJsonlWatcher):
    pattern = "*/*.jsonl"

    @staticmethod
    def record_content(record, role):
        return content((record.get("message") or {}).get("content", []))

    def parse(self, record, state):
        if record.get("isSidechain"):
            return None
        session_id = record.get("sessionId", state["session_id"])
        if not isinstance(session_id, str) or not session_id:
            return InvalidRecord("invalid Claude session ID")
        if session_id != state["session_id"]:
            raise ValueError("Claude session changed inside one log")
        data = record.get("message") or {}
        if not isinstance(data, dict):
            if record.get("type") in ("user", "assistant"):
                return InvalidRecord("invalid Claude message")
            data = {}
        raw = data.get("content", [])
        turns = state.setdefault("open_turns", {})
        uuid = record.get("uuid")
        parent = record.get("parentUuid")
        kind = record.get("type")
        reply_id = data.get("id")
        if any(key is not None and not isinstance(key, str) for key in (uuid, parent, reply_id)):
            return InvalidRecord("invalid Claude message ID")
        hidden = record.get("isMeta") or kind == "user" and generated_prompt(record)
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
                    return user_message(turn, parts, record)
                if mixed:
                    return None
            state["active"] = True
            turn = turns[uuid] = {
                "session_id": state["session_id"],
                "turn_id": uuid,
                "cwd": record.get("cwd"),
                "sequence": 0,
                "links": {},
                "blocks": {},
            }
            return user_message(turn, parts, record)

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
