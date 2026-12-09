"""Claude Code transcript projection for the shared incremental dialogue index."""

from datetime import datetime
import json
from uuid import UUID

from ._trace import image_part, redact_text, tool_output, tool_text
from ._dialogue_index import BaseDialogueIndex
from .....constants import DEFAULT_MAX_FILE_BYTES


class ClaudeCodeDialogueIndex(BaseDialogueIndex):
    """Aggregate native API blocks while retaining their real message and turn identities."""

    harness = "claude_code"

    def paths(self):
        """Only watch top-level sessions, never nested subagent transcripts."""
        for path in sorted(self.root.glob("*/*.jsonl")):
            self.check_stopped()
            try:
                UUID(path.stem)
            except ValueError:
                continue
            if path.resolve() == path and path.is_file():
                yield path

    @staticmethod
    def _visible(record):
        raw = record.get("message") or {}
        if not isinstance(raw, dict):
            raise ValueError("Claude Code message must be an object")
        return (
            not any(record.get(key) for key in ("isSidechain", "isMeta", "isCompactSummary", "isSynthetic", "teamName"))
            and raw.get("model") != "<synthetic>"
        )

    @staticmethod
    def _content(raw):
        content = raw.get("content", [])
        if isinstance(content, str):
            return [{"type": "text", "text": content}]
        if not isinstance(content, list) or any(not isinstance(part, dict) for part in content):
            raise ValueError("Claude Code content must be text or content blocks")
        return content

    @classmethod
    def _prompt(cls, record):
        if record.get("type") != "user" or not cls._visible(record):
            return False
        origin = record.get("origin") or {}
        if not isinstance(origin, dict) or origin.get("kind") not in (None, "human"):
            return False
        parts = cls._content(record.get("message") or {})
        text = "\n".join(part["text"] for part in parts if part.get("type") == "text")
        return not text.lstrip().startswith(("<local-command-", "<command-name>", "<command-message>")) and any(
            part.get("type") in ("text", "image") for part in parts
        )

    @staticmethod
    def _tool_result(part):
        return part.get("type", "").endswith("tool_result") and "tool_use_id" in part

    def _previous_lines(self, handle, offset):
        """Read complete records backwards from a newline boundary, one block at a time."""
        end = offset - 1  # Exclude the final newline from the last record.
        fragments = []
        length = 0
        while end > 0:
            self.check_stopped()
            start = max(0, end - 65536)
            handle.seek(start)
            block = handle.read(end - start)
            if len(block) != end - start:
                raise ValueError("Claude Code transcript changed while recovering the active turn")
            for index, fragment in enumerate(reversed(block.split(b"\n"))):
                if index:
                    yield b"".join(reversed(fragments))
                    fragments.clear()
                    length = 0
                length += len(fragment)
                if length >= DEFAULT_MAX_FILE_BYTES:
                    raise ValueError("Claude Code record exceeds the record limit")
                fragments.append(fragment)
            end = start
        if offset:
            yield b"".join(reversed(fragments))

    def _meta(self, handle, offset=0):
        meta = {"user": True, "turn_id": None, "pending": None}
        # Recover an active pre-baseline turn without importing any of its messages.
        for line in self._previous_lines(handle, offset):
            self.check_stopped()
            record = json.loads(line)
            if self._prompt(record):
                meta["turn_id"] = record["uuid"]
                break
        return meta

    @staticmethod
    def _row(record, meta, identifier, text, attachments=0):
        stamp = datetime.fromisoformat(record["timestamp"])
        if stamp.tzinfo is None:
            raise ValueError("Claude Code message timestamps must include a timezone")
        return {
            "timestamp": stamp.isoformat(),
            "thread_id": record["sessionId"],
            "session_id": record["sessionId"],
            "turn_id": meta["turn_id"],
            "message_id": identifier,
            "cwd": redact_text(record["cwd"]),
            "role": record["type"],
            "content": redact_text(text),
            "image_attachments": attachments,
        }

    @staticmethod
    def _flush(meta, started_at):
        pending, meta["pending"] = meta["pending"], None
        if pending is None:
            return []
        row = pending["row"]
        row["content"] = "\n".join(pending["blocks"].values())
        row["phase"] = "final_answer" if pending["stop_reason"] == "end_turn" else "commentary"
        if not row["content"] or datetime.fromisoformat(row["timestamp"]) < started_at:
            return []
        return [(row, [])]

    def parse(self, record, meta, started_at):
        role = record.get("type")
        if role not in ("user", "assistant"):
            return (
                self._flush(meta, started_at) if role == "system" and record.get("subtype") == "turn_duration" else []
            )
        if not self._visible(record):
            return []
        raw = record.get("message") or {}
        parts = self._content(raw)
        if role == "user":
            results = [part for part in parts if self._tool_result(part)]
            prompt = self._prompt(record)
            if not results and not prompt:
                return []
            rows = self._flush(meta, started_at)
            rows.extend(self._tool_rows(record, meta, results, started_at))
            if not prompt:
                return rows
            meta["turn_id"] = record["uuid"]
            text = "\n".join(part["text"] for part in parts if part.get("type") == "text")
            attachments = [image_part(part) for part in parts if part.get("type") == "image"]
            row = self._row(record, meta, record["uuid"], text, len(attachments))
            if datetime.fromisoformat(row["timestamp"]) >= started_at and (text or attachments):
                rows.append((row, attachments))
            return rows
        return self._assistant(record, meta, parts, started_at)

    def _assistant(self, record, meta, parts, started_at):
        raw = record["message"]
        identifier = raw.get("id") or record["uuid"]
        pending = meta["pending"]
        rows = []
        if pending and pending["native_id"] != identifier:
            rows.extend(self._flush(meta, started_at))
        for number, part in enumerate(parts):
            if part.get("type") in {"tool_use", "server_tool_use", "mcp_tool_use"} or self._tool_result(part):
                rows.extend(self._flush(meta, started_at))
                rows.extend(self._tool_rows(record, meta, [part], started_at))
                meta["last_tool_message"] = identifier
            elif part.get("type") == "text" and part.get("text"):
                block = str(record.get("apiBlockIndex", record["uuid"]))
                if number:
                    block = f"{block}:{number}"
                if meta["pending"] is None:
                    row_id = f"{identifier}:{block}" if meta.get("last_tool_message") == identifier else identifier
                    meta["pending"] = {
                        "row": self._row(record, meta, row_id, ""),
                        "native_id": identifier,
                        "blocks": {},
                        "stop_reason": None,
                    }
                meta["pending"]["blocks"][block] = redact_text(part["text"])
        pending = meta["pending"]
        if pending:
            if raw.get("stop_reason"):
                pending["stop_reason"] = raw["stop_reason"]
            if sum(len(value.encode()) for value in pending["blocks"].values()) > DEFAULT_MAX_FILE_BYTES:
                raise ValueError("Claude Code message exceeds the record limit")
        return rows

    def _tool_rows(self, record, meta, parts, started_at):
        for part in parts:
            result = self._tool_result(part)
            role = "tool_result" if result else "tool_call"
            call_id = part["tool_use_id"] if result else part["id"]
            if result:
                text, images = tool_output(part.get("content", ""))
            else:
                text, images = tool_text(part.get("input", {})), []
            row = self._row(record, meta, f"{role}:{call_id}", text, len(images))
            row.update(role=role, call_id=call_id)
            if "name" in part:
                row["tool_name"] = part["name"]
            if "is_error" in part:
                row["is_error"] = part["is_error"]
            if datetime.fromisoformat(row["timestamp"]) >= started_at:
                yield row, images

    def finish(self, meta, started_at):
        pending = meta["pending"]
        return self._flush(meta, started_at) if pending and pending["stop_reason"] else []
