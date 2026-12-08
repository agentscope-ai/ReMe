"""Codex native rollout adapter for the shared dialogue index."""

from datetime import datetime
import json

from ._trace import redact_text, tool_output, tool_text
from ._dialogue_index import BaseDialogueIndex
from .....constants import DEFAULT_MAX_FILE_BYTES


class CodexDialogueIndex(BaseDialogueIndex):
    """Read displayed Codex messages, excluding ReMe and subagent sessions."""

    harness = "codex"

    def paths(self):
        """Discover native rollouts across all date directories."""
        for path in sorted(self.root.glob("*/*/*/rollout-*.jsonl")):
            self.check_stopped()
            if path.resolve() == path and path.is_file():
                yield path

    def parse(self, record, meta, started_at):
        """Codex completed items already have stable identity and phase."""
        payload = record.get("payload", {})
        if record.get("type") == "turn_context" and isinstance(payload.get("cwd"), str):
            meta["cwd"] = redact_text(payload["cwd"])
        if payload.get("turn_id"):
            meta["turn_id"] = payload["turn_id"]
        if record.get("type") == "response_item" and payload.get("type") != "image_generation_call":
            message = self._tool(record, meta, started_at)
        elif record.get("type") == "response_item":
            return self._tool_observations(record, self._completed_tools(payload), meta, started_at)
        elif record.get("type") == "event_msg" and payload.get("type") == "item_completed":
            item = payload.get("item", {})
            if observations := self._completed_tools(item):
                return self._tool_observations(record, observations, meta, started_at)
            message = self._message(record, meta, started_at)
        else:
            return []
        return [] if message is None else [message]

    def _tool_observations(self, record, observations, meta, started_at):
        return [
            row
            for payload in observations
            if (row := self._tool({**record, "payload": payload}, meta, started_at)) is not None
        ]

    @staticmethod
    def _completed_tools(item):
        """Native completed items also appear without model-facing records in some rollouts."""
        identifier = item.get("id")
        kind = item.get("type")
        if kind == "Extension":
            kind = {"web.search": "WebSearch", "image_gen.generation": "ImageGeneration", "clock.sleep": "Sleep"}.get(
                item.get("kind"),
            )
        common = {"call_id": identifier}
        outcome = {key: item[key] for key in ("status", "exit_code", "success") if item.get(key) is not None}
        if kind == "FunctionCallOutput":
            return [{**item, **common, "type": "function_call_output"}]
        if kind == "CommandExecution" and "command" in item:
            name, arguments = "exec_command", {"command": item["command"], "cwd": item.get("cwd")}
            output = item.get("aggregated_output") or ""
        elif kind in {"DynamicToolCall", "McpToolCall"}:
            name, arguments = item.get("tool"), item.get("arguments", {})
            output = item.get("result") or item.get("content_items") or item.get("error") or ""
            if isinstance(output, dict) and "content" in output:
                result = output
                output = list(result["content"])
                if result.get("structuredContent") is not None:
                    output.append({"type": "text", "text": result["structuredContent"]})
                if "isError" in result:
                    outcome["is_error"] = result["isError"]
        elif kind in {"ImageGeneration", "image_generation_call"}:
            name, arguments = "image_generation", item.get("revised_prompt") or item.get("revisedPrompt")
            data = "" if item.get("fileId") else item.get("result") or ""
            if data.startswith("data:"):
                url = data
            else:
                mime = next(
                    (
                        mime
                        for prefix, mime in (("iVBOR", "png"), ("/9j/", "jpeg"), ("UklGR", "webp"))
                        if data.startswith(prefix)
                    ),
                    None,
                )
                url = f"data:image/{mime};base64,{data}" if mime else None
            output = [item["failure"]] if item.get("failure") else [{"type": "input_image", "image_url": url}]
        elif kind == "FileChange":
            name, arguments = "apply_patch", item.get("changes", {})
            output = {key: item[key] for key in ("stdout", "stderr") if item.get(key)}
        elif kind == "WebSearch":
            name, arguments, output = "web_search", item.get("action") or item.get("query"), item.get("results")
        elif kind == "Sleep":
            name, arguments, output = "clock.sleep", {"duration_ms": item["durationMs"]}, None
        elif kind == "ImageView":
            name, arguments, output = "view_image", item.get("path"), None
        elif kind == "CollabAgentToolCall":
            name, arguments, output = item.get("tool"), item.get("prompt"), item.get("agents_states")
        else:
            return []
        common.update(name=name, namespace=item.get("namespace") or item.get("server"))
        result = {**common, "type": "function_call_output", "output": output, **outcome}
        call = {**common, "type": "function_call", "arguments": arguments}
        return [call, result] if output is not None or item.get("status") else [call]

    @staticmethod
    def _tool(record, meta, started_at):
        payload = record["payload"]
        kind = payload.get("type")
        inputs = {
            "function_call": "arguments",
            "custom_tool_call": "input",
            "tool_search_call": "arguments",
            "local_shell_call": "action",
            "web_search_call": "action",
        }
        outputs = {"function_call_output": "output", "custom_tool_call_output": "output", "tool_search_output": "tools"}
        if kind not in inputs and kind not in outputs:
            return None
        stamp = datetime.fromisoformat(record["timestamp"])
        if stamp < started_at:
            return None
        call_id = payload.get("call_id") or payload.get("id")
        # Hosted tools can omit both IDs. The native ordinal or timestamp still identifies this observation.
        identity = call_id or f"{kind}:{record.get('ordinal', record['timestamp'])}"
        role = "tool_call" if kind in inputs else "tool_result"
        if role == "tool_call":
            content, attachments = tool_text(payload.get(inputs[kind])), []
        else:
            content, attachments = tool_output(payload.get(outputs[kind]))
        row = {
            "timestamp": stamp.isoformat(),
            "thread_id": meta["thread_id"],
            "session_id": meta["session_id"],
            "turn_id": meta.get("turn_id"),
            "cwd": meta["cwd"],
            "message_id": f"{role}:{identity}",
            "role": role,
            "call_id": call_id,
            "content": content,
            "image_attachments": len(attachments),
        }
        if name := payload.get("name") or (kind if role == "tool_call" else None):
            row["tool_name"] = ".".join(filter(None, [payload.get("namespace"), name]))
        for key in ("status", "exit_code", "is_error", "success"):
            if key in payload:
                row[key] = payload[key]
        return row, attachments

    def _meta(self, handle, offset=0):
        handle.seek(0)
        line = handle.readline(DEFAULT_MAX_FILE_BYTES + 1)
        if not line.endswith(b"\n"):
            return None
        if len(line) > DEFAULT_MAX_FILE_BYTES:
            raise ValueError("Codex session metadata exceeds the record limit")
        record = json.loads(line)
        if record.get("type") != "session_meta":
            raise ValueError("Codex rollout must begin with session_meta")
        payload = record["payload"]
        source = payload.get("source")
        meta = {
            "thread_id": payload["id"],
            "session_id": payload.get("session_id") or payload["id"],
            "cwd": redact_text(payload["cwd"]),
            "user": payload.get("thread_source", "user") == "user"
            and not isinstance(source, dict)
            and payload.get("originator") != "reme",
        }
        # A tool may finish just after first activation, before another user message occurs.
        while meta["user"] and offset > len(line):
            self.check_stopped()
            start = max(len(line), offset - 65536)
            if start > len(line):
                start = self._complete_end(handle, start)
            handle.seek(start)
            tail = handle.read(offset - start).splitlines()
            for raw in reversed(tail):
                if b'"turn_id"' not in raw and b'"turn_context"' not in raw:
                    continue
                try:
                    previous = json.loads(raw)
                except ValueError:
                    continue
                previous_payload = previous.get("payload") if isinstance(previous, dict) else None
                if not isinstance(previous_payload, dict):
                    continue
                if turn := previous_payload.get("turn_id"):
                    meta.setdefault("turn_id", turn)
                if previous.get("type") == "turn_context":
                    if isinstance(previous_payload.get("cwd"), str):
                        meta["cwd"] = redact_text(previous_payload["cwd"])
                    return meta
            offset = start
        return meta

    @staticmethod
    def _message(record, meta, started_at):
        if record.get("type") != "event_msg":
            return None
        payload = record.get("payload", {})
        if payload.get("type") != "item_completed":
            return None
        item = payload.get("item", {})
        kind = item.get("type")
        is_user = kind == "UserMessage"
        phase = item.get("phase")
        if not is_user and not (kind == "AgentMessage" and phase in {"commentary", "final_answer"}):
            return None
        timestamp = datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            raise ValueError("Codex message timestamps must include a timezone")
        if timestamp < started_at:
            return None
        parts = item["content"]
        text_type = "text" if is_user else "Text"
        text = "\n".join(part["text"] for part in parts if part["type"] == text_type)
        attachments = [part for part in parts if part["type"] in {"image", "local_image"}] if is_user else []
        if not text and not attachments:
            return None
        message = {
            "timestamp": timestamp.isoformat(),
            "thread_id": meta["thread_id"],
            "session_id": meta["session_id"],
            "turn_id": payload["turn_id"],
            "message_id": item["id"],
            "cwd": meta["cwd"],
            "role": "user" if is_user else "assistant",
            "content": redact_text(text),
            "image_attachments": len(attachments),
        }
        if not is_user:
            message["phase"] = phase
        if attachments:
            message["image_paths"] = []
        return message, attachments

    @staticmethod
    def _input_images(record):
        """Find the model-facing image references without collecting the model-facing text."""
        payload = record.get("payload", {})
        if record.get("type") != "response_item" or payload.get("type") != "message" or payload.get("role") != "user":
            return []
        return [part for part in payload.get("content", []) if part.get("type") == "input_image"]

    def _previous_input_images(self, handle, message_offset):
        """Read the preceding complete record without changing the scan position."""
        end = handle.tell()
        try:
            start = self._complete_end(handle, message_offset - 1)
            length = message_offset - start
            if length <= DEFAULT_MAX_FILE_BYTES:
                handle.seek(start)
                return self._input_images(json.loads(handle.read(length)))
        except ValueError:
            pass
        finally:
            handle.seek(end)
        return []

    def _attachment_files(self, handle, message_offset, attachments, key, budget):
        """Recover local-image bytes from Codex's adjacent user input, including after a scan boundary."""
        local = any(part.get("type") == "local_image" for part in attachments)
        input_images = self._previous_input_images(handle, message_offset) if local else []
        use_input = len(input_images) == len(attachments)
        resolved = [
            input_images[index] if use_input and part.get("type") == "local_image" else part
            for index, part in enumerate(attachments)
        ]
        return super()._attachment_files(handle, message_offset, resolved, key, budget)
