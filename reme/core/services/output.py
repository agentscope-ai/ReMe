"""Render Job results for the CLI, MCP and native agent tools."""

import json


def decode_job_response(body: bytes) -> dict:
    """Validate the HTTP envelope without importing the server on the CLI fast path."""
    data = json.loads(body)
    if not (
        isinstance(data, dict)
        and "answer" in data
        and isinstance(data.get("success"), bool)
        and isinstance(data.get("metadata"), dict)
    ):
        raise ValueError("Invalid Job response")
    return data


def execution_data(metadata):
    return metadata.get("reme_shell") or metadata.get("reme_python")


def execution_notes(data, *, tool=False):
    """Summarize actionable state without replaying all stage or path metadata."""
    notes = []
    code = data["exit_code"]
    if tool and code:
        stages = data.get("stages") or []
        command = stages[-1]["command"] if stages else None
        meaning = {"rg": "No matches", "grep": "No matches", "diff": "Files differ", "test": "False", "[": "False"}
        if code == 1 and command in meaning and not data.get("stderr"):
            notes.append(meaning[command])
        notes.append(f"[Exit code {code}]")
    if data.get("truncated"):
        notes.append("[Output truncated. Narrow the query or process the data in Python.]")
    changes = data.get("changed_paths") or []
    if changes and (code or data.get("truncated") or (tool and not data.get("stdout"))):
        paths = ", ".join(str(path) for path in changes[:5])
        if len(changes) > 5:
            paths += f" (+{len(changes) - 5} more)"
        notes.append(f"[Modified] {paths}")
    return "\n".join(notes)


def tool_text(data):
    """Keep ordinary stdout byte-for-byte, including trailing newlines."""
    text = data.get("stdout", "")
    for part in (data.get("stderr"), execution_notes(data, tool=True)):
        if part:
            if text and not text.endswith("\n"):
                text += "\n"
            text += part
    return text


def file_tool_content(job, response):
    """Share file previews and execution output across MCP and native SDKs."""
    if job.full_name == "file-system.view_image":
        return tool_content(response, "image")
    if job.full_name in {"file-system.shell", "file-system.python"}:
        return tool_content(response)
    return None


def tool_content(response, result_kind="auto"):
    """Render workspace tool text and any previews for an agent SDK."""
    if response.success and result_kind == "image":
        return None, [response.answer]
    text = response.answer if response.success else response.metadata.get("error", {}).get("message", response.answer)
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    data = execution_data(response.metadata) or {}
    if "exit_code" in data:
        text = tool_text(data)
    return text, data.get("images", []) if response.success else []
