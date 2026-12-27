"""Job response decoding and display of Shell and Python results."""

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
