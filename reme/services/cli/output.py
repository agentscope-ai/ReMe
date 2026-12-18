"""Render non-streaming Job responses at the terminal boundary."""

import json
import sys

from ...utils.execution import execution_data, execution_notes


def json_requested(arguments: dict) -> bool:
    """Consume the CLI-only output flag before forwarding Job arguments."""
    value = arguments.pop("cli_json", False)
    if not isinstance(value, bool):
        raise SystemExit("cli_json must be true or false")
    return value


def transfer_error(exc: Exception) -> str:
    """Help the caller choose a physical path without resolving symlinks on their behalf."""
    if getattr(exc, "code", None) == "not_directory":
        return f"{exc}\nCheck local_path for symbolic links. Use pwd -P to locate the physical directory."
    return str(exc)


def write_response(response: dict, *, show_metadata=False, as_json=False):
    """Keep pipeline data clean. Only the CLI translates status into process exit."""
    metadata = response.get("metadata") or {}
    data = execution_data(metadata)
    success = response.get("success", True)
    status = 0 if success else 1
    if data and "exit_code" in data:
        status = data["exit_code"] or status
    if as_json:
        print(json.dumps(response, ensure_ascii=False))
    elif data and "exit_code" in data:
        sys.stdout.write(data["stdout"])
        sys.stdout.flush()
        diagnostic = data["stderr"]
        sys.stderr.write(diagnostic)
        notes = execution_notes(data)
        if notes:
            if diagnostic and not diagnostic.endswith("\n"):
                sys.stderr.write("\n")
            print(notes, file=sys.stderr)
        if show_metadata:
            print(json.dumps(metadata, ensure_ascii=False), file=sys.stderr)
    else:
        answer = response.get("answer", "")
        output = sys.stdout if success else sys.stderr
        print(answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False, indent=2), file=output)
        if show_metadata and metadata:
            print(json.dumps(metadata, ensure_ascii=False), file=output)
    if status:
        raise SystemExit(status if 0 < status < 256 else 1)
