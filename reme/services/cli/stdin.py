"""Fill a missing CLI Job argument from redirected UTF-8 text."""

import sys

_STDIN_FIELDS = {"shell": "cmd", "python": "code", "write": "content", "apply_patch": "patch"}
_MAX_STDIN_BYTES = 32 * 1024 * 1024


def fill_stdin(job_name: str, arguments: dict) -> dict:
    """Use the resolved Job name and leave explicit arguments and other commands alone."""
    field = _STDIN_FIELDS.get(job_name)
    if field is None or field in arguments:
        return arguments
    if job_name == "write":
        path = arguments.get("path")
        if not isinstance(path, str) or not path.strip():
            raise SystemExit("reme write requires path=remefs://...")
    return {**arguments, field: _read_stdin_text(job_name, field)}


def _read_stdin_text(job_name: str, field: str) -> str:
    hint = f"reme {job_name} requires {field}=... or redirected stdin (e.g. <<'EOF')"
    data = bytearray()
    try:
        if sys.stdin is None or sys.stdin.isatty():
            raise SystemExit(hint)
        # Read bytes before newline translation, including the final newline of a heredoc.
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        while True:
            chunk = stream.read(min(65536, _MAX_STDIN_BYTES + 1 - len(data)))
            if chunk is None:
                raise SystemExit(f"reme {job_name}: stdin unavailable")
            if not chunk:
                break
            data.extend(chunk.encode("utf-8") if isinstance(chunk, str) else chunk)
            if len(data) > _MAX_STDIN_BYTES:
                raise SystemExit(f"reme {job_name}: stdin exceeds {_MAX_STDIN_BYTES} bytes")
    except (OSError, ValueError):
        raise SystemExit(f"reme {job_name}: cannot read stdin") from None
    if not data:
        raise SystemExit(f"{hint}. Received empty stdin.")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise SystemExit(f"reme {job_name}: stdin must be UTF-8") from None
