"""Read complete records from Codex's native UTF-8 JSONL without modifying its byte offsets."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import monotonic

from ....schema import TokenUsage
from ....utils.logging import get_logger


class RolloutRecordError(ValueError):
    """A complete native record could not be recovered."""

    def __init__(self, session_id, filename, line, offset):
        self.session_id = session_id
        super().__init__(
            f"Unreadable Codex history: session={session_id} file={filename} line={line} offset={offset}",
        )


@dataclass
class _LogCounter:
    """Counts observations since the last report for one failing record."""

    count: int = 0
    last_report: float | None = None


@lru_cache(maxsize=256)
def _counter(_location, _result):
    return _LogCounter()


_log_lock = Lock()


def _report(location, result):
    # Session checks and token accounting can read the same record concurrently.
    with _log_lock:
        counter = _counter(location, result)
        counter.count += 1
        now = monotonic()
        if counter.last_report is not None and now - counter.last_report < 60:
            return
        count = counter.count
        counter.last_report, counter.count = now, 0
    get_logger().warning(f"{location} {result} occurrences={count}")


def _decode(line):
    value = json.loads(line.decode("utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def read_records(path: Path, session_id: str):
    """Read native records, leaving an incomplete final write for the next poll."""
    with path.open("rb") as stream:
        offset = 0
        for number, line in enumerate(stream, 1):
            start, offset = offset, offset + len(line)
            if not line.strip():
                continue
            # Sparse writes may leave NUL padding before a valid record.
            trimmed = line.lstrip(b"\0")
            padding = len(line) - len(trimmed)
            try:
                record = _decode(trimmed)
            except ValueError as exc:
                if not line.endswith(b"\n"):
                    return
                error = RolloutRecordError(session_id, path.name, number, start)
                _report(str(error), f"decode_error={type(exc).__name__} leading_nuls={padding}")
                raise error from None
            if padding:
                _report(
                    str(RolloutRecordError(session_id, path.name, number, start)), f"leading_nuls={padding} recovered"
                )
            yield record


def read_token_usage(thread, home: Path) -> TokenUsage:
    """Recover reported cumulative spending before starting a restored native session's next turn."""
    raw_path = getattr(thread, "path", None)
    if not raw_path:
        return TokenUsage()
    path = Path(raw_path).resolve()
    if not path.is_relative_to(home.resolve()):
        raise ValueError("Codex session path is outside its configured home")
    usage = TokenUsage()
    for record in read_records(path, getattr(thread, "id", None) or path.stem):
        payload = record.get("payload", {})
        if record.get("type") == "event_msg" and payload.get("type") == "token_count":
            if info := payload.get("info"):
                usage = TokenUsage.from_provider(info["total_token_usage"])
    return usage
