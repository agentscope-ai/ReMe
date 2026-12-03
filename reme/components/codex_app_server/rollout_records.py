"""Read complete records from Codex's native UTF-8 JSONL without modifying its byte offsets."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from threading import Lock
from time import monotonic

from ...schema.agent_session import SessionHistoryUnavailable
from ...utils.logger_utils import get_logger


class RolloutRecordError(SessionHistoryUnavailable):
    """A complete native record could not be recovered."""

    def __init__(self, session_id, filename, line, offset):
        super().__init__(
            session_id,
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
    # The live subscription and tool statistics can reread the same record from different threads.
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


def read_records(path: Path, session_id: str, *, byte_limit: int | None = None):
    """A live, unfinished tail can be retried on the next read. A fork's prefix is immutable."""
    with path.open("rb") as stream:
        offset = 0
        number = 0
        while byte_limit is None or offset < byte_limit:
            line = stream.readline(-1 if byte_limit is None else byte_limit - offset + 1)
            if not line:
                break
            number += 1
            start, offset = offset, offset + len(line)
            if byte_limit is not None and offset > byte_limit:
                raise ValueError("Codex history base prefix ends inside a record")
            if not line.strip():
                continue
            try:
                record = _decode(line)
            except ValueError as first:
                trimmed = line.lstrip(b"\0")
                padding = len(line) - len(trimmed)
                failure = type(first).__name__
                result = "retry=not_applicable"
                record = None
                if padding:
                    try:
                        record = _decode(trimmed)
                        result = "retry=recovered"
                    except ValueError as retry:
                        result = f"retry=failed retry_error={type(retry).__name__}"
                if record is None and byte_limit is None and not line.endswith(b"\n"):
                    return
                error = RolloutRecordError(session_id, path.name, number, start)
                _report(str(error), f"decode_error={failure} leading_nuls={padding} {result}")
                if record is None:
                    raise error from None
            yield record
        if byte_limit is not None and offset < byte_limit:
            raise ValueError("Codex history base is shorter than its recorded prefix")
