"""Reconcile visible events across native JSONL resets without storing skipped text."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from .journal import SessionBatch
from .sessions import encode


class _HistoryRecord(dict):
    """Only the reader can attach a checkpoint. Log keys cannot supply one."""

    def __init__(self, data, chunk, end):
        super().__init__(json.loads(data))
        self.raw = data
        self.chunk = chunk
        self.end = end


def records(data, chunk, defer):
    position = chunk.start
    for line in BytesIO(data):
        position += len(line)
        yield position, _HistoryRecord(line, chunk, position) if defer else json.loads(line)


def _digests(parts):
    for part in parts:
        if "record" in part:
            yield from part["digests"]
        else:
            yield sha256(encode(part)).hexdigest()


def defer_parts(record, parts):
    if not parts or not isinstance(record, _HistoryRecord):
        return parts
    # Retain the native line boundary and a digest of the entire record. No
    # text or inline image data is copied into the pending parser state.
    cursor = json.loads(record.chunk.cursor_at(record.end))
    return [
        {
            "record": record.end,
            "signature": bytes(cursor["signature"]).hex(),
            "sha256": sha256(record.raw).hexdigest(),
            "digests": list(_digests(parts)),
        }
    ]


def _identity(row):
    return sha256(encode([row["turn_id"], row["message_id"]])).hexdigest()


def _fingerprint(row):
    return sha256(encode([row["role"], row.get("phase"), list(_digests(row["content"]))])).hexdigest()


class JsonlBatch(SessionBatch):
    def reset_state(self, progress):
        # A native reset always replays from zero. A matching 4 KiB suffix is
        # insufficient to reuse the old position, even for equal-sized files.
        seen = progress.get("seen", {})
        for row in progress.get("pending", []):
            seen.pop(_identity(row), None)
        progress.clear()
        progress["seen"] = seen

    def accept(self, progress, row, historical):
        # Published messages already have a transcript. Only skipped history
        # needs an independent identity when a replaced file is replayed.
        seen = progress.setdefault("seen", {}) if historical else progress.get("seen")
        if not historical and not seen:
            return True
        key = _identity(row)
        if key in seen:
            if seen[key] != _fingerprint(row):
                raise ValueError("Conflicting JSONL message identity")
            return False
        if historical:
            seen[key] = _fingerprint(row)
        return True

    async def prepare(self, watcher, messages):
        for row in messages:
            parts = []
            for part in row["content"]:
                if "record" not in part:
                    parts.append(part)
                    continue
                cursor = encode(
                    {
                        "stamp": self.cursor["stamp"],
                        "offset": part["record"],
                        "signature": list(bytes.fromhex(part["signature"])),
                    }
                )
                raw = await watcher._read_native(lambda: watcher._reader.previous_record(Path(self.path), cursor))
                if not raw or sha256(raw).hexdigest() != part["sha256"]:
                    raise ValueError("Historical JSONL record changed")
                restored = watcher.record_content(json.loads(raw), row["role"])
                if list(_digests(restored)) != part["digests"]:
                    raise ValueError("Historical JSONL content changed")
                parts.extend(restored)
            row["content"] = parts
