"""Reconcile visible events across native JSONL resets without storing skipped text."""

import json
from collections import OrderedDict
from dataclasses import dataclass, field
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


# Keep the latest identities individually so a replaced tail can be reconciled.
# Older closed history needs only a count and an ordered digest.
_RECENT_MESSAGES = 64
_MAX_CACHED_MESSAGES = 65536


def _slot(key):
    # Use 23 bits of the ID digest to select one bit in the 1 MiB presence table.
    return divmod(int(key[:6], 16) >> 1, 8)


class HistoryCache:
    """Share one bounded LRU across verified file prefixes, without retaining log text."""

    def __init__(self):
        self.entries = OrderedDict()
        self.size = 0

    def get(self, token, candidates):
        if token not in self.entries:
            return None
        self.entries.move_to_end(token)
        lookup, _ = self.entries[token]
        if isinstance(lookup, bytearray):
            # This table only proves absence. A possible match always replays
            # the source and compares the complete ID and content fingerprint.
            for key in candidates:
                index, bit = _slot(key)
                if lookup[index] & (1 << bit):
                    return None
            return {}
        return lookup

    def put(self, token, lookup):
        if token in self.entries:
            return
        # A pair of hex digests plus its dict entry costs about 256 bytes.
        weight = len(lookup) // 256 if isinstance(lookup, bytearray) else len(lookup)
        if weight > _MAX_CACHED_MESSAGES:
            return
        while self.size + weight > _MAX_CACHED_MESSAGES:
            _, (_, removed) = self.entries.popitem(last=False)
            self.size -= removed
        self.entries[token] = lookup, weight
        self.size += weight


def _extend(prefix, key, fingerprint):
    prefix["digest"] = sha256(encode([prefix.get("digest"), key, fingerprint])).hexdigest()
    prefix["count"] = prefix.get("count", 0) + 1


def _matches_prefix(replay, prefix, key, digest):
    _extend(replay, key, digest)
    if replay["count"] < prefix["count"]:
        return False
    if replay != prefix:
        raise ValueError("Historical JSONL messages changed")
    return True


@dataclass(frozen=True)
class JsonlBatch(SessionBatch):
    live: dict[str, str] = field(default_factory=dict, init=False)

    def reset_state(self, progress):
        # Native resets replay from zero, possibly across several pages.
        pending = {_identity(row) for row in progress.get("pending", [])}
        recent = [entry for entry in progress.get("recent", []) if entry[0] not in pending]
        prefix = progress.get("prefix")
        # Keep the transcript available for deduplication until a paged reset
        # has caught up to the previously committed messages.
        count = progress.get("reset_count", progress.get("processed", {}).get("count", 0))
        progress.clear()
        if count:
            progress["reset_count"] = count
        if prefix:
            progress.update(prefix=prefix, replay={})
        if recent:
            progress["recent"] = recent

    def accept(self, progress, row, historical):
        # Once a transcript expires, its rows can no longer deduplicate a reset.
        # Count every visible event in source order, including skipped history.
        key, digest = _identity(row), _fingerprint(row)
        if "replay" in progress:
            if _matches_prefix(progress["replay"], progress["prefix"], key, digest):
                progress["processed"] = progress.pop("replay")
            # During the initial scan, the parser still needs open questions.
            # Journal only retains turns that remain open at the cutoff.
            return historical

        _extend(progress.setdefault("processed", {}), key, digest)
        recent = progress.setdefault("recent", []) if historical else progress.get("recent", [])
        duplicate = next((value for previous, value in recent if previous == key), None)
        if duplicate and duplicate != digest:
            raise ValueError("Conflicting JSONL message identity")
        if historical:
            # Count every occurrence so replay sees the same ordered sequence.
            recent.append([key, digest])
            if len(recent) > _RECENT_MESSAGES:
                _extend(progress.setdefault("prefix", {}), *recent.pop(0))
        elif not duplicate and "prefix" in progress:
            if self.live.setdefault(key, digest) != digest:
                raise ValueError("Conflicting JSONL message identity")
        return not duplicate

    async def _earlier(self, watcher, prefix):
        # A later append can repeat even the first skipped ID. Rebuild the
        # lookup from the approved log, never from a second copy of its text.
        cache = watcher._history_cache
        token = self.path, prefix["digest"], prefix["count"]
        cached = cache.get(token, self.live)
        if cached is not None:
            return cached
        # For large histories save full fingerprints only for this batch's candidates.
        presence = bytearray(1 << 20) if prefix["count"] > _MAX_CACHED_MESSAGES else None
        state = {"session_id": self.session_id}
        found, verified = {}, {}
        with watcher._reader_for(self.path) as reader:
            while True:
                batch = await watcher._read_native(reader.poll)
                if batch.errors:
                    raise ValueError(batch.errors[0].message)
                if len(batch.chunks) != 1 or batch.chunks[0].path.as_posix() != self.path:
                    raise ValueError("Expected one JSONL history source")
                chunk = batch.chunks[0]
                for _, record in records(chunk.data, chunk, False):
                    row = watcher.parse(record, state)
                    if not row:
                        continue
                    key, digest = _identity(row), _fingerprint(row)
                    if presence is not None:
                        index, bit = _slot(key)
                        presence[index] |= 1 << bit
                    if presence is None or key in self.live:
                        if found.setdefault(key, digest) != digest:
                            raise ValueError("Conflicting JSONL message identity")
                    if _matches_prefix(verified, prefix, key, digest):
                        cache.put(token, found if presence is None else presence)
                        return found
                if not chunk.data or not batch.has_more:
                    raise ValueError("Incomplete JSONL history replay")
                reader.ack(batch, {chunk.path: chunk.end})

    async def prepare(self, watcher, messages, *, progress=None):
        at_end = self.cursor["offset"] == self.cursor["stamp"]["size"]
        if progress and "replay" in progress and at_end:
            raise ValueError("Incomplete JSONL history replay")
        if progress and "reset_count" in progress:
            if at_end or progress.get("processed", {}).get("count", 0) >= progress["reset_count"]:
                del progress["reset_count"]
        if self.live:
            earlier = await self._earlier(watcher, progress["prefix"])
            if duplicates := self.live.keys() & earlier.keys():
                if any(earlier[key] != self.live[key] for key in duplicates):
                    raise ValueError("Conflicting JSONL message identity")
                messages[:] = [row for row in messages if _identity(row) not in duplicates]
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
