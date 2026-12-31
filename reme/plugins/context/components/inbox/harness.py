"""Queue and group complete turns in readiness order."""

import json
from dataclasses import replace

from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.context.components.resource_store.harness.transcript import PendingAppend, intervals, transcript
from reme.plugins.context.schema.inbox import Delivery, ExpiredSession
from reme.plugins.context.schema.session import Reference, Session
from reme.plugins.file_system import CallScope
from reme.plugins.file_system.runtime.records import existing

from .batch import BatchInbox


class HarnessInbox(BatchInbox):
    uses_harness = True

    @property
    def resource(self):
        return self.file_system.workspace_dirs.workspace_path("resource_dir")

    def sources(self, sessions):
        paths = [s.path(self.resource, name) for s in sessions for name in ("messages.jsonl", "meta.json", "images")]
        return self.file_system.files(scope=CallScope(paths))

    async def put(self, message, *, generation, source=None):
        if not self.control.enabled:
            return
        ref = Reference.model_validate(message)
        session = Session(ref.harness, ref.session_id)
        if source is None:
            async with self.sources([session]) as files:
                source = await transcript(files, self.resource, session)
        if source.session != session or source.meta["generation"] != generation:
            raise ValueError("Stale session delivery")
        turn = source.turns_by_start.get(ref.ranges[0][0])
        if not turn or turn["ranges"] != ref.ranges:
            raise ValueError("Expected exactly one complete turn")

        retired = set()

        def receive(state):
            for key in retired:
                state.get("acked", {}).pop(key, None)
            if self.already_acked(state, turn) or any(r["item"] == turn for r in state.get("ready", [])):
                return False
            self.enqueue(state, turn)
            self.check_capacity(state)
            return True

        async with self.control.lock:
            if not self.control.enabled:
                return
            try:
                accepted = await self.update_state(receive)
            except FileSystemError as exc:
                if exc.code != "limit_exceeded":
                    raise
                retired = await self._retired_receipts(session.harness)
                if not retired:
                    raise
                accepted = await self.update_state(receive)
            if accepted:
                self.wake()

    async def _retired_receipts(self, harness):
        """Reclaim receipts only under space pressure, within the collecting watcher's source."""
        retired = set()
        for key in (await self.state()).get("acked", {}):
            name, session_id, generation = key.split("/")
            if name != harness:
                continue
            path = Session(name, session_id).path(self.resource, "meta.json")
            async with self.file_system.files(scope=CallScope([path])) as files:
                blob = await existing(files, path)
            if not blob:
                continue
            try:
                meta = json.loads(blob.data)
            except (ValueError, RecursionError):
                continue
            if not isinstance(meta, dict) or not {"root", "path", "cursor"} <= meta.keys():
                continue
            if set(meta) == {"root", "path", "cursor"} or meta.get("generation") and meta["generation"] != generation:
                retired.add(key)
        return retired

    @staticmethod
    def _key(turn):
        return turn["session_key"] + "/" + turn["generation"]

    def already_acked(self, state, item):
        done = state.get("acked", {}).get(self._key(item), [])
        return intervals([*done, *item["ranges"]]) == done

    def record_ack(self, state, item):
        done = state.setdefault("acked", {})
        key = self._key(item)
        done[key] = intervals([*done.get(key, []), *item["ranges"]])

    async def deliveries(self, refs):
        blocked = set()
        start = 0
        while start < len(refs):
            chunk = refs[start : start + self.batch_size]
            # Do not hold the watcher lock while a model is running.
            async with self.file_system.guard_resources():
                expired = {}
                rows, count = await self._expand(chunk, expired=expired, blocked=blocked)
                start += count
                if expired:

                    def discard(state):
                        stale = [ref for ref in chunk if ref["id"] in expired]
                        self.remove(state, stale, acknowledge=False)

                    await self.update_state(discard)
                    for ref in chunk:
                        if reason := expired.get(ref["id"]):
                            turn = ref["item"]
                            self.file_system.logger.warning(
                                f"Discarding {turn['session_key']} turn {turn['turn_id']}: {reason}"
                            )
            if rows:
                # The next group gets a new read budget. Never pack it back into this one.
                rows[-1] = replace(rows[-1], end_batch=True)
                for delivery in rows:
                    yield delivery

    async def read(self, refs, *, verify_only=False):
        items = []
        start = 0
        while start < len(refs):
            rows, count = await self._expand(refs[start : start + self.batch_size], verify_only=verify_only)
            items.extend(item for row in rows for item in row.items)
            start += count
        return items

    async def _expand(self, refs, *, expired=None, blocked=None, verify_only=False):
        # Leave headroom for the agent's tool result limit even with a larger Shell budget.
        max_bytes = min(self.file_system.limits.display_bytes, 32 * 1024)
        sources = {r["item"]["session_key"]: Session(*r["item"]["session_key"].split("/")) for r in refs}
        async with self.sources(sources.values()) as files:
            records, errors = {}, {}
            result = []
            for index, ref in enumerate(refs):
                turn = ref["item"]
                key = turn["session_key"]
                if blocked and key in blocked:
                    continue
                try:
                    if key not in records:
                        session = sources[key]
                        if index and not await self._fits(files, session):
                            return result, index
                        records[key] = await transcript(files, self.resource, session)
                    if key in errors:
                        expired[ref["id"]] = errors[key]
                        continue
                    source = records[key]
                    if source is None:
                        continue
                    if source.turns_by_start.get(turn["ranges"][0][0]) != turn:
                        if expired is None:
                            raise PermissionError("Source turn changed")
                        expired[ref["id"]] = "Source turn changed"
                        continue
                    if verify_only:
                        continue
                    items, long_lines = [], {}
                    for ranges, line in source.read_ranges(turn, max_bytes):
                        item = await source.hint(files, turn, ranges)
                        items.append(item)
                        if line and len(line) > self.file_system.limits.display_bytes:
                            long_lines[item["reme_shell"]["cmd"]] = line
                    result.append(Delivery(ref, items, long_lines=long_lines))
                except PendingAppend:
                    # Keep the reference queued. Only journal replay may accept the tail.
                    if expired is None:
                        raise
                    records[key] = None
                except ExpiredSession as exc:
                    if expired is None:
                        raise
                    errors[key] = expired[ref["id"]] = str(exc)
                    records[key] = None
                except FileSystemError as exc:
                    # A damaged transcript or attachment blocks only its session.
                    # Direct reads of the selected evidence must still fail.
                    if blocked is None or exc.code not in {
                        "limit_exceeded",
                        "is_directory",
                        "not_directory",
                        "invalid_path",
                        "permission_denied",
                    }:
                        raise
                    if index and exc.code == "limit_exceeded":
                        return result, index
                    self.file_system.logger.warning(f"Deferring {key} during source read: {exc}")
                    blocked.add(key)
                    if exc.code == "limit_exceeded":
                        return result, 1
            return result, len(refs)

    async def _fits(self, files, session):
        remaining = files.call.limits.max_total_read_bytes - files.call.counts["max_total_read_bytes"]
        for name in ("meta.json", "messages.jsonl"):
            info = await files.exists(session.path(self.resource, name))
            if info and info.size:
                remaining -= info.size
        return remaining >= 0
