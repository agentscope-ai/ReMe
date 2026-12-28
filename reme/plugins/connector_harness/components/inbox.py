"""Queue and group complete turns in readiness order."""

from dataclasses import replace

from reme.app import register
from reme.core.schema.file_system_error import FileSystemError
from reme.plugins.connector_harness.sessions.identity import Reference, Session
from reme.plugins.context.components.inbox.batch import BatchInbox
from reme.plugins.context.schema.inbox import Delivery, ExpiredSession
from reme.plugins.file_system import CallScope

from ..sessions.transcript import PendingAppend, check_generation, intervals, transcript


@register("harness")
class HarnessInbox(BatchInbox):
    uses_harness = True

    async def verified_blob(self, path, item, refs):
        """Verify precisely the turns authorized for this session in this batch."""
        key = f"{item['harness']}/{item['session_id']}"
        turns = [ref["item"] for ref in refs if ref["item"]["session_key"] == key]
        if not turns:
            raise PermissionError("Session does not belong to this batch")
        return await check_generation(self.file_system, path, item["generation"], turns=turns)

    @property
    def resource(self):
        return self.workspace_dirs.workspace_path("resource_dir")

    def sources(self, sessions, *, call=None):
        paths = [s.path(self.resource, name) for s in sessions for name in ("messages.jsonl", "meta.json", "images")]
        return self.file_system.files(scope=CallScope(paths), parent=call)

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

        def receive(state):
            if self.already_acked(state, turn) or any(r["item"] == turn for r in state.get("ready", [])):
                return False
            self.enqueue(state, turn)
            self.check_capacity(state)
            return True

        async with self.control.lock:
            if self.control.enabled and await self.update_state(receive):
                self.wake()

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
                            self.logger.warning(f"Discarding {turn['session_key']} turn {turn['turn_id']}: {reason}")
            if rows:
                # The next group gets a new read budget. Never pack it back into this one.
                rows[-1] = replace(rows[-1], end_batch=True)
                for delivery in rows:
                    yield delivery

    async def read(self, refs, *, tokens=None, image_digests=None, call=None):
        items = []
        start = 0
        while start < len(refs):
            rows, count = await self._expand(
                refs[start : start + self.batch_size], tokens=tokens, image_digests=image_digests, call=call
            )
            items.extend(item for row in rows for item in row.items)
            start += count
        return items

    async def unchanged(self, tokens, call):
        """Check both halves of each verified session while publication is serialized."""
        async with self.file_system.files(scope=CallScope(list(tokens)), parent=call) as files:
            for path, token in tokens.items():
                if not token:
                    return False
                info = await files.exists(path)
                if not info or info.change_token != token:
                    return False
        return True

    async def _expand(self, refs, *, tokens=None, image_digests=None, expired=None, blocked=None, call=None):
        # Leave headroom for the agent's tool result limit even with a larger Shell budget.
        max_bytes = min(self.file_system.limits.display_bytes, 32 * 1024)
        sources = {r["item"]["session_key"]: Session(*r["item"]["session_key"].split("/")) for r in refs}
        async with self.sources(sources.values(), call=call) as files:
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
                        if index and call is None and not await self._fits(files, session):
                            return result, index
                        records[key] = await transcript(files, self.resource, session, tokens=tokens)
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
                    items, long_lines = [], {}
                    for ranges, line in source.read_ranges(turn, max_bytes):
                        item = await source.hint(files, turn, ranges, image_digests)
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
                    self.logger.warning(f"Deferring {key} during source read: {exc}")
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

    async def forget_retired(self, retired):
        """Drop deduplication ranges only for transcripts that have been removed."""

        def discard(state):
            done = state.get("acked", {})
            for key in done.keys() & retired:
                del done[key]

        await self.update_state(discard)

    async def pending_sessions(self):
        state = await self.state()
        return {ref["item"]["session_key"] for ref in state.get("ready", [])}
