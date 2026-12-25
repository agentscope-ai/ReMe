"""Queue and group complete turns in readiness order."""

from ...core.registry import R
from ...schema.context import Reference, Session
from ...schema.file_path import RemePath
from ..connector.harness.sessions import ExpiredSession, PendingAppend, intervals, transcript
from ..file_system import CallScope
from .batch import BatchInbox, Delivery


@R.register("harness")
class HarnessInbox(BatchInbox):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.resource = RemePath.from_relative(
            self.app_context.app_config.resource_dir if self.app_context else "resource"
        )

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
        for start in range(0, len(refs), self.batch_size):
            chunk = refs[start : start + self.batch_size]
            # Do not hold the watcher lock while a model is running.
            async with self.file_system.guard_resources():
                expired = {}
                rows = await self._expand(chunk, expired=expired)
                if expired:

                    def discard(state):
                        state["ready"] = [r for r in state["ready"] if r["id"] not in expired]

                    await self.update_state(discard)
                    for ref in chunk:
                        if reason := expired.get(ref["id"]):
                            turn = ref["item"]
                            self.logger.warning(f"Discarding {turn['session_key']} turn {turn['turn_id']}: {reason}")
            for delivery in rows:
                yield delivery

    async def read(self, refs, *, versions=None, image_digests=None, call=None):
        rows = await self._expand(refs, versions=versions, image_digests=image_digests, call=call)
        return [item for row in rows for item in row.items]

    async def unchanged(self, versions, call):
        """Check both halves of each verified session while publication is serialized."""
        async with self.file_system.files(scope=CallScope(list(versions)), parent=call) as files:
            for path, version in versions.items():
                if not version or files.capabilities(path).coarse_file_versions:
                    return False
                info = await files.exists(path)
                if not info or info.version != version:
                    return False
        return True

    async def _expand(self, refs, *, versions=None, image_digests=None, expired=None, call=None):
        # Leave headroom for the agent's tool result limit even with a larger Shell budget.
        max_bytes = min(self.file_system.limits.display_bytes, 32 * 1024)
        sources = {}
        for ref in refs:
            key = ref["item"]["session_key"]
            sources[key] = Session(*key.split("/"))
        async with self.sources(sources.values(), call=call) as files:
            records, errors = {}, {}
            for key, session in sources.items():
                try:
                    records[key] = await transcript(files, self.resource, session, versions=versions)
                except PendingAppend:
                    # Keep the reference queued. Only journal replay may accept the tail.
                    if expired is None:
                        raise
                except ExpiredSession as exc:
                    if expired is None:
                        raise
                    errors[key] = str(exc)
            result = []
            for ref in refs:
                turn = ref["item"]
                key = turn["session_key"]
                if key in errors:
                    expired[ref["id"]] = errors[key]
                    continue
                if key not in records:
                    continue
                source = records[key]
                if source.turns_by_start.get(turn["ranges"][0][0]) != turn:
                    if expired is None:
                        raise PermissionError("Source turn changed")
                    expired[ref["id"]] = "Source turn changed"
                    continue
                items = [
                    await source.hint(files, turn, ranges, image_digests)
                    for ranges in source.read_ranges(turn, max_bytes)
                ]
                result.append(Delivery(ref, items))
            return result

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
