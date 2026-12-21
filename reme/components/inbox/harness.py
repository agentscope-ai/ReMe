"""Queue and group complete turns in readiness order."""

from ...core.registry import R
from ...schema.context import Reference, Session, working_directory_path
from ...schema.file_path import RemePath
from ..connector.harness.sessions import ExpiredSession, intervals, transcript
from ..file_system import CallScope
from .batch import BatchInbox


@R.register("harness")
class HarnessInbox(BatchInbox):
    def __init__(self, *, group_by=(), max_turns_per_run=5, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(group_by, (tuple, list)) or set(group_by) - {"harness", "session_id", "working_directory"}:
            raise ValueError("Invalid Harness grouping")
        if type(max_turns_per_run) is not int or not 1 <= max_turns_per_run <= 5:
            raise ValueError("Expected 1 to 5 turns per batch")
        self.group_by = tuple(group_by)
        self.limit = max_turns_per_run
        self.resource = RemePath.from_relative(
            self.app_context.app_config.resource_dir if self.app_context else "resource"
        )

    def sources(self, sessions):
        paths = [s.path(self.resource, suffix) for s in sessions for suffix in (".jsonl", ".session.json")]
        return self.file_system.files(scope=CallScope([*paths, self.resource.child("images")]))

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
            done = state.get("acked", {}).get(self._key(turn), [])
            if turn in state.get("ready", []) or intervals([*done, *turn["ranges"]]) == done:
                return False
            state.setdefault("ready", []).append(turn)
            return True

        async with self.control.lock:
            if self.control.enabled and await self.update_state(receive):
                self.wake()

    @staticmethod
    def _key(turn):
        return turn["session_key"] + "/" + turn["generation"]

    def record_ack(self, state, item):
        done = state.setdefault("acked", {})
        key = self._key(item)
        done[key] = intervals([*done.get(key, []), *item["ranges"]])

    def select(self, state, match_project):
        group = None
        selected = []
        for turn in list(state.get("ready", [])):
            cwd = turn["working_directory"]
            name = match_project(cwd) if match_project else None
            if match_project and name is None:
                state["ready"].remove(turn)
                self.record_ack(state, turn)
                continue
            harness, session = turn["session_key"].split("/")
            fields = {"harness": harness, "session_id": session, "working_directory": working_directory_path(cwd)}
            key = (name, *(fields[field] for field in self.group_by))
            if not selected:
                group = key
            if group == key:
                selected.append(turn)
                if len(selected) == self.limit:
                    break
        return selected

    async def take(self, *, match_project=None):
        refs, _ = await self.take_batch(match_project=match_project)
        return refs

    async def take_batch(self, *, match_project=None):
        while refs := await super().take(match_project=match_project):
            # The watcher commits the transcript and its metadata in separate writes.
            async with self.app_context.job_guard("context.resources"):
                expired = []
                items = await self.read(refs, expired=expired)
                if not expired:
                    return refs, items
                async with self.control.lock:
                    if not self.control.enabled or self.control.running:
                        return [], []
                    await self.update_state(lambda state: self._discard(state, expired))
                for turn, reason in expired:
                    refs.remove(turn)
                    self.logger.warning(f"Discarding {turn['session_key']} turn {turn['turn_id']}: {reason}")
                if refs:
                    return refs, items
        return [], []

    @staticmethod
    def _discard(state, expired):
        # An expired turn was never processed. Leave the acknowledgment ranges untouched.
        ready = state.get("ready", [])
        for turn, _ in expired:
            if turn in ready:
                ready.remove(turn)

    async def read_items(self, refs, *, versions=None, expired=None):
        # Leave headroom for the agent's tool result limit even with a larger Shell budget.
        max_bytes = min(self.file_system.limits.display_bytes, 32 * 1024)
        sources = {t["session_key"]: Session(*t["session_key"].split("/")) for t in refs}
        async with self.sources(sources.values()) as files:
            records, errors = {}, {}
            for key, session in sources.items():
                try:
                    records[key] = await transcript(files, self.resource, session)
                except ExpiredSession as exc:
                    if expired is None:
                        raise
                    errors[key] = str(exc)
            if versions is not None:
                versions.update((str(source.path), source.meta["version"]) for source in records.values())
            result = []
            for turn in refs:
                key = turn["session_key"]
                if key in errors:
                    expired.append((turn, errors[key]))
                    continue
                source = records[key]
                if source.turns_by_start.get(turn["ranges"][0][0]) != turn:
                    if expired is None:
                        raise PermissionError("Source turn changed")
                    expired.append((turn, "Source turn changed"))
                    continue
                for ranges in source.read_ranges(turn, max_bytes):
                    result.append(await source.hint(files, turn, ranges))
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
        return {turn["session_key"] for turn in state.get("ready", [])}
