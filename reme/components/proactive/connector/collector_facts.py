"""Rebuildable, per-collector view of package publication and delivery journals."""

import asyncio
from datetime import datetime
from time import monotonic, perf_counter
from typing import NamedTuple

from ....schema.resource_delivery import ResourceDeliveryReceipt
from ....utils.async_utils import complete_in_thread


class PackageFact(NamedTuple):
    """Delivery and collection facts retained for one published package."""

    collected_at: datetime | None
    rejected: dict
    pending: int
    error: str


class CollectorFacts:
    """Only committed package paths need rereading between external-file reconciliations."""

    def __init__(self, files, roots, job, logger):
        self.files = files
        self.roots = set(roots)
        self.job = job
        self.logger = logger
        self.lock = asyncio.Lock()
        self.packages = {}
        self.dirty = set()
        self.reconcile_at = 0
        self.summary = None

    def changed(self, directory):
        """Mark a package belonging to this collector for the next read."""
        if directory.parent.parent in self.roots:
            self.dirty.add(directory)

    def _package(self, directory):
        value = self.files.read_json(directory / ".delivery.json", {"runtime_names": [], "delivered_to": []})
        collection = self.files.read_json(directory / ".collection.json", {})
        if not isinstance(value, dict) or not isinstance(collection, dict):
            raise ValueError("Invalid collection journal")
        if collection.get("connector_job", value.get("connector_job")) != self.job:
            return None
        delivery = ResourceDeliveryReceipt.model_validate(value)
        stamp = collection.get("collected_at") or value.get("collected_at")
        instant = datetime.fromisoformat(stamp) if isinstance(stamp, str) else None
        if stamp is not None and (instant is None or instant.tzinfo is None):
            raise ValueError("Collection time must include a timezone")
        pending = delivery.pending_count
        return PackageFact(
            instant,
            delivery.rejected,
            pending,
            str(value.get("last_error") or "") if pending else "",
        )

    def _refresh(self, dirty, reconcile):
        started = perf_counter()
        parsed = 0
        if reconcile:
            paths = {self.files.checked(path).parent for root in self.roots for path in root.glob("*/*/metadata.json")}
            for directory in self.packages.keys() - paths:
                del self.packages[directory]
        else:
            paths = dirty
        for directory in paths:
            # External edits and atomic replacements are visible on the next reconciliation.
            if not reconcile and not self.files.checked(directory / "metadata.json").is_file():
                self.packages.pop(directory, None)
                continue
            version = tuple(self.files.version(directory / name) for name in (".collection.json", ".delivery.json"))
            cached = self.packages.get(directory)
            if directory in dirty or cached is None or cached[0] != version:
                parsed += 1
                try:
                    fact = self._package(directory)
                except (OSError, ValueError) as exc:
                    # Keep a damaged journal visible without repeatedly parsing it until it changes.
                    fact = str(exc)
                self.packages[directory] = (version, fact)
        pending, latest, errors = 0, {}, set()
        for directory in sorted(self.packages):
            fact = self.packages[directory][1]
            if isinstance(fact, str):
                errors.add(fact)
                continue
            if fact is None:
                continue
            instant, _, remaining, error = fact
            root = directory.parent.parent
            previous = latest.get(root)
            if (
                previous is None
                or previous.collected_at is None
                or (instant is not None and instant >= previous.collected_at)
            ):
                latest[root] = fact
            pending += remaining
            if error:
                errors.add(error)
        collected = max((fact.collected_at for fact in latest.values() if fact.collected_at is not None), default=None)
        for instant, rejected, _, _ in latest.values():
            if rejected:
                reasons = "; ".join(f"{target}: {reason}" for target, reason in sorted(rejected.items()))
                errors.add(f"{instant.isoformat()} — {reasons}" if instant else reasons)
        elapsed = perf_counter() - started
        if elapsed >= 1:
            self.logger.info(f"Collector {self.job} read {elapsed:.2f}s: checked={len(paths)} parsed={parsed}")
        return {
            "last_collected_at": collected.isoformat() if collected else None,
            "pending_delivery_count": pending if latest else None,
            "last_error": "; ".join(sorted(errors))[:2000] or None,
        }

    async def read(self):
        """Return a shared summary and reconcile external edits at least once per minute of polling."""
        async with self.lock:
            reconcile = monotonic() >= self.reconcile_at
            if reconcile or self.dirty:
                dirty, self.dirty = self.dirty, set()
                try:
                    self.summary = await complete_in_thread(self._refresh, dirty, reconcile)
                except BaseException:
                    self.dirty.update(dirty)
                    self.reconcile_at = 0
                    raise
                if reconcile:
                    self.reconcile_at = monotonic() + 60
            return self.summary
