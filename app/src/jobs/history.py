from collections import Counter, defaultdict, deque
from time import monotonic

from ..schema.common import now, uid


class JobHistory:
    def __init__(self, limit):
        self.active = {}
        self.finished = defaultdict(lambda: deque(maxlen=limit))
        self.counts = defaultdict(Counter)
        self.started = now()

    def start(self, name, phase, worker, parent=None):
        data = {
            "job": name,
            "phase": phase,
            "worker_id": worker,
            "execution_id": uid(),
            "request_id": parent["request_id"] if parent else uid(),
            "started_at": now(),
            "state": "running",
            "task_ids": [],
        }
        if parent:
            data["parent_execution_id"] = parent["execution_id"]
        self.active[data["execution_id"]] = data
        self.counts[name]["total"] += 1
        return data

    def finish(self, data, start, state):
        name = data["job"]
        data.update(finished_at=now(), state=state, duration_ms=round((monotonic() - start) * 1000, 3))
        step = data.pop("step", None)
        if state == "failed":
            data["failed_step"] = step
        self.active.pop(data["execution_id"])
        self.counts[name][state] += 1
        self.counts[name]["duration"] += data["duration_ms"]
        self.finished[name].appendleft(data)

    def stats(self, name):
        c = self.counts[name]
        done = c["succeeded"] + c["failed"] + c["cancelled"]
        return {
            "name": name,
            "since": self.started,
            "total": c["total"],
            "running": c["total"] - done,
            "succeeded": c["succeeded"],
            "failed": c["failed"],
            "cancelled": c["cancelled"],
            "mean_ms": c["duration"] / done if done else None,
        }
