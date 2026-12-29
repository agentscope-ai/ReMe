import time

import psutil

from ..schema.common import now


class Sampler:
    def __init__(self):
        self.previous = {}
        self.last_sample = None
        self.snapshot = {}
        self.by_task = {}

    def sample(self, identities):
        ts = time.monotonic()
        current = {}
        seen = set()
        values = {}
        partial = False
        for key, (pid, created) in identities.items():
            try:
                root = psutil.Process(pid)
                if root.create_time() != created:
                    raise psutil.NoSuchProcess(pid)
                processes = [root] if key == "daemon" else [root, *root.children(recursive=True)]
            except psutil.Error:
                partial = True
                continue
            cpu = None
            rss = None
            for proc in processes:
                try:
                    identity = proc.pid, proc.create_time()
                    if identity in seen:
                        continue
                    seen.add(identity)
                    usage = proc.cpu_times()
                    total = usage.user + usage.system
                    rss = (rss or 0) + proc.memory_info().rss
                    current[identity] = (ts, total)
                    if identity in self.previous:
                        t, old = self.previous[identity]
                        if ts > t:
                            cpu = (cpu or 0) + max(0, total - old) * 100 / (ts - t)
                        else:
                            partial = True
                    else:
                        partial = True
                except psutil.Error:
                    partial = True
            values[key] = {"rss_bytes": rss, "cpu_percent": round(cpu, 2) if cpu is not None else None}
        self.previous = current

        def combined(group):
            result = {}
            for field in ("rss_bytes", "cpu_percent"):
                numbers = [v[field] for v in group if v[field] is not None]
                result[field] = sum(numbers) if numbers else None
            return result

        at = now()
        tasks = {k: dict(v, sampled_at=at) for k, v in values.items() if k not in ("worker", "daemon")}
        self.by_task = tasks
        self.snapshot = {
            "sampled_at": at,
            "window_ms": round((ts - self.last_sample) * 1000) if self.last_sample is not None else None,
            "status": "partial" if partial else "ok",
            "daemon": values.get("daemon"),
            "worker": values.get("worker"),
            "tasks": combined(tasks.values()),
            "total": combined(values.values()),
        }
        self.last_sample = ts
