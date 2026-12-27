import asyncio
import platform
import time
from copy import deepcopy
from typing import get_args

from ...core.registry import register
from ...schema import Section
from ...schema.job import now
from .base import MachineComponent


@register("local")
class LocalMachineComponent(MachineComponent):
    def __init__(self, **params):
        super().__init__(**params)
        self.previous = {}
        self.cache = {}
        self.locks = {k: asyncio.Lock() for k in get_args(Section)}

    def read(self, key):
        import psutil

        data: dict[str, object]
        if key == "gpu":
            from .gpu import collect

            return collect()
        if key == "cpu":
            data = {
                "model": platform.processor(),
                "logical": psutil.cpu_count(),
                "physical": psutil.cpu_count(False),
                "usage_percent": psutil.cpu_percent(0.1),
            }
        elif key == "system":
            data = {
                "os": platform.system(),
                "architecture": platform.machine(),
                "uptime_seconds": time.time() - psutil.boot_time(),
            }
        elif key in ("memory", "swap"):
            m = psutil.virtual_memory() if key == "memory" else psutil.swap_memory()
            data = {
                "total_bytes": m.total,
                "used_bytes": m.used,
                "usage_percent": m.percent,
                "available_bytes": getattr(m, "available", m.free),
            }
        else:
            if key == "disk":
                if self.app is None:
                    raise RuntimeError("disk probe requires an application workspace")
                p = self.app.paths.workspace
                while not p.exists():
                    p = p.parent
                disk = psutil.disk_usage(str(p))
                data = {"total_bytes": disk.total, "available_bytes": disk.free}
                counter = psutil.disk_io_counters()
                names = ("read_bytes", "write_bytes")
            else:
                data = {}
                counter = psutil.net_io_counters()
                names = ("bytes_sent", "bytes_recv")
            t = time.monotonic()
            prev, ts = self.previous.get(key, (None, 0))
            for f in names:
                delta = getattr(counter, f) - getattr(prev, f) if prev and counter else -1
                data[f + "_per_second"] = round(delta / (t - ts)) if delta >= 0 else None
            self.previous[key] = counter, t
        return "ok", data, None

    async def section(self, k):
        async with self.locks[k]:
            ts, item = self.cache.get(k, (0, None))
            if item and time.monotonic() - ts < 5:
                return item
            try:
                status, data, reason = await asyncio.to_thread(self.read, k)
            except Exception:
                status, data, reason = "unavailable", None, "probe_failed"
            item = {"status": status, "data": data, "reason": reason, "sampled_at": now()}
            self.cache[k] = (time.monotonic(), item)
            return item

    async def status(self, sections=None):
        keys = get_args(Section) if sections is None else sections
        values = await asyncio.gather(*(self.section(k) for k in keys))
        states = {v["status"] for v in values}
        return {
            "sampled_at": now(),
            "sections": dict(zip(keys, deepcopy(values), strict=True)),
            "status": next(iter(states)) if len(states) == 1 else "partial",
        }
