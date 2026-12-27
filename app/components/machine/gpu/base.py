import platform
import shutil
from concurrent.futures import ThreadPoolExecutor

from . import amd, apple, nvidia


def metric(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def collect():
    if platform.system() == "Darwin":
        return apple.collect()
    providers = [p for p in (amd, nvidia) if shutil.which(p.tool)]
    if not providers:
        return "unavailable", None, "missing_probe"
    devices = []
    failed = False
    with ThreadPoolExecutor(max_workers=2) as pool:

        def probe(provider):
            return list(provider.collect(metric))

        work = [pool.submit(probe, p) for p in providers]
        for future in work:
            try:
                devices.extend(future.result())
            except Exception:
                failed = True
    if failed:
        return ("partial" if devices else "unavailable"), devices or None, "probe_failed"
    return "ok", devices, None
