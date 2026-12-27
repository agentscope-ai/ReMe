"""Apple Silicon shares system memory. Never add it to dedicated VRAM totals."""

import plistlib
import subprocess


def collect():
    result = subprocess.run(
        ["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-a"],
        capture_output=True,
        timeout=3,
        check=True,
    )
    devices = []
    for card in plistlib.loads(result.stdout):
        if not card.get("IOClass", "").startswith("AGX"):
            continue
        stats = card.get("PerformanceStatistics", {})
        name = card.get("model")
        if isinstance(name, bytes):
            name = name.rstrip(b"\0").decode(errors="replace")
        devices.append(
            {
                "vendor": "apple",
                "name": name,
                "index": len(devices),
                "usage_percent": stats.get("Device Utilization %"),
                "shared_memory_used_bytes": stats.get("In use system memory"),
                "used_bytes": None,
                "total_bytes": None,
            }
        )
    if not devices:
        return "unsupported", None, "apple_gpu_probe_unavailable"
    if any(device["usage_percent"] is None for device in devices):
        return "partial", devices, "utilization_unavailable"
    return "ok", devices, None
