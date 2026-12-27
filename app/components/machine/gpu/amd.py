import json
import subprocess

tool = "rocm-smi"


def collect(metric):
    output = subprocess.run(
        [tool, "--showproductname", "--showuse", "--showmeminfo", "vram", "--json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=3,
    )
    for card, row in json.loads(output.stdout).items():
        if card.startswith("card"):
            yield {
                "vendor": "amd",
                "index": int(card[4:]),
                "name": row.get("Card series"),
                "usage_percent": metric(row.get("GPU use (%)")),
                "total_bytes": metric(row.get("VRAM Total Memory (B)")),
                "used_bytes": metric(row.get("VRAM Total Used Memory (B)")),
            }
