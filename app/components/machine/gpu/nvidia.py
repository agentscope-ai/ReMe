import csv
import subprocess

tool = "nvidia-smi"


def collect(metric):
    keys = "index,name,utilization.gpu,memory.total,memory.used,temperature.gpu"
    result = subprocess.run(
        [tool, "--query-gpu=" + keys, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=3,
    )
    for index, name, usage, total, used, temp in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        yield {
            "vendor": "nvidia",
            "index": int(index),
            "name": name,
            "usage_percent": metric(usage),
            "total_bytes": int(float(total) * 2**20) if metric(total) is not None else None,
            "used_bytes": int(float(used) * 2**20) if metric(used) is not None else None,
            "temperature": metric(temp),
        }
