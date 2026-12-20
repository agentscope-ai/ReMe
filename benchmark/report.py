"""Render the same raw Shell samples for the detailed report and both READMEs."""

from .common import latency
from .shell import NAMES

READ_SIZES = ("128 B", "512 B", "1 KiB", "2 KiB", "4 KiB", "8 KiB", "16 KiB", "32 KiB")


def readme_reads(report, zh):
    title = "小文件任务（中位数，毫秒）" if zh else "Small files (median, ms)"
    yield f"| {title} | Bash | ReMe Local | ReMe SQLite |"
    yield "| --- | ---: | ---: | ---: |"
    labels = {f"cat-{size.replace(' ', '')}": f"读取 {size}" if zh else f"Read {size}" for size in READ_SIZES}
    for count in (4, 16):
        labels[f"rg-{count}"] = f"用 rg 搜索 {count} 篇 1 KiB 笔记" if zh else f"Search {count} × 1 KiB with rg"
    for row in report["small"]:
        if label := labels.get(row["case"]):
            cells, _ = timings(row, NAMES, report["repeats"], zh=zh, p95=False)
            yield f"| {label} | " + " | ".join(cells) + " |"


def timings(row, names, repeats, *, zh, p95):
    cells, medians = [], {}
    for name in names:
        values = row["samples_ms"][name]
        if name in row["errors"] or not values or len(values) != repeats:
            cells.append("失败" if zh else "FAIL")
            continue
        stats = latency(values)
        medians[name] = stats["median_ms"]
        cell = f"{medians[name]:.2f}"
        if p95:
            cell += f" / {stats['p95_ms']:.2f}"
        cells.append(cell)
    return cells, medians


def small_table(report):
    baseline = "baseline" in report["reme_python_sha256"]
    columns = {"bash": "Bash", "baseline": "Local before", "local": "Local after", "sqlite": "SQLite"}
    if not baseline:
        columns = {"bash": "Bash", "local": "Local", "sqlite": "SQLite"}
    headers = ["Case (median / P95, ms)", *columns.values()]
    if baseline:
        headers.append("Local speedup")
    yield "| " + " | ".join(headers) + " |"
    yield "| --- |" + " ---: |" * (len(headers) - 1)

    for row in report["small"]:
        cells, medians = timings(row, columns, report["repeats"], zh=False, p95=True)
        if baseline:
            valid = medians.get("baseline") and medians.get("local")
            cells.append(f"{medians['baseline'] / medians['local']:.2f}×" if valid else "—")
        yield f"| `{row['case']}` | " + " | ".join(cells) + " |"


def summary(checks, zh=False):
    groups = {
        "read": "读取与检索" if zh else "Read and search",
        "pipeline": "管道与控制流" if zh else "Pipelines and control flow",
        "write": "写入与文件变化" if zh else "File changes",
        "all": "合计" if zh else "Total",
    }
    yield f"| {'结果一致性' if zh else 'Matching results'} | Local ↔ Bash | SQLite ↔ Bash | Local ↔ SQLite |"
    yield "| --- | ---: | ---: | ---: |"
    for category, label in groups.items():
        rows = [row for row in checks if category == "all" or row["category"] == category]
        counts = [sum(row["equal"][key] for row in rows) for key in ("bash/local", "bash/sqlite", "local/sqlite")]
        yield f"| {label} | " + " | ".join(f"{n}/{len(rows)}" for n in counts) + " |"


def performance(tasks, repeats):
    yield "| Task (median / P95, ms) | Bash | ReMe Local | ReMe SQLite | Local/Bash | SQLite/Bash | SQLite/Local |"
    yield "| --- |" + " ---: |" * 6
    for row in tasks:
        cells, medians = timings(row, NAMES, repeats, zh=False, p95=True)
        if len(medians) == 3 and all(medians.values()):
            a, b, c = medians.values()
            cells.extend(f"{n:.2f}×" for n in (b / a, c / a, c / b))
        else:
            cells.extend(["—"] * 3)
        yield f"| `{row['case']}` | " + " | ".join(cells) + " |"


def failures(rows):
    for row in rows:
        for name, error in row["errors"].items():
            yield f"\n- `{row['case']}` ({name}) {error}"


def render(report, locale=None):
    if locale:
        if "small" in report:
            return "\n".join(readme_reads(report, locale == "zh"))
        if "warm" not in report:
            raise ValueError("README tables require a warm run")
        return "\n".join(summary(report["warm"]["checks"], locale == "zh"))
    if "small" in report:
        return "\n".join([*small_table(report), *failures(report["small"])])
    lines = []
    for mode in ("warm", "cli"):
        if mode not in report:
            continue
        section = report[mode]
        lines += [f"## {'Warm workers' if mode == 'warm' else 'Fresh CLI processes'}", ""]
        lines.extend(summary(section["checks"]))
        if section["tasks"]:
            lines += ["", *performance(section["tasks"], report["repeats"])]
        lines.extend(failures(section["checks"] + section["tasks"]))
        lines.append("")
    if not lines:
        raise ValueError("Expected a Shell report")
    return "\n".join(lines).strip()
