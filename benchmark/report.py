"""Render the same raw Shell samples for the detailed report and both READMEs."""

from .common import latency
from .shell import NAMES

FEATURED = {
    "sed-4MiB": ("Extract 20 lines from 4 MiB", "从 4 MiB 日志提取 20 行"),
    "rg-1000": ("Search 1,000 notes", "搜索 1,000 篇笔记"),
    "head-early": ("First 5 hits near the start of 4 MiB", "在 4 MiB 日志开头取前 5 条命中"),
    "dedup-1000": ("Deduplicate tasks across 1,000 notes", "合并 1,000 篇笔记的待办并去重"),
    "append-4MiB": ("Append 1 byte to 4 MiB", "向 4 MiB 日志追加 1 字节"),
}


SMALL_FEATURED = {
    "cat-128B": ("Read 128 B", "读 128 B"),
    "cat-1KiB": ("Read 1 KiB", "读 1 KiB"),
    "cat-4KiB": ("Read 4 KiB", "读 4 KiB"),
    "cat-32KiB": ("Read 32 KiB", "读 32 KiB"),
    "head": ("First 5 lines of 8 KiB", "8 KiB 取前 5 行"),
    "range": ("Lines 61–65 of 8 KiB", "8 KiB 取第 61–65 行"),
    "rg": ("Search 8 KiB with rg", "8 KiB 用 rg 搜索"),
    "cat-16KiB": ("Read 1 × 16 KiB", "读 1 × 16 KiB"),
    "cat-4x4096": ("Read 4 × 4 KiB", "读 4 × 4 KiB"),
    "cat-16x1024": ("Read 16 × 1 KiB", "读 16 × 1 KiB"),
    "cat-64x256": ("Read 64 × 256 B", "读 64 × 256 B"),
    "rg-4": ("Search 4 × 1 KiB with rg", "用 rg 搜索 4 × 1 KiB"),
    "rg-16": ("Search 16 × 1 KiB with rg", "用 rg 搜索 16 × 1 KiB"),
    "rg-32": ("Search 32 × 1 KiB with rg", "用 rg 搜索 32 × 1 KiB"),
}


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


def small_table(report, locale):
    zh = locale == "zh"
    baseline = "baseline" in report["reme_python_sha256"]
    columns = {"bash": "Bash"}
    if baseline:
        columns["baseline"] = "Local 改前" if zh else "Local before"
    columns["local"] = ("Local 改后" if zh else "Local after") if baseline else "Local"
    columns["sqlite"] = "SQLite"
    headers = ["小文件任务（中位数，毫秒）" if zh else "Small files (median, ms)", *columns.values()]
    if not locale:
        headers[0] = "Case (median / P95, ms)"
    if baseline:
        headers.append("Local 提速" if zh else "Local speedup")
    yield "| " + " | ".join(headers) + " |"
    yield "| --- |" + " ---: |" * (len(headers) - 1)

    tasks = {row["case"]: row for row in report["small"]}
    for case in SMALL_FEATURED if locale else tasks:
        row = tasks[case]
        label = SMALL_FEATURED[case][int(zh)] if locale else f"`{case}`"
        cells, medians = timings(row, columns, report["repeats"], zh=zh, p95=not locale)
        if baseline:
            valid = medians.get("baseline") and medians.get("local")
            cells.append(f"{medians['baseline'] / medians['local']:.2f}×" if valid else "—")
        yield f"| {label} | " + " | ".join(cells) + " |"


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


def performance(tasks, repeats, locale):
    zh = locale == "zh"
    title = "任务（中位数 / P95，毫秒）" if zh else "Task (median / P95, ms)"
    extra = "" if locale else " Local/Bash | SQLite/Bash | SQLite/Local |"
    yield f"| {title} | Bash | ReMe Local | ReMe SQLite |" + extra
    yield "| --- |" + " ---: |" * (3 if locale else 6)
    if locale:
        by_name = {row["case"]: row for row in tasks}
        tasks = [by_name[name] for name in FEATURED if name in by_name]
    for row in tasks:
        case = row["case"]
        label = FEATURED[case][int(zh)] if locale else f"`{case}`"
        cells, medians = timings(row, NAMES, repeats, zh=zh, p95=True)
        if not locale:
            if len(medians) == 3 and all(medians.values()):
                a, b, c = medians.values()
                cells.extend(f"{n:.2f}×" for n in (b / a, c / a, c / b))
            else:
                cells.extend(["—"] * 3)
        yield f"| {label} | " + " | ".join(cells) + " |"


def failures(rows):
    for row in rows:
        for name, error in row["errors"].items():
            yield f"\n- `{row['case']}` ({name}) {error}"


def render(report, locale=None):
    if "small" in report:
        return "\n".join([*small_table(report, locale), *failures(report["small"])])
    lines = []
    for mode in ("warm", "cli"):
        if mode not in report or (locale and mode == "cli"):
            continue
        section = report[mode]
        if not locale:
            lines += [f"## {'Warm workers' if mode == 'warm' else 'Fresh CLI processes'}", ""]
        lines.extend(summary(section["checks"], locale == "zh"))
        if section["tasks"]:
            lines += ["", *performance(section["tasks"], report["repeats"], locale)]
        lines.extend(failures(section["checks"] + section["tasks"]))
        lines.append("")
    if not lines:
        raise ValueError("README tables require a warm run")
    return "\n".join(lines).strip()
