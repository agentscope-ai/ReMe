"""Render the same raw Shell samples for the detailed report and both READMEs."""

from .common import latency
from .shell import NAMES

FEATURED = {
    "cat-1KiB": ("Read 1 KiB", "读取 1 KiB 笔记"),
    "sed-4MiB": ("Extract 20 lines from 4 MiB", "从 4 MiB 日志提取 20 行"),
    "rg-1000": ("Search 1,000 notes", "搜索 1,000 篇笔记"),
    "head-early": ("First 5 hits near the start of 4 MiB", "在 4 MiB 日志开头取前 5 条命中"),
    "dedup-1000": ("Deduplicate tasks across 1,000 notes", "合并 1,000 篇笔记的待办并去重"),
    "append-4MiB": ("Append 1 byte to 4 MiB", "向 4 MiB 日志追加 1 字节"),
}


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
        cells = []
        medians = []
        for name in NAMES:
            samples = row["samples_ms"][name]
            if name in row["errors"] or len(samples) != repeats:
                cells.append("失败" if zh else "FAIL")
                continue
            stats = latency(samples)
            medians.append(stats["median_ms"])
            cells.append(f"{stats['median_ms']:.2f} / {stats['p95_ms']:.2f}")
        if not locale:
            if len(medians) == 3 and all(medians):
                a, b, c = medians
                cells.extend(f"{n:.2f}×" for n in (b / a, c / a, c / b))
            else:
                cells.extend(["—"] * 3)
        yield f"| {label} | " + " | ".join(cells) + " |"


def render(report, locale=None):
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
        for row in section["checks"] + section["tasks"]:
            for name, error in row["errors"].items():
                lines.append(f"\n- `{row['case']}` ({name}) {error}")
        lines.append("")
    if not lines:
        raise ValueError("README tables require a warm run")
    return "\n".join(lines).strip()
