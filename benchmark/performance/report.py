"""Render the same raw Shell samples for the detailed report and both READMEs."""

from .common import latency
from .shell import NAMES

READ_SIZES = ("1 KiB", "16 KiB", "32 KiB", "64 KiB")


def readme_reads(report, zh):
    title = "小文件任务（中位数，毫秒）" if zh else "Small files (median, ms)"
    yield f"| {title} | Bash | ReMe Local | ReMe SQLite |"
    yield "| --- | ---: | ---: | ---: |"
    labels = {f"cat-{size.replace(' ', '')}": f"读取 {size}" if zh else f"Read {size}" for size in READ_SIZES}
    for count in (4, 16, 32, 64):
        labels[f"rg-{count}"] = f"用 rg 搜索 {count} 篇 1 KiB 笔记" if zh else f"Search {count} × 1 KiB with rg"
    for row in report["small"]:
        if label := labels.get(row["case"]):
            cells = timings(row, report["repeats"], zh=zh, p95=False)
            yield f"| {label} | " + " | ".join(cells) + " |"


def timings(row, repeats, *, zh=False, p95=True):
    for name in NAMES:
        values = row["samples_ms"][name]
        if name in row["errors"] or not values or len(values) != repeats:
            yield "失败" if zh else "FAIL"
            continue
        stats = latency(values)
        cell = f"{stats['median_ms']:.2f}"
        if p95:
            cell += f" / {stats['p95_ms']:.2f}"
        yield cell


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
    yield "| Task (median / P95, ms) | Bash | ReMe Local | ReMe SQLite |"
    yield "| --- | ---: | ---: | ---: |"
    for row in tasks:
        yield f"| `{row['case']}` | " + " | ".join(timings(row, repeats)) + " |"


def failures(rows):
    for row in rows:
        for name, error in row["errors"].items():
            yield f"\n- `{row['case']}` ({name}) {error}"


def render(report, locale=None):
    if "small" in report:
        checks = report["checks"]
        tasks = report["small"]
        if locale:
            matched = sum(not row["errors"] and all(row["equal"].values()) for row in checks)
            score = f"{matched}/{len(checks)}"
            system = report["environment"]["system"]
            if locale == "zh":
                intro = f"ReMe Local 和 SQLite 在 **{score}** 个脚本上与 Bash 结果一致。"
                intro += f"每项在 {system} 常驻进程中预热后测 {report['repeats']} 次。"
            else:
                intro = f"ReMe Local and SQLite matched Bash on **{score}** scripts. "
                intro += f"Each task ran {report['repeats']} times after warm-up in persistent {system} processes."
            return "\n".join([intro, "", *readme_reads(report, locale == "zh"), *failures(checks + tasks)])
        table = performance(tasks, report["repeats"])
        return "\n".join([*table, "", *summary(checks), *failures(checks + tasks)])
    if locale:
        if "warm" not in report:
            raise ValueError("README tables require a warm run")
        return "\n".join(summary(report["warm"]["checks"], locale == "zh"))
    lines = []
    for mode in ("warm", "cli"):
        if mode not in report:
            continue
        section = report[mode]
        lines += [f"### {'Warm workers' if mode == 'warm' else 'Fresh CLI processes'}", ""]
        lines.extend(summary(section["checks"]))
        if section["tasks"]:
            lines += ["", *performance(section["tasks"], report["repeats"])]
        lines.extend(failures(section["checks"] + section["tasks"]))
        lines.append("")
    if not lines:
        raise ValueError("Expected a Shell report")
    return "\n".join(lines).strip()
