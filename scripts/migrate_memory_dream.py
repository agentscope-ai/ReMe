"""Preview or apply the stopped-workspace migration to staggered memory dreams."""

import argparse
import asyncio
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import shutil
from uuid import uuid4

from reme.components.proactive.inbox import EventInbox
from reme.config import resolve_app_config
from reme.core.context import ApplicationContext
from reme.schema.proactive_agent import ProactiveRuntimeDefinition
from reme.utils.files.workspace_files import WorkspaceFiles
from reme.utils.proactive_record import is_date_directory, is_round_record

_OLD_JOB = "daily_memory_cron"
_OLD_TASK = (
    "根据本轮输入及其引用的文件、图片，梳理目前在做的项目，跟进各个项目的进展、难点和更正，整理需要进一步讨论或决定的问题。\n"
    "根据进展的重要性和待讨论、待决策事项判断是否提醒。"
)


def _rows(files, path):
    if not path.exists():
        return []
    files.checked(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _owned(files, daily, source, relative):
    path = files.path(relative)
    return path.parent.parent == daily and is_date_directory(path.parent) and is_round_record(path, source)


def _excluded(rows, owns):
    return [
        row["item"]["id"]
        for row in rows
        if row["source_ref"]
        and row["source_ref"]["source_id"] == f"preset:{_OLD_JOB}"
        and (not row["item"]["paths"] or not all(owns(path) for path in row["item"]["paths"]))
    ]


async def migrate(workspace, *, config_name="proactive", apply=False):
    """Keep durable records intact and use Inbox receipts for skipped old inputs."""
    config = resolve_app_config(config=config_name, workspace_dir=str(workspace), log_config=False)
    context = ApplicationContext(**config)
    files = WorkspaceFiles(Path(context.app_config.workspace_dir))
    cfg = context.app_config
    daily = files.path(cfg.daily_dir)
    metadata = files.path(cfg.metadata_dir)
    agents = files.path(cfg.reme_agent_dir)
    routes = {
        target: (job_name, step.source_runtime)
        for job_name, job in cfg.jobs.items()
        for step in job.steps
        if step.backend == "daily_memory_step"
        for target in step.runtime_names
    }
    sources = set(source for _, source in routes.values())
    legacy = files.read_json(metadata / "memory_dream.json", {})
    if not isinstance(legacy, dict) or any(not isinstance(p, str) or type(v) is not int for p, v in legacy.items()):
        raise ValueError("Invalid legacy memory dream snapshot")
    snapshots, skipped, definitions = {}, {}, {}
    for target, (_, source) in routes.items():
        snapshots[target] = {p: v for p, v in legacy.items() if _owned(files, daily, source, p)}
        directory = files.checked(agents / target)
        receipts = _rows(files, directory / "inbox/inbox_read.jsonl")
        processed = {row["item"]["id"] for receipt in receipts for row in receipt["items"]}
        pending = [
            row for row in _rows(files, directory / "inbox/inbox_unread.jsonl") if row["item"]["id"] not in processed
        ]
        skipped[target] = _excluded(pending, partial(_owned, files, daily, source))
        definition = files.read_json(directory / "config.json", None)
        if definition is not None:
            batch = cfg.components["agent_runtime"][target].max_batch_events
            definitions[target] = ProactiveRuntimeDefinition.model_validate({**definition, "max_batch_events": batch})
    tasks = {}
    for source in sources:
        path = files.checked(agents / source / "TASK.md")
        text = files.read(path) if path.exists() else ""
        tasks[source] = "update_default" if text.strip() == _OLD_TASK else "preserve_custom"
    report = {
        "applied": apply,
        "snapshot_entries": {name: len(value) for name, value in snapshots.items()},
        "skipped_events": {name: len(value) for name, value in skipped.items()},
        "max_batch_events": {name: value.max_batch_events for name, value in definitions.items()},
        "tasks": tasks,
    }
    if not apply:
        return report
    async with AsyncExitStack() as stack:
        inboxes = {}
        # Acquire every owner lock before changing configuration or checkpoints.
        for name in sorted(sources | routes.keys()):
            directory = files.checked(agents / name / "inbox")
            inboxes[name] = await stack.enter_async_context(
                EventInbox(
                    app_context=context,
                    agent_name=name,
                    directory=directory.relative_to(files.workspace).as_posix(),
                    claim_max_items=30,
                ),
            )
        backup = files.checked(
            metadata
            / "memory_dream_migration_backup"
            / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:6]),
        )
        paths = [metadata / "memory_dream.json", metadata / f"proactive/connectors/{_OLD_JOB}.json"]
        for name in sources | routes.keys():
            paths.extend(
                agents / name / relative
                for relative in (
                    "TASK.md",
                    "config.json",
                    "inbox/inbox_read.jsonl",
                    "inbox/inbox_unread.jsonl",
                )
            )
        for path in paths:
            if path.is_file():
                files.checked(path)
                target = files.checked(backup / path.relative_to(files.workspace))
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        report["backup"] = str(backup)
        for target, (job_name, source) in routes.items():
            path = files.checked(metadata / "memory_dream" / f"{target}.json")
            if not path.exists():
                files.write_json(path, snapshots[target])
            if target in definitions:
                files.write_json(agents / target / "config.json", definitions[target].model_dump(mode="json"))
            inbox = inboxes[target]
            rows, offset = [], 0
            while True:
                page = await inbox.read(state="pending", offset=offset, limit=100)
                rows.extend(page["items"])
                offset += len(page["items"])
                if offset >= page["total"]:
                    break
            excluded = _excluded(rows, partial(_owned, files, daily, source))
            # Migration receipts must not evict existing processing or handoff receipts.
            inbox.max_read_items = max(
                inbox.max_read_items,
                sum(len(receipt.item_ids) for receipt in await inbox.receipts()) + len(await inbox.pending_ids()),
            )
            while batch := await inbox.claim(item_ids=excluded):
                await inbox.ack(batch["token"], metadata={"skipped": "memory_dream_source_changed"})
            report["skipped_events"][target] = len(excluded)
            control = files.checked(metadata / f"proactive/connectors/{job_name}.json")
            old_control = files.read_json(metadata / f"proactive/connectors/{_OLD_JOB}.json", None)
            if old_control and not control.exists():
                files.write_json(
                    control,
                    {
                        "schema_version": 1,
                        "connector_job": job_name,
                        "enabled": old_control["enabled"],
                        "runtime_names": [target] if target in old_control.get("runtime_names", routes) else [],
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
        for source, action in tasks.items():
            path = files.checked(agents / source / "TASK.md")
            if action == "update_default" and files.read(path).strip() == _OLD_TASK:
                files.write(path, cfg.components["agent_runtime"][source].initial_task)
    return report


def main():
    """Default to a read-only preview; applying requires stopped Inbox owners."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--config", default="proactive")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        result = asyncio.run(migrate(args.workspace, config_name=args.config, apply=args.apply))
    except BlockingIOError:
        parser.error("Workspace Inbox owners are running; stop the ReMe service before using --apply")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
