"""One-shot migration preserves memory, receipts and independent progress."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

from pathlib import Path

import pytest

from reme.components.proactive.connector.controls import ConnectorControls
from reme.components.proactive.inbox import EventInbox
from reme.core.context import ApplicationContext
from reme.schema import Event
from reme.schema.proactive_trace import SourceRef
from reme.utils.files.workspace_files import WorkspaceFiles
from scripts.migrate_memory_dream import migrate, _OLD_TASK
from .proactive_helpers import running_system
from .test_memory_dream import memory_runtimes, source_note, NAMES


def snapshot(root, *, read_owner_locks=True):
    return {
        path.relative_to(root).as_posix(): (
            None if not read_owner_locks and path.name == ".lock" and path.parent.name == "inbox" else path.read_bytes()
        )
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("custom_task", [False, True])
@pytest.mark.asyncio
async def test_migration_is_readonly_by_default_and_preserves_existing_data(tmp_path, custom_task):
    note = source_note(tmp_path)
    wanted = note.relative_to(tmp_path).as_posix()
    other = wanted.replace("proactive_memory_", "proactive_fin_")
    source = SourceRef(source_id="preset:daily_memory_cron", name="Old scan", trigger_type="event")
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, _, _):
        for name in NAMES:
            runtime = await manager.resolve(name)
            for identifier, path in (("wanted", wanted), ("excluded", other), ("processed", other)):
                await runtime.inbox.append(
                    Event(
                        id=identifier,
                        event_ts=manager.now(),
                        source="daily_memory",
                        description="Old event",
                        paths=[path],
                    ),
                    source_ref=source,
                )
            batch = await runtime.inbox.claim(item_ids=["processed"])
            await runtime.inbox.ack(batch["token"], metadata={"kept": True})
            await runtime.inbox.append(
                Event(
                    id="external",
                    event_ts=manager.now(),
                    source="external",
                    description="Unrelated input",
                    paths=[other],
                ),
            )
    files = WorkspaceFiles(tmp_path)
    files.write_json(files.path("metadata/memory_dream.json"), {wanted: 1, other: 2})
    for name in NAMES:
        path = files.path(f"reme_agents/{name}/config.json")
        definition = files.read_json(path, None)
        files.write_json(path, {**definition, "max_batch_events": 20})
    task_path = files.path("reme_agents/proactive_memory/TASK.md")
    task = "User-specific task requirements" if custom_task else _OLD_TASK + "\n"
    files.write(task_path, task)
    await ConnectorControls(tmp_path, "metadata").update("daily_memory_cron", enabled=False, runtime_names=[NAMES[0]])
    before = snapshot(tmp_path)
    preview = await migrate(tmp_path)
    assert snapshot(tmp_path) == before
    assert preview["snapshot_entries"] == {name: 1 for name in NAMES}
    assert preview["skipped_events"] == {name: 1 for name in NAMES}
    assert preview["tasks"]["proactive_memory"] == ("preserve_custom" if custom_task else "update_default")
    result = await migrate(tmp_path, apply=True)
    assert Path(result["backup"]).is_dir()
    assert (Path(result["backup"]) / "reme_agents/proactive_memory/TASK.md").read_text() == task
    assert files.read_json(files.path("metadata/memory_dream.json"), {}) == {wanted: 1, other: 2}
    assert note.read_text() == "Evidence"
    for name in NAMES:
        assert files.read_json(files.path(f"metadata/memory_dream/{name}.json"), {}) == {wanted: 1}
        assert files.read_json(files.path(f"reme_agents/{name}/config.json"), {})["max_batch_events"] == 30
        control = await ConnectorControls(tmp_path, "metadata").read(f"{name}_cron")
        assert not control["enabled"]
        assert control["runtime_names"] == ([name] if name == NAMES[0] else [])
        context = ApplicationContext(workspace_dir=str(tmp_path))
        async with EventInbox(app_context=context, directory=f"reme_agents/{name}/inbox") as inbox:
            assert await inbox.pending_ids() == {"wanted", "external"}
            receipts = await inbox.receipts()
            assert any(row.item_ids == ["processed"] and row.metadata["kept"] for row in receipts)
            assert any(row.item_ids == ["excluded"] and row.metadata["skipped"] for row in receipts)
    if custom_task:
        assert task_path.read_text() == task
    else:
        assert "用户明确的偏好" in task_path.read_text()
    checkpoint = files.path(f"metadata/memory_dream/{NAMES[0]}.json")
    files.write_json(checkpoint, {wanted: 3})
    repeated = await migrate(tmp_path, apply=True)
    assert repeated["skipped_events"] == {name: 0 for name in NAMES}
    assert files.read_json(checkpoint, {}) == {wanted: 3}


@pytest.mark.asyncio
async def test_migration_refuses_running_inbox_owners_without_changing_files(tmp_path):
    async with running_system(tmp_path, runtimes=memory_runtimes()):
        # Windows protects the locked byte from reads for as long as the Inbox is open.
        before = snapshot(tmp_path, read_owner_locks=False)
        with pytest.raises(BlockingIOError):
            await migrate(tmp_path, apply=True)
        assert snapshot(tmp_path, read_owner_locks=False) == before


@pytest.mark.asyncio
async def test_migration_drains_excluded_events_across_byte_limited_claims(tmp_path):
    source = SourceRef(source_id="preset:daily_memory_cron", name="Old scan", trigger_type="event")
    async with running_system(tmp_path, runtimes=memory_runtimes()) as (manager, _, _):
        runtime = await manager.resolve(NAMES[0])
        for index in range(35):
            await runtime.inbox.append(
                Event(
                    id=f"excluded-{index}",
                    event_ts=manager.now(),
                    source="daily_memory",
                    description="x" * 3000,
                    paths=["daily/2026-12-01/proactive_fin_120000.md"],
                ),
                source_ref=source,
            )
    result = await migrate(tmp_path, apply=True)
    assert result["skipped_events"][NAMES[0]] == 35
    context = ApplicationContext(workspace_dir=str(tmp_path))
    async with EventInbox(app_context=context, directory=f"reme_agents/{NAMES[0]}/inbox") as inbox:
        assert not await inbox.pending_ids()
        assert sum(len(receipt.item_ids) for receipt in await inbox.receipts()) == 35
