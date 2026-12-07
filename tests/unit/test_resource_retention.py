"""Resource TTL policies, durable reference protection and safe deletion."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from functools import wraps
from datetime import date, datetime, timezone
import json
import os
import shutil
from threading import Event as ThreadEvent
from pathlib import Path

import pytest
from pydantic import ValidationError

from reme.components.job import CronJob
from reme.components.proactive.inbox import EventInbox
from reme.config import resolve_app_config
from reme.core.context import ApplicationContext
from reme.schema import Event, ResourceCleanupPolicy
from reme.steps.file_io.cleanup_resource import CleanupResourceStep
from reme.utils.files.path_lock import get_path_lock
from reme.utils.files.resource_handoff import acknowledge_upload_handoffs, register_upload_handoff
from reme.schema.resource_delivery import ResourceUploadHandoff
from reme.utils.files.resource_cleanup import ResourceCleanup
from reme.utils.files.workspace_files import WorkspaceFiles


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    class Clock(datetime):
        """Use one instant with real application-timezone conversion."""

        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 7, 0, 30, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr("reme.steps.file_io.cleanup_resource.datetime", Clock)


def write(workspace, path, value="payload"):
    target = workspace / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value) if isinstance(value, (dict, list)) else value)
    return target


def cleanup(workspace, **kwargs):
    return CleanupResourceStep(app_context=ApplicationContext(workspace_dir=str(workspace), **kwargs))


@pytest.mark.asyncio
async def test_default_three_days_discovers_sources_and_preserves_non_dated_state(tmp_path):
    expired = ["resource/2026-12-04/raw.txt", "resource/new_source/2026-12-04/batch/payload.txt"]
    retained = [
        "resource/new_source/2026-12-05/recent.txt",
        "resource/2026-12-08/future.txt",
        "resource/2026-02-30/invalid.txt",
        "resource/20261201/noncanonical.txt",
        "resource/loose.txt",
        "resource/new_source/progress.jsonl",
        "archive/2026-01-01/permanent.txt",
    ]
    for path in [*expired, *retained]:
        write(tmp_path, path)
    response = await cleanup(tmp_path)()
    assert response.success
    assert all(not (tmp_path / path).exists() for path in expired)
    assert all((tmp_path / path).exists() for path in retained)
    assert not (await cleanup(tmp_path)()).metadata["deleted_paths"]
    assert not (tmp_path / "metadata/file_catalog").exists()


@pytest.mark.asyncio
async def test_directory_overrides_are_specific_and_cannot_be_bypassed_by_parent_deletion(tmp_path):
    expired = [
        "resource/screenshot/2026-12-06/a.png",
        "resource/screenshot/fast/2026-12-06/a.png",
        "resource/2026-12-01/remove.txt",
    ]
    retained = [
        "resource/screenshot/keep/2026-12-04/a.png",
        "resource/screenshot-other/2026-12-06/a.png",
        "resource/2026-12-01/archive/keep.txt",
    ]
    for path in [*expired, *retained]:
        write(tmp_path, path)
    response = await cleanup(tmp_path)(overrides={"screenshot": 1, "screenshot/keep": 7, "2026-12-01/archive": 10})
    assert response.success
    assert all(not (tmp_path / path).exists() for path in expired)
    assert all((tmp_path / path).exists() for path in retained)


@pytest.mark.asyncio
async def test_configured_timezone_and_custom_resource_root(tmp_path):
    target = write(tmp_path, "assets/tmp/2026-12-04/raw.txt")
    step = cleanup(tmp_path, timezone="America/Los_Angeles", resource_dir="assets/tmp")
    assert (await step()).success and target.exists()
    assert (await step(ttl_days=2)).success and not target.exists()


@pytest.mark.parametrize("ttl", [0, -1, True, 1.5, "3", None])
@pytest.mark.asyncio
async def test_invalid_ttl_fails_before_deleting(tmp_path, ttl):
    path = write(tmp_path, "resource/2026-01-01/a.txt")
    with pytest.raises(ValidationError):
        await cleanup(tmp_path)(ttl_days=ttl)
    assert path.exists()


@pytest.mark.parametrize(
    "overrides",
    [
        {"../archive": 1},
        {"/tmp": 1},
        {"~/resource": 1},
        {"C:/tmp": 1},
        {"": 1},
        {".": 1},
        {"source//child": 1},
        {"source/*": 1},
        {"source": 0},
        {"source": True},
        {"source": "1"},
    ],
)
def test_invalid_overrides_are_rejected(overrides):
    with pytest.raises(ValidationError):
        ResourceCleanupPolicy(overrides=overrides)


@pytest.mark.parametrize("resource_dir", ["", ".", "..", "resource/../archive", "~/resource", "/tmp"])
@pytest.mark.asyncio
async def test_unsafe_roots_fail_before_deleting(tmp_path, resource_dir):
    path = write(tmp_path, "resource/2026-01-01/a.txt")
    with pytest.raises(ValueError):
        await cleanup(tmp_path, resource_dir=resource_dir)()
    assert path.exists()


@pytest.mark.asyncio
async def test_links_are_not_followed_and_overrides_cannot_split_packages(tmp_path):
    permanent = write(tmp_path, "archive/2026-01-01/keep.txt")
    root = tmp_path / "resource"
    root.mkdir()
    (root / "2026-01-01").symlink_to(permanent.parent, target_is_directory=True)
    (root / "alias").symlink_to(tmp_path / "archive", target_is_directory=True)
    with pytest.raises(ValueError):
        await cleanup(tmp_path)(overrides={"alias": 1})
    (tmp_path / "linked").symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError):
        await cleanup(tmp_path, resource_dir="linked")()
    assert (await cleanup(tmp_path)()).success and permanent.exists()
    write(tmp_path, "resource/source/2026-12-01/batch/metadata.json", {})
    with pytest.raises(ValueError, match="above resource packages"):
        await cleanup(tmp_path)(overrides={"source/2026-12-01/batch": 1})


@pytest.mark.asyncio
async def test_scoped_requests_fail_closed(tmp_path):
    path = write(tmp_path, "resource/2026-01-01/a.txt")
    for allowed in (["daily"], "invalid", {}):
        with pytest.raises(PermissionError):
            await cleanup(tmp_path)(_allowed_paths=allowed)
    assert path.exists()


@pytest.mark.asyncio
async def test_pending_and_claimed_events_protect_packages_until_ack(tmp_path):
    path = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")
    write(tmp_path, "resource/source/2026-12-01/batch/metadata.json", {})
    sibling = write(tmp_path, "resource/source/2026-12-01/other/a.txt")
    context = ApplicationContext(workspace_dir=str(tmp_path))
    async with EventInbox(directory="reme_agents/agent/inbox", app_context=context) as inbox:
        await inbox.append(
            Event(
                event_ts=datetime.now(timezone.utc),
                source="source",
                description="new",
                paths=[path.relative_to(tmp_path).as_posix()],
            ),
        )
        assert (await cleanup(tmp_path)()).success and path.exists() and not sibling.exists()
        batch = await inbox.claim()
        response = await cleanup(tmp_path)()
        assert response.success and path.exists() and response.metadata["skipped_paths"]
        await inbox.ack(batch["token"])
        assert (await cleanup(tmp_path)()).success and not path.exists()


@pytest.mark.asyncio
async def test_unloaded_runtime_journals_are_protected_and_corruption_stops_cleanup(tmp_path):
    path = write(tmp_path, "resource/source/2026-12-01/a.txt")
    journal = "reme_agents/disabled/inbox/inbox_unread.jsonl"
    item = Event(
        event_ts=datetime.now(timezone.utc),
        source="source",
        description="pending",
        paths=[path.relative_to(tmp_path).as_posix()],
    )
    write(tmp_path, journal, json.dumps({"item": item.model_dump(mode="json")}) + "\n")
    assert (await cleanup(tmp_path)()).success and path.exists()
    write(tmp_path, journal, "{incomplete")
    with pytest.raises(ValueError):
        await cleanup(tmp_path)()
    assert path.exists()


@pytest.mark.asyncio
async def test_delivery_and_harness_checkpoints_protect_unresolved_packages(tmp_path):
    pending = write(tmp_path, "resource/source/2026-12-01/pending/a.txt")
    completed = write(tmp_path, "resource/source/2026-12-01/completed/a.txt")
    for path, delivered in [(pending, []), (completed, ["agent"])]:
        write(tmp_path, str(path.parent.relative_to(tmp_path) / "metadata.json"), {})
        write(
            tmp_path,
            str(path.parent.relative_to(tmp_path) / ".delivery.json"),
            {"runtime_names": ["agent"], "delivered_to": delivered},
        )
    trace = write(tmp_path, "resource/codex_trace/2026-12-01/batch/dialogue.jsonl")
    stage = write(tmp_path, "resource/codex_dialogue/2026-12-01/.harness-batch/dialogue.md")
    state = write(
        tmp_path,
        "resource/codex_dialogue/pending.json",
        {
            "trace": {"resource": {"path": "resource/codex_trace/2026-12-01/batch"}},
            "dialogue": {"resource": {"path": "resource/codex_dialogue/2026-12-01/batch"}, "stage": ".harness-batch"},
        },
    )
    assert (await cleanup(tmp_path)()).success
    assert pending.exists() and trace.exists() and stage.exists() and state.exists() and not completed.exists()


@pytest.mark.asyncio
async def test_source_lock_serializes_cleanup_with_producers(tmp_path):
    path = write(tmp_path, "resource/source/2026-12-01/a.txt")
    async with await get_path_lock(tmp_path / "resource/source"):
        task = asyncio.create_task(cleanup(tmp_path)())
        await asyncio.sleep(0.02)
        assert not task.done() and path.exists()
    assert (await task).success and not path.exists()


@pytest.mark.asyncio
async def test_event_admission_waits_for_retention_scan(tmp_path):
    context = ApplicationContext(workspace_dir=str(tmp_path))
    async with EventInbox(directory="reme_agents/agent/inbox", app_context=context) as inbox:
        async with await get_path_lock(tmp_path / "resource"):
            task = asyncio.create_task(
                inbox.append(Event(event_ts=datetime.now(timezone.utc), source="source", description="new")),
            )
            await asyncio.sleep(0.02)
            assert not task.done()
        assert await task


@pytest.mark.asyncio
async def test_cancellation_finishes_deletion_before_releasing_locks(tmp_path, monkeypatch):
    path = write(tmp_path, "resource/source/2026-12-01/a.txt")
    entered, release = ThreadEvent(), ThreadEvent()
    original = shutil.rmtree

    @wraps(original)
    def remove(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr("reme.utils.files.resource_cleanup.shutil.rmtree", remove)
    task = asyncio.create_task(cleanup(tmp_path)())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and (await get_path_lock(tmp_path / "resource/source")).locked()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not path.exists()


def test_deletion_stays_anchored_when_resource_root_is_replaced(tmp_path, monkeypatch):
    write(tmp_path, "resource/source/2026-12-01/a.txt")
    permanent = write(tmp_path, "archive/source/2026-12-01/a.txt")
    original = shutil.rmtree

    @wraps(original)
    def remove(name, **kwargs):
        (tmp_path / "resource").rename(tmp_path / "moved")
        (tmp_path / "resource").symlink_to(tmp_path / "archive", target_is_directory=True)
        return original(name, **kwargs)

    monkeypatch.setattr("reme.utils.files.resource_cleanup.shutil.rmtree", remove)
    files = WorkspaceFiles(tmp_path)
    result = ResourceCleanup(
        files,
        tmp_path / "resource",
        tmp_path / "reme_agents",
        date(2026, 12, 7),
        ResourceCleanupPolicy(),
    ).run()
    assert not result["errors"] and permanent.exists()


@pytest.mark.asyncio
async def test_proactive_config_passes_hourly_policy_through_the_cron_context(tmp_path):
    settings = resolve_app_config(config="proactive", log_config=False)["jobs"]["resource_cleanup_cron"]
    assert settings["cron"] == "0 * * * *" and settings["ttl_days"] == 3
    assert settings["overrides"] == {"screenshot": 1}
    context = ApplicationContext(workspace_dir=str(tmp_path))
    job = CronJob(name="resource_cleanup_cron", app_context=context, **settings)
    job._stop_event = asyncio.Event()
    job.step_specs = [job._resolve_step(raw) for raw in job.step_configs]
    path = write(tmp_path, "resource/screenshot/2026-12-06/1.png")
    assert (await job._execute_steps()).success and not path.exists()
    assert not job.enable_serve
    assert "resource_cleanup_cron" not in resolve_app_config(config="default", log_config=False)["jobs"]


@pytest.mark.asyncio
async def test_deletion_errors_are_reported_without_blocking_other_sources(tmp_path, monkeypatch):
    blocked = write(tmp_path, "resource/a/2026-12-01/a.txt")
    removed = write(tmp_path, "resource/b/2026-12-02/a.txt")
    original = shutil.rmtree

    @wraps(original)
    def remove(name, **kwargs):
        if name == "2026-12-01":
            raise PermissionError("blocked")
        return original(name, **kwargs)

    monkeypatch.setattr("reme.utils.files.resource_cleanup.shutil.rmtree", remove)
    response = await cleanup(tmp_path)()
    assert not response.success and response.metadata["errors"] == {"resource/a/2026-12-01": "blocked"}
    assert blocked.exists() and not removed.exists()


def test_sources_created_after_lock_discovery_are_deferred(tmp_path):
    path = write(tmp_path, "resource/new/2026-12-01/a.txt")
    files = WorkspaceFiles(tmp_path)
    result = ResourceCleanup(
        files,
        tmp_path / "resource",
        tmp_path / "reme_agents",
        date(2026, 12, 7),
        ResourceCleanupPolicy(),
        sources=[],
    ).run()
    assert not result["deleted_paths"] and path.exists()


@pytest.mark.asyncio
async def test_unsupported_directory_deletion_fails_before_mutation(tmp_path, monkeypatch):
    path = write(tmp_path, "resource/source/2026-12-01/a.txt")
    monkeypatch.setattr(shutil.rmtree, "avoids_symlink_attacks", False)
    with pytest.raises(RuntimeError, match="symlink-resistant"):
        await cleanup(tmp_path)()
    assert path.exists()


@pytest.mark.asyncio
async def test_payload_named_pending_json_is_not_a_collection_checkpoint(tmp_path):
    path = write(tmp_path, "resource/source/2026-12-01/batch/pending.json", ["user payload"])
    assert (await cleanup(tmp_path)()).success and not path.exists()


@pytest.mark.asyncio
async def test_orphaned_staging_directories_expire_without_a_pending_checkpoint(tmp_path):
    orphan = write(tmp_path, "resource/source/2026-12-01/.harness-orphan/a.txt")
    assert (await cleanup(tmp_path)()).success and not orphan.exists()


@pytest.mark.parametrize(
    "receipt",
    [
        {"runtime_names": "agent", "delivered_to": "agent"},
        {"runtime_names": ["agent"], "delivered_to": ["other"]},
        {"runtime_names": ["agent"], "delivered_to": ["agent"], "rejected": {"agent": "refused"}},
    ],
)
@pytest.mark.asyncio
async def test_malformed_delivery_receipts_cannot_authorize_deletion(tmp_path, receipt):
    path = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")
    write(tmp_path, "resource/source/2026-12-01/batch/.delivery.json", receipt)
    with pytest.raises(ValueError):
        await cleanup(tmp_path)()
    assert path.exists()


@pytest.mark.parametrize(
    "checkpoint",
    [
        {},
        {"resource": []},
        {"trace": []},
        {"dialogue": "invalid"},
        {"trace": {}},
        {"trace": None, "dialogue": "invalid"},
        {"dialogue": {"stage": ".harness-live"}},
        {"trace": {"resource": None}},
        {"trace": {"resource": {}}},
        {"trace": {"resource": {"path": None}}},
        {"trace": {"resource": {"path": "resource/source/2026-12-01/batch"}, "stage": None}},
    ],
)
@pytest.mark.asyncio
async def test_malformed_pending_checkpoints_stop_before_deletion(tmp_path, checkpoint):
    path = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")
    write(tmp_path, "resource/source/pending.json", checkpoint)
    with pytest.raises(ValueError):
        await cleanup(tmp_path)()
    assert path.exists()


@pytest.mark.asyncio
async def test_invalid_projection_checkpoint_preserves_both_packages_before_cleanup(tmp_path):
    trace = write(tmp_path, "resource/codex_trace/2026-12-01/batch/dialogue.jsonl")
    stage = write(tmp_path, "resource/codex_dialogue/2026-12-01/.harness-live/dialogue.md")
    write(
        tmp_path,
        "resource/codex_dialogue/pending.json",
        {
            "trace": {"resource": {"path": trace.parent.relative_to(tmp_path).as_posix()}},
            "dialogue": {"stage": stage.parent.name},
        },
    )
    with pytest.raises(ValueError, match="resource path"):
        await cleanup(tmp_path)()
    assert trace.exists() and stage.exists()


@pytest.mark.asyncio
async def test_empty_collection_checkpoint_does_not_pin_unrelated_resources(tmp_path):
    expired = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")
    pending = write(tmp_path, "resource/codex_dialogue/pending.json", {"trace": None, "updates": {"opaque": []}})
    assert (await cleanup(tmp_path)()).success
    assert pending.exists() and not expired.exists()


@pytest.mark.asyncio
async def test_valid_json_with_invalid_inbox_items_stops_before_deletion(tmp_path):
    path = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")
    write(tmp_path, "reme_agents/agent/inbox/inbox_unread.jsonl", '{"item":{}}\n')
    with pytest.raises(ValueError):
        await cleanup(tmp_path)()
    assert path.exists()


@pytest.mark.asyncio
async def test_directory_event_releases_upload_handoff_after_admission(tmp_path):
    path = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")
    files = WorkspaceFiles(tmp_path)
    event = Event(
        id="directory-event",
        event_ts=datetime.now(timezone.utc),
        source="source",
        description="directory",
        paths=[path.parent.relative_to(tmp_path).as_posix()],
    )
    register_upload_handoff(
        files,
        path.parent,
        ResourceUploadHandoff(resource_dir="resource", pending={event.id: ["agent"]}),
    )
    assert (await cleanup(tmp_path)()).success and path.exists()
    await acknowledge_upload_handoffs(files, [event], {"agent"})
    assert (await cleanup(tmp_path)()).success and not path.exists()


@pytest.mark.asyncio
async def test_completed_upload_receipt_does_not_block_late_duplicate_ack(tmp_path):
    path = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")
    files = WorkspaceFiles(tmp_path)
    event = Event(
        id="duplicate-event",
        event_ts=datetime.now(timezone.utc),
        source="source",
        description="duplicate",
        paths=[path.relative_to(tmp_path).as_posix()],
    )
    register_upload_handoff(files, path.parent, ResourceUploadHandoff(resource_dir="resource", pending={}))
    async with await get_path_lock(tmp_path / "resource"):
        await asyncio.wait_for(acknowledge_upload_handoffs(files, [event], {"agent"}), 1)
    assert (await cleanup(tmp_path)()).success and not path.exists()
    await acknowledge_upload_handoffs(files, [event], {"agent"})
    assert not path.parent.exists()


@pytest.mark.asyncio
async def test_pending_resources_do_not_interpret_opaque_adapter_cursor_fields(tmp_path):
    trace = write(tmp_path, "resource/codex_trace/2026-12-01/batch/dialogue.jsonl")
    other = write(tmp_path, "resource/other/2026-12-01/old.txt")
    write(
        tmp_path,
        "resource/codex_dialogue/pending.json",
        {
            "trace": {"resource": {"path": trace.parent.relative_to(tmp_path).as_posix()}},
            "updates": {"opaque": {"resource": "adapter data", "trace": "adapter data", "dialogue": "adapter data"}},
        },
    )
    assert (await cleanup(tmp_path)()).success and trace.exists() and not other.exists()


@pytest.mark.asyncio
async def test_unreadable_runtime_inventory_stops_before_deleting_resources(tmp_path, monkeypatch):
    path = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")
    agents = tmp_path / "reme_agents"
    agents.mkdir()
    original = Path.iterdir

    def scan(target):
        if target == agents:
            raise PermissionError("unreadable runtime inventory")
        return original(target)

    monkeypatch.setattr(Path, "iterdir", scan)
    with pytest.raises(PermissionError, match="runtime inventory"):
        await cleanup(tmp_path)()
    assert path.exists()


@pytest.mark.asyncio
async def test_incomplete_resource_walk_stops_before_deletion(tmp_path, monkeypatch):
    path = write(tmp_path, "resource/source/2026-12-01/batch/a.txt")

    def walk(*_args, onerror=None, **_kwargs):
        if onerror:
            onerror(PermissionError("unreadable resource state"))
        return iter(())

    monkeypatch.setattr(os, "walk", walk)
    with pytest.raises(PermissionError, match="resource state"):
        await cleanup(tmp_path)()
    assert path.exists()
