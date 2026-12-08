"""Preset discovery, durable routing and native HTTP/MCP management."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from contextlib import asynccontextmanager
import json
from threading import Event as ThreadEvent
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastmcp import Client
import httpx
import pytest

from reme.components.job import BaseJob
from reme.components.proactive.connector import ConnectorManager
from reme.components.service import HttpService
from reme.core.context import RuntimeContext
from reme.schema.proactive_connector import ManageConnectorRequest
from reme.steps.proactive.connector import BaseConnectorStep
from reme.steps.proactive.connector.base import (
    connector_control_path,
    read_connector_control,
)
from reme.steps.proactive.tools import ManageConnectorStep
from .proactive_helpers import running_system


class ProbeConnector(BaseConnectorStep):
    """Replace the device or network boundary with one source file."""

    source = "connector_probe"

    def collect(self, directory):
        (directory / "data.txt").write_text("Observed source data")
        return [{"path": "data.txt"}]


@asynccontextmanager
async def preset(tmp_path, *, seed=True):
    tasks = [
        {"agent_type": "event", "agent_name": "first"},
        {"agent_type": "event", "agent_name": "second"},
        {"agent_type": "time", "agent_name": "clock", "schedule": "0 8 * * *"},
    ]
    async with running_system(tmp_path, runtimes=tasks if seed else None) as (
        manager,
        context,
        _,
    ):
        context.registry.add("probe_connector_step", ProbeConnector, owner=__name__)
        job = BaseJob(
            name="screen_capture_cron",
            description="A preset source",
            app_context=context,
            steps=[
                {
                    "backend": "probe_connector_step",
                    "connector_job": "screen_capture_cron",
                    "runtime_names": ["first"],
                },
            ],
        )
        context.jobs[job.name] = job
        connectors = ConnectorManager(app_context=context, agent_manager=manager)
        context.components["connector_manager"] = {"default": connectors}
        async with job, connectors:
            tool = ManageConnectorStep(app_context=context)
            yield manager, context, job, tool


def collector(context, job):
    return ProbeConnector(app_context=context, connector_job=job.name, runtime_names=["first"])


@pytest.mark.asyncio
async def test_preset_reports_pending_errors_and_only_the_latest_collection_rejection(tmp_path, monkeypatch):
    clock = 100.0
    monkeypatch.setattr("reme.components.proactive.connector.collector_facts.monotonic", lambda: clock)
    async with preset(tmp_path) as (_, _, job, tool):
        source_id = "preset:" + job.name

        def batch(hour, **delivery):
            directory = tmp_path / "resource" / "connector_probe" / "2026-11-28" / f"{hour:02}0000_abc123"
            directory.mkdir(parents=True)
            stamp = f"2026-11-28T{hour:02}:00:00+00:00"
            (directory / "metadata.json").write_text(json.dumps({"created_at": "2026-11-29T00:00:00+00:00"}))
            (directory / ".collection.json").write_text(json.dumps({"collected_at": stamp}))
            journal = directory / ".delivery.json"
            journal.write_text(
                json.dumps({"connector_job": job.name, "runtime_names": ["first"], "delivered_to": [], **delivery}),
            )
            return journal

        async def status():
            nonlocal clock
            clock += 61  # Reconcile direct edits outside the collector.
            sources = (await tool(action="list")).answer["items"]
            return next(source for source in sources if source["source_id"] == source_id)

        undated = batch(14, rejected={"first": "undated rejection"})
        undated.with_name(".collection.json").unlink()
        source = await status()
        assert source["last_collected_at"] is None
        assert source["last_error"] == "first: undated rejection"
        batch(10, rejected={"first": "unknown agent"})
        batch(9, rejected={"first": "unknown agent"})
        source = await status()
        assert source["pending_delivery_count"] == 0
        assert source["last_error"].count("unknown agent") == 1
        assert source["last_collected_at"] == "2026-11-28T10:00:00+00:00"
        assert source["last_collected_at"] in source["last_error"]

        foreign = batch(15)
        foreign.unlink()
        foreign.with_name(".collection.json").write_text(
            json.dumps({"connector_job": "other", "collected_at": "2026-11-28T15:00:00+00:00"}),
        )
        assert (await status()) == source

        pending = [batch(hour, last_error="offline") for hour in (11, 12)]
        batch(13, delivered_to=["first"])
        source = await status()
        assert source["pending_delivery_count"] == 2 and source["last_error"] == "offline"
        for journal in pending:
            state = json.loads(journal.read_text())
            state["delivered_to"] = ["first"]
            journal.write_text(json.dumps(state))
        source = await status()
        assert source["pending_delivery_count"] == 0 and source["last_error"] is None


@pytest.mark.asyncio
async def test_collector_rereads_only_changed_packages_and_recovers_external_edits(tmp_path, monkeypatch):
    from reme.components.proactive.connector.collector_facts import CollectorFacts
    from reme.utils.files.workspace_files import WorkspaceFiles
    from unittest.mock import Mock

    now = 100.0
    monkeypatch.setattr("reme.components.proactive.connector.collector_facts.monotonic", lambda: now)
    root = tmp_path / "resource"
    facts = CollectorFacts(WorkspaceFiles(tmp_path), [root], "job", Mock())
    parse = Mock(wraps=facts._package)
    monkeypatch.setattr(facts, "_package", parse)
    packages = [root / "date" / str(i) for i in range(3)]
    for directory in packages:
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text("{}")
        (directory / ".delivery.json").write_text(
            '{"connector_job":"job","runtime_names":["observer"],"delivered_to":[]}',
        )
    assert (await facts.read())["pending_delivery_count"] == 3
    assert (await facts.read())["pending_delivery_count"] == 3
    assert parse.call_count == 3
    updated, external, removed = packages
    (updated / ".delivery.json").write_text('{"connector_job":"job","runtime_names":[],"delivered_to":[]}')
    facts.changed(updated)
    assert (await facts.read())["pending_delivery_count"] == 2
    assert parse.call_count == 4 and parse.call_args.args == (updated,)
    (external / ".delivery.json").write_text("invalid")
    (removed / "metadata.json").unlink()
    facts.changed(removed)
    assert (await facts.read())["pending_delivery_count"] == 1
    now += 61
    summary = await facts.read()
    assert summary["pending_delivery_count"] == 0 and summary["last_error"]
    assert parse.call_count == 5 and parse.call_args.args == (external,)
    (external / ".delivery.json").write_text('{"connector_job":"job","runtime_names":[],"delivered_to":[]}')
    now += 61
    assert (await facts.read())["last_error"] is None
    assert parse.call_count == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["codex", "claude_code"])
@pytest.mark.parametrize("archive_only", [False, True])
async def test_harness_status_aggregates_both_packages_and_keeps_independent_controls(tmp_path, provider, archive_only):
    async with preset(tmp_path) as (_, context, _, tool):
        name = f"{provider}_dialogue_cron"
        config = context.app_config.jobs[name]
        steps = [step.model_dump() for step in config.steps]
        steps[0].update(runtime_names=[] if archive_only else ["first"], remote_client="trace")
        steps[1]["runtime_names"] = ["second"]
        job = BaseJob(name=name, app_context=context, steps=steps)
        context.jobs[name] = job
        async with job:
            connectors = context.components["connector_manager"]["default"]
            files = connectors.files
            packages = [files.path(f"resource/{provider}_{kind}/2026-12-01/batch") for kind in ("trace", "dialogue")]
            for directory, targets, delivered in [
                (packages[0], steps[0]["runtime_names"], []),
                (packages[1], ["second"], ["second"]),
            ]:
                files.write_json(directory / "metadata.json", {})
                files.write_json(
                    directory / ".collection.json",
                    {
                        "connector_job": name,
                        "collected_at": f"2026-12-01T12:0{int(directory == packages[1])}:00+00:00",
                    },
                )
                files.write_json(
                    directory / ".delivery.json",
                    {
                        "runtime_names": targets,
                        "delivered_to": delivered,
                        "destination": "https://trace.invalid" if directory == packages[0] else None,
                        "last_error": "offline",
                    },
                )
            source_id = f"preset:{name}"
            source = next(
                item for item in (await tool(action="list")).answer["items"] if item["source_id"] == source_id
            )
            assert source["outputs"][1]["runtime_names"] == ["second"]
            assert source["pending_delivery_count"] == 1 and source["last_error"] == f"{provider}_trace: offline"
            await tool(action="update", source_id=source_id, outputs={f"{provider}_dialogue": []})
            assert steps[0]["runtime_names"] == ([] if archive_only else ["first"])
            journal = packages[0] / ".delivery.json"
            receipt = files.read_json(journal, None)
            files.write_json(
                journal,
                {**receipt, "delivered_to": steps[0]["runtime_names"], "uploaded_path": "resource/trace/batch"},
            )
            connectors.package_changed(name, packages[0])
            source = await connectors.status(source_id)
            assert source["outputs"][1]["runtime_names"] == []
            assert source["pending_delivery_count"] == 0 and source["last_error"] is None
            if not archive_only:
                files.write_json(
                    journal,
                    {**files.read_json(journal, None), "delivered_to": [], "rejected": {"first": "trace rejected"}},
                )
                connectors.package_changed(name, packages[0])
                source = await connectors.status(source_id)
                assert source["pending_delivery_count"] == 0 and "trace rejected" in source["last_error"]


@pytest.mark.asyncio
async def test_preset_name_and_partial_updates_share_the_collection_source_identity(tmp_path):
    async with preset(tmp_path) as (manager, context, job, tool):
        source_id = "preset:" + job.name
        result = (
            await tool(
                action="update",
                source_id=source_id,
                name="Project observations",
                enabled=False,
            )
        ).answer
        assert result["name"] == "Project observations" and result["outputs"][0]["runtime_names"] == ["first"]
        await tool(action="update", source_id=source_id, enabled=True)
        await collector(context, job)()
        source = (await (await manager.resolve("first")).inbox.overview())["items"][0]["source_ref"]
        assert source == {
            "source_id": source_id,
            "name": "Project observations",
            "trigger_type": "event",
        }
        await tool(action="update", source_id=source_id, name="Renamed")
        assert (await (await manager.resolve("first")).inbox.overview())["items"][0]["source_ref"] == source


@pytest.mark.asyncio
async def test_list_is_readonly_and_includes_defaults_and_availability(tmp_path):
    async with preset(tmp_path) as (_, context, job, tool):
        before = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
        result = (await tool(action="list")).answer
        assert result["total"] == len(context.components["connector_manager"]["default"].presets())
        assert any(item["source_id"] == "preset:" + job.name for item in result["items"])
        assert {path: path.read_bytes() for path in tmp_path.rglob("*.json")} == before


@pytest.mark.asyncio
async def test_targets_and_gate_survive_restart_and_apply_to_collection(tmp_path):
    async with preset(tmp_path) as (manager, context, job, tool):
        await tool(action="update", enabled=False, source_id="preset:" + job.name)
        updated = (
            await tool(
                action="update",
                source_id="preset:" + job.name,
                outputs={"connector_probe": ["second"]},
            )
        ).answer
        assert not updated["enabled"] and updated["outputs"][0]["runtime_names"] == ["second"]
        assert (await collector(context, job)()).answer["skipped"] == "paused"
        resumed = (await tool(action="update", enabled=True, source_id="preset:" + job.name)).answer
        assert resumed["outputs"][0]["runtime_names"] == ["second"]
        assert (await collector(context, job)()).success
        assert not await (await manager.resolve("first")).inbox.pending_ids()
        assert len(await (await manager.resolve("second")).inbox.pending_ids()) == 1
    async with preset(tmp_path, seed=False) as (manager, context, job, tool):
        item = next(
            item for item in (await tool(action="list")).answer["items"] if item["source_id"] == "preset:" + job.name
        )
        assert item["enabled"] and item["outputs"][0]["runtime_names"] == ["second"]
        assert (await collector(context, job)()).success
        assert len(await (await manager.resolve("second")).inbox.pending_ids()) == 2
        assert not await (await manager.resolve("first")).inbox.pending_ids()


@pytest.mark.asyncio
async def test_multiple_targets_replacement_and_download_without_targets(tmp_path):
    async with preset(tmp_path) as (manager, context, job, tool):
        for targets in (["first", "second"], ["second"], []):
            await tool(
                action="update",
                source_id="preset:" + job.name,
                outputs={"connector_probe": targets},
            )
            assert (await collector(context, job)()).success
        assert len(await (await manager.resolve("first")).inbox.pending_ids()) == 1
        assert len(await (await manager.resolve("second")).inbox.pending_ids()) == 2
        manifests = list((tmp_path / "resource/connector_probe").glob("*/*/metadata.json"))
        assert len(manifests) == 3
        assert sum(path.with_name(".delivery.json").exists() for path in manifests) == 2
        for path in manifests:
            assert json.loads(path.with_name(".collection.json").read_text())["connector_job"] == job.name
        assert job.step_configs[0]["runtime_names"] == ["first"]


@pytest.mark.asyncio
async def test_detaching_targets_still_finishes_frozen_delivery(tmp_path, monkeypatch):
    async with preset(tmp_path) as (manager, context, job, tool):
        original = manager.deliver_events
        failed = AsyncMock(
            return_value={
                "deliveries": {},
                "rejected": {},
                "errors": {"first": "offline"},
            },
        )
        monkeypatch.setattr(manager, "deliver_events", failed)
        with pytest.raises(RuntimeError, match="offline"):
            await collector(context, job)()
        frozen = failed.await_args.kwargs["events"]
        await tool(
            action="update",
            source_id="preset:" + job.name,
            outputs={"connector_probe": []},
        )
        delivery = AsyncMock(side_effect=original)
        monkeypatch.setattr(manager, "deliver_events", delivery)
        assert (await collector(context, job)()).success
        delivery.assert_awaited_once_with(runtime_names=["first"], events=frozen)
        assert await (await manager.resolve("first")).inbox.pending_ids() == {frozen[0].id}


@pytest.mark.asyncio
async def test_target_changes_during_collection_start_with_next_batch(tmp_path, monkeypatch):
    async with preset(tmp_path) as (manager, context, job, tool):
        step = collector(context, job)
        started, release = ThreadEvent(), ThreadEvent()
        collect = step.collect

        def blocked(directory):
            started.set()
            if not release.wait(5):
                raise RuntimeError("Test collection was not released")
            return collect(directory)

        monkeypatch.setattr(step, "collect", blocked)
        task = asyncio.create_task(step())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            await tool(
                action="update",
                source_id="preset:" + job.name,
                outputs={"connector_probe": ["second"]},
            )
        finally:
            release.set()
        assert (await task).success
        assert len(await (await manager.resolve("first")).inbox.pending_ids()) == 1
        assert not await (await manager.resolve("second")).inbox.pending_ids()
        assert (await collector(context, job)()).success
        assert len(await (await manager.resolve("second")).inbox.pending_ids()) == 1


@pytest.mark.asyncio
async def test_concurrent_gate_and_target_updates_do_not_lose_fields(tmp_path):
    async with preset(tmp_path) as (_, context, job, tool):
        other = ManageConnectorStep(app_context=context)
        await asyncio.gather(
            tool(
                action="update",
                source_id="preset:" + job.name,
                outputs={"connector_probe": ["second"]},
            ),
            other(action="update", enabled=False, source_id="preset:" + job.name),
        )
        control = await read_connector_control(tool, job.name)
        assert control["outputs"]["connector_probe"] == ["second"] and not control["enabled"]


@pytest.mark.parametrize("target", ["missing", "clock", "deleted"])
@pytest.mark.asyncio
async def test_invalid_target_updates_leave_control_unchanged(tmp_path, target):
    async with preset(tmp_path) as (manager, _, job, tool):
        if target == "deleted":
            await manager.create({"agent_type": "event", "agent_name": target})
            await manager.delete(target)
        await tool(action="update", enabled=False, source_id="preset:" + job.name)
        _, path = connector_control_path(tool, job.name)
        before = path.read_bytes()
        with pytest.raises(ValueError):
            await tool(
                action="update",
                source_id="preset:" + job.name,
                outputs={"connector_probe": ["second", target]},
            )
        assert path.read_bytes() == before


@pytest.mark.parametrize(
    "patch",
    [
        {"outputs": None},
        {"outputs": {"connector_probe": ["first", "FIRST"]}},
        {"outputs": {"connector_probe": ["../outside"]}},
        {"enabled": "true"},
        {"unexpected": True},
        {"updated_at": "2026-11-27T10:00:00"},
    ],
)
@pytest.mark.asyncio
async def test_corrupt_control_fails_closed_before_collecting(tmp_path, patch):
    async with preset(tmp_path) as (_, context, job, tool):
        await tool(action="update", enabled=False, source_id="preset:" + job.name)
        _, path = connector_control_path(tool, job.name)
        path.write_text(json.dumps({**json.loads(path.read_text()), **patch}))
        items = (await tool(action="list")).answer["items"]
        assert next(item for item in items if item["source_id"] == "preset:" + job.name)["last_error"]
        with pytest.raises(ValueError):
            await collector(context, job)()
        assert not (tmp_path / "resource").exists()


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"action": "pause"},
        {"action": "list", "connector_job": "sample"},
        {"action": "update", "source_id": "preset:sample"},
        {"action": "update", "source_id": "preset:sample", "outputs": None},
        {"action": "update", "source_id": "preset:sample", "outputs": {"connector_probe": ["a", "A"]}},
        {
            "action": "send",
            "runtime_names": [],
            "events": [{"event_ts": "2026-11-27T10:00:00Z", "source": "log", "description": "New data"}],
        },
        {"action": "send", "runtime_names": ["a"], "events": []},
        {
            "action": "send",
            "runtime_names": ["a"],
            "events": [{"source": "time", "description": "Reserved", "event_ts": "2026-11-20T00:00:00Z"}],
        },
    ],
)
def test_management_requests_reject_irrelevant_or_invalid_arguments(values):
    with pytest.raises(ValueError):
        ManageConnectorRequest.model_validate(values)


@pytest.mark.asyncio
async def test_management_permissions_cover_control_and_target_definitions(tmp_path):
    async with preset(tmp_path) as (_, _, job, tool):
        with pytest.raises(PermissionError):
            await tool(RuntimeContext(_allowed_paths=["resource"]), action="list")
        with pytest.raises(PermissionError):
            await tool(
                RuntimeContext(_allowed_paths=["metadata"]),
                action="update",
                source_id="preset:" + job.name,
                outputs={"connector_probe": ["second"]},
            )


@pytest.mark.asyncio
async def test_http_and_mcp_expose_list_and_empty_recipient_updates(tmp_path):
    async with preset(tmp_path) as (_, context, job, _):
        expected = len(context.components["connector_manager"]["default"].presets())
        service = HttpService(app_context=context, web_enabled=False, jobs=["manage_connector"])
        app = SimpleNamespace(config=context.app_config, context=context)
        service.build_service(app)
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.service),
            base_url="http://localhost",
        ) as client:
            response = await client.post("/manage_connector", json={"action": "list"})
            assert response.status_code == 200 and response.json()["success"]
            assert response.json()["answer"]["total"] == expected
            response = await client.post(
                "/manage_connector",
                json={
                    "action": "update",
                    "source_id": "preset:" + job.name,
                    "outputs": {"connector_probe": ["second"]},
                },
            )
            assert response.json()["success"] and response.json()["answer"]["outputs"][0]["runtime_names"] == ["second"]
        async with Client(service.mcp_server) as client:
            result = await client.call_tool("manage_connector", {"action": "list"})
            assert result.structured_content["total"] == expected
            result = await client.call_tool(
                "manage_connector",
                {
                    "action": "update",
                    "source_id": "preset:" + job.name,
                    "outputs": {"connector_probe": []},
                },
            )
            assert (
                result.structured_content["outputs"][0]["runtime_names"] == [] and result.structured_content["enabled"]
            )
