"""Independent output routing, package facts and configuration projection."""

# pylint: disable=missing-function-docstring,protected-access,redefined-outer-name

import asyncio
from datetime import timedelta
import json
from unittest.mock import AsyncMock

import pytest

from reme.schema.proactive_connector import ManageConnectorRequest
from reme.constants import DEFAULT_INBOX_ITEM_BYTES
from reme.core.context import RuntimeContext
from reme.components.proactive.connector.controls import ConnectorControls
from reme.steps.proactive.connector.harness import (
    ClaudeCodeDialogueInitStep,
    ClaudeCodeTraceStep,
    CodexTraceStep,
    HarnessDialogueStep,
)
from reme.steps.proactive.connector.harness._package import HarnessPackageStep
from .test_manage_connector import ProbeConnector, preset, collector
from . import test_codex_dialogue as codex
from . import test_claude_code_dialogue as claude
from .proactive_helpers import collect_harness


class DialogueProbe(ProbeConnector):
    """A second output from the same collection Job."""

    source = "connector_dialogue"
    output_kind = "dialogue"


def add_dialogue(context, job, **options):
    context.registry.add("dialogue_probe_step", DialogueProbe, owner=__name__)
    job.step_configs.append(
        {
            "backend": "dialogue_probe_step",
            "connector_job": job.name,
            "runtime_names": ["second"],
            **options,
        },
    )


@pytest.mark.parametrize("provider", ["codex", "claude_code"])
@pytest.mark.asyncio
async def test_builtin_harness_exposes_both_registered_outputs(tmp_path, provider):
    async with preset(tmp_path) as (_, context, _, _):
        manager = context.components["connector_manager"]["default"]
        source = await manager.status(f"preset:{provider}_dialogue_cron")
        assert [(output["source"], output["kind"]) for output in source["outputs"]] == [
            (f"{provider}_trace", "trace"),
            (f"{provider}_dialogue", "dialogue"),
        ]
        assert source["outputs"][0]["runtime_names"] == []
        assert "auto_memory" in source["outputs"][1]["runtime_names"]


@pytest.mark.asyncio
async def test_output_overrides_are_independent_durable_and_apply_to_collection(
    tmp_path,
):
    async with preset(tmp_path) as (agents, context, job, tool):
        add_dialogue(context, job)
        source_id = f"preset:{job.name}"
        before = (await tool(action="list")).answer["items"]
        source = next(value for value in before if value["source_id"] == source_id)
        assert [output["source"] for output in source["outputs"]] == [
            "connector_probe",
            "connector_dialogue",
        ]
        assert "runtime_names" not in source
        changed = (await tool(action="update", source_id=source_id, outputs={"connector_probe": []})).answer
        assert [output["runtime_names"] for output in changed["outputs"]] == [
            [],
            ["second"],
        ]
        await asyncio.gather(
            tool(
                action="update",
                source_id=source_id,
                outputs={"connector_probe": ["second"]},
            ),
            context.components["connector_manager"]["default"].update(
                source_id,
                outputs={"connector_dialogue": ["first"]},
            ),
        )
        assert (await collector(context, job)()).success
        assert (await DialogueProbe(app_context=context, connector_job=job.name, runtime_names=["second"])()).success
        for name, expected in (
            ("first", "connector_dialogue"),
            ("second", "connector_probe"),
        ):
            rows = (await (await agents.resolve(name)).inbox.overview())["items"]
            assert [row["item"]["source"] for row in rows] == [expected]
        state = json.loads((tmp_path / f"metadata/proactive/connectors/{job.name}.json").read_text())
        assert state["outputs"] == {
            "connector_probe": ["second"],
            "connector_dialogue": ["first"],
        }
        assert "runtime_names" not in state and state["schema_version"] == 2
    async with preset(tmp_path, seed=False) as (_, context, job, tool):
        add_dialogue(context, job)
        source = (await tool(action="update", source_id=source_id, name="Renamed")).answer
        assert [output["runtime_names"] for output in source["outputs"]] == [
            ["second"],
            ["first"],
        ]


@pytest.mark.asyncio
async def test_projection_respects_step_and_job_destinations_and_remote_target_authority(
    tmp_path,
):
    async with preset(tmp_path) as (_, context, job, tool):
        job.kwargs["remote_client"] = "cloud"
        job.step_configs[0]["remote_client"] = None
        add_dialogue(context, job)
        source_id = f"preset:{job.name}"
        changed = (
            await tool(
                action="update",
                source_id=source_id,
                outputs={"connector_dialogue": ["remote_only"]},
            )
        ).answer
        assert [output["remote_client"] for output in changed["outputs"]] == [
            None,
            "cloud",
        ]
        assert changed["outputs"][1]["runtime_names"] == ["remote_only"]
        for patch in ({"connector_probe": ["remote_only"]}, {"unknown": []}):
            with pytest.raises(ValueError):
                await tool(action="update", source_id=source_id, outputs=patch)


@pytest.mark.asyncio
async def test_package_facts_include_each_output_and_aggregate_without_losing_trace_errors(
    tmp_path,
):
    async with preset(tmp_path) as (_, context, job, _):
        add_dialogue(context, job)
        manager = context.components["connector_manager"]["default"]
        source_id = f"preset:{job.name}"
        await manager.status(source_id)
        for hour, source in enumerate(("connector_probe", "connector_dialogue"), start=10):
            directory = tmp_path / f"resource/{source}/2026-12-07/{hour}0000_abc123"
            directory.mkdir(parents=True)
            (directory / "metadata.json").write_text("{}")
            (directory / ".collection.json").write_text(
                json.dumps(
                    {
                        "connector_job": job.name,
                        "collected_at": f"2026-12-07T{hour}:00:00+08:00",
                    },
                ),
            )
            (directory / ".delivery.json").write_text(
                json.dumps(
                    {
                        "connector_job": job.name,
                        "runtime_names": ["first", "second"],
                        "delivered_to": (["first"] if source == "connector_dialogue" else []),
                        "last_error": ("offline" if source == "connector_probe" else None),
                    },
                ),
            )
            manager.package_changed(job.name, directory)
        source = await manager.status(source_id)
        assert [output["pending_delivery_count"] for output in source["outputs"]] == [
            2,
            1,
        ]
        assert source["pending_delivery_count"] == 3
        assert source["last_collected_at"] == "2026-12-07T11:00:00+08:00"
        assert source["last_error"] == "connector_probe: offline"
        assert not source["outputs"][1]["last_error"]
        manager.collectors[(job.name, "connector_probe")].read = AsyncMock(side_effect=ValueError("bad journal"))
        source = await manager.status(source_id)
        assert source["outputs"][0]["last_error"] == "bad journal"
        assert source["outputs"][1]["pending_delivery_count"] == 1
        assert source["last_error"] == "connector_probe: bad journal"


@pytest.mark.asyncio
async def test_harness_trace_and_markdown_both_obey_their_own_output_overrides(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(HarnessPackageStep, "_now", lambda self: codex._NOW)
    home = tmp_path / "codex"
    transcript = home / "sessions/2026/01/01/rollout-first.jsonl"
    codex.append(transcript, codex.record("meta"))
    async with codex.runtime(tmp_path) as (context, inboxes, _):
        options = codex.options(context, home)
        initial = CodexTraceStep(**options)
        initial.context = RuntimeContext()
        await initial.initialize()
        controls = ConnectorControls(codex.workspace(context), context.app_config.metadata_dir)
        await controls.update(
            "codex_dialogue_cron",
            outputs={
                "codex_trace": ["auto_project_reme"],
                "codex_dialogue": ["auto_memory"],
            },
        )
        codex.append(transcript, codex.record("UserMessage", "New input"))
        trace = CodexTraceStep(**{**options, "runtime_names": []})
        result = await trace()
        assert result.success and result.answer["dialogue_messages"] == 1
        await HarnessDialogueStep(source="codex_dialogue", **{**options, "runtime_names": []})(trace.context)
        for name, expected in (
            ("auto_project_reme", "codex_trace"),
            ("auto_memory", "codex_dialogue"),
        ):
            rows = (await inboxes[name].overview())["items"]
            assert [row["item"]["source"] for row in rows] == [expected]


@pytest.mark.parametrize("outputs", [{}, {"trace": None}, {"trace": ["a", "A"]}, {"../trace": []}])
def test_output_patches_reject_malformed_or_ambiguous_recipients(outputs):
    with pytest.raises(ValueError):
        ManageConnectorRequest(action="update", source_id="preset:probe", outputs=outputs)


def test_job_level_recipient_update_is_removed():
    with pytest.raises(ValueError):
        ManageConnectorRequest(action="update", source_id="preset:probe", runtime_names=["first"])


@pytest.mark.asyncio
async def test_source_identity_survives_step_reordering_and_duplicate_sources_are_rejected(
    tmp_path,
):
    async with preset(tmp_path) as (_, context, job, tool):
        add_dialogue(context, job)
        manager = context.components["connector_manager"]["default"]
        source_id = f"preset:{job.name}"
        await tool(action="update", source_id=source_id, outputs={"connector_probe": []})
        job.step_configs.reverse()
        source = await manager.status(source_id)
        assert {output["source"]: output["runtime_names"] for output in source["outputs"]} == {
            "connector_probe": [],
            "connector_dialogue": ["second"],
        }
        job.step_configs.append(dict(job.step_configs[0]))
        with pytest.raises(ValueError, match="distinct"):
            manager.presets()


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        {
            "schema_version": 1,
            "connector_job": "probe",
            "enabled": False,
            "runtime_names": ["first"],
            "updated_at": "2026-12-07T12:00:00+08:00",
        },
    ],
)
@pytest.mark.asyncio
async def test_incompatible_or_corrupt_controls_fail_closed_without_rewriting_user_state(
    tmp_path,
    value,
):
    controls = ConnectorControls(tmp_path, "metadata")
    path = controls.path("probe")
    path.parent.mkdir(parents=True)
    previous = json.dumps(value)
    path.write_text(previous)
    with pytest.raises(ValueError):
        await controls.read("probe")
    with pytest.raises(ValueError):
        await controls.update("probe", enabled=True)
    assert path.read_text() == previous


@pytest.mark.parametrize("provider", ["codex", "claude_code"])
@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.asyncio
async def test_large_image_and_qa_batches_reach_both_outputs_without_loss(tmp_path, monkeypatch, provider, retry):
    monkeypatch.setattr(HarnessPackageStep, "_now", lambda self: codex._NOW)
    home = tmp_path / "home"
    if provider == "codex":
        path = home / "sessions/2026/01/01/rollout-first.jsonl"
        codex.append(path, codex.record("meta"))
        initialize, trace = codex.CodexDialogueInitStep, CodexTraceStep
        source_options = {"codex_home": home}
    else:
        path = home / "projects/project" / f"{claude.SESSION}.jsonl"
        claude.append(path, claude.record(identifier="old"))
        initialize, trace = ClaudeCodeDialogueInitStep, ClaudeCodeTraceStep
        source_options = {"claude_config_dir": home}
    async with codex.runtime(tmp_path) as (context, inboxes, _):
        if provider == "claude_code":
            context.app_config.resource_dir = "资料/收集"
        targets = ["auto_memory", "auto_dream_personal", "auto_dream_wiki"]
        options = {
            "app_context": context,
            "connector_job": f"{provider}_dialogue_cron",
            "runtime_names": targets,
            **source_options,
        }
        await initialize(**options)()
        controls = ConnectorControls(codex.workspace(context), context.app_config.metadata_dir)
        await controls.update(
            options["connector_job"],
            name='图文 "collector"',
            outputs={f"{provider}_trace": ["auto_project_reme"]},
        )
        records = []
        for number in range(256):
            if provider == "codex":
                user = codex.record("UserMessage", f"QA {number}", f"user-{number}")
                assistant = codex.record("AgentMessage", f"Answer {number}", f"answer-{number}", phase="final_answer")
                for row in (user, assistant):
                    row["payload"]["turn_id"] = f"turn-{number}"
                if number < 120:
                    user["payload"]["item"]["content"].append(
                        {"type": "image", "image_url": "data:image/png;base64,aW1hZ2U="},
                    )
            else:
                user = claude.record(identifier=f"user-{number}")
                assistant = claude.record("assistant", f"Answer {number}", f"answer-{number}", stop="end_turn")
                if number < 120:
                    user["message"]["content"].append(
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}},
                    )
            records.extend((user, assistant))
        codex.append(path, *records)
        if retry:
            manager = context.components["agent_manager"]["default"]
            append = manager.append_events
            failed = False

            async def unavailable_once(name, events, *, source_ref=None):
                nonlocal failed
                if name == "auto_memory" and not failed:
                    failed = True
                    raise OSError("Temporary recipient outage")
                return await append(name, events, source_ref=source_ref)

            monkeypatch.setattr(manager, "append_events", unavailable_once)
            with pytest.raises(RuntimeError, match="Temporary recipient outage"):
                await collect_harness(trace, **options)
        total = 0
        for _ in range(10):
            response = await collect_harness(trace, **options)
            assert response.success and not response.answer.get("rejected"), response.answer
            total += response.answer["dialogue_messages"]
            if not response.answer["dialogue_messages"]:
                break
        assert total == 512 and response.answer["dialogue_messages"] == 0
        for name in [*targets, "auto_project_reme"]:
            inbox = inboxes[name]
            events = [row["item"] for row in (await inbox.read(state="pending", limit=100))["items"]]
            assert len(events) >= 2
            assert all(len(inbox._encode(event)) <= DEFAULT_INBOX_ITEM_BYTES for event in events)
            assert sum(len(event["completed_turn_ids"]) for event in events) == 256
            assert sum(len(event["paths"]) - 2 for event in events) == 120
            assert (await inbox.snapshot())["pending_turns"] == 256
        root = codex.workspace(context) / context.app_config.resource_dir
        payloads = list((root / f"{provider}_trace").glob("*/*/dialogue.jsonl"))
        rows = [row for payload in payloads for row in map(json.loads, payload.read_text().splitlines())]
        assert len(rows) == len({row["message_id"] for row in rows}) == 512


@pytest.mark.asyncio
async def test_a_single_oversized_record_keeps_its_cursor_and_reports_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(HarnessPackageStep, "_now", lambda self: codex._NOW)
    home = tmp_path / "home"
    path = home / "sessions/2026/01/01/rollout-first.jsonl"
    codex.append(path, codex.record("meta"))
    async with codex.runtime(tmp_path) as (context, inboxes, _):
        options = codex.options(context, home)
        await codex.CodexDialogueInitStep(**options)()
        index = codex.dialogue_index(context, home)
        before = index.progress_path.read_bytes()
        user = codex.record("UserMessage", "Many attachments")
        user["payload"]["item"]["content"].extend(
            {"type": "image", "image_url": "data:image/png;base64,aW1hZ2U="} for _ in range(300)
        )
        codex.append(path, user)
        for _ in range(2):
            response = await collect_harness(CodexTraceStep, **options)
            assert not response.success and "event byte limit" in str(response.answer["errors"])
            assert index.progress_path.read_bytes() == before
            assert not await inboxes["auto_memory"].pending_ids()


@pytest.mark.asyncio
async def test_archive_only_tool_images_do_not_limit_the_readable_dialogue(tmp_path, monkeypatch):
    monkeypatch.setattr(HarnessPackageStep, "_now", lambda self: codex._NOW)
    home = tmp_path / "home"
    path = home / "sessions/2026/01/01/rollout-first.jsonl"
    codex.append(path, codex.record("meta"))
    async with codex.runtime(tmp_path) as (context, inboxes, _):
        options = codex.options(context, home)
        await codex.CodexDialogueInitStep(**options)()
        codex.append(
            path,
            codex.record("UserMessage", "Check the images"),
            {
                "type": "response_item",
                "timestamp": (codex._NOW + timedelta(seconds=1)).isoformat(),
                "payload": {
                    "type": "function_call_output",
                    "call_id": "images",
                    "output": [{"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="}] * 300,
                },
            },
        )
        result = await collect_harness(CodexTraceStep, **options)
        assert result.success and result.answer["dialogue_messages"] == 1
        events = (await inboxes["auto_memory"].read())["items"]
        assert len(events) == 1 and len(events[0]["item"]["paths"]) == 2
        assert len(list((codex.workspace(context) / "resource/codex_trace").rglob("*.png"))) == 300


@pytest.mark.asyncio
async def test_dialogue_budget_counts_directory_metadata_before_freezing_a_package(tmp_path, monkeypatch):
    """Directory slices must fit before publication, including the original cwd and image paths."""
    monkeypatch.setattr(HarnessPackageStep, "_now", lambda self: codex._NOW)
    budget = 1800
    monkeypatch.setattr("reme.steps.proactive.connector.harness.base.DEFAULT_INBOX_ITEM_BYTES", budget)
    monkeypatch.setattr("reme.steps.proactive.connector.base.DEFAULT_INBOX_ITEM_BYTES", budget)
    home = tmp_path / "home"
    path = home / "sessions/2026/01/01/rollout-first.jsonl"
    cwd = "/projects/" + "long_" * 120
    meta = codex.record("meta")
    meta["payload"]["cwd"] = cwd
    codex.append(path, meta)
    async with codex.runtime(tmp_path) as (context, inboxes, _):
        options = codex.options(context, home)
        await codex.CodexDialogueInitStep(**options)()
        for number in range(12):
            user = codex.record("UserMessage", "Question", f"user-{number}")
            user["payload"]["item"]["content"].append(
                {"type": "image", "image_url": "data:image/png;base64,aW1hZ2U="},
            )
            assistant = codex.record("AgentMessage", "Answer", f"answer-{number}", phase="final_answer")
            for row in (user, assistant):
                row["payload"]["turn_id"] = f"turn-{number}"
            codex.append(path, user, assistant)
        total = 0
        for _ in range(30):
            result = await collect_harness(CodexTraceStep, **options)
            assert result.success, result.answer
            total += result.answer["dialogue_messages"]
            if not result.answer["dialogue_messages"]:
                break
        assert total == 24 and result.answer["dialogue_messages"] == 0
        inbox = inboxes["auto_memory"]
        events = [row["item"] for row in (await inbox.read(limit=100))["items"]]
        assert len(events) > 1
        assert all(len(inbox._encode(event)) <= budget for event in events)
        assert all(event["metadata"]["working_directory"] == cwd for event in events)
        assert sum(len(event["paths"]) - 2 for event in events) == 12
