"""Exercise dialogue publication across two isolated ReMe workspaces over their HTTP contract."""

# pylint: disable=protected-access

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from reme.components.client.http_client import HttpClient
from reme.components.service.http_service import HttpService
from reme.config import resolve_app_config
from reme.core.application import Application
from reme.core.context import ApplicationContext, RuntimeContext
from reme.schema import Event
from reme.schema.resource_delivery import ResourceUploadHandoff
from reme.schema.resource_metadata import ResourceMetadata
from reme.steps.file_io.cleanup_resource import CleanupResourceStep
from reme.steps.proactive.connector import BaseConnectorStep
from . import test_claude_code_dialogue as claude
from . import test_codex_dialogue as codex
from .proactive_helpers import running_system, runtime_config


@pytest.mark.asyncio
@pytest.mark.parametrize("lose_upload_response", [False, True])
async def test_remote_upload_survives_cleanup_before_event_admission(tmp_path, monkeypatch, lose_upload_response):
    """A paused HTTP handoff must pin even a resource whose directory is already expired."""
    collected = []

    class Probe(BaseConnectorStep):
        """Produce exactly one package across publication retries."""

        source = "upload_probe"

        def collect(self, directory):
            if collected:
                return []
            collected.append(True)
            (directory / "payload.txt").write_text("must survive")
            return [{"path": "payload.txt"}]

    clock = Mock(wraps=datetime)
    clock.now.return_value = datetime(2000, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr("reme.steps.proactive.connector.base.datetime", clock)
    async with running_system(tmp_path / "receiver", runtimes=[{"agent_name": "reader", "agent_type": "event"}]) as (
        manager,
        context,
        _,
    ):
        api = service(context, jobs=["manage_connector", "get_client_info"])
        uploads = []

        async def after_upload(response):
            if response.request.url.path == "/files":
                assert response.status_code == 200
                uploads.append(response)
                result = await CleanupResourceStep(app_context=context)()
                assert result.success and result.metadata["skipped_paths"]
                assert list((tmp_path / "receiver/resource/upload_probe").glob("*/*/payload.txt"))
                if lose_upload_response and len(uploads) == 1:
                    raise httpx.ReadTimeout("lost upload acknowledgement")

        client = HttpClient(base_url="http://receiver")
        client.client = httpx.AsyncClient(
            base_url=client.base_url,
            transport=httpx.ASGITransport(app=api),
            headers={"X-ReMe-API-Token": "receiver"},
            event_hooks={"response": [after_upload]},
        )
        sender = ApplicationContext(workspace_dir=str(tmp_path / "sender"))
        sender.components["client"] = {"cloud": client}
        async with client:
            step = Probe(connector_job="probe", app_context=sender, remote_client="cloud", runtime_names=["reader"])
            if lose_upload_response:
                with pytest.raises(httpx.ReadTimeout):
                    await step()
            assert (await step()).success
        batch = await manager.runtimes["reader"].inbox.claim()
        assert len(batch["items"]) == 1
        for relative in batch["items"][0]["paths"]:
            assert (tmp_path / "receiver" / relative).is_file()
        await manager.runtimes["reader"].inbox.ack(batch["token"])
        assert (await CleanupResourceStep(app_context=context)()).success
        assert not list((tmp_path / "receiver/resource/upload_probe").glob("*/*/metadata.json"))


@pytest.mark.asyncio
async def test_uploaded_handoff_preserves_failed_targets_after_successful_target_consumes(tmp_path):
    """Each recipient's durable result releases only its own upload protection."""
    runtimes = [{"agent_name": name, "agent_type": "event"} for name in ("first", "second")]
    async with running_system(tmp_path / "receiver", runtimes=runtimes) as (manager, context, _):
        api = service(context, jobs=["manage_connector", "get_client_info"])
        second = manager.runtimes["second"].inbox
        second.max_pending_items = 1
        second.append_timeout_seconds = 0.01
        await second.append(Event(event_ts=datetime.now(timezone.utc), source="blocker", description="full"))
        package = tmp_path / "package"
        package.mkdir()
        (package / "payload.txt").write_text("must survive")
        now = datetime.now(timezone.utc)
        metadata = ResourceMetadata(
            source="probe",
            dataclass="Probe",
            created_at=now,
            modified_at=now,
            description="probe",
            files=[{"path": "payload.txt"}],
        )
        target = "resource/probe/2000-01-01/batch"
        event = Event(
            id="uploaded-event",
            event_ts=now,
            source="probe",
            description="probe",
            paths=[f"{target}/metadata.json", f"{target}/payload.txt"],
        )
        handoff = ResourceUploadHandoff(resource_dir="resource", pending={event.id: ["first", "second"]})
        client = HttpClient(base_url="http://receiver")
        client.client = httpx.AsyncClient(
            base_url=client.base_url,
            transport=httpx.ASGITransport(app=api),
            headers={"X-ReMe-API-Token": "receiver"},
        )
        async with client:
            await client.upload_resource(target, package, metadata, handoff=handoff)
            result = await client.job_result(
                "manage_connector",
                action="send",
                runtime_names=["first", "second"],
                events=[event.model_dump(mode="json")],
            )
            assert set(result["deliveries"]) == {"first"} and set(result["errors"]) == {"second"}
            first = manager.runtimes["first"].inbox
            batch = await first.claim()
            await first.ack(batch["token"])
            assert (await CleanupResourceStep(app_context=context)()).success
            assert (tmp_path / "receiver" / target / "payload.txt").exists()
            batch = await second.claim()
            await second.ack(batch["token"])
            result = await client.job_result(
                "manage_connector",
                action="send",
                runtime_names=["second"],
                events=[event.model_dump(mode="json")],
            )
            assert set(result["deliveries"]) == {"second"}
            batch = await second.claim()
            await second.ack(batch["token"])
            assert (await CleanupResourceStep(app_context=context)()).success
            assert not (tmp_path / "receiver" / target).exists()


def service(context, **kwargs):
    """Expose ordinary ReMe job routes and the binary route without a listening socket."""
    server = HttpService(app_context=context, mcp_enabled=False, accept_resource_uploads=True, **kwargs)
    context.service = server
    app = SimpleNamespace(config=context.app_config, context=context)
    server.build_service(app, api_token="receiver")
    server.add_jobs(app)
    return server.service


@pytest.mark.parametrize("preset", ["collector", "proactive"])
def test_preset_harness_routes_and_receivers(preset):
    """The Job destination is inherited only by Markdown in both built-in presets."""
    config = resolve_app_config(config=preset, log_config=False)
    proactive = preset == "proactive"
    assert bool(config["service"].get("accept_resource_uploads")) == proactive
    for provider in ("codex", "claude_code"):
        job = config["jobs"][f"{provider}_dialogue_cron"]
        assert job["enabled"] == proactive and not job.get("remote_client")
        trace, dialogue = job["steps"]
        assert trace["backend"] == f"{provider}_trace_step"
        assert trace["remote_client"] is None and trace["runtime_names"] == []
        assert dialogue["backend"] == "harness_dialogue_step" and dialogue["source"] == f"{provider}_dialogue"
        assert "remote_client" not in dialogue and dialogue["runtime_names"] == [
            "auto_memory",
            "notebook_follow_up",
            "auto_dream_personal",
            "auto_dream_wiki",
            "auto_project",
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["codex", "claude_code"])
@pytest.mark.parametrize("lost", ["/files", "/manage_connector"])
@pytest.mark.parametrize("project_matches", [True, False])
async def test_remote_dialogue_retries_lost_event_response(tmp_path, monkeypatch, source, lost, project_matches):
    """Both native cron jobs retain the same resource and Event until the remote inbox acknowledges them."""
    home = tmp_path / "home"
    if source == "codex":
        transcript = home / "sessions/2026/01/01/rollout-test.jsonl"
        codex.append(transcript, codex.record("meta"))
        monkeypatch.setenv("CODEX_HOME", str(home))
    else:
        transcript = home / "projects/project" / f"{claude.SESSION}.jsonl"
        claude.append(transcript, claude.record(identifier="old"))
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    job = f"{source}_dialogue_cron"
    config = resolve_app_config(config="collector", log_config=False)
    config["jobs"][job].update(enabled=True, remote_client="cloud")
    config["components"] = {"client": {"cloud": {"backend": "http", "base_url": "https://receiver.invalid"}}}
    local = Application(**config, workspace_dir=str(tmp_path / "sender"))
    project = runtime_config("auto_project", "auto_project")
    project["projects"] = {"reme": ["/projects/ReMe2" if project_matches else "/projects/Other"]}
    runtimes = [
        {"agent_name": name, "agent_type": "event", "task_description": "Memory"}
        for name in ("auto_memory", "notebook_follow_up")
    ] + [project]
    async with running_system(tmp_path / "receiver", runtimes=runtimes) as (manager, context, _):
        context.app_config.resource_dir = "imports/dialogue"
        remote = service(context, jobs=["manage_connector", "get_client_info"])
        requests = []

        async def lose_first_ack(response):
            route = response.request.url.path
            requests.append(route)
            if route == lost and requests.count(route) == 1:
                assert response.status_code == 200
                context.app_config.resource_dir = "reconfigured"
                raise httpx.ReadTimeout("lost acknowledgement")

        client = local.context.components["client"]["cloud"]
        client.client = httpx.AsyncClient(
            base_url=client.base_url,
            transport=httpx.ASGITransport(app=remote),
            headers={"X-ReMe-API-Token": "receiver"},
            event_hooks={"response": [lose_first_ack]},
        )
        async with local:
            cron = local.context.jobs[job]
            await cron._initialize()
            now = datetime.now(timezone.utc) + timedelta(seconds=1)
            if source == "codex":
                codex.append(transcript, codex.record("UserMessage", "new dialogue", when=now))
            else:
                claude.append(transcript, claude.record(text="new dialogue", timestamp=now.isoformat()))
            with pytest.raises(httpx.ReadTimeout):
                await cron._execute_steps()
            assert (await cron._execute_steps()).success
            assert (await cron._execute_steps()).answer["dialogue_messages"] == 0
        assert requests == ["/get_client_info", "/files", lost, "/manage_connector"]
        root = tmp_path / "receiver"
        for name in ("auto_memory", "auto_project"):
            if name == "auto_project" and not project_matches:
                assert not await manager.runtimes[name].inbox.pending_ids()
                continue
            (event,) = (await manager.runtimes[name].inbox.claim())["items"]
            assert event["metadata"]["working_directory"] == "/projects/ReMe2"
            metadata, dialogue = event["paths"]
            assert metadata.startswith(f"imports/dialogue/{source}_dialogue/")
            assert (root / dialogue).name.startswith("dialogue-") and (root / dialogue).suffix == ".md"
            assert "new dialogue" in (root / dialogue).read_text()
            assert not (root / metadata).with_name("dialogue.jsonl").exists()
            assert not list(root.rglob(f"{source}_trace"))
        assert len(list(root.glob("imports/dialogue/*/*/*/metadata.json"))) == 1
        upload = next(root.glob("imports/dialogue/*/*/*/.upload.json"))
        assert manager.files.read_json(upload, {})["pending"] == {}


@pytest.mark.asyncio
async def test_resource_upload_path_auth_and_immutable_content(tmp_path):
    """An authenticated caller picks the exact directory and can safely retry identical bytes."""
    root = tmp_path / "receiver"
    api = service(ApplicationContext(workspace_dir=str(root)))
    package = tmp_path / "package"
    package.mkdir()
    payload = package / "example.bin"
    payload.write_bytes(bytes(range(256)))
    now = datetime.now(timezone.utc)
    metadata = ResourceMetadata(
        source="test",
        dataclass="Example",
        description="",
        created_at=now,
        modified_at=now,
        files=[{"path": payload.name}],
    )
    client = HttpClient(base_url="http://localhost", expected_workspace=str(root))
    client.client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api),
        base_url=client.base_url,
        headers=client.headers,
    )
    target = "custom/incoming/batch"
    async with client:
        with pytest.raises(httpx.HTTPStatusError, match="401"):
            await client.upload_resource(target, package, metadata)
        client.client.headers["X-ReMe-API-Token"] = "receiver"
        # An endpoint may restart on another workspace after a user selected it in Studio.
        other = service(ApplicationContext(workspace_dir=str(tmp_path / "other")))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=other), base_url=client.base_url) as switched:
            for route in ("/files?action=resource", "/manage_connector"):
                response = await switched.post(route, headers=client.client.headers)
                assert response.status_code == 409
        for _ in range(2):
            assert await client.upload_resource(target, package, metadata) == target
        payload.write_bytes(b"changed")
        with pytest.raises(httpx.HTTPStatusError, match="409"):
            await client.upload_resource(target, package, metadata)
        assert (root / target / payload.name).read_bytes() == bytes(range(256))
        for path in ("../outside", "/absolute", "custom/../replacement"):
            with pytest.raises(httpx.HTTPStatusError, match="422"):
                await client.upload_resource(path, package, metadata)
        assert not (tmp_path / "outside").exists()
        with pytest.raises(httpx.HTTPStatusError, match="422"):
            await client.upload_resource(
                "fresh-root",
                package,
                metadata,
                handoff=ResourceUploadHandoff(resource_dir="fresh-root", pending={"event": ["reader"]}),
            )
        assert not (root / "fresh-root").exists()


@pytest.mark.asyncio
async def test_remote_collection_requires_upload_protection_before_publication(tmp_path):
    """An unsupported receiver cannot accept an unprotected resource package."""
    client = HttpClient(base_url="http://receiver")
    client.job_result = AsyncMock(return_value={"resource_dir": "resource", "resource_upload_handoffs": False})
    client.upload_resource = AsyncMock()
    step = BaseConnectorStep(connector_job="probe", app_context=ApplicationContext(workspace_dir=str(tmp_path)))
    step.context = RuntimeContext()
    manifest = tmp_path / "resource/probe/2026-12-07/batch/metadata.json"
    with pytest.raises(ValueError, match="upload handoffs"):
        await step.upload_events(client, [], manifest, {"runtime_names": [], "delivered_to": []}, AsyncMock())
    client.upload_resource.assert_not_awaited()


@pytest.mark.asyncio
async def test_remote_path_expansion_cannot_turn_an_oversized_event_into_a_terminal_rejection(tmp_path):
    """A changed receiver root must fail before admission without committing a rejection."""
    context = ApplicationContext(workspace_dir=str(tmp_path))
    client = HttpClient(base_url="http://receiver")
    client.job_result = AsyncMock()
    context.components = {"client": {"cloud": client}}
    step = BaseConnectorStep(connector_job="probe", app_context=context, remote_client="cloud")
    step.context = RuntimeContext()
    event = Event(event_ts=datetime.now(timezone.utc), source="probe", description="x" * 30000, paths=["resource/item"])
    expanded = event.model_copy(update={"paths": ["nested/" * 500 + "metadata.json"]})
    step.upload_events = AsyncMock(return_value=[expanded])
    batch = {"destination": client.base_url, "runtime_names": ["reader"], "delivered_to": []}
    with pytest.raises(ValueError, match="delivery remains pending"):
        await step.deliver_batch([event], batch, AsyncMock(), tmp_path / "resource/probe/metadata.json")
    client.job_result.assert_not_awaited()
    assert not batch["delivered_to"] and not batch["rejected"]


@pytest.mark.parametrize(
    "endpoint",
    ["https://owner-app.hf.space", "https://studio-owner-app.api-inference.modelscope.net"],
)
def test_remote_client_keeps_platform_instance_and_local_tokens_separate(monkeypatch, endpoint):
    """Only the selected remote credentials are attached to a cloud client."""
    monkeypatch.setenv("REME_API_TOKEN", "local")
    monkeypatch.setenv("REMOTE_INSTANCE", "remote")
    monkeypatch.setenv("REMOTE_PLATFORM", "platform")
    assert not HttpClient(base_url=endpoint).headers
    assert HttpClient(
        base_url=endpoint,
        api_token_env="REMOTE_INSTANCE",
        platform_token_env="REMOTE_PLATFORM",
    ).headers == {
        "X-ReMe-API-Token": "remote",
        "Authorization": "Bearer platform",
    }
    with pytest.raises(ValueError, match="recognized"):
        HttpClient(base_url="https://self-hosted.invalid", platform_token_env="REMOTE_PLATFORM")


def test_upload_route_respects_service_job_allowlist():
    """Only jobs exposed over HTTP can collide with the upload endpoint."""
    from reme.components.job import BaseJob

    app = SimpleNamespace(context=SimpleNamespace(jobs={"files": BaseJob(name="files")}))
    HttpService(accept_resource_uploads=True, jobs=[]).add_jobs(app)
    with pytest.raises(ValueError, match="conflicts with the /files endpoint"):
        HttpService(accept_resource_uploads=True).add_jobs(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["codex", "claude_code"])
@pytest.mark.parametrize("notify_trace", [False, True])
@pytest.mark.parametrize("lost", ["trace", "dialogue"])
async def test_trace_and_dialogue_have_independent_remote_packages(tmp_path, monkeypatch, provider, notify_trace, lost):
    """An archive-only upload, separate hosts, lost acknowledgements and tool-only batches."""
    import base64
    import json

    trace_name, dialogue_name = f"{provider}_trace", f"{provider}_dialogue"
    job = f"{dialogue_name}_cron"
    home = tmp_path / "home"
    if provider == "codex":
        transcript = home / "sessions/2026/01/01/rollout-test.jsonl"
        codex.append(transcript, codex.record("meta"))
        monkeypatch.setenv("CODEX_HOME", str(home))
    else:
        transcript = home / "projects/project" / f"{claude.SESSION}.jsonl"
        claude.append(transcript, claude.record(identifier="old"))
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))

    config = resolve_app_config(config="collector", log_config=False)
    config["jobs"][job].update(enabled=True, remote_client="dialogue")
    trace_options, dialogue_options = config["jobs"][job]["steps"]
    trace_options.update(remote_client="trace", runtime_names=["auto_dream_procedural"] if notify_trace else [])
    dialogue_options["runtime_names"] = ["auto_memory"]
    config["components"] = {
        "client": {name: {"backend": "http", "base_url": f"https://{name}.invalid"} for name in ("trace", "dialogue")},
    }
    sender = Application(**config, workspace_dir=str(tmp_path / "sender"))
    clients = sender.context.components["client"]
    calls = {"trace": [], "dialogue": []}

    def connect(name, ctx):
        async def observe(response):
            route = response.request.url.path
            calls[name].append(route)
            if name == lost and calls[name] == ["/get_client_info", "/files"]:
                assert response.status_code == 200
                raise httpx.ReadTimeout(f"lost {name} upload receipt")

        client = clients[name]
        client.client = httpx.AsyncClient(
            base_url=client.base_url,
            transport=httpx.ASGITransport(app=service(ctx)),
            headers={"X-ReMe-API-Token": "receiver"},
            event_hooks={"response": [observe]},
        )

    async with (
        running_system(
            tmp_path / "trace",
            runtimes=[{"agent_name": "auto_dream_procedural", "agent_type": "event"}],
        ) as (trace_manager, trace_ctx, _),
        running_system(tmp_path / "dialogue", runtimes=[{"agent_name": "auto_memory", "agent_type": "event"}]) as (
            dialogue_manager,
            dialogue_ctx,
            _,
        ),
    ):
        connect("trace", trace_ctx)
        connect("dialogue", dialogue_ctx)
        async with sender:
            cron = sender.context.jobs[job]
            await cron._initialize()
            now = datetime.now(timezone.utc) + timedelta(seconds=1)
            user_image, tool_image = [base64.b64encode(data).decode() for data in (b"user-image", b"tool-image")]
            secret = "sensitive-fixture-123"
            if provider == "codex":
                prompt = codex.record("UserMessage", f"Check this TOKEN={secret}", when=now)
                prompt["payload"]["item"]["content"].append(
                    {"type": "image", "image_url": f"data:image/png;base64,{user_image}"},
                )

                def native(payload):
                    return {"type": "response_item", "timestamp": now.isoformat(), "payload": payload}

                call = native(
                    {
                        "type": "function_call",
                        "name": "test_tool",
                        "call_id": "c1",
                        "arguments": json.dumps({"api_key": secret, "test": "fixture"}),
                    },
                )
                result = native(
                    {
                        "type": "function_call_output",
                        "call_id": "c1",
                        "output": [
                            {"type": "input_text", "text": f"tool-only evidence Bearer {secret}"},
                            {"type": "input_image", "image_url": f"data:image/png;base64,{tool_image}"},
                        ],
                    },
                )
                codex.append(transcript, prompt, call)
            else:

                def attachment(data):
                    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}

                prompt = claude.record(
                    timestamp=now.isoformat(),
                    parts=[
                        {"type": "text", "text": f"Check this TOKEN={secret}"},
                        attachment(user_image),
                    ],
                )
                call = claude.record(
                    "assistant",
                    identifier="call",
                    timestamp=now.isoformat(),
                    stop="tool_use",
                    parts=[
                        {
                            "type": "tool_use",
                            "id": "c1",
                            "name": "test_tool",
                            "input": {"api_key": secret, "test": "fixture"},
                        },
                    ],
                )
                result = claude.record(
                    identifier="result",
                    timestamp=now.isoformat(),
                    parts=[
                        {
                            "type": "tool_result",
                            "tool_use_id": "c1",
                            "is_error": True,
                            "content": [
                                {"type": "text", "text": f"tool-only evidence Bearer {secret}"},
                                attachment(tool_image),
                            ],
                        },
                    ],
                )
                claude.append(transcript, prompt, call)
            with pytest.raises(httpx.ReadTimeout, match=lost):
                await cron._execute_steps()
            other = "dialogue" if lost == "trace" else "trace"
            completed_requests = calls[other].copy()
            assert "/files" in completed_requests
            if other == "dialogue" or notify_trace:
                assert "/manage_connector" in completed_requests
            assert (await cron._execute_steps()).success
            assert calls[other] == completed_requests
            assert calls["trace"] == ["/get_client_info", "/files"] + (["/files"] if lost == "trace" else []) + (
                ["/manage_connector"] if notify_trace else []
            )
            # The tool result arrives one batch later and is still linked to the original call.
            codex.append(transcript, result)
            md_requests = calls["dialogue"].copy()
            assert (await cron._execute_steps()).answer["dialogue_messages"] == 0
            assert calls["dialogue"] == md_requests
        trace_files = list((tmp_path / "trace/resource" / trace_name).glob("*/*/dialogue.jsonl"))
        assert len(trace_files) == 2
        rows = {row["role"]: row for path in trace_files for row in map(json.loads, path.read_text().splitlines())}
        assert set(rows) == {"user", "tool_call", "tool_result"}
        assert rows["tool_call"]["call_id"] == rows["tool_result"]["call_id"] == "c1"
        assert rows["tool_call"]["turn_id"] == rows["tool_result"]["turn_id"] == rows["user"]["turn_id"]
        assert {row["harness"] for row in rows.values()} == {provider}
        assert {row["cwd"] for row in rows.values()} == {"/projects/ReMe2"}
        assert {datetime.fromisoformat(row["timestamp"]) for row in rows.values()} == {now}
        assert json.loads(rows["tool_call"]["content"]) == {"api_key": "***", "test": "fixture"}
        assert rows["tool_call"]["tool_name"] == "test_tool"
        assert "tool-only evidence" in rows["tool_result"]["content"]
        assert {p.read_bytes() for path in trace_files for p in path.parent.glob("*.png")} == {
            b"user-image",
            b"tool-image",
        }
        (md,) = (tmp_path / "dialogue/resource" / dialogue_name).glob("*/*/dialogue-*.md")
        assert {p.read_bytes() for p in md.parent.glob("*.png")} == {b"user-image"}
        assert (
            "Check this" in md.read_text() and "tool-only" not in md.read_text() and "test_tool" not in md.read_text()
        )
        assert not list((tmp_path / "dialogue/resource").rglob("*.jsonl"))
        assert not list((tmp_path / "trace/resource").rglob("*.md"))
        assert md.read_text().startswith(f"---\nharness: {provider}\n---\n")
        for payload in [md, *trace_files]:
            manifest = ResourceMetadata.model_validate_json(payload.with_name("metadata.json").read_text())
            entry = manifest.files[0].model_dump()
            assert entry["harness"] == provider and (
                entry.get("working_directories") or [entry["working_directory"]]
            ) == ["/projects/ReMe2"]
            assert (
                datetime.fromisoformat(entry["first_event_at"]) == datetime.fromisoformat(entry["last_event_at"]) == now
            )
            assert entry["path"] == payload.name
        assert sum(path.parent.name == md.parent.name for path in trace_files) == 1
        for path in (tmp_path / "sender/resource").rglob("*"):
            if path.is_file():
                assert secret.encode() not in path.read_bytes()
        assert (await trace_manager.runtimes["auto_dream_procedural"].inbox.snapshot())["pending_count"] == (
            2 if notify_trace else 0
        )
        (dialogue_event,) = (await dialogue_manager.runtimes["auto_memory"].inbox.claim())["items"]
        assert dialogue_event["metadata"]["harness"] == provider
        if notify_trace:
            trace_events = (await trace_manager.runtimes["auto_dream_procedural"].inbox.claim())["items"]
            assert {event["metadata"]["harness"] for event in trace_events} == {provider}
