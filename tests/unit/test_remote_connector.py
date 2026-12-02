"""Exercise dialogue publication across two isolated ReMe workspaces over their HTTP contract."""

# pylint: disable=protected-access

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from reme.components.client.http_client import HttpClient
from reme.components.service.http_service import HttpService
from reme.config import resolve_app_config
from reme.core.application import Application
from reme.schema.resource_metadata import ResourceMetadata
from . import test_claude_code_dialogue as claude
from . import test_codex_dialogue as codex
from .proactive_helpers import running_system


def service(context, **kwargs):
    """Expose ordinary ReMe job routes and the binary route without a listening socket."""
    server = HttpService(app_context=context, mcp_enabled=False, accept_resource_uploads=True, **kwargs)
    context.service = server
    app = SimpleNamespace(config=context.app_config, context=context)
    server.build_service(app, api_token="receiver")
    server.add_jobs(app)
    return server.service


def test_proactive_receives_uploads_and_its_own_collectors_stay_local():
    """Enabling the receiving route must never opt the built-in dialogue jobs into remote delivery."""
    config = resolve_app_config(config="proactive", log_config=False)
    assert config["service"]["accept_resource_uploads"]
    for name in ("codex_dialogue_cron", "claude_code_dialogue_cron"):
        job = config["jobs"][name]
        assert job["enabled"] and not job.get("remote_client")
        assert all(not step.get("remote_client") for step in job["steps"])


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["codex", "claude_code"])
@pytest.mark.parametrize("lost", ["/files", "/manage_connector"])
async def test_remote_dialogue_retries_lost_event_response(tmp_path, monkeypatch, source, lost):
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
    runtimes = [
        {"agent_name": name, "agent_type": "event", "task_description": name}
        for name in ["proactive_memory", "proactive_note"]
    ]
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
        for name in ("proactive_memory", "proactive_note"):
            (event,) = (await manager.runtimes[name].inbox.claim())["items"]
            metadata, dialogue = event["paths"]
            assert metadata.startswith(f"imports/dialogue/{source}_dialogue/")
            assert (root / dialogue).name == "dialogue.md"
            assert "new dialogue" in (root / dialogue).read_text()
            assert (root / metadata).with_name("dialogue.jsonl").is_file()
        assert len(list(root.glob("imports/dialogue/*/*/*/metadata.json"))) == 1


@pytest.mark.asyncio
async def test_resource_upload_path_auth_and_immutable_content(tmp_path):
    """An authenticated caller picks the exact directory and can safely retry identical bytes."""
    from reme.core.context import ApplicationContext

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
