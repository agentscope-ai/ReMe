"""Todo/Idea job contracts, authoritative JSON and interrupted archive recovery."""

# pylint: disable=protected-access,redefined-outer-name

import asyncio
from types import SimpleNamespace

from fastmcp import Client
import httpx
from pydantic import ValidationError
import pytest
import pytest_asyncio

from reme.core.context import ApplicationContext
from reme.components.client.http_client import HttpClient
from reme.components.client.mcp_client import MCPClient
from reme.components.job import BaseJob
from reme.components.service import HttpService
from reme.config import resolve_app_config
from reme.schema import IdeaRequest, TodoRequest


@pytest_asyncio.fixture
async def jobs(tmp_path, request):
    """Run real registered steps with no models, network or repository workspace."""
    config = resolve_app_config(config="proactive", log_config=False)
    context = ApplicationContext(workspace_dir=str(tmp_path), **getattr(request, "param", {}))
    result = {name: BaseJob(name=name, app_context=context, **config["jobs"][name]) for name in ("manage_notebook",)}
    context.jobs = result
    for job in result.values():
        await job.start()
    yield result
    for job in reversed(list(result.values())):
        await job.close()


async def call(jobs, name, **kwargs):
    """Require successful business responses and return their JSON-ready payloads."""
    response = await jobs["manage_notebook"](
        **({"kind": name} if kwargs.get("action") != "list_projects" else {}),
        **kwargs,
    )
    assert response.success, response.answer
    return response.answer


@pytest.mark.asyncio
async def test_filters_pagination_and_optional_fields(jobs):
    """Listing filters authoritative records and does not impose missing user fields."""
    first = await call(jobs, "todo", action="create", project="ReMe", text="实现接口")
    await call(jobs, "todo", action="create", project="ReMe", text="编写文档")
    other = await call(jobs, "todo", action="create", text="临时事项")
    assert other["project"] == "随笔" and "due_date" not in other
    await call(jobs, "todo", action="update", id=first["id"], status="in_progress", progress_text="API ready")
    result = await call(jobs, "todo", action="list", project="ReMe", offset=1, limit=1)
    assert result["total"] == 2 and len(result["items"]) == 1
    assert (await call(jobs, "todo", action="list", query="api READY"))["total"] == 1
    assert (await call(jobs, "todo", action="list", status="pending"))["total"] == 2
    assert (await call(jobs, "todo", action="list", project=""))["items"][0]["id"] == other["id"]
    assert (await call(jobs, "todo", action="list", offset=100))["items"] == []


@pytest.mark.asyncio
async def test_notebook_timeline_order_before_pagination(jobs):
    """Agenda pages follow due dates and archive edits preserve the closure order."""
    first = await call(jobs, "todo", action="create", text="First", due_date="2026-11-25")
    later = await call(jobs, "todo", action="create", text="Later", due_date="2026-12-04")
    undated = await call(jobs, "todo", action="create", text="Undated")
    for offset, task in enumerate((first, later, undated)):
        page = await call(jobs, "todo", action="list", offset=offset, limit=1)
        assert page["items"][0]["id"] == task["id"]

    for kind, records in (("todo", (first, later)), ("idea", None)):
        if records is None:
            records = [await call(jobs, kind, action="create", text=text) for text in ("First", "Later")]
        older, newer = (record["id"] for record in records)
        for identifier in (older, newer):
            if kind == "todo":
                await call(jobs, kind, action="update", id=identifier, status="closed")
            else:
                await call(jobs, kind, action="archive", id=identifier)
        await call(jobs, kind, action="update", id=older, text="First, edited")
        archive = await call(jobs, kind, action="list", scope="archive", limit=1)
        assert archive["items"][0]["id"] == newer


@pytest.mark.asyncio
async def test_concurrent_creates_and_progress_preserve_every_record(jobs):
    """Concurrent calls neither lose task creations nor overwrite progress notes."""
    tasks = await asyncio.gather(*(call(jobs, "todo", action="create", text=f"任务 {index}") for index in range(12)))
    identifier = tasks[0]["id"]
    await asyncio.gather(
        *(call(jobs, "todo", action="update", id=identifier, progress_text=f"进展 {index}") for index in range(12)),
    )
    assert (await call(jobs, "todo", action="list"))["total"] == 12
    result = await call(jobs, "todo", action="get", id=identifier)
    assert {note["text"] for note in result["progress"]} == {f"进展 {index}" for index in range(12)}


@pytest.mark.parametrize(
    "model,payload",
    [
        (TodoRequest, {"action": "create", "id": "caller-id", "text": "事项"}),
        (TodoRequest, {"action": "create"}),
        (TodoRequest, {"action": "list", "progress_text": "无效"}),
        (TodoRequest, {"action": "list", "limit": 101}),
        (TodoRequest, {"action": "list_projects", "project": "ReMe"}),
        (TodoRequest, {"action": "get"}),
        (TodoRequest, {"action": "update", "id": "t1"}),
        (TodoRequest, {"action": "update", "id": "t1", "text": None}),
        (TodoRequest, {"action": "update", "id": "t1", "status": "doing"}),
        (TodoRequest, {"action": "update", "id": "t1", "status": "done"}),
        (TodoRequest, {"action": "update", "id": "t1", "status": "pending", "close_note": "已完成"}),
        (TodoRequest, {"action": "update", "id": "t1", "status": "closed", "close_note": " "}),
        (TodoRequest, {"action": "update", "id": "t1", "progress_text": None}),
        (TodoRequest, {"action": "update", "id": "t1", "progress_time": "2026-11-18T10:00:00Z"}),
        (
            TodoRequest,
            {"action": "update", "id": "t1", "progress_text": "进展", "progress_time": "2026-11-18T10:00:00"},
        ),
        (IdeaRequest, {"action": "archive"}),
        (IdeaRequest, {"action": "create", "text": " "}),
        (IdeaRequest, {"action": "list", "status": "pending"}),
        (IdeaRequest, {"action": "list_projects"}),
        (IdeaRequest, {"action": "restore", "id": "i1", "text": "不能忽略"}),
    ],
)
def test_action_specific_requests_reject_ignored_or_invalid_fields(model, payload):
    """Each action rejects fields that would otherwise be ignored or misinterpreted."""
    with pytest.raises(ValidationError):
        model.model_validate({"kind": "todo" if model is TodoRequest else "idea", **payload})


@pytest.mark.asyncio
async def test_http_and_mcp_expose_both_jobs_and_preserve_unset_fields(jobs):
    """Actual transport calls preserve omitted fields and support explicit clearing."""
    context = jobs["manage_notebook"].app_context
    service = HttpService(app_context=context, web_enabled=False)
    app = SimpleNamespace(config=context.app_config, context=context)
    service.build_service(app)
    service.add_jobs(app)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service.service),
        base_url="http://localhost",
    ) as client:
        response = await client.post("/manage_notebook", json={"kind": "idea", "action": "create", "text": "HTTP 想法"})
        assert response.status_code == 200 and response.json()["success"]
        idea = response.json()["answer"]
        assert idea["project"] == "随笔"
        response = await client.post(
            "/manage_notebook",
            json={"kind": "todo", "action": "create", "source_idea": idea["id"], "due_date": "2026-11-20"},
        )
        assert response.json()["success"]
        task = response.json()["answer"]
        response = await client.post(
            "/manage_notebook",
            json={"kind": "todo", "action": "update", "id": task["id"], "progress_text": "HTTP 追加进展"},
        )
        assert response.json()["success"]
        saved = response.json()["answer"]
        assert saved["due_date"] == "2026-11-20" and saved["source_idea"] == idea["id"]
        response = await client.post(
            "/manage_notebook",
            json={"kind": "todo", "action": "update", "id": task["id"], "due_date": None, "source_idea": None},
        )
        assert response.json()["success"]
        assert "due_date" not in response.json()["answer"] and "source_idea" not in response.json()["answer"]
        await call(jobs, "idea", action="archive", id=idea["id"])
        projects = {"items": [{"project": "随笔", "todo_count": 1, "idea_count": 1}], "total": 1}
        response = await client.post("/manage_notebook", json={"action": "list_projects"})
        assert response.json()["success"] and response.json()["answer"] == projects
    async with Client(service.mcp_server) as client:
        assert {tool.name for tool in await client.list_tools()} == {"manage_notebook"}
        result = await client.call_tool("manage_notebook", {"action": "list_projects"})
        assert result.structured_content == projects
        await client.call_tool(
            "manage_notebook",
            {"kind": "todo", "action": "create", "text": "MCP 任务", "due_date": "2026-11-20"},
        )
        task = (await call(jobs, "todo", action="list"))["items"][0]
        assert task["project"] == "随笔"
        await client.call_tool(
            "manage_notebook",
            {"kind": "todo", "action": "update", "id": task["id"], "progress_text": "MCP 追加进展"},
        )
        saved = await call(jobs, "todo", action="get", id=task["id"])
        assert saved["due_date"] == "2026-11-20" and len(saved["progress"]) == 1
        await client.call_tool(
            "manage_notebook",
            {
                "kind": "todo",
                "action": "update",
                "id": task["id"],
                "status": "closed",
                "close_note": "验收通过",
                "due_date": None,
            },
        )
        closed = await call(jobs, "todo", action="get", id=task["id"])
        assert closed["status"] == "closed" and closed["close_note"] == "验收通过" and "due_date" not in closed
        await client.call_tool(
            "manage_notebook",
            {"kind": "todo", "action": "update", "id": task["id"], "status": "closed", "close_note": None},
        )
        cleared = await call(jobs, "todo", action="get", id=task["id"])
        assert cleared["closed_at"] == closed["closed_at"] and "close_note" not in cleared


@pytest.mark.parametrize("backend", ["http", "mcp"])
@pytest.mark.asyncio
async def test_native_clients_send_action_as_job_payload(jobs, backend):
    """CLI client dispatch works with the same action-bearing jobs as direct tools."""
    context = jobs["manage_notebook"].app_context
    service = HttpService(app_context=context, web_enabled=False)
    app = SimpleNamespace(config=context.app_config, context=context)
    service.build_service(app)
    service.add_jobs(app)
    if backend == "http":
        client = HttpClient()
        client.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.service),
            base_url="http://localhost",
        )
    else:
        client = MCPClient(transport=service.mcp_server)
    async with client:
        chunks = [
            chunk
            async for chunk in client.call_job(
                "manage_notebook",
                {"kind": "todo", "action": "create", "text": "CLI 事项"},
            )
        ]
    assert chunks
    task = (await call(jobs, "todo", action="list"))["items"][0]
    assert task["text"] == "CLI 事项" and task["project"] == "随笔"


@pytest.mark.asyncio
async def test_empty_project_discovery_and_bound_creation_use_project_sources(jobs, tmp_path):
    """Empty project directories are visible before any Todo or Idea is created."""
    from reme.utils.files.project_store import ProjectStore

    ProjectStore(tmp_path).initialize("reme")
    projects = await call(jobs, "todo", action="list_projects")
    assert projects == {"items": [{"project": "reme", "todo_count": 0, "idea_count": 0}], "total": 1}
    task = await call(jobs, "todo", action="create", text="Bound task", _project_name="reme")
    assert task["project"] == "reme"
    assert not (tmp_path / "project/随笔").exists()
