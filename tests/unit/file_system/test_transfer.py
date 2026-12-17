"""Exercise local transfer, both storage backends, published indexes and retries."""

import pytest
import pytest_asyncio

from reme.services import create_service
from reme import Application
from reme.components.client.transfer import transfer
from reme.config import resolve_app_config


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_directory_round_trip_and_query(storage, tmp_path):
    tmp_path = tmp_path.resolve()
    config = resolve_app_config(
        config="file_system",
        workspace_dir=str(tmp_path / "ws"),
        enable_logo=False,
        log_to_console=False,
        log_to_file=False,
    )
    config["components"]["storage"] = {"local": {"backend": storage}}
    source = tmp_path / "source"
    source.mkdir()
    (source / "empty").mkdir()
    (source / "notes.md").write_text("---\nmemory_tags: [research]\n---\nSQLite [[daily/b.md]]\n", encoding="utf-8")
    (source / "image.zip").write_bytes(b"PK\xff")
    uri = "remefs://daily"
    async with Application(**config) as app:

        async def upload(overwrite=False):
            return await transfer(
                "upload", job=app.context.jobs["upload"], local_path=source, remefs_path=uri, overwrite=overwrite
            )

        assert (await upload())["files_copied"] == 2
        assert (await upload())["files_skipped"] == 2
        destination = tmp_path / "backup"
        await transfer("download", job=app.context.jobs["download"], local_path=destination, remefs_path=uri)
        assert (destination / "empty").is_dir()
        assert (destination / "image.zip").read_bytes() == b"PK\xff"
        for kind in ("keyword_index", "tag_index", "file_graph"):
            index = app.context.components[kind]["default"]
            await index.reconcile()
        hits = await app.run_job("search", query="SQLite", tags=["research"])
        assert hits.success and hits.metadata["results"][0]["passages"][0]["matched_lines"] == [4]
        tags = await app.run_job("search", tags=["research"])
        assert tags.success and tags.answer["items"] == [{"path": "daily/notes.md", "tags": ["research"]}]
        graph = await app.run_job("traverse", path="daily/notes.md")
        assert graph.success and graph.metadata["graph"]["edges"][0]["target"] == "daily/b.md"
        (source / "image.zip").write_bytes(b"new")
        with pytest.raises(ValueError, match="already exists"):
            await upload()
        assert (await upload(True))["files_copied"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_binary_http_client_and_server_own_different_roots(tmp_path, storage):
    import io
    import zipfile

    import httpx

    tmp_path = tmp_path.resolve()
    source = tmp_path / "caller" / "artifact.zip"
    source.parent.mkdir()
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("example.txt", "a zip that is an ordinary file")
    cfg = resolve_app_config(config="file_system", workspace_dir=str(tmp_path / "server"), log_to_file=False)
    cfg["components"]["storage"] = {"local": {"backend": storage}}
    async with Application(**cfg) as app:
        service = create_service(app, api_token="test-instance")
        service.build_service(app)
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://localhost"
        ) as client:
            assert (await client.post("/download", json={"remefs_path": "remefs://project/z"})).status_code == 401
            client.headers["X-ReMe-API-Token"] = "test-instance"
            uri = "remefs://project/archive.zip"
            await transfer("upload", client=client, local_path=source, remefs_path=uri)
            destination = tmp_path / "copy.zip"
            await transfer("download", client=client, local_path=destination, remefs_path=uri)
            assert destination.read_bytes() == source.read_bytes()
            bad = io.BytesIO()
            with zipfile.ZipFile(bad, "w") as archive:
                archive.writestr("first.txt", "first")
                archive.writestr("Nested/file", "ok")
                archive.writestr("nested/file", "ambiguous")
            response = await client.post(
                "/upload",
                params={"remefs_path": "remefs://project/unpacked"},
                headers={"Content-Type": "application/zip"},
                content=bad.getvalue(),
            )
            assert response.status_code == 200 and not response.json()["success"]
            assert not (await app.run_job("shell", cmd="test -e remefs://project/unpacked/first.txt")).success
            for invalid in ({"local_path": str(source)}, {"remefs_path": uri, "local_path": str(source)}):
                assert (await client.post("/download", json=invalid)).status_code == 422


@pytest_asyncio.fixture(params=["job", "http"])
async def transfer_endpoint(request, tmp_path):
    """Run the public client against a LocalStorage mounted below the workspace."""
    import httpx

    workspace = tmp_path.resolve() / "server"
    cfg = resolve_app_config(config="file_system", workspace_dir=str(workspace), log_to_file=False)
    cfg["components"]["storage"]["local"]["path"] = "mount"
    async with Application(**cfg) as app:
        service = create_service(app, api_token="transfer-test")
        service.build_service(app)
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api),
            base_url="http://localhost",
            headers={"X-ReMe-API-Token": "transfer-test"},
        ) as client:

            async def copy(action, local, uri):
                endpoint = {"job": app.context.jobs[action]} if request.param == "job" else {"client": client}
                return await transfer(action, local_path=local, remefs_path=uri, **endpoint)

            yield copy, workspace / "mount"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["upload", "download"])
async def test_directory_transfer_rejects_shared_disk_overlap(transfer_endpoint, action):
    copy, mount = transfer_endpoint
    source = mount / "project" / "source"
    source.mkdir(parents=True, exist_ok=True)
    (source / "note.md").write_text("keep")
    for other in (source / "new" / "copy", source, source.parent):
        local, remote = (source, other) if action == "upload" else (other, source)
        uri = "remefs://" + remote.relative_to(mount).as_posix()
        with pytest.raises(ValueError, match="directories overlap"):
            await copy(action, local, uri)
    assert not (source / "new").exists()
    assert not (source.parent / "note.md").exists()
    assert (source / "note.md").read_text() == "keep"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["upload", "download"])
async def test_partial_transfer_reports_commits_and_can_be_retried(transfer_endpoint, tmp_path, monkeypatch, action):
    from reme.components.client.transfer import TransferError
    from reme.components.file_system.runtime.files import ScopedFileOps

    copy, mount = transfer_endpoint
    local = tmp_path.resolve() / "caller" / "notes"
    remote = mount / "project" / "notes"
    uri = "remefs://project/notes"
    source, destination = (local, remote) if action == "upload" else (remote, local)
    source.mkdir(parents=True)
    for name in ("a.txt", "b.txt"):
        (source / name).write_bytes(b"note")

    attempted = []
    write = ScopedFileOps.write_bytes

    async def fail_on_second_file(files, path, data, **kwargs):
        # Startup reconciliation may write index snapshots during the transfer.
        if path.name in {"a.txt", "b.txt"}:
            attempted.append(path.name)
            if len(attempted) == 2:
                raise OSError("second file failed")
        return await write(files, path, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ScopedFileOps, "write_bytes", fail_on_second_file)
        with pytest.raises(TransferError, match="second file failed") as error:
            await copy(action, local, uri)

    first, failed = attempted
    progress = error.value.progress
    assert progress["path"] == (uri + "/" + failed if action == "upload" else str(local / failed))
    assert progress["local_path"] == str(local)
    assert progress["remefs_path"] == uri
    assert (progress["files_copied"], progress["files_skipped"], progress["bytes_copied"]) == (1, 0, 4)
    assert (destination / first).read_bytes() == b"note"
    assert not (destination / failed).exists()

    receipt = await copy(action, local, uri)
    assert (receipt["files_copied"], receipt["files_skipped"]) == (1, 1)
    assert (destination / failed).read_bytes() == b"note"


@pytest.mark.asyncio
async def test_lost_upload_receipt_reports_unknown_outcome(tmp_path):
    import httpx

    from reme.components.client.transfer import TransferError

    async def lose_receipt(request):
        await request.aread()
        raise httpx.ReadError("connection lost", request=request)

    source = tmp_path.resolve() / "note.txt"
    source.write_text("some text")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lose_receipt), base_url="http://localhost") as client:
        with pytest.raises(TransferError) as error:
            await transfer("upload", local_path=source, remefs_path="remefs://daily/note.txt", client=client)
    assert error.value.progress == {
        "local_path": str(source),
        "remefs_path": "remefs://daily/note.txt",
        "outcome": "unknown",
    }


def _export_directory(path):
    """Build a directory payload in a separate sender process."""
    import asyncio

    from reme.components.client.transfer import local_files
    from reme.components.file_system.transfer import export, spool

    async def build():
        async with local_files(path) as (files, root):
            with spool() as data:
                await export(files, root, files.call.limits, data)
                data.seek(0)
                return data.read()

    return asyncio.run(build())


@pytest.mark.asyncio
async def test_directory_identity_survives_a_process_boundary(tmp_path):
    import asyncio
    import io
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from reme.components.client.transfer import local_files
    from reme.components.file_system.transfer import DIRECTORY, receive

    source = tmp_path.resolve()
    (source / "note.txt").write_text("content")
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as executor:
        archive = await asyncio.get_running_loop().run_in_executor(executor, _export_directory, source)
    async with local_files(source / "copy") as (files, root):
        with pytest.raises(ValueError, match="directories overlap"):
            await receive(files, root, DIRECTORY, io.BytesIO(archive), False, {})
    assert not (source / "copy").exists()


@pytest.mark.asyncio
async def test_http_upload_uses_limits_of_configured_transfer_step(tmp_path):
    import httpx

    cfg = resolve_app_config(config="file_system", workspace_dir=str(tmp_path), log_to_file=False)
    group = cfg["components"]["file_system"]
    group["small"] = {**group["default"], "limits": {"max_file_bytes": 4}}
    steps = cfg["jobs"]["upload"]["steps"]
    steps[0]["file_system"] = "small"
    steps.insert(0, {"backend": "version_step"})
    async with Application(**cfg) as app:
        service = create_service(app, api_token="test-instance")
        service.build_service(app)
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api),
            base_url="http://localhost",
            headers={"X-ReMe-API-Token": "test-instance", "Content-Type": "application/octet-stream"},
        ) as client:
            uri = "remefs://project/note"
            params = {"remefs_path": uri}
            assert (await client.post("/upload", params=params, content=b"12345")).status_code == 413
            accepted = await client.post("/upload", params=params, content=b"1234")
            assert accepted.status_code == 200 and accepted.json()["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_stdio_transfer_tools_guard_both_paths(tmp_path, storage):
    from reme.components.client.mcp import MCPClient

    tmp_path = tmp_path.resolve()
    disk = tmp_path / "disk"
    disk.mkdir()
    config = resolve_app_config(
        config="file_system",
        workspace_dir=str(tmp_path / "ws"),
        service={"backend": "mcp", "transport": "stdio", "transfer_dir": str(disk)},
        log_config=False,
        log_to_file=False,
    )
    if storage == "local":
        config["service"]["injected_job_kwargs"] = {"_allowed_paths": ["resource"]}
    else:
        config["jobs"]["upload"]["steps"][0]["write_paths"] = ["remefs://resource"]
        config["jobs"]["download"]["steps"][0]["read_paths"] = ["remefs://resource"]
    config["components"]["storage"]["local"] = {"backend": storage}
    config["components"]["file_system"]["default"]["limits"] = {"max_file_bytes": 4}
    async with Application(**config) as app:
        service = create_service(app)
        service.build_service(app)
        service.add_jobs(app)
        async with MCPClient(transport=service.mcp_server) as client:
            tools = {item["name"]: item for item in await client.list_actions()}
            for name in ("reme_upload", "reme_download"):
                schema = tools[name]["input_schema"]
                assert set(schema["required"]) == {"local_path", "remefs_path"}
                assert set(schema["properties"]) == {"local_path", "remefs_path", "overwrite"}
            uri = "remefs://resource/a.bin"
            source = disk / "input.bin"
            source.write_bytes(b"\x00\xffab")
            payload = {"local_path": str(source), "remefs_path": uri}
            upload = await client.call_tool_result("reme_upload", payload)
            assert not upload.is_error, upload.content
            assert upload.structured_content["bytes_copied"] == 4
            outside = tmp_path / "private"
            outside.write_bytes(b"x")
            for invalid in (
                {"local_path": "input.bin"},
                {"local_path": str(outside)},
                {"local_path": str(disk / ".." / "private")},
                {"remefs_path": "remefs://daily/blocked"},
                {"data_base64": "x"},
                {"kind": "directory"},
                {"_allowed_paths": ["daily"]},
            ):
                for name in ("reme_upload", "reme_download"):
                    result = await client.call_tool_result(name, {**payload, "overwrite": True, **invalid})
                    assert result.is_error, (name, invalid, result)
            assert outside.read_bytes() == b"x"
            source.write_bytes(b"12345")
            assert (await client.call_tool_result("reme_upload", {**payload, "overwrite": True})).is_error
            source.write_bytes(b"")
            assert (await client.call_tool_result("reme_download", payload)).is_error
            result = await client.call_tool_result("reme_download", {**payload, "overwrite": True})
            assert not result.is_error and "data_base64" not in result.structured_content
            assert source.read_bytes() == b"\x00\xffab"
            folder = disk / "src"
            folder.mkdir()
            (folder / "empty").mkdir()
            (folder / "file").write_bytes(b"")
            uri = "remefs://resource/folder"
            target = disk / "target"
            for name, path in [("reme_upload", folder), ("reme_download", target)]:
                result = await client.call_tool_result(name, {"local_path": str(path), "remefs_path": uri})
                assert not result.is_error, result.content
            assert (target / "file").read_bytes() == b""
            assert (target / "empty").is_dir()


@pytest.mark.asyncio
async def test_agent_transfer_tools_use_the_current_directory_and_path_limits(tmp_path):
    from reme.components.agent.agent_wrapper import AsAgentWrapper, CcAgentWrapper, CodexAgentWrapper

    disk = tmp_path.resolve() / "disk"
    disk.mkdir()
    config = resolve_app_config(
        config="file_system", workspace_dir=str(tmp_path / "server"), log_config=False, log_to_file=False
    )
    async with Application(**config) as app:
        agent = AsAgentWrapper(app_context=app.context)
        assert not {"upload", "download"}.intersection((await agent._session_options({}))["job_tools"])
        agent = AsAgentWrapper(app_context=app.context, transfer_dir=disk)
        options = await agent._session_options(
            {"job_tools": ["upload", "download"], "injected_job_kwargs": {"_allowed_paths": ["resource"]}}
        )
        upload, download = agent._job_tools(options)
        assert (upload.name, download.name) == ("reme_upload", "reme_download")
        path = disk / "readme.md"
        path.write_text("hello")
        with pytest.raises(ValueError, match="authorized"):
            await upload(local_path=str(path), remefs_path="remefs://daily/no")
        uri = "remefs://resource/readme.md"
        await upload(local_path=str(path), remefs_path=uri)
        path.unlink()
        await download(local_path=str(path), remefs_path=uri)
        assert path.read_text() == "hello"
        assert "download" not in (await agent._session_options({"sandbox": "read-only"}))["job_tools"]
        changed = AsAgentWrapper(app_context=app.context, transfer_dir=tmp_path.resolve())
        resumed = await changed._session_options({"resume": "files", "job_tools": ["download"]})
        (download,) = changed._job_tools(resumed)
        updated = tmp_path.resolve() / "updated.md"
        await download(local_path=str(updated), remefs_path=uri)
        assert updated.read_text() == "hello"
        for wrapper, tool in ((CcAgentWrapper, "mcp__reme__upload"), (CodexAgentWrapper, "reme_upload")):
            agent = wrapper(app_context=app.context, transfer_dir=disk)
            jobs = agent._bound_tools(options)
            assert jobs[0].parameters["required"] == ["local_path", "remefs_path"]
            if wrapper is CcAgentWrapper:
                opts = agent._build_options("copy", **options)
                assert tool in opts.allowed_tools
                prompt = opts.system_prompt["prompt"]
            else:
                prompt = agent._thread_options(options, jobs)["base_instructions"]
            assert tool in prompt.splitlines()[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("download", ["hidden", "http_only", "tool"])
async def test_local_mcp_bridge_uses_the_remote_http_grants(tmp_path, monkeypatch, download):
    import httpx
    from fastmcp import Client

    from reme.components.client.http import HttpClient
    from reme.components.client.mcp import MCPClient
    from reme.services.mcp.bridge import local_mcp_server

    disk = tmp_path.resolve() / "disk"
    disk.mkdir()
    allowed = ["shell", "upload"]
    if download != "hidden":
        allowed.append("download")
    config = resolve_app_config(
        config="file_system",
        workspace_dir=str(tmp_path / "server"),
        service={"jobs": allowed, "injected_job_kwargs": {"_allowed_paths": ["resource"]}},
        log_config=False,
        log_to_file=False,
    )
    config["jobs"]["download"]["enable_tool"] = download == "tool"
    async with Application(**config) as app:
        service = create_service(app, api_token="transfer-test")
        service.build_service(app)
        service.add_jobs(app)

        async def inspect_request(request):
            assert str(disk) not in str(request.url)
            assert str(disk).encode() not in await request.aread()

        async def connect(self):
            self.client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=service.api),
                base_url="http://localhost",
                headers=self.headers,
                event_hooks={"request": [inspect_request]},
            )

        monkeypatch.setenv("REME_API_TOKEN", "transfer-test")
        monkeypatch.setattr(HttpClient, "_start", connect)

        def transport(client):
            assert client.mcp_path == "/tools"
            return service.mcp_server

        monkeypatch.setattr(MCPClient, "build_transport", transport)
        path = disk / "plan.md"
        path.write_text("hello")
        uri = "remefs://resource/plan.md"
        async with local_mcp_server(transfer_dir=str(disk), mcp_path="/tools") as server, Client(server) as client:
            expected = {"reme_shell", "reme_upload"}
            if download == "tool":
                expected.add("reme_download")
            assert {t.name for t in await client.list_tools()} == expected
            payload = {"local_path": str(path), "remefs_path": uri}
            blocked = {**payload, "remefs_path": "remefs://daily/no"}
            assert (await client.call_tool_mcp("reme_upload", blocked)).is_error
            assert not (await client.call_tool_mcp("reme_upload", payload)).is_error
            read = await client.call_tool("reme_shell", {"cmd": f"cat {uri}"})
            assert read.content[0].text == "hello"
            path.unlink()
            result = await client.call_tool_mcp("reme_download", payload)
            if download == "tool":
                assert not result.is_error and path.read_text() == "hello"
            else:
                assert result.is_error and not path.exists()
