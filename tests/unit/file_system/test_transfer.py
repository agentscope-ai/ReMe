"""Exercise local transfer, both storage backends, published indexes and retries."""

import pytest
import pytest_asyncio

from reme import Application
from reme.components.client.transfer import transfer
from reme.config import resolve_app_config


@pytest.mark.asyncio
@pytest.mark.parametrize("storage", ["local", "sqlite"])
async def test_directory_round_trip_and_query(storage, tmp_path):
    tmp_path = tmp_path.resolve()
    config = resolve_app_config(
        config="default", workspace_dir=str(tmp_path / "ws"), enable_logo=False, log_to_console=False, log_to_file=False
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
                "upload", job=app.context.jobs["reme_upload"], local_path=source, remefs_path=uri, overwrite=overwrite
            )

        assert (await upload())["files_copied"] == 2
        assert (await upload())["files_skipped"] == 2
        destination = tmp_path / "backup"
        await transfer("download", job=app.context.jobs["reme_download"], local_path=destination, remefs_path=uri)
        assert (destination / "empty").is_dir()
        assert (destination / "image.zip").read_bytes() == b"PK\xff"
        for kind in ("keyword_index", "tag_index", "file_graph"):
            index = app.context.components[kind]["default"]
            await index.reconcile()
            await index.flush_pending()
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
        service = app.context.service
        service.build_service(app, api_token="test-instance")
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.service), base_url="http://localhost"
        ) as client:
            assert (await client.post("/reme_download", json={"remefs_path": "remefs://project/z"})).status_code == 401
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
                "/reme_upload",
                params={"remefs_path": "remefs://project/unpacked"},
                headers={"Content-Type": "application/zip"},
                content=bad.getvalue(),
            )
            assert response.status_code == 200 and not response.json()["success"]
            assert not (await app.run_job("reme_read", path="remefs://project/unpacked/first.txt")).success
            for invalid in ({"local_path": str(source)}, {"remefs_path": uri, "local_path": str(source)}):
                assert (await client.post("/reme_download", json=invalid)).status_code == 422


@pytest_asyncio.fixture(params=["job", "http"])
async def transfer_endpoint(request, tmp_path):
    """Run the public client against a LocalStorage mounted below the workspace."""
    import httpx

    workspace = tmp_path.resolve() / "server"
    cfg = resolve_app_config(config="file_system", workspace_dir=str(workspace), log_to_file=False)
    cfg["components"]["storage"]["local"]["path"] = "mount"
    async with Application(**cfg) as app:
        service = app.context.service
        service.build_service(app, api_token="transfer-test")
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.service),
            base_url="http://localhost",
            headers={"X-ReMe-API-Token": "transfer-test"},
        ) as client:

            async def copy(action, local, uri):
                endpoint = {"job": app.context.jobs["reme_" + action]} if request.param == "job" else {"client": client}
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
    steps = cfg["jobs"]["reme_upload"]["steps"]
    steps[0]["file_system"] = "small"
    steps.insert(0, {"backend": "version_step"})
    async with Application(**cfg) as app:
        service = app.context.service
        service.build_service(app, api_token="test-instance")
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.service),
            base_url="http://localhost",
            headers={"X-ReMe-API-Token": "test-instance", "Content-Type": "application/octet-stream"},
        ) as client:
            uri = "remefs://project/note"
            params = {"remefs_path": uri}
            assert (await client.post("/reme_upload", params=params, content=b"12345")).status_code == 413
            accepted = await client.post("/reme_upload", params=params, content=b"1234")
            assert accepted.status_code == 200 and accepted.json()["success"]
