import subprocess
import sys

import httpx
import pytest
from fastmcp import Client

from reme.services import create_service
from reme import Application
from reme.components.file_system import CallScope
from reme.config import resolve_app_config
from reme.core.context import RuntimeContext
from reme.schema.shell import ReadRequest, ShellRequest
from reme.steps.file_system import ReadStep
from tests.unit.file_system_support import PNG_3X2


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_jobs_http_and_mcp_share_the_same_operations(tmp_path, monkeypatch, backend):
    monkeypatch.setenv("REME_SERVICE_INFO", "")
    config = resolve_app_config(
        config="file_system", workspace_dir=str(tmp_path), enable_logo=False, log_to_file=False, log_config=False
    )
    if backend == "sqlite":
        config["components"]["storage"]["sqlite_default"] = {"backend": "sqlite"}
        config["components"]["file_system"]["default"]["storage"] = "sqlite_default"
    app = Application(**config)
    async with app:
        fs = app.context.components["file_system"]["default"]
        scope = CallScope(read_paths=["remefs://"], write_paths=["remefs://"])
        result = await fs.shell(ShellRequest(cmd="mkdir -p remefs://digest"), scope=scope)
        assert result.exit_code == 0
        patch = "*** Begin Patch\n*** Add File: digest/a.md\n+hello\n*** End Patch"
        created = await app.run_job("apply_patch", patch=patch)
        assert created.success, created
        service = create_service(app, api_token="")
        assert "cli_aliases" not in service.kwargs
        service.build_service(app)
        service.add_jobs(app)
        assert {"/refresh_indexes", "/reconcile_indexes"}.isdisjoint(route.path for route in service.api.routes)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1"
        ) as client:
            for name in ("read", "write", "edit", "reme_read"):
                assert (await client.post(f"/{name}", json={})).status_code == 404
            response = await client.post(
                "/apply_patch",
                json={"patch": "*** Begin Patch\n*** Update File: digest/a.md\n@@\n-hello\n+world\n*** End Patch"},
            )
            assert response.status_code == 200 and response.json()["success"]
            response = await client.post("/shell", json={"cmd": "cat remefs://digest/a.md"})
            assert response.json()["answer"] == "world\n"
            response = await client.post(
                "/python",
                json={
                    "code": "print(reme.cat('remefs://digest/a.md').text, end='')",
                    "execution_timeout": 5,
                },
            )
            assert response.json()["success"] and response.json()["answer"] == "world\n"
            response = await client.post("/shell", json={"cmd": "cat remefs://digest/a.md", "file_system": "other"})
            assert response.status_code == 200 and not response.json()["success"]
        async with Client(service.mcp_server) as client:
            names = {tool.name for tool in await client.list_tools()}
            assert names.isdisjoint({"reme_read", "reme_write", "reme_edit"})
            help_text = (await client.call_tool("reme_help", {})).content[0].text
            for name in ("read", "write", "edit"):
                assert f"`{name}`" not in help_text
            result = await client.call_tool("reme_shell", {"cmd": "cat remefs://digest/a.md"})
            assert not result.is_error and result.content[0].text == "world\n"
            code = (
                "p = 'remefs://digest/sdk.md'\n"
                "reme.tee(p, stdin='hello\\n', create_only=True)\n"
                "version = reme.stat(p).version\n"
                "reme.tee(p, stdin=reme.sed('s/hello/world/', p).text, expected_version=version)\n"
                "print(reme.cat(p).text, end='')"
            )
            result = await client.call_tool("reme_python", {"code": code, "execution_timeout": 5})
            assert not result.is_error and result.content[0].text == "world\n"
            from base64 import b64decode

            from reme.schema.file_path import BackendPath
            from reme.schema.storage import WriteCondition

            await fs.storage.write_bytes(
                BackendPath(("digest", "test.png")), PNG_3X2, condition=WriteCondition("missing")
            )
            script = (
                "reme.apply_patch('*** Begin Patch\\n*** Add File: digest/py.md\\n+hello\\n*** End Patch'); "
                "print(reme.cat('remefs://digest/py.md').text.strip()); "
                "reme.view_image('remefs://digest/test.png'); print(hasattr(reme, 'python'))"
            )
            result = await client.call_tool("reme_python", {"code": script, "execution_timeout": 5})
            assert not result.is_error and result.content[0].text == "hello\nFalse\n"
            assert b64decode(result.content[1].data, validate=True) == PNG_3X2
        fs = app.context.components["file_system"]["default"]
        doc = await fs.read(
            ReadRequest(path="remefs://digest/a.md"),
            scope=CallScope(read_paths=["remefs://digest"]),
        )
        assert doc.content == "world\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_shell_and_python_share_tee_conditions(tmp_path, backend):
    cfg = resolve_app_config(config="file_system", workspace_dir=str(tmp_path), log_config=False, log_to_file=False)
    cfg["components"]["storage"] = {"local": {"backend": backend}}
    async with Application(**cfg) as app:
        path = "remefs://digest/note.md"
        create = f"printf original | tee --create-only {path}"
        assert (await app.run_job("shell", cmd=create)).success
        code = r"""
p = "remefs://digest/note.md"
v = reme.stat(p).version
assert v and reme.cat(p).text == "original"
reme.tee(p, stdin=" new", append=True, expected_version=v)
for kwargs, error in [
    (dict(create_only=True), "already_exists"),
    (dict(expected_version=v), "file_conflict"),
    (dict(append=True, expected_version=v), "file_conflict"),
    (dict(append=True, create_only=True), "invalid_arguments"),
    (dict(expected_version=v, create_only=True), "invalid_arguments"),
]:
    try:
        reme.tee(p, stdin="unexpected", **kwargs)
    except ReMeOperationError as exc:
        assert exc.code == error, (exc.code, error)
    else:
        raise AssertionError(kwargs)
assert reme.cat(p).text == "original new"
print(reme.stat(p).version)
"""
        result = await app.run_job("python", code=code)
        assert result.success, result.answer
        save = f"printf saved | tee --expected-version '{result.answer.strip()}' {path}"
        assert (await app.run_job("shell", cmd=save)).success
        for command in (save, create, save + " remefs://digest/other.md", save.replace("tee ", "tee --create-only ")):
            assert not (await app.run_job("shell", cmd=command)).success
        assert (await app.run_job("shell", cmd=f"cat {path}")).answer == "saved"


@pytest.mark.asyncio
async def test_python_permissions_use_method_names_for_both_entry_points(tmp_path):
    from shlex import quote

    cfg = resolve_app_config(config="file_system", workspace_dir=str(tmp_path), log_config=False, log_to_file=False)
    cfg["components"]["file_system"]["default"]["python"] = {"exposed_ops": ["cat", "head", "sed", "tee"]}
    cfg["jobs"]["python"]["steps"][0].update(ops=["cat", "sed", "tee", "rm"], commands=["cat", "head", "sed", "rm"])
    async with Application(**cfg) as app:
        assert (await app.run_job("shell", cmd="echo original > remefs://daily/note.md")).success
        code = r"""
p = "remefs://daily/note.md"
assert reme.cat(p).text == "original\n"
assert reme.sed("s/original/new/", p).text == "new\n"
for attempt in (
    lambda: reme.rm(p),
    lambda: reme.head(p),
    lambda: reme.tee(p, stdin="bad"),
    lambda: reme._invoke("tee", {"argv": [p]}),
    lambda: reme._invoke("command", {"name": "rm", "argv": [p]}),
):
    try:
        attempt()
    except ReMeOperationError as exc:
        assert exc.code == "permission_denied"
    else:
        raise AssertionError("unauthorized method")
assert reme.cat(p).text == "original\n"
"""
        for job, kwargs in (("python", {"code": code}), ("shell", {"cmd": "python -c " + quote(code)})):
            result = await app.run_job(job, **kwargs)
            assert result.success, result.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_studio_editor_keeps_versioned_http_access(tmp_path, backend):
    cfg = resolve_app_config(config="studio", workspace_dir=str(tmp_path), log_config=False, log_to_file=False)
    cfg["components"]["storage"] = {"local": {"backend": backend}}
    async with Application(**cfg) as app:
        service = create_service(app, api_token="")
        service.build_service(app)
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1"
        ) as client:
            path = "remefs://daily/note.md"
            assert (await app.run_job("shell", cmd=f"printf original > {path}")).success
            opened = (await client.post("/read", json={"path": path})).json()["answer"]
            assert opened["content"] == "original" and opened["version"]
            save = dict(path=path, content="saved", mode="replace", expected_version=opened["version"])
            assert (await client.post("/write", json=save)).json()["success"]
            stale = (await client.post("/write", json={**save, "content": "stale"})).json()
            assert not stale["success"] and stale["metadata"]["file_system"]["error"]["code"] == "file_conflict"
            assert (await app.run_job("shell", cmd=f"cat {path}")).answer == "saved"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["local", "sqlite"])
async def test_text_tools_work_without_python_or_structured_jobs(tmp_path, backend):
    config = resolve_app_config(config="file_system", workspace_dir=str(tmp_path), log_to_file=False, log_config=False)
    config["components"]["storage"] = {"local": {"backend": backend}}
    config["service"]["jobs"] = ["shell", "apply_patch"]
    async with Application(**config) as app:
        service = create_service(app, api_token="")
        service.build_service(app)
        service.add_jobs(app)
        async with Client(service.mcp_server) as client:
            assert {tool.name for tool in await client.list_tools()} == {"reme_shell", "reme_apply_patch"}

            async def patch(body):
                result = await client.call_tool(
                    "reme_apply_patch", {"patch": f"*** Begin Patch\n{body}\n*** End Patch"}
                )
                assert result.structured_content["changed_paths"] == ["remefs://digest/note.md"]

            async def shell(cmd):
                result = await client.call_tool("reme_shell", {"cmd": cmd})
                return result.content[0].text if result.content else ""

            await patch("*** Add File: digest/note.md\n+old\n+extra")
            assert await shell("cat remefs://digest/note.md") == "old\nextra\n"
            await patch("*** Add File: digest/note.md\n+first")
            await shell("echo second >> remefs://digest/note.md")
            assert await shell("sed -n '2p' remefs://digest/note.md") == "second\n"
            await patch("*** Update File: digest/note.md\n@@\n-first\n+updated")
            assert await shell("cat remefs://digest/note.md") == "updated\nsecond\n"
            await patch("*** Delete File: digest/note.md")
            assert await shell("test -e remefs://digest/note.md || echo missing") == "missing\n"


@pytest.mark.asyncio
async def test_composed_step_validates_only_its_explicit_request(filesystem, scope):
    (filesystem.workspace_path / "digest/a.md").write_text("hello")
    step = ReadStep(file_system=filesystem, request_key="file_request", read_paths=["remefs://digest"])
    context = RuntimeContext(intermediate="keep", file_request={"path": "remefs://digest/a.md"})
    result = await step(context)
    assert result.success and result.answer["content"] == "hello"
    assert context.data["intermediate"] == "keep"
    with pytest.raises(ValueError):
        await step(RuntimeContext(file_request={"path": "remefs://digest/a.md", "root": "/"}))


@pytest.mark.parametrize("explicit", [False, True], ids=["stdin", "explicit"])
def test_one_shot_cli_uses_the_normal_lifecycle(tmp_path, explicit):
    body = '*** Begin Patch\n*** Add File: digest/cli.md\n+  {"中文":true}\n+$HOME\\n\n+\n*** End Patch\n'
    args = [f"patch={body}"] if explicit else []
    subprocess.run(
        [
            sys.executable,
            "-m",
            "reme.reme",
            "start",
            "config=file_system",
            "job=apply_patch",
            f"workspace_dir={tmp_path}",
            *args,
            "enable_logo=false",
            "log_to_file=false",
        ],
        input=b"ignored" if explicit else body.encode(),
        check=True,
        timeout=180,
    )
    assert (tmp_path / "digest/cli.md").read_bytes() == '  {"中文":true}\n$HOME\\n\n\n'.encode()


@pytest.mark.asyncio
async def test_jobs_select_local_and_sqlite_components_by_name(tmp_path):
    app = Application(
        workspace_dir=str(tmp_path),
        service={"backend": "http"},
        enable_logo=False,
        log_to_file=False,
        log_config=False,
        components={
            "storage": {"local": {"backend": "local"}, "archive": {"backend": "sqlite"}},
            "file_system": {
                "default": {"backend": "base", "storage": "local"},
                "archive": {"backend": "base", "storage": "archive"},
            },
        },
        jobs={
            name: {
                "backend": "base",
                "steps": [
                    {
                        "backend": "fs_write_step",
                        "file_system": component,
                        "read_paths": ["remefs://"],
                        "write_paths": ["remefs://"],
                    }
                ],
            }
            for name, component in (
                ("write_local", "default"),
                ("write_archive", "archive"),
            )
        },
    )
    async with app:
        for job, content in (("write_local", "workspace"), ("write_archive", "archive")):
            result = await app.context.jobs[job](path="remefs://a.md", content=content)
            assert result.success, result
            assert result.answer["changed_paths"] == ["remefs://a.md"]
        archive = app.context.components["file_system"]["archive"]
        scope = CallScope(read_paths=["remefs://"])
        assert (await archive.read(ReadRequest(path="remefs://a.md"), scope=scope)).content == "archive"
        assert (tmp_path / "a.md").read_text() == "workspace"


@pytest.mark.asyncio
async def test_shell_respects_python_job_and_caller_grants(tmp_path):
    from reme.core.job_scope import tool_scope

    cfg = resolve_app_config(config="file_system", workspace_dir=str(tmp_path), enable_logo=False, log_to_file=False)
    cfg["service"]["jobs"] = ["shell"]
    options = cfg["jobs"]["python"]["steps"][0]
    options.update(read_paths=["remefs://daily"], write_paths=[], commands=["ls"], ops=["ls"])
    async with Application(**cfg) as app:
        (tmp_path / "daily").mkdir(exist_ok=True)
        (tmp_path / "project").mkdir(exist_ok=True)
        cmd = """python -c 'print([e.path for e in reme.ls()])'"""
        # The trusted, in-process caller has both Jobs. Only the common roots reach the child.
        result = await app.run_job("shell", cmd=cmd)
        assert result.success and "daily" in result.answer and "project" not in result.answer
        assert "project" in (await app.run_job("shell", cmd="ls remefs://")).answer

        service = create_service(app, api_token="")
        service.build_service(app)
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1"
        ) as client:
            assert (await client.post("/python", json={"code": "pass"})).status_code == 404
            reply = (await client.post("/shell", json={"cmd": "python -c 'pass'"})).json()
            assert not reply["success"] and reply["metadata"]["reme_shell"]["error"]["code"] == "permission_denied"
        async with Client(service.mcp_server) as client:
            result = await client.call_tool("reme_shell", {"cmd": "python -c 'pass'"})
            assert result.content[0].text == reply["answer"]

        token = tool_scope.set(frozenset({"shell"}))
        try:
            assert not (await app.run_job("shell", cmd="python -c 'pass'")).success
        finally:
            tool_scope.reset(token)
        app.context.jobs["python"].enabled = False
        assert not (await app.run_job("shell", cmd="python -c 'pass'")).success
        assert (await app.run_job("shell", cmd="ls remefs://")).success


@pytest.mark.parametrize("init", [True, False])
def test_network_listener_requires_token_for_an_enabled_python_job_under_any_name(tmp_path, init):
    from reme.services.access import validate_python_listener

    config = resolve_app_config(config="file_system", workspace_dir=str(tmp_path))
    job = config["jobs"]["script"] = config["jobs"].pop("python")
    if init:
        job.update(backend="cron", cron="0 3 * * *", init_steps=job.pop("steps"))
    app = Application(**config)
    with pytest.raises(ValueError, match="REME_API_TOKEN"):
        validate_python_listener(app.config.jobs.values(), "0.0.0.0", authenticated=False)
    with pytest.raises(ValueError, match="REME_API_TOKEN"):
        validate_python_listener(app.context.jobs.values(), "0.0.0.0", authenticated=False)
    app.context.jobs["script"].enabled = False
    validate_python_listener(app.context.jobs.values(), "0.0.0.0", authenticated=False)


@pytest.mark.asyncio
async def test_service_and_job_limits_only_narrow_file_access(tmp_path):
    config = resolve_app_config(config="file_system", workspace_dir=str(tmp_path), log_to_file=False, log_config=False)
    (tmp_path / "daily/shared").mkdir(parents=True)
    config["jobs"]["apply_patch"]["_allowed_paths"] = ["daily"]
    config["service"]["injected_job_kwargs"] = {"_allowed_paths": ["daily/shared", "digest"]}
    async with Application(**config) as app:
        service = create_service(app, api_token="")
        service.build_service(app)
        service.add_jobs(app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.api), base_url="http://127.0.0.1"
        ) as client:
            for directory in ("daily", "digest", "daily/shared"):
                patch = f"*** Begin Patch\n*** Add File: {directory}/note.md\n+note\n*** End Patch"
                result = await client.post("/apply_patch", json={"patch": patch})
                assert result.json()["success"] == (directory == "daily/shared"), result.text
        for restriction in (None, [], "digest"):
            result = await app.run_job(
                "apply_patch",
                patch="*** Begin Patch\n*** Add File: digest/note.md\n+no\n*** End Patch",
                _allowed_paths=restriction,
            )
            assert not result.success
        assert not (tmp_path / "digest/note.md").exists()
        assert (tmp_path / "daily/shared/note.md").read_text() == "note\n"
