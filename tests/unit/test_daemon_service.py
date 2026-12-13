"""End-to-end lifecycle of the diskless HTTP supervisor."""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import psutil
import pytest

from reme.services import create_service
from reme.services.access import _allows_tokenless_host
from reme.services.http.launch import register_launch_routes
from reme.daemon.discovery import running_http_workers
from reme.daemon.launch_management import LaunchManagement
from reme.daemon.supervisor import _wait_for_worker
from reme.daemon.worker import managed_server

HEADERS = {"X-ReMe-API-Token": "test-instance-key"}


@pytest.mark.parametrize(
    "bind_host,hostname,allowed",
    [
        ("0.0.0.0", "localhost", True),
        ("0.0.0.0", "192.0.2.4", True),
        ("::", "2001:db8::4", True),
        ("2001:0db8::4", "2001:db8::4", True),
        ("::", "studio.example", False),
        ("0.0.0.0", "studio.example", False),
        ("127.0.0.1", "192.0.2.4", False),
        ("studio.example", "studio.example", True),
    ],
)
def test_tokenless_listener_hostnames(bind_host, hostname, allowed):
    """Check the host policy independently of browser metadata and DNS."""
    assert _allows_tokenless_host(bind_host, hostname) is allowed


def test_forced_worker_shutdown_stops_detached_child():
    """A worker that misses its deadline must release its entire process tree."""
    command = """
import os, subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=os.name == "posix")
print(child.pid, flush=True)
child.wait()
"""
    with subprocess.Popen([sys.executable, "-c", command], stdout=subprocess.PIPE, text=True) as worker:
        child = psutil.Process(int(worker.stdout.readline()))
        try:
            _wait_for_worker(worker, timeout=0.05)
            assert worker.returncode
            _, alive = psutil.wait_procs([child], timeout=3)
            assert all(proc.status() == psutil.STATUS_ZOMBIE for proc in alive)
        finally:
            if child.is_running():
                child.kill()


def free_port():
    """Choose an available local port for an isolated service."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_launch(process, port, log, old=None):
    """Wait for an acknowledged generation to accept management requests."""
    # A cold supervisor and worker load their SDKs before serving the first request.
    # The shutdown deadline is checked separately, after a real service_info response.
    deadline = time.monotonic() + 180
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=HEADERS, timeout=1, trust_env=False) as client:
        while process.poll() is None and time.monotonic() < deadline:
            try:
                response = client.post("/service_info", json={"fields": ["launch_config"]})
                response.raise_for_status()
                fields = response.json()["answer"]["launch_config"]
                launch = {
                    "answer": {k: fields[k] for k in ("cli_args", "env")},
                    "metadata": {k: v for k, v in fields.items() if k not in {"cli_args", "env"}},
                }
                if launch["metadata"]["run_id"] != old:
                    return launch
            except httpx.HTTPError:
                pass
            time.sleep(0.15)
    raise AssertionError(f"Worker did not become ready. {log.read_text()[-3000:]}")


@pytest.mark.asyncio
async def test_cancelled_request_releases_resources_before_application_close(tmp_path):
    """Model the Uvicorn drain timeout with a request awaiting its asynchronous finalizer."""
    manager = LaunchManagement(
        {"cli_args": {"config": "default", "workspace_dir": str(tmp_path)}, "env": {}}, {}, {}, []
    )
    started = asyncio.Event()
    resource = None

    def mount(service):
        nonlocal resource
        resource = service.app_context.jobs["health_check"]

    async def request():
        started.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.01)
            assert resource.is_started

    server = managed_server(manager, "", AsyncMock(), mount=mount)
    api = server.config.app
    async with api.router.lifespan_context(api):
        task = asyncio.create_task(request())
        server.server_state.tasks.add(task)
        await started.wait()
        task.cancel()
    assert task.cancelled()
    assert not resource.is_started


@pytest.mark.parametrize("case", ["idle", "stream", "restart", "stalled"])
def test_cli_http_service_closes_with_its_owner(tmp_path, case):
    """Owner EOF releases the port within 10s, including with another subscriber or a stuck worker."""
    port = free_port()
    log = tmp_path / "service.log"
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "REME_API_TOKEN": "test-instance-key",
    }
    args = [
        "start",
        "config=studio",
        f"service.port={port}",
        "exit_on_stdin_eof=true",
    ]
    if case == "stream":
        args.append("service.timeout_graceful_shutdown=30")
        args.append(
            'jobs.feed={"backend":"stream","steps":[{"backend":"fs_python_step"}]}',
        )
    with (
        log.open("w") as output,
        subprocess.Popen(
            [sys.executable, "-m", "reme.reme", *args],
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=output,
            cwd=tmp_path,
            env=env,
        ) as process,
    ):
        worker = None
        ports = [port]
        try:
            process.stdin.write(b"\n")
            process.stdin.flush()
            current = wait_launch(process, port, log)
            assert "exit_on_stdin_eof" not in current["answer"]["cli_args"]
            (worker,) = psutil.Process(process.pid).children()
            with ExitStack() as connections:
                if case == "stream":
                    client = connections.enter_context(httpx.Client(headers=HEADERS, trust_env=False))
                    response = connections.enter_context(
                        client.stream(
                            "POST",
                            f"http://127.0.0.1:{port}/feed",
                            json={"code": "import time; time.sleep(30)"},
                        ),
                    )
                    response.raise_for_status()
                    assert response.status_code == 200
                elif case == "restart":
                    ports.append(free_port())
                    launch = current["answer"]
                    launch["cli_args"]["service"]["port"] = ports[-1]
                    with httpx.Client(headers=HEADERS, trust_env=False) as client:
                        accepted = client.post(
                            f"http://127.0.0.1:{port}/restart_service",
                            json=launch,
                            headers={"If-Match": current["metadata"]["run_id"]},
                        )
                    assert accepted.status_code == 202
                elif case == "stalled":
                    worker.suspend()
                process.stdin.close()
                assert process.wait(timeout=10) == (1 if case == "stalled" else 0)
            output_text = log.read_text()
            if case == "stalled":
                assert "Killing its process tree" in output_text
            else:
                assert "Application shutdown complete" in output_text
                if case == "stream":
                    assert "timeout graceful shutdown exceeded" in output_text
            assert not worker.is_running()
            for listener in ports:
                with socket.socket() as probe:
                    assert probe.connect_ex(("127.0.0.1", listener)) != 0
        finally:
            if process.poll() is None:
                if worker and worker.is_running():
                    worker.kill()
                process.kill()


def test_complete_restart_uses_cold_environment(tmp_path):
    """Exercise replacement, removal and cold reset across real processes."""
    port, changed_port = free_port(), free_port()
    work = tmp_path / "work"
    args = {"config": "studio", "workspace_dir": str(work), "service": {"port": port}, "log_to_file": False}
    dotenv = tmp_path / ".env"
    dotenv.write_text("REME_API_TOKEN=test-instance-key\nLLM_BASE_URL=https://a.example\nLLM_API_KEY=cold-key\n")
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "REME_API_TOKEN"):
        env.pop(key, None)
    command = [sys.executable, "-m", "reme.reme", "start", *(f"{k}={json.dumps(v)}" for k, v in args.items())]
    log = tmp_path / "process.log"
    for cold in (True, False):
        with (
            log.open("a") as output,
            subprocess.Popen(command, cwd=tmp_path, env=env, stdout=output, stderr=output) as process,
        ):
            try:
                current = wait_launch(process, port, log)
                field = current["metadata"]["env_fields"]["LLM_BASE_URL"]
                assert field["value"] == ("https://a.example" if cold else "https://c.example")
                assert field["source"] == "dotenv"
                assert current["answer"] == {"cli_args": args, "env": {}}
                assert "cold-key" not in json.dumps(current) and "test-instance-key" not in json.dumps(current)
                if not cold:
                    break
                dotenv.write_text(
                    "REME_API_TOKEN=test-instance-key\nLLM_BASE_URL=https://c.example\nLLM_API_KEY=new-cold-key\n",
                )
                with httpx.Client(trust_env=False, timeout=15, headers=HEADERS) as client:

                    def submit(at, payload, run_id, transport=client):
                        return transport.post(
                            f"http://127.0.0.1:{at}/restart_service",
                            json=payload,
                            headers={"If-Match": run_id},
                        )

                    old = current["metadata"]["run_id"]
                    with socket.socket() as occupied:
                        occupied.bind(("127.0.0.1", 0))
                        occupied.listen()
                        unavailable = {**args, "service": {"port": occupied.getsockname()[1]}}
                        assert submit(port, {"cli_args": unavailable, "env": {}}, old).status_code == 400
                    unavailable = {**args, "service": {"host": ":::", "port": port}}
                    assert submit(port, {"cli_args": unavailable, "env": {}}, old).status_code == 400
                    assert submit(port, {"env": {}}, old).status_code == 422
                    malformed = submit(port, {"env": {"LLM_API_KEY": ["private-fixture"]}, "cli_args": {}}, old)
                    assert malformed.status_code == 422 and "private-fixture" not in malformed.text
                    spec = client.get(f"http://127.0.0.1:{port}/openapi.json").json()
                    operation = spec["paths"]["/restart_service"]["post"]
                    schema = operation["requestBody"]["content"]["application/json"]["schema"]
                    assert schema["$ref"].endswith("/LaunchArgs")
                    assert "202" in operation["responses"]
                    assert "If-Match" in {p["name"] for p in operation["parameters"]}
                    invalid_root = tmp_path / "ordinary-file"
                    invalid_root.touch()
                    for directory in (invalid_root, invalid_root / "nested"):
                        bad_launch = {"cli_args": {**args, "workspace_dir": str(directory)}, "env": {}}
                        refused = submit(port, bad_launch, old)
                        assert refused.status_code == 400 and "workspace" in refused.json()["detail"]
                    assert client.get(f"http://127.0.0.1:{port}/health_check", headers={"If-Match": old}).json() == {
                        "run_id": old,
                    }
                    assert submit(port, current["answer"], "outdated").status_code == 409
                    assert submit(port, {"cli_args": {"config": "missing.yaml"}, "env": {}}, old).status_code == 400
                    changed = {
                        "cli_args": {**args, "service": {"port": changed_port, "cli_aliases": {"recall": "search"}}},
                        "env": {"LLM_BASE_URL": "https://b.example", "LLM_API_KEY": "new-key"},
                    }
                    accepted = submit(port, changed, old)
                    assert accepted.status_code == 202
                    current = wait_launch(process, changed_port, log, old)
                    assert accepted.json()["answer"]["run_id"] == current["metadata"]["run_id"]
                    assert any(
                        parent == process.pid and p == changed_port and "recall=search" in options
                        for _, parent, _, p, options in running_http_workers()
                    )
                    assert current["answer"]["env"] == {
                        "LLM_BASE_URL": "https://b.example",
                        "LLM_API_KEY": {"keep": True},
                    }
                    assert "new-key" not in json.dumps(current)
                    old = current["metadata"]["run_id"]
                    assert submit(changed_port, current["answer"], old).status_code == 202
                    current = wait_launch(process, changed_port, log, old)
                    assert current["metadata"]["env_fields"]["LLM_API_KEY"]["source"] == "override"
                    old = current["metadata"]["run_id"]
                    assert submit(changed_port, {"cli_args": args, "env": {}}, old).status_code == 202
                    current = wait_launch(process, port, log, old)
                    assert current["metadata"]["env_fields"]["LLM_BASE_URL"]["value"] == "https://a.example"
                    health = client.post(f"http://127.0.0.1:{port}/health_check", json={}).json()["metadata"]["health"]
                    assert health["healthy"] and health["run_id"] == current["metadata"]["run_id"]
                    assert not (tmp_path / ".config/reme").exists()
            finally:
                process.terminate()
                process.wait(timeout=25)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host,peer,token,headers,status",
    [
        ("127.0.0.1", "127.0.0.1", "", {}, 200),
        ("127.0.0.1", "127.0.0.1", "", {"Origin": "http://127.0.0.1"}, 200),
        ("127.0.0.1", "127.0.0.1", "", {"Origin": "https://unrelated.example"}, 403),
        ("127.0.0.1", "127.0.0.1", "", {"Sec-Fetch-Site": "cross-site"}, 403),
        ("127.0.0.1", "127.0.0.1", "", {"Host": "remote.example", "Origin": "http://remote.example"}, 403),
        ("0.0.0.0", "10.0.0.1", "", {}, 200),
        ("0.0.0.0", "10.0.0.1", "admin", {"Authorization": "Bearer admin"}, 401),
        ("0.0.0.0", "10.0.0.1", "admin", {"X-ReMe-API-Token": "admin"}, 200),
    ],
)
async def test_management_access(host, peer, token, headers, status):
    """Authorize each request against its listener, peer and credentials."""
    management = LaunchManagement(
        {
            "cli_args": {
                "config": "studio",
                "service": {"host": host},
                "jobs": {"python": {"enabled": False}},
            },
            "env": {},
        },
        {},
        {},
        [],
    )
    from reme import Application

    app = Application(**management.application_config())
    service = create_service(app, api_token=token)
    service.build_service(app)
    service.add_jobs(app)
    register_launch_routes(service, management, AsyncMock())
    transport = httpx.ASGITransport(app=service.api, client=(peer, 123), root_path="/reme")
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        assert (
            await client.post("/service_info", json={"fields": ["launch_config"]}, headers=headers)
        ).status_code == status
        assert (await client.get("/openapi.json", headers=headers)).status_code == status
        previous_origin = {"Origin": "http://127.0.0.1:8123"}
        for expected in ("", "previous"):
            probe = await client.get("/health_check", headers={**previous_origin, "If-Match": expected})
            assert probe.status_code == 412
        probe = await client.get("/health_check", headers={**previous_origin, "If-Match": management.run_id})
        assert probe.json() == {"run_id": management.run_id}
        if status != 200:
            for path in ("/restart_service", "/mcp"):
                assert (await client.post(path, headers=headers)).status_code == status
