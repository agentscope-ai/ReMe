"""Managed restarts and authenticated workspace access over real loopback listeners."""

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml
from fastmcp import Client


@pytest.fixture
def service(tmp_path, unused_tcp_port):
    token = "integration-only"
    url = f"http://127.0.0.1:{unused_tcp_port}"
    config = tmp_path / "test.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "plugins": ["file-system"],
                "workspace": {
                    "root": str(tmp_path / "workspace"),
                    "state_root": str(tmp_path / "state"),
                    "session_dir": "daily",
                },
                "jobs": {"manage_service": {"expose": True}},
                "service": {"host": "127.0.0.1", "port": unused_tcp_port},
            }
        )
    )
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "LANG") if key in os.environ}
    env.update(
        HOME=str(tmp_path),
        TMPDIR=str(tmp_path),
        REME_TOKEN=token,
        REME_URL=url,
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
    )
    log = tmp_path / "service.log"
    command = [sys.executable, "-m", "reme.__main__"]
    with (
        log.open("wb") as output,
        httpx.Client(base_url=url, headers={"Authorization": f"Bearer {token}"}, trust_env=False) as http,
    ):
        process = subprocess.Popen(
            [*command, "start", f"config={config}"], cwd=tmp_path, env=env, stdout=output, stderr=output
        )

        def wait(previous=None):
            deadline = time.monotonic() + 30
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    response = http.post("/jobs/health_check", json={})
                    if response.is_success:
                        data = response.json()["answer"]
                        if data["ready"] and data["worker_id"] != previous:
                            return data["worker_id"]
                except httpx.TransportError:
                    pass
                time.sleep(0.1)
            raise AssertionError(log.read_text()[-1200:])

        def cli(*args, stdin=None):
            return subprocess.run(
                [*command, *args], cwd=tmp_path, env=env, input=stdin, text=True, capture_output=True, timeout=15
            )

        try:
            yield http, cli, wait, wait(), token, log, config
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=20)


def test_restart_keeps_workspace_and_rejects_invalid_launches(service, tmp_path):
    http, cli, wait, first, _, log, config = service
    assert http.post("/jobs/version", headers={"Authorization": "Bearer invalid"}).status_code == 401

    def manage(action, **params):
        return http.post("/jobs/manage_service", json={"action": action, **params}).json()

    assert not manage("restart", expected_worker_id="stale")["success"]
    assert not manage("restart", cli_args={"workspace": {"root": str(tmp_path / "other")}})["success"]
    assert not manage("restart", cli_args={"workspace": {"session_dir": "other"}})["success"]
    assert not manage("restart", cli_args={"config": "missing.yaml"})["success"]
    assert manage("status")["answer"]["worker_id"] == first
    status = cli("daemon", "status", f"config={config}")
    assert status.returncode == 0, status.stderr
    directory = "remefs://daily/codex/demo"
    command = cli(
        "shell",
        stdin=f"mkdir -p {directory} && echo original > {directory}/SUMMARY.md"
        " && echo original > remefs://project/note.md",
    )
    assert command.returncode == 0, command.stderr
    secret = "test-model-key"
    original = manage("get_launch")["answer"]
    assert not manage("restart", env={})["success"]
    assert manage("get_launch")["answer"] == original
    result = manage(
        "restart",
        expected_worker_id=original["worker_id"],
        env={**original["env"], "LLM_API_KEY": secret},
        cli_args={**original["cli_args"], "language": "zh"},
    )
    assert result["success"], result
    assert wait(first) == result["answer"]["worker_id"]
    launch = manage("get_launch")["answer"]
    assert launch["cli_args"]["language"] == "zh"
    assert launch["cli_args"]["config"] == str(config)
    assert secret not in str(launch) and secret not in log.read_text()
    read = cli("shell", stdin="cat remefs://project/note.md")
    assert read.returncode == 0 and read.stdout == "original\n", read.stderr
    listing = http.post("/jobs/list_context", json={"type": "session"}).json()
    (item,) = listing["answer"]["session"]["items"]
    assert item["path"] == directory and item["summary"] == "original"


def test_mcp_restart_returns_receipt_before_replacement(service):
    http, _, wait, first, token, _, _ = service

    async def restart():
        async with Client(str(http.base_url.join("/mcp")), auth=token, timeout=10) as client:
            tools = {tool.name for tool in await client.list_tools()}
            assert {"shell", "manage_service"} <= tools
            assert not {"upload", "download", "manage_agent"}.intersection(tools)
            stale = await client.call_tool(
                "manage_service", {"action": "restart", "expected_worker_id": "stale"}, raise_on_error=False
            )
            assert stale.is_error
            receipt = await client.call_tool("manage_service", {"action": "restart", "expected_worker_id": first})
            assert receipt.structured_content["answer"]["state"] == "reserved"
            return receipt.structured_content["answer"]["worker_id"]

    assert asyncio.run(restart()) == wait(first)


def test_remote_cli_transfers_file_and_directory_without_sending_client_paths(service, tmp_path):
    http, cli, _, _, _, log, _ = service
    source = tmp_path / "source"
    source.mkdir()
    (source / "note.bin").write_bytes(b"binary\x00\xff" * 256)
    for name in ("note.bin", "directory"):
        local = source if name == "directory" else source / name
        destination = tmp_path / "copy" / name
        remote = f"remefs://project/{name}"
        upload = cli("upload", f"local_path={local}", f"remefs_path={remote}")
        assert upload.returncode == 0, upload.stderr
        assert str(local) not in log.read_text()
        download = cli("download", f"local_path={destination}", f"remefs_path={remote}")
        assert download.returncode == 0, download.stderr
        file = destination / "note.bin" if name == "directory" else destination
        assert file.read_bytes() == (source / "note.bin").read_bytes()
    rejected = http.post("/jobs/upload", json={"local_path": "server.txt", "remefs_path": "remefs://project/file"})
    assert rejected.status_code >= 400
