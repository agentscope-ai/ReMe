"""Exercise a managed restart on real loopback listeners and isolated workspaces."""

import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import psutil
import yaml


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _health(client):
    result = client.post("/health_check", json={}).raise_for_status().json()
    assert result["success"] and result["metadata"]["health"]["healthy"]
    return result["metadata"]["health"]["run_id"]


@contextmanager
def _service(home, *, config=None):
    home.mkdir()
    (home / ".env").touch()
    port = _free_port()
    workspace = home / "workspace"
    args = [
        sys.executable,
        "-m",
        "reme.reme",
        "start",
        *([f"config={config}"] if config else ["config=file_system", f"workspace_dir={workspace}"]),
        "service.host=127.0.0.1",
        f"service.port={port}",
        "service.mcp_enabled=false",
        "exit_on_stdin_eof=true",
        "enable_logo=false",
        "log_to_file=false",
    ]
    if config:
        config.write_text(yaml.safe_dump({"extends": "file_system", "workspace_dir": str(workspace)}))
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "LANG") if key in os.environ}
    env.update(HOME=str(home), TMPDIR=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    log = home / "service.log"
    with log.open("wb") as output, httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
        process = subprocess.Popen(args, cwd=home, env=env, stdin=subprocess.PIPE, stdout=output, stderr=output)

        def wait_for_worker(previous=None):
            deadline = time.monotonic() + 30
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    current = _health(client)
                    if current != previous:
                        return current
                except httpx.TransportError:
                    pass
                time.sleep(0.1)
            raise AssertionError(log.read_text()[-1200:])

        try:
            yield client, wait_for_worker, wait_for_worker(), process.pid, log
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise


def test_failed_reload_restores_the_served_workspace(tmp_path):
    config = tmp_path / "service.yaml"
    home = tmp_path / "home"
    original, other, broken = home / "workspace", tmp_path / "other", tmp_path / "broken"
    (other / "project").mkdir(parents=True)
    (other / "project/note.md").write_text("other")
    broken.mkdir()
    (broken / "project").touch()
    with _service(home, config=config) as (client, wait, current, pid, log):
        (original / "project/note.md").write_text("original")
        secret = "private-config-value"
        for workspace in (other, broken):
            settings = {
                "extends": "file_system",
                "workspace_dir": str(workspace),
                "service": {"host": "127.0.0.1", "port": client.base_url.port, "mcp_enabled": False},
                "environment": {"LLM_API_KEY": secret},
                "log_to_file": False,
            }
            config.write_text(yaml.safe_dump(settings))
            args = {"config": str(config)}
            if workspace == other:
                args["workspace_dir"] = str(broken)
            body = {"cli_args": args, "env": {}}
            response = client.post("/restart_service", headers={"If-Match": current}, json=body)
            assert response.status_code == 202
            old, current = current, wait(current)
            assert current != response.json()["answer"]["run_id"]
            assert client.get("/health_check", headers={"If-Match": old}).status_code == 412
            note = client.post("/shell", json={"cmd": "cat remefs://project/note.md"}).json()
            assert note["answer"].strip() == "original"
            assert client.post("/shell", json={"cmd": "echo ok >> remefs://project/follow.md"}).json()["success"]
            assert not (other / "project/follow.md").exists()
        assert (original / "project/follow.md").read_text().splitlines() == ["ok", "ok"]
        assert secret not in log.read_text()
        assert all(secret not in " ".join(child.cmdline()) for child in psutil.Process(pid).children())


def test_managed_restart(tmp_path):
    with _service(tmp_path / "a") as (a, wait, first, pid, log), _service(tmp_path / "b") as (b, _, other, _, _):
        workspace = tmp_path / "a" / "workspace"
        service = {"host": "127.0.0.1", "port": a.base_url.port, "mcp_enabled": False, "mcp_path": "/tools"}
        settings = dict(config="file_system", workspace_dir=str(workspace), service=service, log_to_file=False)
        secret = "test-restart-secret"

        def restart(run_id, **overrides):
            return a.post(
                "/restart_service",
                headers={"If-Match": run_id},
                json={"cli_args": {**settings, **overrides}, "env": {"LLM_API_KEY": secret}},
            )

        assert restart("stale").status_code == 409
        assert restart(first, workspace_dir=str(tmp_path / "b" / "workspace")).status_code == 409
        assert _health(a) == first and _health(b) == other
        assert restart(first, service={**service, "port": True}).status_code == 422
        assert restart(first, components={"file_system": {"default": {"storage": "absent"}}}).status_code == 400
        assert _health(a) == first and _health(b) == other

        accepted = restart(first)
        assert accepted.status_code == 202
        second = wait(first)
        assert second == accepted.json()["answer"]["run_id"]
        assert len(psutil.Process(pid).children()) == 1
        assert a.get("/health_check", headers={"If-Match": first}).status_code == 412
        assert a.get("/health_check", headers={"If-Match": second}).status_code == 200
        assert restart(first).status_code == 409

        # The filesystem encounters this conflict only when it creates its directories.
        broken = tmp_path / "broken"
        broken.mkdir()
        (broken / "project").touch()
        failed_port = _free_port()
        accepted = restart(second, workspace_dir=str(broken), service={**service, "port": failed_port})
        assert accepted.status_code == 202
        restored = wait(second)
        assert restored not in {first, accepted.json()["answer"]["run_id"]}
        assert (broken / ".reme.lock").exists()
        assert _health(b) == other
        (workspace / "project" / "note.md").write_text("restored")
        assert a.post("/shell", json={"cmd": "cat remefs://project/note.md"}).json()["answer"].strip() == "restored"
        (worker,) = psutil.Process(pid).children()
        assert "--mcp-path=/tools" in worker.cmdline()
        assert secret not in " ".join(worker.cmdline()) and secret not in log.read_text()
        assert log.read_text().count("replacement failed") == 1
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", failed_port))
