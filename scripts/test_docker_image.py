"""Exercise a built Docker image with isolated memory and no model credentials."""

from __future__ import annotations

import argparse
from base64 import urlsafe_b64encode
import json
import os
from pathlib import Path
import subprocess
from secrets import token_bytes
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
import uuid

_OFFLINE_JOBS = {
    "default": ("dream_cron", "proactive_refresh_cron", "optimize_index_cron"),
    "proactive": (
        "dream_personal_cron",
        "dream_procedural_cron",
        "dream_wiki_cron",
        "codex_dialogue_cron",
        "claude_code_dialogue_cron",
        "screen_capture_cron",
        "finance_news_cron",
        "gold_quotes_cron",
        "oil_quotes_cron",
        "nasdaq_quotes_cron",
        "btc_quotes_cron",
        "agent_manager_loop",
        "chat_notifications_loop",
    ),
}


def docker(*arguments: str) -> str:
    """Run Docker without interpolating shell text."""
    return subprocess.check_output(["docker", *arguments], text=True).strip()


def request(base_url: str, path: str, payload: dict | None = None, headers: dict | None = None) -> tuple[object, dict]:
    """Read JSON, MCP's SSE response, or a static resource from the container."""
    request_headers = {"Content-Type": "application/json", **(headers or {})}
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(base_url + path, data=body, headers=request_headers)
    with build_opener(ProxyHandler({})).open(req, timeout=10) as response:
        text = response.read().decode()
        response_headers = dict(response.headers)
        if "text/event-stream" in response.headers.get("Content-Type", ""):
            messages = [json.loads(line[5:].strip()) for line in text.splitlines() if line.startswith("data:")]
            return messages[-1], response_headers
        try:
            return json.loads(text), response_headers
        except ValueError:
            return text, response_headers


def wait_ready(container: str, base_url: str, port: int) -> None:
    """Wait for initialization, checking the same health command Docker runs."""
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            payload, _ = request(base_url, "/health_check", {})
            if payload["success"] and payload["metadata"]["health"]["healthy"]:
                docker("exec", container, "python", "/usr/local/lib/reme_container.py", "--healthcheck")
                assert " - healthy" in docker("exec", container, "reme", "health_check")
                assert f"PORT={port} " in docker("exec", container, "reme", "find_reme")
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if docker("inspect", "--format", "{{.State.Running}}", container) != "true":
            raise RuntimeError("ReMe exited before it became healthy")
        time.sleep(1)
    raise TimeoutError("ReMe did not become healthy within 180 seconds")


def start_container(
    image: str,
    container: str,
    data: Path,
    state: Path,
    port: int = 2432,
    cli_override: bool = False,
    config: str = "default",
) -> str:
    """Launch with separate writable workspace and supervisor state mounts."""
    model = (
        [
            "--env",
            "LLM_API_KEY=offline-smoke-fixture",
            "--env",
            "LLM_BASE_URL=http://127.0.0.1:1/v1",
            "--env",
            f"REME_ENCRYPTION_KEY={urlsafe_b64encode(token_bytes(32)).decode('ascii')}",
        ]
        if config == "proactive"
        else ["--env", "LLM_API_KEY="]
    )
    docker(
        "run",
        "--detach",
        "--name",
        container,
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--publish",
        f"127.0.0.1::{port}",
        "--mount",
        f"type=bind,source={data},target=/data",
        "--mount",
        f"type=bind,source={state},target=/state",
        *model,
        "--env",
        "REME_ADMIN_PUBLISHED_HOST=127.0.0.1",
        "--env",
        "TZ=Europe/London",
        "--env",
        f"REME_PORT={2333 if cli_override else port}",
        "--env",
        f"REME_CONFIG={config}",
        image,
        "start",
        *(f"jobs.{name}.enabled=false" for name in _OFFLINE_JOBS[config]),
        *([f"service.port={port}"] if cli_override else []),
    )
    mappings = json.loads(docker("inspect", "--format", "{{json .NetworkSettings.Ports}}", container))
    host_port = mappings[f"{port}/tcp"][0]["HostPort"]
    base_url = f"http://127.0.0.1:{host_port}"
    wait_ready(container, base_url, port)
    return base_url


def stop_container(container: str) -> None:
    """Require SIGTERM to close the application instead of timing out into SIGKILL."""
    docker("stop", "--time", "60", container)
    exit_code = docker("inspect", "--format", "{{.State.ExitCode}}", container)
    # Uvicorn re-raises SIGTERM after completing its lifespan shutdown.
    assert exit_code in {"0", "143"}, f"Container did not shut down cleanly: {exit_code}"
    logs = subprocess.check_output(["docker", "logs", container], text=True, stderr=subprocess.STDOUT)
    assert "Application shutdown complete" in logs, logs
    docker("rm", container)


def check_admin(base_url: str, state: Path) -> dict:
    """Verify that the published loopback requires the instance's private token."""
    try:
        request(base_url, "/admin/config")
    except HTTPError as error:
        assert error.code == 401
    else:
        raise AssertionError("Container management accepted a request without its token")

    token = (state / "admin-token").read_text().strip()
    config, _ = request(base_url, "/admin/config", headers={"X-ReMe-Admin-Token": token})
    assert config["initialized"]
    return config


def check_mcp(base_url: str) -> None:
    """Initialize streamable HTTP MCP and verify its tools remain available."""
    headers = {"Accept": "application/json, text/event-stream"}
    result, response_headers = request(
        base_url,
        "/mcp",
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "smoke", "version": "1"},
            },
        },
        headers,
    )
    headers["MCP-Protocol-Version"] = result["result"]["protocolVersion"]
    session_id = next((value for key, value in response_headers.items() if key.lower() == "mcp-session-id"), None)
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    request(base_url, "/mcp", {"jsonrpc": "2.0", "method": "notifications/initialized"}, headers)
    tools, _ = request(base_url, "/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, headers)
    names = {tool["name"] for tool in tools["result"]["tools"]}
    assert {"version", "search", "health_check", "read"} <= names


def run_smoke(image: str) -> None:
    """Verify packaged assets, file safety, indexing, restart recovery, and signals."""
    docker("run", "--rm", image, "python", "-c", "import os, faiss, zvec; assert os.getuid() != 0")
    version = docker(
        "run",
        "--rm",
        "--env",
        "LLM_API_KEY=",
        image,
        "reme",
        "start",
        "job=version",
        *(f"jobs.{name}.enabled=false" for name in _OFFLINE_JOBS["default"]),
    )
    with tempfile.TemporaryDirectory(prefix="reme-docker-smoke-") as directory:
        data = Path(directory) / "data"
        state = Path(directory) / "state"
        proactive_state = Path(directory) / "proactive-state"
        data.mkdir()
        state.mkdir(mode=0o700)
        proactive_state.mkdir(mode=0o700)
        container = f"reme-smoke-{uuid.uuid4().hex[:12]}"
        try:
            base_url = start_container(image, container, data, state)
            check_admin(base_url, state)
            original_token = (state / "admin-token").read_bytes()
            original_settings = (state / "settings.json").read_bytes()
            result, _ = request(base_url, "/version", {})
            assert result["success"] and result["answer"] == version
            check_mcp(base_url)
            note = "# Docker persistence\n\nDurable quokka memory survives container replacement.\n"
            result, _ = request(base_url, "/write", {"path": "daily/2026-09-30/smoke.md", "content": note})
            assert result["success"], result
            result, _ = request(base_url, "/write", {"path": "../escape.md", "content": "blocked"})
            assert not result["success"], result
            note_file = data / "daily/2026-09-30/smoke.md"
            assert note_file.read_text() == note
            assert note_file.stat().st_uid == os.getuid()
            stop_container(container)
            # Recreate with a different CLI port to catch probes using stale ENV defaults.
            base_url = start_container(image, container, data, state, port=2433, cli_override=True)
            check_admin(base_url, state)
            assert (state / "admin-token").read_bytes() == original_token
            assert (state / "settings.json").read_bytes() == original_settings
            result, _ = request(base_url, "/read", {"path": "daily/2026-09-30/smoke.md"})
            assert result["success"] and "Durable quokka" in result["answer"]
            deadline = time.monotonic() + 30
            while True:
                result, _ = request(base_url, "/search", {"query": "quokka"})
                assert result["success"], result
                if "smoke.md" in json.dumps(result):
                    break
                if time.monotonic() >= deadline:
                    raise AssertionError(f"Persisted memory was not indexed: {result}")
                time.sleep(1)
            stop_container(container)
            base_url = start_container(image, container, data, proactive_state, config="proactive")
            assert check_admin(base_url, proactive_state)["api_key_set"]
            assert "offline-smoke-fixture" not in (proactive_state / "settings.json").read_text()
            page, _ = request(base_url, "/")
            assert isinstance(page, str) and '<div id="root">' in page
            result, _ = request(base_url, "/get_client_info", {})
            assert result["success"] and "watch_agent_session" in result["answer"]["jobs"]
            assert result["answer"]["timezone"] == "Europe/London"
            stop_container(container)
        except Exception:
            subprocess.run(["docker", "logs", container], check=False)
            raise
        finally:
            subprocess.run(["docker", "rm", "--force", container], check=False, capture_output=True)
    print(f"Docker smoke checks passed: {image}")


def main() -> None:
    """Run against an already-built image; never build or publish implicitly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="reme:local")
    args = parser.parse_args()
    run_smoke(args.image)


if __name__ == "__main__":
    main()
