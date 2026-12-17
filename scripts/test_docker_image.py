"""Exercise a built Docker image with isolated memory and no model credentials."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from secrets import token_urlsafe
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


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


def wait_ready(container: str, base_url: str, port: int, token: str) -> None:
    """Wait for initialization, checking the same health command Docker runs."""
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            payload, _ = request(base_url, "/health_check", {}, headers={"X-ReMe-API-Token": token})
            if payload["success"] and payload["metadata"]["health"]["healthy"]:
                docker("exec", container, "python", "/usr/local/lib/reme_container.py", "--healthcheck")
                health = docker("exec", container, "reme", "health_check")
                assert health.splitlines() == ["healthy", "✅"], health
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
    token: str,
    port: int = 2432,
    cli_override: bool = False,
    web: bool = False,
) -> str:
    """Launch with a writable workspace and an explicit API token."""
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
        "--env",
        "LLM_API_KEY=offline-smoke-fixture" if web else "LLM_API_KEY=",
        "--env",
        "LLM_BASE_URL=http://127.0.0.1:1/v1",
        "--env",
        f"REME_API_TOKEN={token}",
        "--env",
        "TZ=Europe/London",
        "--env",
        f"REME_PORT={2333 if cli_override else port}",
        "--env",
        "REME_CONFIG=studio" if web else "REME_CONFIG=file_system",
        image,
        "start",
        f"service.web_enabled={json.dumps(web)}",
        *([f"service.port={port}"] if cli_override else []),
    )
    mappings = json.loads(docker("inspect", "--format", "{{json .NetworkSettings.Ports}}", container))
    host_port = mappings[f"{port}/tcp"][0]["HostPort"]
    base_url = f"http://127.0.0.1:{host_port}"
    wait_ready(container, base_url, port, token)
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


def check_api_access(base_url: str, token: str, *, studio: bool = False) -> dict:
    """Verify that the published loopback requires the instance's private token."""
    path = "/service_info" if studio else "/health_check"
    fields = {"fields": ["launch_config"]} if studio else {}
    try:
        request(base_url, path, fields)
    except HTTPError as error:
        assert error.code == 401
    else:
        raise AssertionError("Container management accepted a request without its token")

    result, _ = request(base_url, path, fields, headers={"X-ReMe-API-Token": token})
    assert result["success"], result
    if not studio:
        health = result["metadata"]["health"]
        assert health["healthy"] and health["run_id"]
        return health
    launch = result["answer"]["launch_config"]
    assert launch["run_id"]
    return launch


def check_mcp(base_url: str, token: str) -> None:
    """Initialize streamable HTTP MCP and verify its tools remain available."""
    headers = {"Accept": "application/json, text/event-stream", "X-ReMe-API-Token": token}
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
    assert "reme_service_info" not in names
    assert {"reme_version", "reme_search", "reme_health_check", "reme_shell", "reme_apply_patch"} <= names
    assert names.isdisjoint({"reme_read", "reme_write", "reme_edit"})


def wait_for_persisted_note(api_request) -> None:
    """The service can accept reads before its keyword index finishes rebuilding."""
    deadline = time.monotonic() + 30
    while True:
        result, _ = api_request("/search", {"query": "quokka"})
        metadata = result["metadata"]
        if result["success"]:
            if any(hit["path"] == "remefs://daily/smoke.md" for hit in metadata["results"]):
                return
        elif metadata.get("error", {}).get("code") != "index_rebuilding":
            raise AssertionError(f"Search failed: {result}")
        if time.monotonic() >= deadline:
            raise AssertionError(f"Persisted memory was not indexed: {result}")
        time.sleep(1)


def run_smoke(image: str) -> None:
    """Verify packaged assets, file safety, indexing, restart recovery, and signals."""
    docker("run", "--rm", image, "python", "-c", "import os, reme_engine; assert os.getuid() != 0")
    version = docker(
        "run",
        "--rm",
        "--env",
        "LLM_API_KEY=",
        image,
        "reme",
        "start",
        "job=version",
    )
    with tempfile.TemporaryDirectory(prefix="reme-docker-smoke-") as directory:
        data = Path(directory) / "data"
        token = token_urlsafe(32)
        data.mkdir()
        container = f"reme-smoke-{uuid.uuid4().hex[:12]}"

        def api_request(path: str, payload: dict):
            return request(base_url, path, payload, headers={"X-ReMe-API-Token": token})

        try:
            base_url = start_container(image, container, data, token)
            result, _ = api_request("/version", {})
            assert result["success"] and result["answer"] == version
            health = check_api_access(base_url, token)
            check_mcp(base_url, token)
            note = "# Docker persistence\n\nDurable quokka memory survives container replacement.\n"
            lines = "".join(f"+{line}\n" for line in note.splitlines())
            patch = f"*** Begin Patch\n*** Add File: daily/smoke.md\n{lines}*** End Patch"
            result, _ = api_request("/apply_patch", {"patch": patch})
            assert result["success"], result
            result, _ = api_request("/apply_patch", {"patch": patch.replace("daily/smoke.md", "daily/../../escape.md")})
            assert not result["success"], result
            note_file = data / "daily/smoke.md"
            assert note_file.read_text() == note
            assert note_file.stat().st_uid == os.getuid()
            stop_container(container)
            # Recreate with a different CLI port to catch probes using stale ENV defaults.
            base_url = start_container(image, container, data, token, port=2433, cli_override=True)
            assert check_api_access(base_url, token)["run_id"] != health["run_id"]
            result, _ = api_request("/shell", {"cmd": "cat remefs://daily/smoke.md"})
            assert result["success"] and result["answer"] == note
            wait_for_persisted_note(api_request)
            stop_container(container)
            base_url = start_container(image, container, data, token, web=True)
            launch = check_api_access(base_url, token, studio=True)
            assert launch["env_fields"]["LLM_API_KEY"]["is_set"]
            assert "offline-smoke-fixture" not in json.dumps(launch)
            page, _ = request(base_url, "/")
            assert isinstance(page, str) and '<div id="root">' in page
            result, _ = api_request("/service_info", {"fields": ["jobs", "timezone"]})
            assert result["success"] and "read" in result["answer"]["jobs"]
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
