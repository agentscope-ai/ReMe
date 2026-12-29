"""Check real CLI and daemon task lifetimes across worker and launcher exits."""

import asyncio
import json
import os
import signal
import subprocess

import httpx
import psutil
import pytest
import yaml
from fastmcp import Client


async def restart_mcp(url, worker):
    async with Client(url, auth="test-only") as client:
        tools = {tool.name for tool in await client.list_tools()}
        assert tools == {
            "ops.version",
            "ops.help",
            "ops.health_check",
            "ops.manage_task",
            "ops.manage_service",
            "ops.manage_jobs",
            "ops.ping",
            "ops.timers",
        }
        result = await client.call_tool("ops.manage_task", {"action": "types"})
        assert result.structured_content is not None
        assert result.structured_content["answer"][0]["name"] == "counter"

        name = "ops.manage_service"
        status = await client.call_tool(name, {"action": "status"})
        assert status.structured_content is not None
        assert status.structured_content["answer"]["worker_id"] == worker
        stale = await client.call_tool(
            name, {"action": "restart", "expected_worker_id": "previous"}, raise_on_error=False
        )
        assert stale.is_error
        receipt = await client.call_tool(name, {"action": "restart", "expected_worker_id": worker})
        assert receipt.structured_content is not None
        assert receipt.structured_content["answer"]["state"] == "reserved"
        return receipt.structured_content["answer"]


def timer(*batches):
    return {"job": "tick", "interval_seconds": 3600, "on_start": True, "params": {"batches": list(batches)}}


def test_same_task_survives_worker_restart(serve, tmp_path, monkeypatch):
    monkeypatch.setenv("SAMPLE_DATA_TOKEN", "data-only")
    monkeypatch.setenv("SAMPLE_OTHER_TOKEN", "not-for-task")
    jobs = {
        "manage_task": {"expose": True},
        "manage_jobs": {"expose": True},
        "manage_service": {"expose": True},
        "ping": {"steps": [{"backend": "version_step"}]},
        "tick": {"expose": False, "steps": [{"backend": "submit_counter"}]},
        "timers": {"steps": [{"backend": "schedule_status_step"}]},
        "paused": {"expose": False, "steps": [{"backend": "version_step"}]},
    }
    schedules = {
        "primary": timer({}, {"steps": 300}),
        "other": timer({}),
        "short": timer({"steps": 1}),
        "empty": timer(),
        "failed": timer({"mode": "exception"}),
        "partial": timer({"steps": 1}, {"steps": "bad"}),
        "maintenance": {"job": "paused", "interval_seconds": 3600},
    }
    with serve(
        token="test-only",
        check_resources=True,
        components={"probe": {"default": {"backend": "probe"}}},
        schedules=schedules,
        service={"mcp": {"prefix": "ops."}},
        jobs=jobs,
    ) as (http, cli, wait_for):

        def call(job, **args):
            reply = http.post("/jobs/" + job, json=args).json()
            assert reply["success"], reply
            return reply["answer"]

        def ready(old=None):
            response = http.post("/jobs/manage_service", json={"action": "status"})
            reply = response.json()
            # A final keep-alive request may reach the retiring worker before the socket closes.
            if old and response.status_code == 503 and reply["metadata"]["error"]["code"] == "unavailable":
                return None
            assert reply["success"], reply
            status = reply["answer"]
            return status if status["ready"] and status["worker_id"] != old else None

        def runs():
            rows = {r["name"]: r["last_run"] for r in call("timers") if r["name"] != "maintenance"}
            return rows if all(rows.values()) else None

        def task(tid):
            return call("manage_task", action="get", task_id=tid)

        worker = wait_for(ready)["worker_id"]
        assert http.post("/jobs/version", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert cli("manage_service", "action=status")["answer"]["worker_id"] == worker
        assert http.post("/jobs/tick", json={}).status_code == 404
        for action in ("submit", "retry", "rerun"):
            assert http.post("/jobs/manage_task", json={"action": action, "name": "counter"}).status_code == 422
        call("manage_jobs", action="pause", name="paused", expected_worker_id=worker)

        records = wait_for(runs)
        tid, duplicate = records["primary"]["task_ids"]
        assert tid == duplicate
        assert records["other"]["task_ids"] != [tid]
        assert records["empty"]["task_ids"] == []
        assert records["empty"]["success"]
        assert len(records["partial"]["task_ids"]) == 1
        assert not records["partial"]["success"]
        (failed,) = records["failed"]["task_ids"]
        wait_for(lambda: task(failed)["state"] == "failed")
        assert task(failed)["error"] == "ValueError"
        (short,) = records["short"]["task_ids"]
        wait_for(lambda: task(tid)["progress"])
        first = task(tid)
        wait_for(lambda: task(short)["state"] == "succeeded")
        assert task(short)["result"] == {"done": True}
        assert (tmp_path / ".sample/tasks/counter" / short / "inputs").read_text() == "verified"
        running = cli("task", "counter", "steps=1")
        assert running["task_id"] not in (tid, short)
        assert running["result"] == {"done": True}

        def logs_ready():
            lines = call("manage_task", action="logs", task_id=tid)["items"]
            return "@flow: ordinary log text" in lines and "native output without a newline" in lines

        wait_for(logs_ready)
        for action in ("drain", "resume"):
            state = call("manage_service", action=action, expected_worker_id=worker)
            assert state["drained"] == (action == "drain")
        assert call("ping") == "1.0"
        restart = asyncio.run(restart_mcp(str(http.base_url.join("/mcp")), worker))
        second = wait_for(lambda: ready(worker))
        assert second["worker_id"] == restart["worker_id"]
        status = call("manage_service", action="status", restart_id=restart["restart_id"])
        assert status["restart"]["state"] == "ready"
        assert status["restart_count"] == 1
        for action in ("restart", "drain", "resume"):
            stale = {"action": action, "expected_worker_id": worker}
            assert http.post("/jobs/manage_service", json=stale).status_code == 409

        repeated = wait_for(runs)
        assert repeated["primary"]["task_ids"] == [tid, tid]
        assert repeated["short"]["task_ids"] != [short]
        assert task(tid)["pid"] == first["pid"]
        assert task(tid)["progress"]["step"] > first["progress"]["step"]
        assert call("manage_jobs", action="get", name="paused")["state"] == "paused"
        call("manage_task", action="stop", task_id=tid)
        wait_for(lambda: task(tid)["state"] == "cancelled")
        assert list(tmp_path.glob(".sample/daemon/sample-*/state.db"))
        assert list(tmp_path.glob(f".sample/logs/sample-*/tasks/{tid}.log"))


def alive(process):
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.parametrize("crash", [False, True])
def test_tasks_follow_only_their_own_launcher(tmp_path, unused_tcp_port, crash, sample_cli, wait_until):
    """Exercise stop, launcher death, recovery and Ctrl+C using isolated local processes."""
    path = tmp_path / "app.yaml"
    schedule = timer({"mode": "block"})
    config = {
        "workspace": {"root": "isolated"},
        "service": {"port": unused_tcp_port, "mcp": {"enabled": False}},
        "daemon": {"drain_timeout": 1},
        "jobs": {
            "tick": {"expose": False, "steps": [{"backend": "submit_counter"}]},
            "manage_task": {"expose": True},
            "manage_service": {"expose": True},
        },
        "schedules": {"first": schedule},
    }
    path.write_text(yaml.safe_dump(config))
    command, env = sample_cli
    env["SAMPLE_TOKEN"] = "local-test"
    processes = []
    children = []

    def launch(name, *args):
        with (tmp_path / name).open("w") as log:
            proc = subprocess.Popen(
                [*command, *args], env=env, cwd=tmp_path, stdout=log, stderr=log, start_new_session=True
            )
        processes.append(proc)
        return proc

    def stop():
        result = subprocess.check_output(
            [*command, "daemon", "stop", "config=app.yaml"], cwd=tmp_path, env=env, timeout=10
        )
        assert json.loads(result)["state"] == "stopping"

    def call(job, action, **params):
        response = http.post("/jobs/" + job, json={"action": action, **params})
        assert response.is_success, response.text
        return response.json()["answer"]

    def observe():
        items = call("manage_task", "list")["items"]
        if items and items[0]["progress"]:
            return items[0]
        return None

    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{unused_tcp_port}",
            headers={"Authorization": "Bearer local-test"},
            timeout=2,
            trust_env=False,
        ) as http:
            daemon = launch("daemon.log", "start", "config=app.yaml")
            original = wait_until(observe)
            assert original["state"] == "running"
            worker = psutil.Process(call("manage_service", "status")["pid"])
            managed = psutil.Process(original["pid"])
            descendant = psutil.Process(original["progress"]["descendant"])
            children.extend([worker, managed, descendant])
            assert os.getpgid(descendant.pid) == managed.pid

            # The local task uses the same directory and an intentionally invalid timer.
            manual = launch(
                "manual.log", "task", "config=app.yaml", "schedules.first.job=missing", "counter", "steps=600"
            )
            wait_until(lambda: "@flow: ordinary log text" in (tmp_path / "manual.log").read_text())
            (direct,) = psutil.Process(manual.pid).children()
            children.append(direct)
            assert len(call("manage_task", "list")["items"]) == 1

            if crash:
                daemon.kill()
            else:
                stop()
            daemon.wait(timeout=10)
            wait_until(lambda: not any(alive(child) for child in (worker, managed, descendant)))
            assert manual.poll() is None
            assert alive(direct)
            manual.send_signal(signal.SIGINT)
            assert manual.wait(timeout=10) == 130
            wait_until(lambda: not alive(direct))

            schedule["on_start"] = False
            path.write_text(yaml.safe_dump(config))
            recovered = launch("recovery.log", "start", "config=app.yaml")
            expected = "lost" if crash else "cancelled"
            wait_until(lambda: call("manage_task", "get", task_id=original["task_id"])["state"] == expected)
            rows = call("manage_task", "list")["items"]
            assert [row["task_id"] for row in rows] == [original["task_id"]]
            assert rows[0]["pid"] == managed.pid
            stop()
            assert recovered.wait(timeout=10) == 0
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        for child in children:
            if alive(child):
                child.kill()
