"""Run authenticated WebSockets through a managed worker replacement."""

import json
from pathlib import Path

import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect


def test_custom_route_lifetime(serve, tmp_path, monkeypatch):
    monkeypatch.delenv("SAMPLE_SETTING", raising=False)
    jobs = {
        "manage_jobs": {"expose": True},
        "manage_service": {"expose": True},
        "ping": {"steps": [{"backend": "version_step"}]},
        "stop_on_close": {"steps": [{"backend": "wait_for_release"}], "cancel_on_disconnect": True},
        "run_on_close": {"steps": [{"backend": "wait_for_release"}], "cancel_on_disconnect": False},
    }
    with serve(
        Path(__file__).parent,
        "from route_app import RouteApp; RouteApp.cli()",
        jobs=jobs,
        components={"probe": {"default": {"backend": "probe"}}},
        service={"mcp": {"enabled": False}},
        daemon={"drain_timeout": 4},
        token="test-only",
    ) as (http, _, wait_for):
        url = str(http.base_url.join("/api/control")).replace("http://", "ws://")

        def open_socket(token="test-only", **kwargs):
            headers = {"Authorization": "Bearer " + token}
            return connect(url, proxy=None, additional_headers=headers, close_timeout=1, **kwargs)

        def manage(action, **kwargs):
            return http.post("/jobs/manage_service", json={"action": action, **kwargs})

        def finished(name, execution_id):
            params = {"action": "history", "name": name, "execution_id": execution_id}
            return http.post("/jobs/manage_jobs", json=params).json()["answer"]["items"]

        with pytest.raises(InvalidStatus) as denied:
            open_socket("wrong")
        assert denied.value.response.status_code == 403
        with open_socket() as first, open_socket() as second:
            first.send("status")
            old = json.loads(first.recv(timeout=5))["answer"]["worker_id"]
            first.send("restart")
            assert json.loads(first.recv(timeout=5))["metadata"]["error"]["code"] == "forbidden"
            assert http.post("/api/restart").json()["metadata"]["error"]["code"] == "forbidden"
            invalid = manage("restart", env={"SAMPLE_TOKEN": {"keep": True}, "SAMPLE_SETTING": "duplicate"})
            assert invalid.json()["metadata"]["error"]["code"] == "invalid_config"
            assert manage("status").json()["answer"]["worker_id"] == old

            first.send("stop_on_close")
            task = first.recv(timeout=5)
            second.send("ping")
            assert second.recv(timeout=5) == "1.0"
            first.send("interrupt")
            assert first.recv(timeout=5) == "stopped"
            assert wait_for(lambda: finished("stop_on_close", task))[0]["state"] == "cancelled"
            first.send("stop_on_close")
            cancelled = first.recv(timeout=5)
            second.send("run_on_close")
            detached = second.recv(timeout=5)

        assert wait_for(lambda: finished("stop_on_close", cancelled))[0]["state"] == "cancelled"
        with open_socket() as idle:
            idle.send("release")
            assert wait_for(lambda: finished("run_on_close", detached))[0]["state"] == "succeeded"
            assert manage("drain", expected_worker_id=old).is_success
            with pytest.raises(InvalidStatus):
                open_socket()
            assert http.post("/api/restart").status_code == 503
            idle.send("ping")
            assert idle.recv(timeout=5) == "draining"
            assert manage("resume", expected_worker_id=old).is_success
            idle.send("ping")
            assert idle.recv(timeout=5) == "1.0"

            with open_socket(compression=None, max_queue=1) as slow:
                slow.send("bulk")
                assert slow.recv(timeout=5) == "sending"
                receipt = manage("restart", expected_worker_id=old)
                assert receipt.status_code == 202
                new = receipt.json()["answer"]["worker_id"]
                with pytest.raises(ConnectionClosed):
                    idle.recv(timeout=5)
                wait_for(lambda: manage("status").json()["answer"]["worker_id"] == new)
                assert (tmp_path / f"{old}.closed").read_text() == "closed"
        with open_socket() as replacement:
            replacement.send("status")
            assert json.loads(replacement.recv(timeout=5))["answer"]["worker_id"] == new
