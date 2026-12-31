"""Exercise independent CLI tasks and their scheduled counterparts."""

import json
import subprocess

import pytest


@pytest.fixture
def counter(tmp_path, sample_cli):
    command, env = sample_cli

    def run(*options, arg):
        return subprocess.run(
            [*command, "task", *options, "counter", arg],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    return run


@pytest.mark.parametrize(
    ("mode", "error"), [("invalid", "TypeError"), ("too_large", "too_large"), ("exception", "ValueError")]
)
def test_task_rejects_invalid_result_and_propagates_error(tmp_path, counter, mode, error):
    result = counter("schedules.unused.job=missing", arg=f"mode={mode}")
    assert result.returncode
    assert error in result.stderr
    assert "private sample error" not in result.stderr
    assert not (tmp_path / ".sample/daemon").exists()


def test_task_runs_without_service_or_web_assets(tmp_path, counter):
    options = ("workspace.root=data", "service.web.enabled=true", "service.web.static_dir=absent")
    ids = set()
    for _ in range(2):
        result = counter(*options, arg="steps=1")
        assert result.returncode == 0, result.stderr
        row = json.loads(result.stdout)
        assert row["result"] == {"done": True}
        assert (tmp_path / "data/tasks/counter" / row["task_id"]).is_dir()
        ids.add(row["task_id"])
    assert len(ids) == 2
    assert not (tmp_path / "data/daemon").exists()
    bad = counter(*options, arg="steps=invalid")
    assert bad.returncode
    assert "invalid task arguments" in bad.stderr


def test_schedule_identifies_child_without_management_routes(serve, tmp_path):
    jobs = {
        "tick": {
            "steps": [{"backend": "submit_counter"}],
            "expose": False,
        },
        "schedule_status": {"steps": [{"backend": "schedule_status_step"}]},
    }
    schedules = {"hourly": {"job": "tick", "interval_seconds": 3600, "on_start": True}}
    with serve(
        jobs=jobs,
        schedules=schedules,
        workspace={"root": "data"},
        token="test-only",
    ) as (http, _, wait_for):

        def latest():
            response = http.post("/jobs/schedule_status", json={})
            if response.is_success:
                return response.json()["answer"][0]["last_run"]
            return None

        last = wait_for(latest)
        assert last["success"]
        (tid,) = last["task_ids"]
        marker = tmp_path / "data" / "tasks" / "counter" / tid / "timer"
        assert wait_for(marker.exists)
        assert marker.read_text() == "app.hourly"
        for job in ("tick", "manage_service", "manage_task"):
            assert http.post("/jobs/" + job, json={}).status_code == 404


def test_local_startup_timeout_reports_the_same_error_as_managed_tasks(counter):
    result = counter("daemon.startup_timeout=0.000001", arg="steps=1")
    assert result.returncode and "startup_timeout" in result.stderr


def test_direct_and_nested_counter_share_validation_and_results(tmp_path, sample_cli):
    command, env = sample_cli

    def run(name, value):
        return subprocess.run(
            [*command, "task", name, f"steps={value}"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    single = run("counter", 1)
    pair = run("twice", 1)
    assert single.returncode == pair.returncode == 0, (single.stderr, pair.stderr)
    assert json.loads(pair.stdout)["result"] == [json.loads(single.stdout)["result"]] * 2
    assert len(list((tmp_path / ".sample/tasks/counter").iterdir())) == 3
    invalid = run("twice", "bad")
    assert invalid.returncode and "invalid task arguments" in invalid.stderr
