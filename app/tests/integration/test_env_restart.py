"""Exercise launch snapshots, invalid plans and authenticated worker replacement."""

import os
import signal

import yaml


def test_refresh_environment(serve, tmp_path, monkeypatch):
    monkeypatch.delenv("SAMPLE_SETTING", raising=False)
    env = tmp_path / ".env"
    env.write_text("SAMPLE_SETTING=first\n")
    jobs = {"setting": {"steps": [{"backend": "read_setting"}]}, "manage_service": {"expose": True}}
    with serve(jobs=jobs, token="first-secret", start_args=("language=zh",)) as (http, cli, wait_for):

        def manage(action, **kwargs):
            return http.post("/jobs/manage_service", json={"action": action, **kwargs}).json()

        def read(name="setting"):
            response = http.post("/jobs/" + name, json={})
            return response.is_success and response.json()["answer"]

        assert cli("run", "setting")["answer"] == "first"
        assert cli("setting")["answer"] == "first"
        (tmp_path / "extra.env").write_text("SAMPLE_SETTING=local\n")
        assert cli("run", "setting", "--env-file", "extra.env")["answer"] == "local"
        original = manage("get_launch")["answer"]
        assert original["cli_args"] == {"config": "app.yaml", "language": "zh"}
        assert original["env"] == {"SAMPLE_TOKEN": {"keep": True}, "SAMPLE_SETTING": "first"}
        env.write_text("SAMPLE_SETTING=other\n")
        config = tmp_path / "app.yaml"
        cfg = yaml.safe_load(config.read_text())
        cfg["jobs"]["other"] = jobs["setting"]
        config.write_text(yaml.safe_dump(cfg))
        first = cli("daemon", "restart")
        wait_for(lambda: read("other") == "first")
        config.write_text("broken: [\n")
        assert not manage("restart")["success"]
        assert read() == "first"
        config.write_text(yaml.safe_dump(cfg))
        assert not manage("restart", cli_args={"workspace": {"root": "elsewhere"}})["success"]
        assert not manage("restart", env={"PYTHONPATH": "bad"})["success"]
        assert not manage("restart", expected_worker_id=original["worker_id"])["success"]
        reply = manage(
            "restart",
            env={**original["env"], "SAMPLE_SETTING": "second"},
            cli_args={"config": "app.yaml", "service": {"host": "127.0.0.1"}},
        )
        assert reply["success"], reply
        wait_for(lambda: read() == "second")
        launch = manage("get_launch")["answer"]
        assert launch["cli_args"] == {"config": "app.yaml", "service": {"host": "127.0.0.1"}}
        assert launch["env"]["SAMPLE_SETTING"] == "second"
        status = cli("daemon", "status", "restart_id=" + first["restart_id"])
        assert status["restart"]["state"] == "ready"
        assert status["restart_count"] == 2
        receipt = cli("manage_service", "--stream", "action=restart")["answer"]

        def restarted():
            latest = manage("status")
            return (
                latest["success"]
                and latest["answer"]["worker_id"] == receipt["worker_id"]
                and latest["answer"]["ready"]
            )

        wait_for(restarted)
        status = cli("daemon", "status")
        os.kill(status["pid"], signal.SIGKILL)
        wait_for(lambda: read() == "second")
        status = cli("daemon", "status")
        config.write_text("broken: [\n")
        os.kill(status["pid"], signal.SIGKILL)
        wait_for(lambda: cli("daemon", "status")["state"] == "failed")
        config.write_text(yaml.safe_dump(cfg))
        cli("daemon", "restart", 'env.SAMPLE_TOKEN={"keep":true}')
        wait_for(lambda: read() == "missing")
        latest = manage("get_launch")["answer"]
        assert latest["env"] == {"SAMPLE_TOKEN": {"keep": True}}
        assert latest["cli_args"] == launch["cli_args"]
    for path in tmp_path.rglob("*"):
        if path.suffix in {".log", ".db", ".json"}:
            assert b"first-secret" not in path.read_bytes()
