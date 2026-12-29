import logging
import os
from contextlib import closing

import pytest
from reme_app import Application, FlowError, RuntimeConfig
from reme_app.daemon.service_manager import ServiceManager
from reme_app.daemon.storage import Store
from reme_app.daemon.supervisor import Supervisor
from reme_app.daemon.task_manager import TaskManager
from reme_app.schema import ManageServiceRequest


def test_launch_uses_one_environment_for_expansion_and_validation(tmp_path, monkeypatch):
    from pydantic import model_validator

    class Config(RuntimeConfig):
        @model_validator(mode="after")
        def check_language(self):
            if self.language != os.getenv("DEMO_LANGUAGE", "en"):
                raise ValueError("language and environment disagree")
            return self

    class Demo(Application):
        config_model = Config
        launch_env = ("DEMO_LANGUAGE",)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEMO_LANGUAGE", raising=False)
    (tmp_path / ".env").write_text("DEMO_LANGUAGE=zh\n")
    server = Supervisor(Demo, {"language": "${DEMO_LANGUAGE:-en}"})
    assert server.config.language == "zh"
    (tmp_path / ".env").write_text("DEMO_LANGUAGE=en\n")
    server.activate(server.preflight())
    assert server.config.language == "zh"
    assert "DEMO_LANGUAGE" not in os.environ
    server.activate(server.preflight(env={}))
    assert server.config.language == "en"


def test_restart_keeps_pending_inputs_separate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = {"service": {"port": 8123}}
    server = Supervisor(Application, args)
    args["service"]["port"] = 8124
    assert server.current.cli_args["service"]["port"] == 8123

    for pending in (server.preflight(), server.preflight(cli_args={"service": {"keep": True}})):
        pending.env["PATH"] = "changed"
        pending.cli_args["service"]["port"] = 8125
        assert server.current.env["PATH"] == os.environ["PATH"]
        assert server.current.cli_args["service"]["port"] == 8123


def test_restart_round_trips_masked_null_and_rejects_invalid_markers(tmp_path, monkeypatch):
    from types import SimpleNamespace

    class Config(RuntimeConfig):
        api_key: str | None = None

    class Demo(Application):
        config_model = Config
        launch_env = ("DEMO_KEY",)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEMO_KEY", "test-only")
    server = Supervisor(Demo, {"api_key": None})
    server.service = SimpleNamespace(wid="original")
    masked = server.describe()["cli_args"]
    assert masked == {"api_key": {"keep": True}}
    assert server.preflight(cli_args=masked).cli_args == {"api_key": None}
    with pytest.raises(FlowError, match="No previous value"):
        server.preflight(cli_args={"language": {"keep": True}})
    with pytest.raises(FlowError, match="Invalid environment value"):
        server.preflight(env={"DEMO_KEY": {"keep": 1}})


def test_restart_replaces_each_group_independently(tmp_path, monkeypatch):
    class Demo(Application):
        launch_env = ("DEMO_LANGUAGE", "DEMO_KEY")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("APPLICATION_TOKEN", raising=False)
    monkeypatch.setenv("DEMO_LANGUAGE", "zh")
    monkeypatch.setenv("DEMO_KEY", "original")
    (tmp_path / "app.yaml").write_text("language: ${DEMO_LANGUAGE:-en}\n")
    args = {"config": "app.yaml", "service": {"host": "localhost", "port": 8123}}
    server = Supervisor(Demo, args)

    launch = server.preflight(env={"DEMO_KEY": {"keep": True}})
    assert launch.cli_args == args
    assert launch.env["DEMO_KEY"] == "original"
    assert launch.env["PATH"] == os.environ["PATH"]
    assert "DEMO_LANGUAGE" not in launch.env
    assert launch.config.language == "en"
    assert os.environ["DEMO_LANGUAGE"] == "zh"

    launch = server.preflight(cli_args={"service": {"port": {"keep": True}}})
    assert launch.env["DEMO_LANGUAGE"] == "zh"
    assert launch.cli_args == {"service": {"port": 8123}}
    assert launch.config.service.host == "127.0.0.1"
    assert launch.plan.explain("service.port")["source"] == "CLI"
    assert launch.config.language == "en"

    cleared = server.preflight(env={}, cli_args={})
    assert not server.editable_env.intersection(cleared.env)
    assert cleared.cli_args == {}
    assert cleared.config.service.port == Demo.default_port
    assert server.preflight().config.language == "zh"


def test_restart_cannot_widen_the_launch_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UNDECLARED", "private")
    server = Supervisor(Application, {})
    with pytest.raises(FlowError, match="token_env"):
        server.preflight(cli_args={"service": {"token_env": "UNDECLARED"}})
    assert "UNDECLARED" not in server.editable_env


def test_restart_rejects_oversized_plan_before_worker_replacement(manager, monkeypatch):
    from reme_app.daemon import channel

    current = manager.server.current
    monkeypatch.setattr(channel, "LIMIT", len(current.plan.payload.encode()) + 200)
    with pytest.raises(FlowError, match="too_large"):
        manager.server.preflight()
    assert manager.server.current is current


@pytest.mark.parametrize("source", ["cli", "yaml"])
async def test_spawn_failure_replays_launch_inputs(manager, tmp_path, monkeypatch, source):
    import asyncio
    from unittest.mock import AsyncMock

    server = manager.server
    server.channel.port = 12345
    server.logger = logging.getLogger("recovery-test")
    service = server.service
    service.state = "running"
    service.wid = "original"
    config = tmp_path / "service.yaml"
    config.write_text("service: {port: 8123}")
    args = {**server.current.cli_args, "config": str(config)}
    server.activate(server.preflight(env={"APPLICATION_TOKEN": "original"}, cli_args=args))
    if source == "yaml":
        config.write_text("service: {port: 8124}")
    params = {"action": "restart", "env": {"APPLICATION_TOKEN": "replacement"}}
    if source == "cli":
        params["cli_args"] = {**args, "service": {"port": 8124}}
    request = ManageServiceRequest.validate(params)
    receipt = service.manage(request, local=True)
    start = service.start
    attempts = []

    async def try_start():
        attempts.append((service.pending.config.service.port, service.pending.env["APPLICATION_TOKEN"]))
        if len(attempts) == 1:
            await start()
        else:
            server.stopping = True

    monkeypatch.setattr(service, "start", try_start)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=OSError("spawn failed")))
    await asyncio.wait_for(service.monitor(), 3)
    assert attempts == [(8124, "replacement"), (8123 if source == "cli" else 8124, "original")]
    assert service.restart_status(receipt["restart_id"])["state"] == "failed"


def test_rotating_credentials_keeps_previous_values_private(tmp_path, monkeypatch):
    class Demo(Application):
        launch_env = ("NEXT_LOGIN",)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FIRST_LOGIN", "first")
    monkeypatch.setenv("NEXT_LOGIN", "next")
    server = Supervisor(Demo, {"service": {"token_env": "FIRST_LOGIN"}})
    with closing(Store(tmp_path / "state.db")) as store:
        server.store = store
        server.tasks = TaskManager(server)
        server.service = ServiceManager(server)
        server.activate(server.preflight(cli_args={"service": {"token_env": "NEXT_LOGIN"}}))
        assert server.describe()["env"] == {"FIRST_LOGIN": {"keep": True}, "NEXT_LOGIN": {"keep": True}}


async def test_concurrent_restart_and_launch_privacy(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from reme_app.daemon.service_manager import ServiceManager
    from reme_app.schema import ManageServiceRequest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APPLICATION_TOKEN", "private-test")
    monkeypatch.setenv("OTHER_ENV", "hidden")
    app = Supervisor(Application, {"service": {"host": "127.0.0.1", "port": 12345}})
    app.store = Mock()
    app.service = ServiceManager(app)
    app.service.state = "running"
    app.service.wid = "before"
    req = ManageServiceRequest.validate({"action": "restart", "cli_args": {"service": {"port": 12346}}})
    receipt = app.service.manage(req)
    assert app.describe()["cli_args"] == {"service": {"host": "127.0.0.1", "port": 12345}}
    assert app.describe()["env"] == {"APPLICATION_TOKEN": {"keep": True}}
    assert app.service.pending is not None
    assert app.service.pending.cli_args == {"service": {"port": 12346}}
    assert app.service.pending.config.service.port == 12346
    with pytest.raises(FlowError, match="restart_in_progress"):
        app.service.manage(req)
    app.service.expire(receipt["restart_id"])
    assert app.service.pending is None
    assert app.describe()["worker_id"] == "before"
