"""Exercise the shared configuration, scheduler and Job lifecycle through public Jobs."""

import pytest

from reme.config import resolve_app_config
from reme.core.job_scope import service_tool_scope, visible_jobs
from reme.daemon.launch_management import LaunchManagement
from reme.schema.application_config import JobConfig
from reme.services.cli.local import _local_job


@pytest.mark.parametrize(
    "options",
    [
        {"enable_serve": False},
        {"enable_tool": False},
        {"backend": "background", "exposure": "http"},
        {"backend": "stream", "exposure": "tool"},
        {"init_steps": [{"backend": "setup"}]},
    ],
)
def test_invalid_job_configuration(options):
    with pytest.raises(ValueError, match="exposure|init_steps"):
        JobConfig(**options)


def test_credential_text_and_backend_override():
    settings = resolve_app_config(
        log_config=False,
        _environment={"LLM_API_KEY": "false"},
        components={"agent_wrapper": {"default": {"backend": "codex", "model": "custom"}}},
    )
    assert settings["components"]["as_llm"]["default"]["credential"]["api_key"] == "false"
    assert settings["components"]["agent_wrapper"]["default"] == {"backend": "codex", "model": "custom"}


def test_worker_preparation_does_not_start_resources(tmp_path, make_app):
    assert "restart_service" not in make_app().context.jobs
    with pytest.raises(FileNotFoundError):
        resolve_app_config(config="_managed", log_config=False)
    root = tmp_path / "cold"
    args = {"config": "file_system", "workspace_dir": str(root), "service": {"port": "29001"}}
    manager = LaunchManagement({"cli_args": args, "env": {}}, {}, {}, {})
    assert not root.exists()
    assert manager.listener["port"] == 29001
    assert manager.app.context.jobs["restart_service"].exposure == "internal"
    assert "restart_service" not in visible_jobs(manager.app.context)


def test_job_visibility_and_nested_scopes(make_app):
    app = make_app(
        jobs={"version": {"exposure": "http"}, "help": {"exposure": "internal"}},
    )
    assert "version" in visible_jobs(app.context)
    assert "version" not in visible_jobs(app.context, tools_only=True)
    assert "help" not in visible_jobs(app.context)
    with service_tool_scope(["search", "list_tags"]), service_tool_scope(["list_tags", "version"]):
        assert list(visible_jobs(app.context)) == ["list_tags"]


def test_out_of_order_history(make_app):
    history = make_app(job_history_limit=1).context.history
    old, new = (history.start_job_execution("version") for _ in range(2))
    history.finish_job_execution("version", new, "succeeded")
    assert len(history.get_job_status("version")["version"]) == 2
    history.finish_job_execution("version", old, "succeeded")
    assert [row["id"] for row in history.get_job_status("version")["version"]] == [new.id]


@pytest.mark.asyncio
async def test_job_owns_input_and_each_step_is_fresh(make_app):
    from reme.core.registry import R
    from reme.steps import BaseStep

    instances = []

    class Echo(BaseStep):
        async def execute(self):
            instances.append(self)
            self.context["history"].append(self.context["text"])
            self.kwargs["options"]["labels"].append(self.kwargs["label"])
            self.context.response.answer = (self.kwargs["label"], self.context["text"])

    with R.preserve(allow_mutation=True):
        R.register("echo_test")(Echo)
        step = {"backend": "echo_test", "label": "custom", "options": {"labels": []}}
        job = {"steps": [step], "text": "default", "history": []}
        app = make_app(jobs={"echo": job})
    async with app:
        first = await app.run_job("echo")
        second = await app.run_job("echo", text="hello", extra=True)
        assert first.answer == ("custom", "default")
        assert second.answer == ("custom", "hello")
        assert instances[0] is not instances[1]
        assert [step.context["history"] for step in instances] == [["default"], ["hello"]]
        assert all(step.kwargs["options"]["labels"] == ["custom"] for step in instances)


@pytest.mark.asyncio
async def test_local_version_does_not_start_automatic_jobs(make_app):
    app = make_app("default")
    app.context.schedule_cron = True
    async with _local_job(app, "version") as job:
        assert (await job()).success
        assert app.context.jobs["watch_codex"]._task is None
        assert app.context.jobs["run_auto_memory"]._task is None
    assert app.context.schedule_cron
