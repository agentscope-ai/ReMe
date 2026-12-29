"""ReMe application and its plugin-specific assembly rules."""

from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

from reme_app import Application
from reme_app.core import BoundTool
from reme_app.schema import JobConfig

from ..._version import __version__
from ..schema.file_transfer import FILE_TRANSFER_JOBS
from ..services.banner import LOGO
from ..workspace import lock_workspace, runtime_directories
from .settings import ReMeConfig

HOST_WARNING = (
    "Python sandbox disabled. Code runs on the ReMe server with the service account's permissions "
    "and can access files outside the ReMe workspace."
)


def python_runtime(allow_host_python):
    """A broken installation is an error, never authorization for a host fallback."""
    if find_spec("wasi_python") is not None:
        return "wasi"
    try:
        version("wasi-python")
    except PackageNotFoundError:
        return "host" if allow_host_python else "disabled"
    raise ValueError("WASI Python installation is broken. Reinstall reme-ai[core].")


def _steps(job):
    # The framework validates the full configuration after application-specific fields are resolved.
    return JobConfig.model_construct(steps=job.get("steps", [])).bindings()


class ReMe(Application):
    # Runtime plans and daemon workers use the public package as the application entry point.
    __module__ = "reme.core.application"
    app_name = "reme"
    default_port = 2333
    version = __version__
    logo = LOGO
    defaults = "reme:builtin/config/default.yaml"
    config_model = ReMeConfig
    cli_local_fields = {name: ("local_path",) for name in FILE_TRANSFER_JOBS}
    launch_env = (
        "LLM_API_KEY",
        "CC_LLM_API_KEY",
        "DASHSCOPE_API_KEY",
        "LLM_BASE_URL",
        "CC_LLM_BASE_URL",
        "LLM_MODEL_NAME",
        "REME_MODEL_EFFORT",
    )

    def __init__(self, **kwargs):
        self._workspace = ExitStack()
        super().__init__(**kwargs)

    @classmethod
    def select_preset(cls, options):
        """An explicit plugin list can run without the memory agents."""
        return None if "plugins" in options else super().select_preset(options)

    @classmethod
    def configure(cls, merged, assembly):
        components = merged.get("components", {})
        jobs = merged.get("jobs", {})
        for name, job in jobs.items():
            if "allowed_paths" in job:
                paths = job.pop("allowed_paths")
                for step in _steps(job):
                    settings = step.setdefault("settings", {})
                    if "allowed_paths" in settings:
                        raise ValueError(f"jobs.{name}: specify allowed_paths once on the Job")
                    settings["allowed_paths"] = paths
        file_jobs = {name: job for name, job in jobs.items() if assembly.registry.job_name(f"file-system.{name}")}
        python = file_jobs.get("python")
        runtime = "disabled"
        if python and python.get("enabled", True):
            runtime = python_runtime(merged.get("allow_host_python") is True)
            if runtime == "disabled":
                if python.get("enabled") is True:
                    raise ValueError("Install reme-ai[core] on the ReMe server to enable Python.")
                python["enabled"] = False
        if "shell" in file_jobs or python:
            from reme.plugins.file_system.steps.execution import describe_execution

            describe_execution(file_jobs, components.get("file_system", {}), runtime, HOST_WARNING)

        if components.get("context_agent"):
            from reme.plugins.context.components.agent.configuration import configure_agents

            configure_agents(merged, assembly)

        for full_name, name in FILE_TRANSFER_JOBS.items():
            if file_jobs.get(name, {}).get("defaults"):
                raise ValueError(f"Transfer Job {full_name} does not accept defaults")

    def bind_agent_tool(self, tool: BoundTool) -> BoundTool:
        from ..tools import bind_job

        return bind_job(tool)

    async def _start(self):
        # Claim the workspace before any component can publish files or recover a journal.
        self._workspace.enter_context(lock_workspace(self.paths.workspace))
        if self.host_python:
            self.logger.warning(HOST_WARNING)
        await super()._start()

    async def _close(self):
        with self._workspace:
            await super()._close()

    @property
    def host_python(self):
        name = self.registry.job_name("file-system.python")
        if not name or not self.config.jobs[name].enabled:
            return False
        return self.config.allow_host_python and python_runtime(True) == "host"

    @classmethod
    def validate_config(cls, config, paths, *, registry, mode):
        config.workspace.check_directories(runtime_directories(paths))
        if wrappers := config.components.get("agent_wrapper"):
            from ..tools import validate_job_arguments

            for wrapper in wrappers.values():
                validate_job_arguments(wrapper.settings.get("injected_job_kwargs"))

    @classmethod
    def stdin_field(cls, job, params):
        from ..services import cli

        return cli.stdin_field(job, params)

    @classmethod
    async def cli_transfer(cls, job, params, *, client=None, app=None):
        from ..services import cli

        return await cli.transfer(job, params, client=client, app=app)

    @classmethod
    def cli_render(cls, job, result, options):
        from ..services import cli

        return cli.render(result, options)

    @classmethod
    def mcp_enabled(cls, full_name: str) -> bool:
        return full_name not in FILE_TRANSFER_JOBS

    def mcp_result(self, job, response):
        from ..services import mcp

        return mcp.result(job, response)

    async def http_response(self, job, request, caller):
        from ..services import http

        return await http.response(self, job, request, caller)
