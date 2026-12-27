"""ReMe application and its plugin-specific assembly rules."""

import asyncio
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

from pydantic import Field

from ._version import __version__
from .app import Application, FlowError
from .app.schema import JobConfig
from .constants import FILE_TRANSFER_JOBS
from .core.component import BaseComponent
from .schema.application_config import WorkspaceDirectories
from .schema.file_path import portable_filename_key
from .services.banner import LOGO


class ReMeSettings(WorkspaceDirectories):
    allowed_paths: list[str] | None = None
    allow_host_python: bool = Field(default=False, strict=True)
    language: str = "en"
    environment: dict[str, str] = Field(default_factory=dict)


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
    raise ValueError("WASI Python installation is broken. Reinstall reme-ai[python].")


def _steps(job):
    # The framework validates the full configuration after application-specific fields are resolved.
    return JobConfig.model_construct(steps=job.get("steps", [])).bindings()


def _subscribe(merged, aliases):
    """Intersect Inbox subscriptions with the active sources and their grants."""
    components = merged.get("components", {})
    connectors = components.get("connector", {})
    sources = {
        full: name
        for full, name in aliases.get("components.connector", {}).items()
        if name in connectors and connectors[name]["backend"].startswith("connector-harness.")
    }
    selected = defaultdict(list)
    directories = {}
    for name, box in components.get("inbox", {}).items():
        # Adding another source must never rename or share an existing Inbox directory.
        directory = portable_filename_key(name.rpartition(".")[2])
        if directory in directories:
            raise ValueError(f"Inbox directory conflict: {directories[directory]} and {name}")
        directories[directory] = name
        patterns = box.pop("subscriptions", [])
        if not isinstance(patterns, list) or not all(isinstance(k, str) for k in patterns):
            raise ValueError(f"inbox.{name}.subscriptions must be a list of connector names")
        for pattern in patterns:
            matches = [key for key in sources if pattern in (key, key.rpartition(".")[0] + ".*")]
            if not matches:
                raise ValueError(f"inbox.{name}: unknown subscription {pattern}")
            for key in matches:
                if name not in selected[key]:
                    selected[key].append(name)

    direct = "connector-harness" in merged["plugins"]
    boxes = aliases.get("components.inbox", {})
    for key, name in sources.items():
        refs = connectors[name].setdefault("refs", {})
        grants = refs.get("recipients")
        recipients = selected[key]
        if grants is not None:
            if not isinstance(grants, list) or not all(isinstance(value, str) for value in grants):
                raise ValueError(f"{key}.refs.recipients must be a list")
            allowed = {boxes.get(value, value) for value in grants}
            recipients = [box for box in recipients if box in allowed]
        refs["recipients"] = []
        for job in merged.get("jobs", {}).values():
            if not any(step.get("refs", {}).get("connector") in (key, name) for step in _steps(job)):
                continue
            if not recipients and not direct:
                job["enabled"] = False
            if job.get("enabled", True):
                refs["recipients"] = recipients


def _configure_tools(merged, aliases):
    """Agent tools are selected explicitly, independent of transport visibility."""
    components = merged.get("components", {})
    jobs = merged.get("jobs", {})
    for kind in ("context_agent", "agent_wrapper"):
        for name, binding in components.get(kind, {}).items():
            settings = binding.get("settings", {})
            if kind == "agent_wrapper" and "job_tools" not in settings:
                continue
            tools = settings.get("job_tools", [])
            if not isinstance(tools, list) or not all(isinstance(key, str) for key in tools):
                raise ValueError(f"{kind}.{name}.job_tools must be a list of job names")
            resolved = [aliases.get("jobs", {}).get(key, key) for key in tools]
            if unknown := set(resolved) - jobs.keys():
                raise ValueError(f"{kind}.{name}.job_tools: unknown Jobs {sorted(unknown)}")
            inbox = aliases.get("jobs", {}).get("context-agent.read_inbox")
            if kind == "context_agent" and (inbox not in resolved or not jobs[inbox].get("enabled", True)):
                raise ValueError(f"{kind}.{name}.job_tools must include the enabled read_inbox Job")
            settings["job_tools"] = resolved


_STDIN = {
    "file-system.shell": "cmd",
    "file-system.python": "code",
    "file-system.apply_patch": "patch",
    "context-agent.manage_agent": "task",
    "auto-project.manage_project": "task",
}


class ReMe(Application):
    app_name = "reme"
    default_port = 2333
    version = __version__
    logo = LOGO
    defaults = "reme:builtin/config/default.yaml"
    plugin_group = "reme.plugins"
    settings_model = ReMeSettings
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
        self.metadata = {}
        self.resource_lock = asyncio.Lock()
        self._guards = defaultdict(asyncio.Lock)
        super().__init__(**kwargs)

    @classmethod
    def configure(cls, merged, registry):
        _subscribe(merged, registry.aliases)
        app = merged.setdefault("app", {})
        if "allow_host_python" in merged:
            app["allow_host_python"] = merged.pop("allow_host_python")
        jobs = merged.get("jobs", {})
        for name, job in jobs.items():
            if "allowed_paths" in job:
                paths = job.pop("allowed_paths")
                for step in _steps(job):
                    settings = step.setdefault("settings", {})
                    if "allowed_paths" in settings:
                        raise ValueError(f"jobs.{name}: specify allowed_paths once on the Job")
                    settings["allowed_paths"] = paths
        aliases = registry.aliases.get("jobs", {})
        python = jobs.get(aliases.get("file-system.python"))
        runtime = "disabled"
        if python and python.get("enabled", True):
            runtime = python_runtime(app.get("allow_host_python") is True)
            if runtime == "disabled":
                if python.get("enabled") is True:
                    raise ValueError("Install reme-ai[python] on the ReMe server to enable Python.")
                python["enabled"] = False
        if "file-system.shell" in aliases:
            from reme.plugins.file_system.steps.execution import describe_execution

            describe_execution(merged, aliases, runtime, HOST_WARNING)

        if jobs:
            _configure_tools(merged, registry.aliases)

        for name in FILE_TRANSFER_JOBS:
            if jobs.get(aliases.get(name), {}).get("defaults"):
                raise ValueError(f"Transfer Job {name} does not accept defaults")

    async def start(self):
        if not self.started and self.host_python:
            self.logger.warning(HOST_WARNING)
        await super().start()

    @property
    def host_python(self):
        job = self.config.jobs.get(self.registry.aliases.get("jobs", {}).get("file-system.python"))
        return bool(job and job.enabled and self.settings.allow_host_python and python_runtime(True) == "host")

    @classmethod
    def app_settings(cls, config):
        return ReMeSettings.model_validate(
            dict(config.app, language=config.language, resource_dir=config.workspace.resource_dir)
        )

    def new_component(self, cls, *, name, backend, settings):
        if not issubclass(cls, BaseComponent):
            return super().new_component(cls, name=name, backend=backend, settings=settings)
        obj = cls(
            name=name, backend=backend.rpartition(".")[-1], app_context=self, **settings.model_dump(exclude_unset=True)
        )
        obj.settings = settings
        return obj

    def component_group(self, kind):
        return {name: value for (group, name), value in self.graph.items.items() if group == kind}

    def component_guard(self, kind, name):
        return self._guards[kind, name]

    @classmethod
    def stdin_field(cls, job, params):
        if "." in job:
            field = _STDIN.get(job)
        else:
            field = next((v for k, v in _STDIN.items() if k.endswith("." + job)), None)
        if field == "task" and params.get("action") != "update_task":
            return None
        return field if field not in params else None

    @classmethod
    async def cli_transfer(cls, job, params, *, client=None, app=None):
        if job in FILE_TRANSFER_JOBS.values():
            if app:
                job = app.job_manager.full_name(job)
            else:
                from .app.services.cli.commands import remote

                info = await remote(client, "builtin.help", {"name": job}, False)
                if not info["success"]:
                    raise FlowError("not_found", f"Cannot identify {job}. Use a fully qualified job name.")
                job = info["answer"]["name"]
                if job not in FILE_TRANSFER_JOBS:
                    return await remote(client, job, params, False)
        if job not in FILE_TRANSFER_JOBS:
            return None

        from reme.plugins.file_system.client.transfer import transfer

        from .schema.file_transfer import TransferRequest

        async def run(**args):
            return await app.call(job, **args)

        args = TransferRequest.model_validate(params)
        answer = await transfer(FILE_TRANSFER_JOBS[job], client=client, job=run if app else None, **args.model_dump())
        return {"success": True, "answer": answer, "metadata": {}}

    @classmethod
    def cli_render(cls, job, result, options):
        if options.json or options.output:
            return False
        import sys

        from .utils.execution import execution_data

        data = execution_data(result.get("metadata", {}))
        if not data:
            return False
        sys.stdout.write(data.get("stdout", ""))
        sys.stderr.write(data.get("stderr", ""))
        if data["exit_code"]:
            raise SystemExit(data["exit_code"])
        return True

    @classmethod
    def mcp_enabled(cls, full_name: str) -> bool:
        return full_name not in FILE_TRANSFER_JOBS

    def mcp_result(self, job, response):
        name = job.full_name
        if name not in {"file-system.view_image", "file-system.shell", "file-system.python"}:
            return None
        from fastmcp.tools import ToolResult
        from mcp.types import TextContent

        from .core.job_scope import tool_content
        from .utils.mcp import image_content

        text, images = tool_content(response, "image" if name.endswith(".view_image") else "auto")
        blocks = [] if text is None else [TextContent(type="text", text=text)]
        blocks.extend(image_content(image) for image in images)
        return ToolResult(content=blocks, is_error=not response.success)

    async def http_response(self, job, request, caller):
        if job.full_name in FILE_TRANSFER_JOBS:
            from reme.plugins.file_system.http import transfer_response

            return await transfer_response(self, job, request, caller)
        return None
