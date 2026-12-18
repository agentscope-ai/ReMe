"""HTTP launch configuration and restart operations for a supervised ReMe application."""

import asyncio
import os
import socket
from typing import get_args
from uuid import uuid4

from pydantic import ValidationError
from yaml import YAMLError

from ..config import resolve_app_config
from ..constants import REME_API_TOKEN, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ..enumeration import ComponentEnum
from ..plugin import resolve_plugin_runtime
from ..schema import ApplicationConfig, Response
from ..schema.launch import LAUNCH_ENV_FIELDS, LaunchArgs, LaunchRejected, is_public_url
from ..services.http import HttpService
from ..utils.concurrency import complete_in_thread


class _LaunchInputError(ValueError):
    """A validation message that can be shown without exposing configuration values."""


def _check_workspace(config: ApplicationConfig) -> None:
    for path in config.workspace_directories:
        while not os.path.lexists(path) and path != path.parent:
            path = path.parent
        if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
            raise _LaunchInputError("The workspace directories must be writable")


def _check_model_effort(config: ApplicationConfig) -> None:
    for wrapper in config.components.get("agent_wrapper", {}).values():
        effort = getattr(wrapper, "effort", None)
        if effort is None:
            continue
        if wrapper.backend == "codex":
            from openai_codex.types import ReasoningEffort

            allowed = [level.value for level in ReasoningEffort]
        elif wrapper.backend == "claude_code":
            from claude_agent_sdk.types import EffortLevel

            allowed = get_args(EffortLevel)
        else:
            continue
        if effort not in allowed:
            raise _LaunchInputError(f"Supported {wrapper.backend} reasoning efforts: {', '.join(allowed)}")


def _check_bind_address(host: str, port: int) -> None:
    """Check a replacement port while the current worker can still reject the request."""
    try:
        for family, kind, protocol, _, address in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
            with socket.socket(family, kind, protocol) as probe:
                # Match asyncio servers on POSIX so recently released ports can be reused.
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(address)
    except OSError:
        raise ValueError("The requested HTTP listener is unavailable") from None


class LaunchManagement:
    """Hold one child's immutable inputs, environment provenance and restart handoff."""

    def __init__(self, launch, baseline, sources, dotenv, run_id=None, *, authenticated=False):
        self.launch = LaunchArgs.model_validate(launch).model_dump()
        self.baseline = baseline
        self.sources = sources
        self.dotenv = dotenv
        self.authenticated = authenticated
        self.config, self.listener = self.resolve(launch)
        self.run_id = run_id or uuid4().hex
        self.pending = None
        self._reservation = asyncio.Lock()

    @classmethod
    def from_worker(cls, inputs, baseline):
        """Keep the worker token out of the launch configuration."""
        return cls(
            inputs["launch"],
            baseline,
            inputs["sources"],
            inputs["dotenv"],
            inputs["run_id"],
            authenticated=bool(inputs["token"].strip()),
        )

    def application_config(self):
        """Include the private restart workflow only when assembling a managed worker."""
        from ..config.loader import managed_jobs

        return {**self.config, "jobs": {**self.config.get("jobs", {}), **managed_jobs()}}

    def resolve(self, launch):
        """Resolve a launch without modifying the running environment."""
        environment = {**self.baseline, **launch["env"]}
        forwarded = {key: environment[key] for key in (*self.dotenv, *LAUNCH_ENV_FIELDS) if key in environment}
        config = resolve_app_config(log_config=False, _environment=environment, **launch["cli_args"])
        config["environment"] = {**forwarded, **config.get("environment", {}), **launch["env"]}
        config["environment"].pop(REME_API_TOKEN, None)
        runtime = resolve_plugin_runtime(config, environment=environment)
        typed = ApplicationConfig.model_validate(runtime.config)
        _check_workspace(typed)
        _check_model_effort(typed)
        service = typed.service
        if service.backend != "http":
            raise ValueError("Managed launches require the HTTP service")
        if "restart_service" in typed.jobs or getattr(service, "mcp_path", None) in (
            "/restart_service",
            "/health_check",
        ):
            raise ValueError("Launch endpoint names are reserved")
        if any(getattr(service, key, None) for key in ("reload", "uds", "fd")) or getattr(service, "workers", 1) != 1:
            raise ValueError("Managed launches require one HTTP listener")
        host = getattr(service, "host", REME_DEFAULT_HOST)
        port = getattr(service, "port", REME_DEFAULT_PORT)
        if isinstance(port, str) and port.isascii() and port.isdigit():
            port = int(port)
            config.setdefault("service", {})["port"] = port
        if not isinstance(host, str) or not host.strip() or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid HTTP listener")
        HttpService.validate_launch(typed, authenticated=self.authenticated)
        steps = (step for job in typed.jobs.values() if job.enabled for step in job.all_steps)
        groups = [(ComponentEnum.JOB, typed.jobs.values()), (ComponentEnum.STEP, steps)]
        groups.extend((kind, items.values()) for kind, items in typed.components.items())
        for kind, items in groups:
            for item in items:
                if not runtime.registry.get(kind, item.backend):
                    raise ValueError(f"Unregistered {kind} backend: {item.backend}")
        return config, {"host": host, "port": port}

    def describe(self):
        """Return the current launch arguments and public environment metadata."""
        overrides = self.launch["env"]
        fields = {}
        for name, kind in LAUNCH_ENV_FIELDS.items():
            baseline = self.baseline.get(name)
            source = self.sources.get(name)
            value = overrides.get(name, baseline)
            field = {
                "default_set": bool(baseline),
                "type": kind,
                "is_set": bool(value),
                "source": "override" if name in overrides else source,
            }
            if kind != "secret":
                # An inherited URL may contain credentials. Its presence can still be reported.
                if kind == "url" and baseline and not is_public_url(baseline):
                    baseline = None
                field["value"] = overrides.get(name, baseline)
                field["default_value"] = baseline
            fields[name] = field
        public = {
            key: {"keep": True} if LAUNCH_ENV_FIELDS[key] == "secret" else value for key, value in overrides.items()
        }
        return Response(
            answer={"cli_args": self.launch["cli_args"], "env": public},
            metadata={
                "run_id": self.run_id,
                "listener": self.listener,
                "env_fields": fields,
            },
        )

    def prepare(self, args: LaunchArgs):
        try:
            launch = {"cli_args": args.cli_args, "env": args.resolve_env(self.launch["env"])}
            config, listener = self.resolve(launch)
            if listener != self.listener:
                # The current worker can still own this port when only the host changes.
                port = listener["port"] if listener["port"] != self.listener["port"] else 0
                _check_bind_address(listener["host"], port)
        except _LaunchInputError as error:
            raise LaunchRejected(400, str(error)) from None
        except ValidationError:
            raise LaunchRejected(422, "Invalid launch parameters") from None
        except (ValueError, TypeError, KeyError, OSError, ImportError, YAMLError):
            # Config and plugin errors can include values expanded from the cold environment.
            raise LaunchRejected(400, "Invalid launch configuration or listener") from None
        next_run = uuid4().hex
        settings = config.get("service", {})
        service = {**listener, **{key: settings[key] for key in ("cli_aliases", "mcp_path") if key in settings}}
        return launch, {"service": service, "plugins": config.get("plugins", [])}, next_run

    async def reserve(self, args, expected):
        """Validate and reserve a single replacement for this worker."""
        async with self._reservation:
            if self.pending is not None or (expected is not None and expected != self.run_id):
                raise LaunchRejected(409, "Reload the current launch before restarting")
            candidate = await complete_in_thread(self.prepare, args)
            _, connection, run_id = candidate
            self.pending = candidate
            listener = connection["service"]
            return {"accepted": True, "run_id": run_id, "host": listener["host"], "port": listener["port"]}

    async def acknowledge(self, run_id, handoff):
        if self.pending is None or self.pending[2] != run_id:
            raise LaunchRejected(409, "Restart reservation is no longer active")
        await handoff(*self.pending)

    def cancel(self, run_id):
        """A delayed disconnect cannot release a later reservation."""
        if self.pending is not None and self.pending[2] == run_id:
            self.pending = None
