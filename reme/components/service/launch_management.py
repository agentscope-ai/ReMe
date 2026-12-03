"""HTTP launch configuration and restart operations for a supervised ReMe application."""

import os
import socket
from collections.abc import Awaitable, Callable
from typing import get_args
from uuid import uuid4

from fastapi import Header, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.routing import Route
from pydantic import ValidationError
from yaml import YAMLError

from ...config.config_parser import resolve_app_config
from ...constants import REME_API_TOKEN, REME_DEFAULT_HOST, REME_DEFAULT_PORT
from ...enumeration import ComponentEnum
from ...plugin import resolve_plugin_runtime
from ...schema import ApplicationConfig, Response
from ...schema.launch import LaunchArgs, LAUNCH_ENV_FIELDS, is_public_url

_LAUNCH_ENDPOINTS = {"get_launch_config", "restart_service"}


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

    def __init__(self, launch, baseline, sources, dotenv, run_id=None):
        self.launch = LaunchArgs.model_validate(launch).model_dump()
        self.baseline = baseline
        self.sources = sources
        self.dotenv = dotenv
        self.config, self.listener = self.resolve(launch)
        self.run_id = run_id or uuid4().hex
        self.pending = None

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
        if _LAUNCH_ENDPOINTS.intersection(typed.jobs) or getattr(service, "mcp_path", "").strip("/") in (
            _LAUNCH_ENDPOINTS | {"health_check"}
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
        steps = (step for job in typed.jobs.values() if job.enabled for step in (*job.init_steps, *job.steps))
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

    def _prepare(self, args: LaunchArgs, expected: str | None):
        if self.pending is not None or (expected is not None and expected != self.run_id):
            raise HTTPException(409, "Reload the current launch before restarting")
        try:
            launch = {"cli_args": args.cli_args, "env": args.resolve_env(self.launch["env"])}
            config, listener = self.resolve(launch)
            if listener != self.listener:
                # The current worker can still own this port when only the host changes.
                port = listener["port"] if listener["port"] != self.listener["port"] else 0
                _check_bind_address(listener["host"], port)
        except _LaunchInputError as error:
            raise HTTPException(400, str(error)) from None
        except ValidationError:
            raise HTTPException(422, "Invalid launch parameters") from None
        except (ValueError, TypeError, OSError, ImportError, YAMLError):
            # Config and plugin errors can include values expanded from the cold environment.
            raise HTTPException(400, "Invalid launch configuration or listener") from None
        next_run = uuid4().hex
        self.pending = (launch, {"service": listener, "plugins": config.get("plugins", [])}, next_run)
        return Response(answer={"accepted": True, "run_id": next_run, **listener})

    def register(self, service, handoff: Callable[[dict, dict, str], Awaitable[None]]):
        """Register the launch endpoints on the HTTP service."""
        api = service.service
        owner = self

        async def ready(request: Request):
            # A browser on the previous port knows the acknowledged run ID but cannot
            # send credentials to a new origin. Only a fully started worker can reply.
            if request.headers.get("if-match") != self.run_id:
                raise HTTPException(412, "Worker does not match the requested run")
            return JSONResponse({"run_id": self.run_id}, headers={"Cache-Control": "no-store"})

        service.add_public_route(Route("/health_check", endpoint=ready, methods=["GET"]))

        class AcceptedRestart(JSONResponse):
            """Deliver the acknowledgement before handing the launch to the parent."""

            async def __call__(self, scope, receive, send):
                try:
                    await super().__call__(scope, receive, send)
                    await handoff(*owner.pending)
                except BaseException:
                    owner.pending = None
                    raise

        @api.post("/get_launch_config")
        async def get_launch_config():
            result = self.describe()
            return JSONResponse(result.model_dump(), headers={"Cache-Control": "no-store"})

        @api.post("/restart_service", status_code=202, response_model=Response)
        async def restart_service(args: LaunchArgs, if_match: str | None = Header(default=None, alias="If-Match")):
            result = self._prepare(args, if_match)
            return AcceptedRestart(result.model_dump(), status_code=202)

        @api.exception_handler(RequestValidationError)
        async def validation_error(request: Request, error: RequestValidationError):
            if request.scope.get("endpoint") is restart_service:
                return JSONResponse({"detail": "Invalid launch parameters"}, status_code=422)
            return await request_validation_exception_handler(request, error)
