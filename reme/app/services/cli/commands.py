"""Use local control for deployments and the same Job route for all remote calls."""

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

from pydantic import ValidationError

from ...config import ServiceConfig, parse
from ...config.environment import LaunchEnvironment
from ...config.loader import expand_environment, locate, plugin_names, service_settings
from ...core import Caller, Paths
from ...schema import FlowError, Workspace
from .output import save_output


def split_call(args, kind):
    for i, word in enumerate(args):
        if "=" not in word and word.strip():
            return parse(args[:i], deployment=True), word, parse(args[i + 1 :])
    raise FlowError("invalid_request", f"missing {kind.lower()} name")


async def daemon(cls, action, config, params):
    from ...daemon.channel import send

    if action not in {"status", "restart", "stop"}:
        raise FlowError("invalid_request", "daemon status | restart | stop")
    try:
        settings = locate(cls, config)
    except (FlowError, ValueError, OSError):
        if action != "status":
            raise
        settings = config
    location = cls.config_model.workspace_location(settings.get("workspace", {}))
    workspace = Workspace.model_validate(expand_environment(location, "workspace"))
    paths = Paths.resolve(cls.app_name, workspace)
    if not paths.socket.exists():
        raise FlowError("daemon_unavailable")
    return await send(json.loads(paths.socket.read_text()), "local", request=dict(action=action, **params))


def stdin_field(cls, command, params, options):
    field = options.stdin or cls.stdin_field(command, params)
    if not field or (not options.stdin and (field in params or sys.stdin.isatty())):
        return
    if field in params:
        raise FlowError("invalid_request", f"duplicate input {field}")
    limit = 32 * 1024 * 1024
    stream = getattr(sys.stdin, "buffer", sys.stdin)
    raw = stream.read(limit + 1)
    if isinstance(raw, str):
        raw = raw.encode()
    if len(raw) > limit:
        raise FlowError("invalid_request", "stdin exceeds 32 MiB")
    if not raw:
        if options.stdin:
            raise FlowError("invalid_request", "empty stdin")
        return
    data = raw.decode("utf-8")
    params[field] = data


async def consume(chunks):
    async for chunk in chunks:
        if chunk.event == "done":
            return chunk.data.model_dump(mode="json")
        print(json.dumps(chunk.data, ensure_ascii=False), file=sys.stderr, flush=True)
    raise FlowError("incomplete_stream")


async def remote(client, command, params, stream):
    async with client.stream(
        "POST",
        "/jobs/" + command,
        json=params,
        headers={"Accept": "text/event-stream" if stream else "application/json"},
    ) as response:
        if not response.is_success:
            try:
                data = json.loads(await response.aread())
            except ValueError:
                data = None
            if isinstance(data, dict) and data.get("success") is False:
                return data
            raise FlowError("http_error", f"HTTP {response.status_code}")
        if "text/event-stream" in response.headers.get("content-type", ""):
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    item = json.loads(line[6:])
                    if item["event"] == "done":
                        return item["data"]
                    print(json.dumps(item["data"], ensure_ascii=False), file=sys.stderr, flush=True)
            raise FlowError("incomplete_stream")
        return json.loads(await response.aread())


async def dispatch(cls, job, params, options, *, app=None, client=None):
    """Resolve the destination before reading any input owned by the client."""
    target = job
    local = {field for name, fields in cls.cli_local_fields.items() if name.endswith("." + job) for field in fields}
    if app is not None:
        visible = app.job_manager.get_visible(job, app.scope)
        if not visible:
            raise FlowError("not_found")
        target = visible.full_name
    elif "." not in job and (local or options.stdin or (cls.stdin_field(job, params) and not sys.stdin.isatty())):
        info = await remote(client, "builtin.help", {"name": job}, False)
        if not info["success"]:
            return info
        answer = info.get("answer")
        target = answer.get("name") if isinstance(answer, dict) else None
        if not isinstance(target, str) or not re.fullmatch(r"(?:[\w-]+\.)+" + re.escape(job), target):
            raise FlowError("not_found", f"Cannot identify {job}. Use a fully qualified job name.")

    # An explicitly qualified Job may define its own arguments with the same names.
    if "." not in job:
        reserved = local.difference(cls.cli_local_fields.get(target, ()))
        if reserved.intersection(params) or options.stdin in reserved:
            raise FlowError("invalid_request", f"Client-only input for {job}. Use a fully qualified job name.")
    stdin_field(cls, target, params, options)
    custom = await cls.cli_transfer(target, params, app=app, client=client)
    if custom is not None:
        return custom
    if app is None:
        return await remote(client, target, params, options.stream)
    if options.stream:
        return await consume(app.stream(target, **params))
    return (await app.call(target, **params)).model_dump(mode="json")


async def invoke(cls, job, params, options, config):
    if config is not None:
        async with cls(lazy_components=True, runtime_plan=cls.plan(config), scope=Caller(protocol="cli")) as app:
            return await dispatch(cls, job, params, options, app=app)
    import httpx

    try:
        return await invoke_remote(cls, job, params, options)
    except httpx.HTTPError as exc:
        raise FlowError("transport_error", f"HTTP request failed ({type(exc).__name__})") from None


async def invoke_remote(cls, job, params, options):
    import httpx

    env = cls.env_prefix()
    service = service_settings(cls, locate(cls, {}))
    svc = ServiceConfig.model_validate(expand_environment(service, "service"))
    base = options.url or os.getenv(env + "_URL")
    if not base:
        try:
            base = (await daemon(cls, "status", {}, {})).get("url")
        except (OSError, FlowError):
            pass
    token = os.getenv(svc.token_env)
    headers = {"Authorization": "Bearer " + token} if token else {}
    async with httpx.AsyncClient(base_url=base or svc.client_url, headers=headers, timeout=60) as client:
        return await dispatch(cls, job, params, options, client=client)


async def cli(cls, argv):
    command, *args = argv or ["help"]
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--output", type=Path)
    for key in ("path", "url", "stdin"):
        parser.add_argument("--" + key)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--json", action="store_true")
    options, args = parser.parse_known_args(args)
    if command == "daemon":
        if not args:
            raise FlowError("invalid_request", "daemon status | restart | stop")
        params = parse(args[1:])
        settings = {k: params.pop(k) for k in ("workspace", "config") if k in params}
        with LaunchEnvironment(options.env_file).applied():
            return await daemon(cls, args[0], settings, params)
    if command == "plugin":
        from ...plugin import PluginManager, read_manifest
        from ...plugin.discovery import plugin_source

        if not args or args[0] != "list":
            raise FlowError("invalid_request", "plugin list [name=...]")
        config = parse(args[1:])
        name = config.pop("name", None)
        plugins = PluginManager(None, cls.plugin_group())
        with LaunchEnvironment(options.env_file).applied():
            selected = plugin_names(expand_environment(locate(cls, config)["plugins"], "plugins"))
        if name:
            entry = plugins.entry(name)
            return dict(name=name, selected=name in selected, manifest=read_manifest(entry), **plugin_source(entry))
        return [
            dict(name=n, selected=n in selected, **plugin_source(e))
            for n, entries in sorted(plugins.entries.items())
            for e in entries
        ]
    environment = LaunchEnvironment(options.env_file)
    with environment.applied():
        if command == "task":
            from ...daemon.task_process import run_local
            from ...task import TaskCatalog

            config, name, params = split_call(args, "Task")
            plan = cls.plan(config, task_only=True)
            catalog = TaskCatalog(plan.registry, cls.task_sequences(plan.registry))
            if name == "help":
                entries = catalog.commands()
                if "name" in params:
                    if params["name"] not in entries:
                        raise FlowError("not_found")
                    return entries[params["name"]]
                return list(entries.values())
            values = environment.resolve()
            if name in catalog.sequences:
                return [await run_local(cls, plan, task, params, values) for task in catalog.sequence(name, params)]
            return await run_local(cls, plan, name, params, values)
        if command in {"config", "start"}:
            action = ""
            if command == "config":
                if not args or args[0] not in {"check", "explain"}:
                    raise FlowError("invalid_request", "config check | explain")
                action, *args = args
            config = parse(args, deployment=True)
            plan = cls.plan(config, managed=True, source="CLI")
            if command == "start":
                from ...daemon import Supervisor

                supervisor = Supervisor(cls, plan, environment=environment, cli_args=config)
                if cls.logo:
                    print(cls.logo, file=sys.stderr)
                await supervisor.run()
                return None
            from ..auth import service_tokens

            service_tokens(plan.config, environment.resolve())
            return {"valid": True, "instance": plan.paths.instance} if action == "check" else plan.explain(options.path)
        if command == "run":
            config, job, params = split_call(args, "Job")
        else:
            config, job, params = None, command, parse(args)
        result = await invoke(cls, job, params, options, config)
        if cls.cli_render(job, result, options):
            return None
        if options.output is not None and result["success"]:

            async def write(_):
                return result

            await save_output(options.output, write)
            print(f"Saved {options.output}", file=sys.stderr)
        if options.json or not result["success"]:
            return result
        if not options.output:
            answer = result["answer"]
            print(answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False, indent=2))
        return None


def run_cli(cls):
    try:
        result = asyncio.run(cli(cls, sys.argv[1:]))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_url=False, include_context=False):
            print(".".join(map(str, error["loc"])), error["type"], file=sys.stderr)
        raise SystemExit(1) from None
    except (FlowError, ValueError, OSError) as exc:
        print("ERROR", exc, file=sys.stderr)
        raise SystemExit(1) from None
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if isinstance(result, dict) and result.get("success") is False:
            raise SystemExit(1)
