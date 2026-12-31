"""Parse CLI arguments, dispatch commands, and render completed Job answers."""

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from ..config.environment import LaunchEnvironment
from ..config.loader import expand_environment, locate, service_settings
from ..core import Caller, Paths
from ..schema import FlowError, ServiceConfig, Workspace

__all__ = ["cli", "daemon", "parse", "run_cli", "split_call"]


def parse(values):
    root = {}
    for arg in values:
        k, sep, v = arg.partition("=")
        if not sep or not all(k.split(".")):
            raise ValueError(f"expected name=value: {k}")
        node = root
        *parents, key = k.split(".")
        for name in parents:
            node = node.setdefault(name, {})
            if not isinstance(node, dict):
                raise ValueError(f"conflicting argument: {k}")
        if key in node:
            raise ValueError(f"duplicate argument: {k}")
        try:
            node[key] = json.loads(v)
        except ValueError:
            node[key] = v
    return root


def split_call(args, kind):
    for i, word in enumerate(args):
        if "=" not in word and word.strip():
            return parse(args[:i]), word, parse(args[i + 1 :])
    raise FlowError("invalid_request", f"missing {kind.lower()} name")


def arguments(argv):
    command, *args = argv or ["help"]
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--output", type=Path)
    for key in ("path", "url", "stdin"):
        parser.add_argument("--" + key)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--json", action="store_true")
    options, args = parser.parse_known_args(args)
    return command, args, options


def progress(data):
    print(json.dumps(data, ensure_ascii=False), file=sys.stderr, flush=True)


def _text(answer):
    return answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False, indent=2)


def save_output(output, answer):
    path = output.expanduser()
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise FlowError("invalid_request", f"Expected a regular output file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / "result"
        temp.write_text(_text(answer), encoding="utf-8")
        temp.replace(path)
    print(f"Saved {output}", file=sys.stderr)


def render(cls, job, result, options):
    if cls.cli_render(job, result, options):
        return None
    if not result["success"]:
        return result
    if options.output is not None:
        save_output(options.output, result["answer"])
    if options.json:
        return result
    if options.output is None:
        print(_text(result["answer"]))
    return None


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
    params[field] = raw.decode("utf-8")


async def consume(chunks):
    async for chunk in chunks:
        if chunk.event == "done":
            return chunk.data.model_dump(mode="json")
        progress(chunk.model_dump(mode="json")["data"])
    raise FlowError("incomplete_stream")


async def dispatch(cls, job, params, options, *, app=None, client=None):
    """Resolve the destination before reading any input owned by the client."""
    if "." in job:
        raise FlowError("not_found", f"Expected a short Job name: {job}")
    target = job
    local = {field for name, fields in cls.cli_local_fields.items() if name.endswith("." + job) for field in fields}
    if app is not None:
        visible = app.job_manager.get_visible(job, app.scope)
        if not visible:
            raise FlowError("not_found")
        target = visible.full_name
    elif client is not None and (local or options.stdin or (cls.stdin_field(job, params) and not sys.stdin.isatty())):
        from ..components.service_client.http import request

        info = await request(client, "help", {"name": job})
        if not info.success:
            return info.model_dump(mode="json")
        answer = info.answer
        target = answer.get("full_name") if isinstance(answer, dict) and answer.get("name") == job else None
        if not isinstance(target, str) or not re.fullmatch(r"(?:[\w-]+\.)+" + re.escape(job), target):
            raise FlowError("not_found", f"Cannot identify the owner of {job}")

    reserved = local.difference(cls.cli_local_fields.get(target, ()))
    if reserved.intersection(params) or options.stdin in reserved:
        raise FlowError("invalid_request", f"Client-only input for {job}")
    stdin_field(cls, target, params, options)
    custom = await cls.cli_transfer(target, params, app=app, client=client)
    if custom is not None:
        return custom
    if app is not None:
        if options.stream:
            return await consume(app.stream(job, **params))
        result = await app.call(job, **params)
    else:
        from ..components.service_client.http import request, stream

        assert client is not None
        if options.stream:
            return await consume(stream(client, job, params))
        result = await request(client, job, params)
    return result.model_dump(mode="json")


async def invoke_local(cls, job, params, options, config):
    async with cls(lazy_components=True, runtime_plan=cls.plan(config), scope=Caller(protocol="cli")) as app:
        return await dispatch(cls, job, params, options, app=app)


async def invoke_remote(cls, job, params, options, base):
    import httpx

    service = service_settings(cls, locate(cls, {}))
    svc = ServiceConfig.model_validate(expand_environment(service, "service"))
    token = os.getenv(svc.token_env)
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        async with httpx.AsyncClient(base_url=base or svc.client_url, headers=headers, timeout=60) as client:
            return await dispatch(cls, job, params, options, client=client)
    except httpx.HTTPStatusError as exc:
        raise FlowError("http_error", f"HTTP {exc.response.status_code}") from None
    except httpx.HTTPError as exc:
        raise FlowError("transport_error", f"HTTP request failed ({type(exc).__name__})") from None


async def daemon(cls, action, config, params):
    from ..daemon.channel import send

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


def list_plugins(cls, args):
    from ..plugin import PluginManager, read_manifest
    from ..plugin.discovery import plugin_source

    if not args or args[0] != "list":
        raise FlowError("invalid_request", "plugin list [name=...]")
    config = parse(args[1:])
    name = config.pop("name", None)
    selected = locate(cls, config)["plugins"]
    plugins = PluginManager(None, cls.plugin_group())
    if name:
        entry = plugins.entry(name)
        return dict(name=name, selected=name in selected, manifest=read_manifest(entry), **plugin_source(entry))
    return [
        dict(name=n, selected=n in selected, **plugin_source(e))
        for n, entries in sorted(plugins.entries.items())
        for e in entries
    ]


async def run_task(cls, args, environment):
    from ..task.catalog import TaskCatalog

    config, name, params = split_call(args, "Task")
    plan = cls.plan(config, task_only=True)
    if name == "help":
        entries = TaskCatalog(plan.registry).commands()
        if "name" not in params:
            return list(entries.values())
        if params["name"] not in entries:
            raise FlowError("not_found")
        return entries[params["name"]]

    from ..daemon.task_process import run_local

    return await run_local(cls, plan, name, params, environment.resolve())


async def cli(cls, argv):
    command, args, options = arguments(argv)
    environment = LaunchEnvironment(options.env_file)
    with environment.applied():
        if command == "daemon":
            if not args:
                raise FlowError("invalid_request", "daemon status | restart | stop")
            params = parse(args[1:])
            settings = {k: params.pop(k) for k in ("workspace", "config") if k in params}
            return await daemon(cls, args[0], settings, params)
        if command == "plugin":
            return list_plugins(cls, args)
        if command == "task":
            return await run_task(cls, args, environment)
        if command in {"config", "start"}:
            action = ""
            if command == "config":
                if not args or args[0] not in {"check", "explain"}:
                    raise FlowError("invalid_request", "config check | explain")
                action, *args = args
            config = parse(args)
            plan = cls.plan(config, managed=True, source="CLI")
            if command == "start":
                from ..daemon.supervisor import Supervisor

                supervisor = Supervisor(cls, plan, environment=environment, cli_args=config)
                if cls.logo:
                    print(cls.logo, file=sys.stderr)
                await supervisor.run()
                return None
            from .auth import service_tokens

            service_tokens(plan.config, environment.resolve())
            return {"valid": True, "instance": plan.paths.instance} if action == "check" else plan.explain(options.path)
        if command == "run":
            config, job, params = split_call(args, "Job")
            result = await invoke_local(cls, job, params, options, config)
        else:
            job, params = command, parse(args)
            base = options.url or os.getenv(cls.env_prefix() + "_URL")
            if not base:
                try:
                    base = (await daemon(cls, "status", {}, {})).get("url")
                except (OSError, FlowError):
                    pass
            result = await invoke_remote(cls, job, params, options, base)
        return render(cls, job, result, options)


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
