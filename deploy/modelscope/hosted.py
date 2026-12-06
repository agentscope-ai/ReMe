"""Read-only preview, privacy checks and supervised ReMe worker on ModelScope."""

import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
from functools import partial
import hashlib
from html import escape
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Event, Thread
import time
from urllib.parse import urlsplit
from zipfile import ZipFile

import httpx
import uvicorn
from fastapi import FastAPI
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

if __package__:
    from .workspace_snapshots import CODEX_HOME, WorkspaceSnapshots, recovery_plan, require_ossfs, restored_threads
else:
    from workspace_snapshots import CODEX_HOME, WorkspaceSnapshots, recovery_plan, require_ossfs, restored_threads

HERE = Path(__file__).resolve().parent
PORT = 7860
SPACE_ID = re.compile(r"[\w-][\w.-]*/[\w-][\w.-]*", re.ASCII)
WORKSPACE = Path("/tmp/reme-runtime/workspace")
_LOGGER = logging.getLogger(__name__)


def private_space(response):
    """Interpret the anonymous catalog response for the platform-assigned, running repository."""
    if response.status_code == 200:
        data = response.json()
        info = data.get("data", data) if isinstance(data, dict) else None
        return (
            isinstance(info, dict)
            and info.get("private") is True
            and not info.get("protected")
            and info.get("visibility", "private") == "private"
        )
    if response.status_code == 404:
        data = response.json()
        return isinstance(data, dict) and data.get("code") == "ResourceNotFound"
    return False


def gateway_denies(response):
    """The public release probe always returns 200 on our app. Require an independent edge denial."""
    if response.is_redirect:
        login = urlsplit(response.headers.get("location", ""))
        return (
            login.scheme == "https"
            and login.hostname in {"modelscope.cn", "www.modelscope.cn"}
            and ("/login" in login.path or "/oauth/" in login.path)
        )
    if response.status_code in {401, 403}:
        # ModelScope also returns 403 to a non-browser on a public web domain.
        if "10010101007" in response.text:
            return False
        return True
    return False


async def omit_privacy_cookies(request):
    """Every probe must reach the gateway without credentials."""
    request.headers.pop("cookie", None)


def privacy_client():
    """Reuse anonymous probe connections for the worker's lifetime."""
    return httpx.AsyncClient(
        timeout=5,
        headers={"Cache-Control": "no-cache"},
        event_hooks={"request": [omit_privacy_cookies]},
    )


async def probe_privacy(client, url, *, headers=None):
    """Retry a temporary gateway failure without retrying an access decision."""
    try:
        response = await client.get(url, headers=headers)
        if response.status_code not in {429, 502, 503, 504}:
            return response
    except httpx.TransportError:
        pass
    return await client.get(url, headers=headers)


async def verify_private(catalog, origin, *, client=None):
    """Check the catalog and every anonymous ingress concurrently for this request."""
    if client is None:
        async with privacy_client() as client:
            return await verify_private(catalog, origin, client=client)
    browser = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/html",
        "Sec-Fetch-Mode": "navigate",
    }
    slug = urlsplit(origin).hostname.removesuffix(".ms.show")
    catalog_result, web_result, api_result = await asyncio.gather(
        probe_privacy(client, catalog),
        probe_privacy(client, origin + "/reme-release", headers=browser),
        probe_privacy(client, f"https://studio-{slug}.api-inference.modelscope.net/reme-release"),
        return_exceptions=True,
    )
    try:
        return (
            all(isinstance(result, httpx.Response) for result in (catalog_result, web_result, api_result))
            and private_space(catalog_result)
            and gateway_denies(web_result)
            and api_result.status_code in {401, 403}
        )
    except ValueError:
        return False


def setup_guide(catalog, needs_key):
    """Show the next step for this installation."""
    title = "Connect your model to start chatting" if needs_key else "Start your own ReMe workspace"
    guide = "Add <code>LLM_API_KEY</code> to your copy’s Secrets, then restart it."
    if not needs_key:
        studio = escape(catalog.replace("/openapi/v1/", "/"), quote=True)
        guide = (
            f'On the <a href="{studio}" target="_blank" rel="noopener noreferrer">ModelScope Studio page</a>, '
            "select <strong>Duplicate</strong>, choose <strong>Private</strong> and select free CPU. " + guide
        )
    return (
        '<section class="reme-guide" lang="en" tabindex="-1" aria-labelledby="setup-heading">'
        f'<h1 id="setup-heading">{title}</h1><p>{guide}</p></section>'
    )


def preview_routes(catalog, needs_key):
    """Serve the compiled React preview and its static assets without starting a ReMe workspace."""
    marker = HERE / "reme-space.json"
    if marker.is_file():
        version = json.loads(marker.read_bytes())["version"]
        with ZipFile(HERE / f"reme_studio-{version}-py3-none-any.whl") as wheel:
            prefix = "reme_studio/static/"
            assets = {
                name.removeprefix(prefix): wheel.read(name)
                for name in wheel.namelist()
                if name == prefix + "space-preview.html" or name.startswith(prefix + "assets/")
            }
    else:
        directory = HERE.parents[1] / "reme_studio/web/dist-static"
        assets = {f"assets/{p.name}": p.read_bytes() for p in (directory / "assets").glob("*") if p.is_file()}
        assets["space-preview.html"] = (directory / "space-preview.html").read_bytes()

    guide = setup_guide(catalog, needs_key)
    html = assets.pop("space-preview.html").decode().replace("<!--space-setup-->", guide)

    async def homepage(_request):
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    async def asset(request):
        path = request.url.path.lstrip("/")
        return Response(assets[path], media_type=mimetypes.guess_type(path)[0])

    return [Route("/", homepage), *(Route(f"/{name}", asset) for name in assets)]


def release_route():
    """Expose the bundle fingerprint for deployment and anonymous gateway checks."""
    marker = HERE / "reme-space.json"
    fingerprint = hashlib.sha256(marker.read_bytes()).hexdigest() if marker.exists() else "development"

    async def release(_request):
        return PlainTextResponse(fingerprint, headers={"Cache-Control": "no-store"})

    return Route("/reme-release", release, methods=["GET"]), fingerprint


def report_ready(api, fingerprint, on_ready=None):
    """Report the serving bundle only after application startup completes."""
    startup = api.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with startup(application) as state:
            if on_ready is not None:
                on_ready()
            print(f"ReMe Space ready {int(time.time())} {fingerprint}", flush=True)
            yield state

    api.router.lifespan_context = lifespan


def public_app(catalog, *, needs_key=False):
    """Render the public preview without creating a workspace or registering ReMe jobs."""
    route, fingerprint = release_route()
    routes = preview_routes(catalog, needs_key)
    api = FastAPI(routes=[route, *routes])
    api.add_middleware(GZipMiddleware, minimum_size=1024)
    report_ready(api, fingerprint)
    return api


def mount_private(service, target, *, on_ready=None):
    """Keep Studio, management routes and jobs under the platform's privacy boundary."""
    catalog, origin, _ = target
    route, fingerprint = release_route()
    service.add_public_route(route)
    api = service.service
    function = os.getenv("FC_FUNCTION_NAME")
    region = os.getenv("FC_REGION")
    gateway_host = urlsplit(origin).hostname
    startup = api.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with privacy_client() as client, startup(application) as state:
            application.state.privacy_client = client
            yield state

    api.router.lifespan_context = lifespan
    report_ready(api, fingerprint, on_ready)

    def private_gateway(app):
        async def guard(scope, receive, send):
            probe = scope.get("method") == "GET" and scope.get("path") == "/reme-release"
            if scope["type"] == "lifespan" or probe:
                return await app(scope, receive, send)
            started = time.perf_counter()
            verified = await verify_private(catalog, origin, client=api.state.privacy_client)
            privacy_ms = (time.perf_counter() - started) * 1000

            async def timed_send(message):
                if message["type"] == "http.response.start":
                    MutableHeaders(scope=message).append("Server-Timing", f"reme_privacy;dur={privacy_ms:.1f}")
                await send(message)

            if verified:
                if function and region:
                    headers = Headers(scope=scope)
                    # FC rotates the private ingress hostname on rebuild. It supplies the reserved function header.
                    hosts = headers.getlist("host")
                    if (
                        headers.getlist("x-fc-function-name") == [function]
                        and headers.getlist("x-forwarded-host") == [gateway_host]
                        and len(hosts) == 1
                        and re.fullmatch(r"[a-z0-9-]+\." + re.escape(region) + r"-vpc\.fcapp\.run", hosts[0])
                    ):
                        scope = {**scope, "headers": list(scope["headers"])}
                        MutableHeaders(scope=scope)["host"] = gateway_host
                return await app(scope, receive, timed_send)
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            response = JSONResponse({"detail": "A private Space is required"}, status_code=403)
            return await response(scope, receive, timed_send)

        return guard

    api.add_middleware(private_gateway)


def _codex_server(config):
    """Keep Codex's runtime files under the fixed local workspace."""
    names = {
        getattr(wrapper, "app_server", "default")
        for wrapper in config.components.get("agent_wrapper", {}).values()
        if wrapper.backend == "codex"
    }
    if not names:
        return None
    if len(names) != 1:
        raise ValueError("ModelScope requires one SDK server for its Codex wrappers")
    (name,) = names
    server = config.components.get("codex_app_server", {}).get(name)
    if server is None or server.backend != "sdk" or getattr(server, "codex_home", CODEX_HOME) != CODEX_HOME:
        raise ValueError("ModelScope requires the Codex SDK with codex_home=.codex")
    return name


def configure_recovery(app):
    """Schedule only local Codex index reconstruction, when cold restore produced a plan."""
    if not recovery_plan(WORKSPACE).is_file():
        return None
    from reme.components.codex_app_server import SdkCodexAppServer

    servers = app.context.components.get("codex_app_server", {})
    server = servers.get(_codex_server(app.config) or "default")
    if isinstance(server, SdkCodexAppServer) and server.session_path == WORKSPACE / CODEX_HOME:
        server.rebuild_history_on_start(restored_threads(WORKSPACE))
        return partial(recovery_plan(WORKSPACE).unlink, missing_ok=True)
    return None


def restore_workspace(backup):
    """Gate only a cold launch on OSSFS."""
    if not WORKSPACE.is_dir():
        require_ossfs(backup)
        WorkspaceSnapshots(WORKSPACE, backup).restore()


@contextmanager
def supervise_backup(backup):
    """Keep the backup process alive across HTTP worker restarts."""
    stop = Event()
    command = [sys.executable, str(HERE / "workspace_snapshots.py"), str(WORKSPACE), str(backup)]

    def watch():
        while not stop.is_set():
            try:
                # Popen's context manager waits without a shutdown timeout.
                process = subprocess.Popen(  # pylint: disable=consider-using-with
                    command,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError as exc:
                _LOGGER.warning("Cannot launch ModelScope workspace sync: %s", exc)
            else:
                while not stop.wait(0.25) and process.poll() is None:
                    pass
                if stop.is_set():
                    with suppress(ProcessLookupError):
                        process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            process.kill()
                        with suppress(subprocess.TimeoutExpired):
                            process.wait(timeout=1)
                    return
                _LOGGER.warning("ModelScope workspace sync exited with status %s", process.returncode)
            stop.wait(2)

    monitor = Thread(target=watch, name="modelscope-workspace-sync", daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stop.set()
        monitor.join(timeout=5)


def private_server(inputs, baseline, restart, *, target):
    """Use the same supervised HTTP worker and restart protocol as local Studio."""
    from reme.components.service.launch_management import LaunchManagement
    from reme.config import deep_merge_config
    from reme.config.config_parser import _read_config_file
    from reme.daemon.worker import managed_server
    from reme.schema.application_config import ApplicationConfig

    if not target:
        raise RuntimeError("Missing Space identity")
    _, origin, _ = target
    if not WORKSPACE.is_dir():
        raise RuntimeError("ModelScope workspace has not been initialized")
    origins = [origin]
    slug = urlsplit(origin).hostname.removesuffix(".ms.show")
    origins.append(f"https://studio-{slug}.api-inference.modelscope.net")
    listener = {
        "host": "0.0.0.0",
        "port": PORT,
        "public_origins": origins,
        "web_enabled": True,
    }

    class SpaceLaunch(LaunchManagement):
        """Keep the platform's listener and trusted domains fixed across restarts."""

        def resolve(self, launch):
            """Apply the Space defaults and validate its fixed HTTP settings."""
            args = {
                "config": "proactive",
                "workspace_dir": str(WORKSPACE),
                "log_to_file": False,
                **launch["cli_args"],
            }
            template = HERE / "reme.yaml"
            if args["config"] == "proactive":
                args["config"] = str(template)
            elif args["config"] in ("proactive_as", "proactive_cc"):
                hosted = _read_config_file(
                    template,
                    sections=frozenset({"jobs", "timezone"}),
                    environment={**self.baseline, **launch["env"]},
                )
                hosted.pop("extends", None)
                args = deep_merge_config(hosted, args)
            service = args.get("service", {})
            if not isinstance(service, dict) or any(service.get(k, v) != v for k, v in listener.items()):
                raise ValueError("The Space manages its HTTP listener and Studio URL")
            args["service"] = {**service, **listener}
            config, address = super().resolve({**launch, "cli_args": args})
            typed = ApplicationConfig.model_validate(config)
            if Path(typed.workspace_dir) != WORKSPACE or any(
                not path.resolve().is_relative_to(WORKSPACE) for path in typed.workspace_directories
            ):
                raise ValueError("ModelScope manages the local workspace path")
            _codex_server(typed)
            return config, address

    manager = SpaceLaunch(
        inputs["launch"],
        baseline,
        inputs["sources"],
        inputs["dotenv"],
        inputs["run_id"],
    )
    on_ready = None

    def configure(app):
        nonlocal on_ready
        on_ready = configure_recovery(app)

    return managed_server(
        manager,
        inputs["token"],
        restart,
        configure_app=configure,
        mount=lambda service: mount_private(service, target, on_ready=on_ready),
        access_log=False,
        log_level="warning",
    )


def serve(target, *, template):
    """Start the public template directly, or the private Studio under its package versions."""
    if sys.argv[1:2] == ["--worker"]:
        from reme.daemon.worker import main

        main(partial(private_server, target=target))
        return
    private = target is not None and asyncio.run(verify_private(target[0], target[1]))
    if private and os.getenv("LLM_API_KEY", "").strip():
        from reme.daemon.supervisor import run_supervised

        inherited = {
            "LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            **os.environ,
        }
        backup = Path(target[2]) / "workspace-snapshots"
        restore_workspace(backup)
        with supervise_backup(backup):
            run_supervised(
                {"config": "proactive", "workspace_dir": str(WORKSPACE)},
                {"service": {"host": "0.0.0.0", "port": PORT}, "plugins": []},
                inherited,
                {},
                worker=(str(HERE / "app.py"), "--worker"),
            )
        return
    uvicorn.run(
        public_app(target[0] if target else template, needs_key=private),
        host="0.0.0.0",
        port=PORT,
        access_log=False,
        log_level="warning",
    )
