"""Read-only preview, privacy checks and supervised ReMe worker on Hugging Face."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import hashlib
from html import escape
import json
import mimetypes
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit
from zipfile import ZipFile

import httpx
import uvicorn
from fastapi import FastAPI
from starlette.datastructures import MutableHeaders
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

if __package__:
    from ..workspace_runtime import configure_recovery, restore_workspace, serve_writer, supervise_backup
    from ..workspace_runtime import validate_workspace
else:
    from workspace_runtime import configure_recovery, restore_workspace, serve_writer, supervise_backup
    from workspace_runtime import validate_workspace


HERE = Path(__file__).resolve().parent
PORT = 7860
SPACE_ID = re.compile(r"[\w-][\w.-]*/[\w-][\w.-]*", re.ASCII)


def snapshot_store():
    """Use a separate runtime credential for workspace backups."""
    if __package__:
        from .bucket_snapshots import BucketSnapshotStore
    else:
        from bucket_snapshots import BucketSnapshotStore

    return BucketSnapshotStore(os.getenv("REME_HF_BUCKET", ""), os.getenv("REME_HF_BUCKET_TOKEN", ""))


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
    return response.status_code == 401 and response.headers.get("www-authenticate", "").startswith(
        'Bearer realm="Authentication required"',
    )


def gateway_denies(origin, response):
    """The public release probe always returns 200 on our app. Require an independent edge denial."""
    if response.is_redirect:
        login = urlsplit(response.headers.get("location", ""))
        return (
            login.scheme == "https"
            and login.hostname == "huggingface.co"
            and ("/login" in login.path or "/oauth/" in login.path)
        )
    if response.status_code in {401, 403}:
        return True
    # HF deliberately masks private apps with its own 404 page.
    return origin.endswith(".hf.space") and response.status_code == 404 and "huggingface.co" in response.text


async def verify_private(catalog, origin):
    """Check the catalog and every anonymous ingress concurrently for this request."""
    browser = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/html",
        "Sec-Fetch-Mode": "navigate",
    }
    try:
        async with httpx.AsyncClient(timeout=5, headers={"Cache-Control": "no-cache"}) as client:
            checks = [
                client.get(catalog),
                client.get(origin + "/reme-release", headers=browser),
            ]
            responses = await asyncio.gather(*checks, return_exceptions=True)
            return (
                all(isinstance(response, httpx.Response) for response in responses)
                and private_space(responses[0])
                and gateway_denies(origin, responses[1])
            )
    except (httpx.HTTPError, ValueError):
        return False


def setup_guide(catalog, needs_key):
    """Show the next step for this installation."""
    title = "Connect your model to start chatting" if needs_key else "Start your own ReMe workspace"
    guide = (
        "Add <code>LLM_API_KEY</code> and <code>REME_HF_BUCKET_TOKEN</code> to Secrets. "
        "Set <code>REME_HF_BUCKET</code> to your private Bucket ID, then restart the Space."
    )
    action = ""
    if not needs_key:
        studio = escape(catalog.replace("/api/", "/"), quote=True)
        guide = "Duplicate the Space as <strong>Private</strong> and select ZeroGPU. " + guide
        action = (
            f'<a class="reme-action" href="{studio}?duplicate=true" '
            'target="_blank" rel="noopener noreferrer">Duplicate this Space</a>'
        )

    return (
        '<section class="reme-guide" lang="en" tabindex="-1" aria-labelledby="setup-heading">'
        f'<h1 id="setup-heading">{title}</h1><p>{guide}</p>{action}</section>'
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


def public_app(catalog, *, needs_key=False, mount=None):
    """Render the public preview without creating a workspace or registering ReMe jobs."""
    route, fingerprint = release_route()
    routes = preview_routes(catalog, needs_key)
    api = FastAPI(routes=[route, *routes])
    api.add_middleware(GZipMiddleware, minimum_size=1024)
    if mount:
        api.add_route("/studio-preview", routes[0].endpoint, methods=["GET"])
        mount(api, preview=True)
    report_ready(api, fingerprint)
    return api


def mount_private(service, target, mount, *, on_ready=None):
    """Keep Studio, management routes and jobs under the platform's privacy boundary."""
    catalog, origin, _ = target
    route, fingerprint = release_route()
    service.add_public_route(route)
    api = service.service
    if mount:
        mount(api)
    report_ready(api, fingerprint, on_ready)

    def private_gateway(app):
        async def guard(scope, receive, send):
            probe = scope.get("method") == "GET" and scope.get("path") == "/reme-release"
            if scope["type"] == "lifespan" or probe:
                return await app(scope, receive, send)
            started = time.perf_counter()
            verified = await verify_private(catalog, origin)
            privacy_ms = (time.perf_counter() - started) * 1000

            async def timed_send(message):
                if message["type"] == "http.response.start":
                    MutableHeaders(scope=message).append("Server-Timing", f"reme_privacy;dur={privacy_ms:.1f}")
                await send(message)

            if verified:
                return await app(scope, receive, timed_send)
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            response = JSONResponse({"detail": "A private Space is required"}, status_code=403)
            return await response(scope, receive, timed_send)

        return guard

    api.add_middleware(private_gateway)


def private_server(inputs, baseline, restart, *, target, mount=None):
    """Use the same supervised HTTP worker and restart protocol as local Studio."""
    from reme.components.service.launch_management import LaunchManagement
    from reme.config import deep_merge_config
    from reme.config.config_parser import _read_config_file
    from reme.daemon.worker import managed_server
    from reme.schema.application_config import ApplicationConfig

    if not target:
        raise RuntimeError("Missing Space identity")
    _, origin, directory = target
    origins = [origin]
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
                "workspace_dir": directory,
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
            validate_workspace(ApplicationConfig.model_validate(config), Path(directory))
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
        on_ready = configure_recovery(app, Path(directory))

    return managed_server(
        manager,
        inputs["token"],
        restart,
        configure_app=configure,
        mount=lambda service: mount_private(service, target, mount, on_ready=on_ready),
        access_log=False,
        log_level="warning",
    )


def serve(target, *, template, mount=None, prepare=None):
    """Start the public template directly, or the private Studio under its package versions."""
    if sys.argv[1:2] == ["--workspace-writer"]:
        serve_writer(Path(target[2]), snapshot_store())
        return
    if sys.argv[1:2] == ["--worker"]:
        from reme.daemon.worker import main

        main(partial(private_server, target=target, mount=mount))
        return
    private = target is not None and asyncio.run(verify_private(target[0], target[1]))
    if private and os.getenv("LLM_API_KEY", "").strip():
        if prepare:
            prepare()
        from reme.daemon.supervisor import run_supervised

        inherited = {
            "LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            **os.environ,
        }
        inherited.pop("REME_HF_BUCKET_TOKEN", None)
        restore_workspace(Path(target[2]), snapshot_store())
        with supervise_backup(HERE / "app.py"):
            run_supervised(
                {"config": "proactive", "workspace_dir": target[2]},
                {"service": {"host": "0.0.0.0", "port": PORT}, "plugins": []},
                inherited,
                {},
                worker=(str(HERE / "app.py"), "--worker"),
            )
        return
    # HF puts its private Space signature in the URL. HTTP and WebSocket request logs include the query.
    uvicorn.run(
        public_app(target[0] if target else template, needs_key=private, mount=mount),
        host="0.0.0.0",
        port=PORT,
        access_log=False,
        log_level="warning",
    )
