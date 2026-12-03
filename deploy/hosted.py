"""Shared read-only preview, privacy checks and supervised workspace for hosted ReMe."""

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
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.gzip import GZipMiddleware
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
PORT = 7860
SPACE_ID = re.compile(r"[\w-][\w.-]*/[\w-][\w.-]*", re.ASCII)


def private_space(url, response):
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
    if url.startswith("https://huggingface.co/"):
        return response.status_code == 401 and response.headers.get("www-authenticate", "").startswith(
            'Bearer realm="Authentication required"',
        )
    if response.status_code == 404:
        data = response.json()
        return isinstance(data, dict) and data.get("code") == "ResourceNotFound"
    return False


def gateway_denies(origin, response):
    """The public release probe always returns 200 on our app. Require an independent edge denial."""
    if response.is_redirect:
        login = urlsplit(response.headers.get("location", ""))
        return (
            login.scheme == "https"
            and login.hostname in {"huggingface.co", "modelscope.cn", "www.modelscope.cn"}
            and ("/login" in login.path or "/oauth/" in login.path)
        )
    if response.status_code in {401, 403}:
        # ModelScope also returns 403 to a non-browser on a public web domain.
        if origin.endswith(".ms.show") and "10010101007" in response.text:
            return False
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
            if origin.endswith(".ms.show"):
                slug = urlsplit(origin).hostname.removesuffix(".ms.show")
                checks.append(client.get(f"https://studio-{slug}.api-inference.modelscope.net/reme-release"))
            responses = await asyncio.gather(*checks, return_exceptions=True)
            return (
                all(isinstance(response, httpx.Response) for response in responses)
                and private_space(catalog, responses[0])
                and gateway_denies(origin, responses[1])
                and (len(responses) == 2 or responses[2].status_code in {401, 403})
            )
    except (httpx.HTTPError, ValueError):
        return False


def setup_guide(catalog, needs_key):
    """Show the next step for this installation."""
    action = ""
    if catalog.startswith("https://modelscope.cn/"):
        language = "zh-CN"
        title = "添加密钥，启动 Remy" if needs_key else "复制空间，开始使用 Remy"
        guide = "在此副本的密钥中添加 <code>LLM_API_KEY</code>，然后重启副本。"
        if not needs_key:
            studio = escape(catalog.replace("/openapi/v1/", "/"), quote=True)
            guide = (
                f'在<a href="{studio}" target="_blank" rel="noopener noreferrer">魔搭创空间页面</a>'
                "右上角点击<strong>「复制」</strong>，选择<strong>「非公开」</strong>和免费 CPU。"
                "在副本的密钥中添加 <code>LLM_API_KEY</code>，重启后即可聊天。"
            )
    else:
        language = "en"
        title = "Connect your model to start chatting" if needs_key else "Start your own ReMe workspace"
        guide = "Add <code>LLM_API_KEY</code> in this copy’s Secrets, then restart it."
        if not needs_key:
            guide = (
                "Duplicate the Space as <strong>Private</strong>. Add <code>LLM_API_KEY</code> "
                "in your copy’s Secrets, then restart to chat."
            )
            if catalog.startswith("https://huggingface.co/"):
                studio = escape(catalog.replace("/api/", "/"), quote=True)
                action = (
                    f'<a class="reme-action" href="{studio}?duplicate=true" '
                    'target="_blank" rel="noopener noreferrer">Duplicate this Space</a>'
                )

    return (
        f'<section class="reme-guide" lang="{language}" tabindex="-1" aria-labelledby="setup-heading">'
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
        directory = HERE.parent / "reme_studio/web/dist-static"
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


def report_ready(api, fingerprint):
    """Report the serving bundle only after application startup completes."""
    startup = api.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with startup(application) as state:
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


def mount_private(service, target, mount):
    """Keep Studio, management routes and jobs under the platform's privacy boundary."""
    catalog, origin, _ = target
    route, fingerprint = release_route()
    service.add_public_route(route)
    api = service.service
    if mount:
        mount(api)
    function = os.getenv("FC_FUNCTION_NAME") if origin.endswith(".ms.show") else None
    region = os.getenv("FC_REGION")
    gateway_host = urlsplit(origin).hostname
    report_ready(api, fingerprint)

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


def private_server(inputs, baseline, restart, *, target, mount=None):
    """Use the same supervised HTTP worker and restart protocol as local Studio."""
    from reme.components.service.launch_management import LaunchManagement
    from reme.daemon.worker import managed_server

    if not target:
        raise RuntimeError("Missing Space identity")
    _, origin, directory = target
    origins = [origin]
    if origin.endswith(".ms.show"):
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
                "workspace_dir": directory,
                "log_to_file": False,
                **launch["cli_args"],
            }
            if args["config"] == "proactive":
                args["config"] = str(HERE / "reme.yaml")
            service = args.get("service", {})
            if not isinstance(service, dict) or any(service.get(k, v) != v for k, v in listener.items()):
                raise ValueError("The Space manages its HTTP listener and Studio URL")
            args["service"] = {**service, **listener}
            return super().resolve({**launch, "cli_args": args})

    manager = SpaceLaunch(
        inputs["launch"],
        baseline,
        inputs["sources"],
        inputs["dotenv"],
        inputs["run_id"],
    )
    return managed_server(
        manager,
        inputs["token"],
        restart,
        mount=lambda service: mount_private(service, target, mount),
        access_log=False,
        log_level="warning",
    )


def serve(target, *, template, mount=None, prepare=None):
    """Start the public template directly, or the private Studio under its package versions."""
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
