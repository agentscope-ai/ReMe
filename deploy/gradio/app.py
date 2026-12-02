"""Gradio entry point for the ReMe template and its private copies."""

from contextlib import asynccontextmanager
import hashlib
from html import escape
import json
import mimetypes
import os
import re
import subprocess
import sys
import site
import tempfile
import time
import venv
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import gradio as gr
import httpx
import uvicorn
from fastapi import FastAPI
from starlette.middleware.gzip import GZipMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
PORT = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
SPACE_ID = re.compile(r"[\w-][\w.-]*/[\w-][\w.-]*", re.ASCII)


def instance():
    """Identify this checkout from its platform environment, independently of incoming requests."""
    hf = os.getenv("HF_SPACE_ID")
    if hf:
        host = os.getenv("HF_SPACE_HOST", "").split(",")[0].strip()
        # HF reserves the unprefixed identity even when an owner overrides the HF_SPACE_* variables.
        if os.getenv("SPACE_ID", hf) != hf or os.getenv("SPACE_HOST", host).split(",")[0].strip() != host:
            return None
        if SPACE_ID.fullmatch(hf) and re.fullmatch(r"[a-z0-9-]+\.hf\.space", host):
            volume = Path("/data")
            directory = (
                volume / "reme" if volume.is_dir() and os.access(volume, os.W_OK) else Path.home() / ".local/share/reme"
            )
            return (
                f"https://huggingface.co/api/spaces/{hf}",
                f"https://{host}",
                str(directory),
            )
        return None
    return modelscope_instance()


def modelscope_instance():
    """Use the Studio identifier or the platform checkout to locate its gateway."""
    studio = os.getenv("STUDIO_ID", "")
    host = os.getenv("STUDIO_HOST", "").removeprefix("https://").rstrip("/")
    if not SPACE_ID.fullmatch(studio):
        # Some ModelScope images only supply the checkout's Git origin.
        try:
            origin = subprocess.check_output(
                ["git", "remote", "get-url", "origin"],
                cwd=HERE,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
        url = urlsplit(origin)
        if url.hostname not in {
            "modelscope.cn",
            "www.modelscope.cn",
        } or not url.path.startswith("/studios/"):
            return None
        studio = url.path.removeprefix("/studios/").removesuffix(".git")
    if SPACE_ID.fullmatch(studio):
        expected = studio.lower().replace("/", "-").replace("_", "-") + ".ms.show"
        if host and host != expected:
            return None
        return (
            f"https://modelscope.cn/openapi/v1/studios/{studio}",
            f"https://{host or expected}",
            "/mnt/workspace/reme-data",
        )
    return None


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
    return response.status_code == 404 and response.json().get("code") == "ResourceNotFound"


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


def verify_private(catalog, origin):
    """Public and protected repositories, open app gateways and unknown responses all fail closed."""
    try:
        with httpx.Client(timeout=5, headers={"Cache-Control": "no-cache"}) as client:
            if not private_space(catalog, client.get(catalog)):
                return False
            probe = "/reme-release"
            browser = {
                "User-Agent": "Mozilla/5.0",
                "Accept": "text/html",
                "Sec-Fetch-Mode": "navigate",
            }
            if not gateway_denies(origin, client.get(origin + probe, headers=browser)):
                return False
            if origin.endswith(".ms.show"):
                slug = urlsplit(origin).hostname.removesuffix(".ms.show")
                api = f"https://studio-{slug}.api-inference.modelscope.net"
                return client.get(api + probe).status_code in {401, 403}
            return True
    except (httpx.HTTPError, ValueError):
        return False


def setup_guide(target, needs_key):
    """Show the next step for this installation."""
    catalog = target[0] if target else ""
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


def preview_routes(target, stage):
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

    guide = setup_guide(target, needs_key=stage == "configure")
    html = assets.pop("space-preview.html").decode().replace("<!--space-setup-->", guide)

    async def homepage(_request):
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    async def asset(request):
        path = request.url.path.lstrip("/")
        return Response(assets[path], media_type=mimetypes.guess_type(path)[0])

    return [Route("/", homepage), Route("/studio-preview", homepage), *(Route(f"/{name}", asset) for name in assets)]


def gradio_page(*, stage="copy"):
    """Build the preview or the link back to a running workspace, and register the SDK hook."""
    with gr.Blocks(analytics_enabled=False, fill_width=True, title="ReMe Studio") as page:
        if stage == "ready":
            gr.Button("Open ReMe Studio", link="/", link_target="_self")
        else:
            gr.HTML(
                '<iframe src="/studio-preview" title="Remy Chat" data-iframe-height></iframe>',
                css_template="iframe { display: block; width: 100%; height: 100dvh; border: 0; }",
                elem_id="reme-hosted-preview",
                apply_default_css=False,
                js_on_load=None,
            )
        if os.getenv("ACCELERATOR") == "zero" or os.getenv("SPACES_ZERO_GPU") == "1":
            import spaces

            @spaces.GPU
            def check_gpu():
                return "Ready"

            gr.Button(visible=False).click(check_gpu, outputs=gr.Textbox(visible=False), api_visibility="private")
    return page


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


def public_app(target, *, stage="copy"):
    """Serve only the public setup page and bundle probe."""
    route, fingerprint = release_route()
    page = gradio_page(stage=stage)
    preview = FastAPI(routes=[route, *preview_routes(target, stage)])
    preview.add_middleware(GZipMiddleware, minimum_size=1024)
    api = gr.mount_gradio_app(
        preview,
        page,
        path="/",
        ssr_mode=False,
        footer_links=[],
        css=".gradio-container .main.fill_width, #reme-hosted-preview .html-container { padding: 0 !important; }",
    )
    report_ready(api, fingerprint)
    return api


def mount_private(service, target):
    """Keep Studio, management routes and jobs under the platform's privacy boundary."""
    catalog, origin, _ = target
    route, fingerprint = release_route()
    service.add_public_route(route)
    # The Spaces SDK patches the mount function when the page registers its first GPU handler.
    page = gradio_page(stage="ready")
    api = gr.mount_gradio_app(service.service, page, path="/gradio", ssr_mode=False)
    report_ready(api, fingerprint)

    def private_gateway(app):
        async def guard(scope, receive, send):
            probe = scope.get("method") == "GET" and scope.get("path") == "/reme-release"
            if scope["type"] == "lifespan" or probe or await run_in_threadpool(verify_private, catalog, origin):
                return await app(scope, receive, send)
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1008})
            response = JSONResponse({"detail": "A private Space is required"}, status_code=403)
            return await response(scope, receive, send)

        return guard

    api.add_middleware(private_gateway)


def private_server(inputs, baseline, restart):
    """Use the same supervised HTTP worker and restart protocol as local Studio."""
    from reme.components.service.launch_management import LaunchManagement
    from reme.daemon.worker import managed_server

    target = instance()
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
        mount=lambda service: mount_private(service, target),
        access_log=False,
        log_level="warning",
    )


def workspace_python(release, directory):
    """Install the workspace wheels in their own environment and reuse the platform's Gradio SDK."""
    metadata = json.loads(release.read_bytes())
    wheels = [HERE / f"{name}-{metadata['version']}-py3-none-any.whl" for name in ("reme_ai", "reme_studio")]
    for wheel in wheels:
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != metadata["files"][wheel.name]:
            raise ValueError(f"Release checksum mismatch for {wheel.name}")
    python = directory / "bin" / "python"
    venv.EnvBuilder(with_pip=True, system_site_packages=True).create(directory)
    # Some platforms install Gradio, torch and spaces in a virtual environment of their own.
    library = directory / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    (library / "host-gradio.pth").write_text("\n".join(site.getsitepackages()) + "\n", encoding="utf-8")
    subprocess.run(
        [
            python,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            str(wheels[0]) + "[as,web]",
            wheels[1],
        ],
        check=True,
    )
    return python


def serve():
    """Start the public template directly, or the private Studio under its package versions."""
    release = HERE / "reme-space.json"
    target = instance()
    private = target is not None and verify_private(target[0], target[1])
    if private and os.getenv("LLM_API_KEY", "").strip():
        if release.is_file():
            digest = hashlib.sha256(release.read_bytes()).hexdigest()
            directory = Path(tempfile.gettempdir()) / f"reme-space-{os.getuid()}-{digest}"
            if Path(sys.prefix) != directory:
                python = workspace_python(release, directory)
                env = {
                    **os.environ,
                    "VIRTUAL_ENV": str(directory),
                    "PATH": f"{python.parent}:{os.environ['PATH']}",
                }
                os.execve(python, [str(python), str(HERE / "app.py")], env)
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
        public_app(target, stage="configure" if private else "copy"),
        host="0.0.0.0",
        port=PORT,
        access_log=False,
        log_level="warning",
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        from reme.daemon.worker import main

        main(private_server)
    else:
        serve()
