"""Same-origin application assets. Only browser navigation gets an SPA fallback."""

import re
from pathlib import PurePosixPath

from fastapi import Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from ...config.plan import web_root
from ...schema import FlowError

CHALLENGE = {"WWW-Authenticate": 'Basic realm="Studio", charset="UTF-8"'}


def mount_web(api, app, access):
    cfg = app.config
    root = web_root(app, cfg, app.paths.launch)
    assert root is not None
    # A URL selects a build asset. StaticFiles checks containment again on every request.
    files = StaticFiles(directory=root)
    assets = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_symlink() or p.is_file()}
    reserved = {
        "api",
        "jobs",
        "mcp",
        "docs",
        "redoc",
        "daemon",
        "openapi.json",
        cfg.service.mcp.path.split("/")[1],
    }

    @api.get("/{path:path}")
    async def asset(path: str, request: Request):
        first = path.partition("/")[0]
        url = PurePosixPath(path)
        if first in reserved or url.is_absolute() or ".." in url.parts or "\x00" in path or "\\" in path:
            return Response(status_code=404)
        try:
            access.authenticate(request.headers, "web")
        except FlowError:
            return Response(status_code=401, headers=CHALLENGE)
        name = path or "index.html"
        if name not in assets:
            if first == "assets" or url.suffix or "text/html" not in request.headers.get("accept", ""):
                return Response(status_code=404)
            name = "index.html"
        response = await files.get_response(name, request.scope)
        hashed = first == "assets" and re.search(r"[-.][A-Za-z0-9_-]{8,}\.", url.name)
        response.headers["Cache-Control"] = "private, max-age=31536000, immutable" if hashed else "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response
