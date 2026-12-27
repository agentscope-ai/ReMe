"""Same-origin application assets. Only browser navigation gets an SPA fallback."""

import re
from pathlib import PurePosixPath

from fastapi import Request
from fastapi.responses import FileResponse, Response

from ...config.plan import web_root
from ...schema import FlowError

CHALLENGE = {"WWW-Authenticate": 'Basic realm="Studio", charset="UTF-8"'}


def mount_web(api, app, access):
    cfg = app.config
    root = web_root(app, cfg, app.paths.launch)
    assert root is not None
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
        first = path.split("/")[0]
        if first in reserved or ".." in PurePosixPath(path).parts or "\x00" in path or "\\" in path:
            return Response(status_code=404)
        try:
            access.authenticate(request.headers, "web")
        except FlowError:
            return Response(status_code=401, headers=CHALLENGE)
        target = (root / (path or "index.html")).resolve()
        if not target.is_relative_to(root):
            return Response(status_code=404)
        if not target.is_file():
            if first == "assets" or target.suffix or "text/html" not in request.headers.get("accept", ""):
                return Response(status_code=404)
            target = root / "index.html"
        hashed = re.search(r"[-.][A-Za-z0-9_-]{8,}\.", target.name)
        cache = "private, max-age=31536000, immutable" if hashed and first == "assets" else "no-store"
        return FileResponse(target, headers={"Cache-Control": cache, "X-Content-Type-Options": "nosniff"})
