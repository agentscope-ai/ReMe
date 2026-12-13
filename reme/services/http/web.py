"""Resolve the optional ReMe workspace frontend build."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

REME_WEB_STATIC_DIR = "REME_WEB_STATIC_DIR"


def _packaged_studio_dir() -> Path | None:
    """Return the static directory supplied by the optional Studio package."""
    try:
        from reme_studio import static_dir
    except ImportError:
        return None
    return static_dir()


def resolve_web_static_dir(configured_dir: str | None = None) -> Path | None:
    """Return the first directory containing a built workspace ``index.html``."""
    repository = Path(__file__).resolve().parents[3]
    for candidate in (
        configured_dir,
        os.getenv(REME_WEB_STATIC_DIR),
        _packaged_studio_dir(),
        repository / "reme_studio" / "web" / "dist-static",
    ):
        if candidate:
            path = Path(candidate).expanduser().resolve()
            if (path / "index.html").is_file():
                return path
    return None


def mount_web(api: FastAPI, configured_dir: str | None):
    """Append Studio after all APIs and return only the newly public routes."""
    static_dir = resolve_web_static_dir(configured_dir)
    if static_dir is None:
        return []

    start = len(api.routes)
    index_file = static_dir / "index.html"
    assets_dir = static_dir / "assets"
    if assets_dir.is_dir():
        api.mount(
            "/assets",
            StaticFiles(directory=str(assets_dir)),
            name="web-assets",
        )

    no_cache_headers = {"Cache-Control": "no-cache, no-store, must-revalidate"}
    post_only_paths = {
        route.path
        for route in api.routes
        if "POST" in (getattr(route, "methods", None) or set())
        and "GET" not in (getattr(route, "methods", None) or set())
    }

    @api.get("/{full_path:path}", include_in_schema=False)
    async def workspace_spa(full_path: str):
        if full_path in {"docs", "redoc", "openapi.json"}:
            raise HTTPException(status_code=404, detail="Not Found")
        if f"/{full_path}" in post_only_paths:
            raise HTTPException(
                status_code=405,
                detail="Method Not Allowed",
                headers={"Allow": "POST"},
            )

        if full_path and not Path(full_path).is_absolute():
            static_file = (static_dir / full_path).resolve()
            if static_file.is_relative_to(static_dir) and static_file.is_file():
                return FileResponse(static_file)

        return FileResponse(index_file, headers=no_cache_headers)

    return api.routes[start:]
