"""Compile fixed application routes without importing the web server."""

import inspect
import re
from importlib.util import find_spec


class Routes:
    def __init__(self, application):
        self._application = application
        self._keys = set()
        self._entries = []

    def http(self, method, path, handler):
        if not isinstance(method, str) or method.upper() not in {
            "GET",
            "HEAD",
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
            "OPTIONS",
        }:
            raise ValueError(f"Invalid HTTP method: {method!r}")
        self._add(method.upper(), path, handler)

    def websocket(self, path, handler):
        self._add("WEBSOCKET", path, handler)

    def _add(self, method, path, handler):
        if not isinstance(path, str) or not re.fullmatch(r"/api(?:/[A-Za-z0-9_-]+)+", path):
            raise ValueError(f"Expected a fixed route under /api/: {path!r}")
        keys = {(method, path)}
        if method == "GET":
            keys.add(("HEAD", path))
        if keys & self._keys:
            raise ValueError(f"Duplicate route: {method} {path}")
        if (
            not inspect.isfunction(handler)
            or not inspect.iscoroutinefunction(handler)
            or inspect.getattr_static(self._application, handler.__name__, None) is not handler
        ):
            raise ValueError(f"Expected an async instance method for {method} {path}")
        try:
            inspect.signature(handler).bind(None, None)
        except TypeError as exc:
            raise ValueError(f"Expected (self, request) or (self, socket) for {method} {path}") from exc
        self._keys.update(keys)
        self._entries.append([method, path, handler.__name__])

    @classmethod
    def compile(cls, application):
        hook = application.register_routes
        if not inspect.ismethod(hook) or inspect.iscoroutinefunction(hook):
            raise ValueError("register_routes must be a synchronous class method")
        routes = cls(application)
        hook(routes)
        if any(method == "WEBSOCKET" for method, _, _ in routes._entries):
            if not (find_spec("websockets") or find_spec("wsproto")):
                raise ValueError("WebSocket routes require a Uvicorn WebSocket backend")
        return routes._entries
