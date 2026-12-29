"""Authenticate requests for service Jobs and the optional web application."""

import os
from base64 import b64encode
from hmac import compare_digest

from ..core.access import Caller
from ..schema import FlowError

WEB_CHALLENGE = {"WWW-Authenticate": 'Basic realm="Studio", charset="UTF-8"'}


def service_tokens(cfg, environment):
    """Check the same credential rules before shutdown and on worker startup."""
    token = environment.get(cfg.service.token_env)
    local = cfg.service.host in {"127.0.0.1", "localhost", "::1"}
    if cfg.service.web.enabled and not token:
        raise ValueError(f"service.web requires the service token in {cfg.service.token_env}")
    if not token and not local:
        raise ValueError("external listener requires authentication")
    return token


class Access:
    """Use the same credential for HTTP, MCP and the optional Studio."""

    def __init__(self, app):
        self.token = service_tokens(app.config, os.environ)
        self.subject = "admin" if self.token else "public"
        self.web_basic = None
        if app.config.service.web.enabled and self.token:
            self.web_basic = b"Basic " + b64encode(("studio:" + self.token).encode())

    def authenticate(self, headers, protocol, *, custom_route=False):
        value = headers.get("authorization", "").encode()
        if protocol == "web" and self.web_basic and compare_digest(value, self.web_basic):
            return Caller(self.subject, "http")
        expected = ("Bearer " + self.token).encode() if self.token else b""
        if not compare_digest(value, expected):
            raise FlowError("unauthenticated")
        return Caller(self.subject, protocol, custom_route=custom_route)
