"""One-shot transport for the CLI talking directly to a local HTTP worker."""

import json
import os
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException

from ...constants import REME_API_TOKEN, REME_API_TOKEN_HEADER, connect_address


@contextmanager
def local_response(host, port, action, arguments, timeout=3600.0):
    """Never proxy, redirect or replay a local mutation."""
    headers = {"Content-Type": "application/json"}
    if token := os.getenv(REME_API_TOKEN, "").strip():
        headers[REME_API_TOKEN_HEADER] = token
    connection = HTTPConnection(*connect_address(host, port), timeout=timeout)
    try:
        body = json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode()
        connection.request("POST", "/" + action, body, headers)
        with connection.getresponse() as response:
            if not 200 <= response.status < 300:
                raise RuntimeError(
                    f"HTTP {response.status} {response.reason}: {response.read(1024).decode(errors='replace')}"
                )
            yield response
    except HTTPException as exc:
        raise RuntimeError(f"Local ReMe request failed: {exc}") from exc
    finally:
        connection.close()
