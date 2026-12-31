LOOPBACK_HOST = "127.0.0.1"


def client_url(host: str, port: int, *, tls: bool = False) -> str:
    """Turn a listener address into a URL for local clients."""
    host = {"0.0.0.0": LOOPBACK_HOST, "::": "::1", "[::]": "::1"}.get(host, host)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    scheme = "https" if tls else "http"
    return f"{scheme}://{host}:{port}"
