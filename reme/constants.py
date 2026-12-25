"""Shared ReMe protocol, workspace, and default values."""

REME_API_TOKEN = "REME_API_TOKEN"
REME_API_TOKEN_HEADER = "X-ReMe-API-Token"
REME_WORKSPACE_HEADER = "X-ReMe-Workspace"
REME_API_CHALLENGE = 'ReMe realm="ReMe"'
REME_SERVICE_INFO = "REME_SERVICE_INFO"

REME_IPV4_LOOPBACK_HOST = "127.0.0.1"

# The service and client defaults are used unless a host or port is configured.
REME_DEFAULT_HOST = REME_IPV4_LOOPBACK_HOST
REME_DEFAULT_PORT = 2333

DEFAULT_MCP_PATH = "/mcp"
MCP_HTTP = "streamable-http"
OPENAPI_SCHEMA_PATH = "/openapi.json"
SSE_MEDIA_TYPE = "text/event-stream"
REME_SSE_DONE_MARKER = "[DONE]"


def normalize_connect_host(host: str) -> str:
    """Return a local destination for a configured bind address."""
    if host == "0.0.0.0":
        return REME_IPV4_LOOPBACK_HOST
    if host == "::":
        return "::1"
    return host


def validate_service_address(host: str, port: int) -> None:
    """Check a network address without changing the server's bind host."""
    if not isinstance(host, str) or not host or any(char.isspace() for char in host):
        raise ValueError("Expected a non-empty service host without whitespace")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError("Expected a service port between 1 and 65535")


def connect_address(host: str, port: int) -> tuple[str, int]:
    """Convert a valid listener to a client destination."""
    validate_service_address(host, port)
    return normalize_connect_host(host), port


# The caller selects disk paths. These Jobs only receive a scoped byte channel.
FILE_TRANSFER_JOBS = frozenset({"upload", "download"})

# Private workspace paths shared by their owners and directory validation.
WORKSPACE_LOCK_FILE = ".reme.lock"
INBOX_DIR = "agents"
SKILLS_DIR = "skills"
# Keep device location data outside ordinary workspace grants.
LOCATION_DIR = "location"

# Shared by the tag index and service metadata.
DEFAULT_MEMORY_TAG_KEY = "memory_tags"
