"""Shared ReMe protocol, workspace, and default values."""

REME_API_TOKEN = "REME_API_TOKEN"
REME_API_TOKEN_HEADER = "X-ReMe-API-Token"
REME_WORKSPACE_HEADER = "X-ReMe-Workspace"
REME_API_CHALLENGE = 'ReMe realm="ReMe"'
REME_SERVICE_INFO = "REME_SERVICE_INFO"

REME_IPV4_LOOPBACK_HOST = "127.0.0.1"
REME_IPV6_LOOPBACK_HOST = "::1"

# The service and client defaults are used unless a host or port is configured.
REME_DEFAULT_HOST = REME_IPV4_LOOPBACK_HOST
REME_DEFAULT_PORT = 2333

# Wildcard address accepted when a service is explicitly configured to listen
# on every IPv4 interface.
REME_WILDCARD_BIND_HOST = "0.0.0.0"
REME_IPV6_WILDCARD_BIND_HOST = "::"

DEFAULT_MCP_PATH = "/mcp"
DEFAULT_MCP_SSE_PATH = "/sse"
OPENAPI_SCHEMA_PATH = "/openapi.json"
SSE_MEDIA_TYPE = "text/event-stream"
REME_SSE_DONE_MARKER = "[DONE]"


def normalize_connect_host(host: str) -> str:
    """Return a local destination for a configured bind address."""
    if host == REME_WILDCARD_BIND_HOST:
        return REME_IPV4_LOOPBACK_HOST
    if host == REME_IPV6_WILDCARD_BIND_HOST:
        return REME_IPV6_LOOPBACK_HOST
    return host


# These Jobs exchange binary streams and need a dedicated transport.
FILE_TRANSFER_JOBS = frozenset({"reme_upload", "reme_download"})

# Shared by the native Agent session adapters.
PROACTIVE_MESSAGE_ID_PREFIX = "reme-proactive-"
DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024

# Memory-tag generation and indexing defaults.
DEFAULT_MEMORY_TAG_KEY = "memory_tags"
DEFAULT_MAX_MEMORY_TAGS = 3
DEFAULT_MAX_MEMORY_TAG_LENGTH = 64
