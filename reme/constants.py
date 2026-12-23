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
DEFAULT_MCP_SSE_PATH = "/sse"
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


# The caller selects disk paths. These Jobs only receive a scoped byte channel.
FILE_TRANSFER_JOBS = frozenset({"upload", "download"})

# Private workspace roots shared by their owners and directory validation.
INBOX_DIR = "agents"
SKILLS_DIR = "skills"
# Keep historical device location data outside ordinary workspace grants.
LOCATION_DIR = "location"

# Shared by the native Agent session adapters.
PROACTIVE_MESSAGE_ID_PREFIX = "reme-proactive-"

# Shared by the tag index and service metadata.
DEFAULT_MEMORY_TAG_KEY = "memory_tags"
