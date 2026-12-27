"""Shared ReMe workspace and SDK defaults."""

REME_IPV4_LOOPBACK_HOST = "127.0.0.1"


def normalize_connect_host(host: str) -> str:
    """Return a local destination for a configured bind address."""
    if host == "0.0.0.0":
        return REME_IPV4_LOOPBACK_HOST
    if host == "::":
        return "::1"
    return host


# The caller selects disk paths. These Jobs only receive a scoped byte channel.
FILE_TRANSFER_JOBS = {"file-system.upload": "upload", "file-system.download": "download"}

# Private workspace paths shared by their owners and directory validation.
WORKSPACE_LOCK_FILE = ".reme.lock"
INBOX_DIR = "agents"
SKILLS_DIR = "skills"
# Keep device location data outside ordinary workspace grants.
LOCATION_DIR = "location"

# Shared by the tag index and service metadata.
DEFAULT_MEMORY_TAG_KEY = "memory_tags"
