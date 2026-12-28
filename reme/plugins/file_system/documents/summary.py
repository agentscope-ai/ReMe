"""Canonical workspace summary paths and identities."""

from reme.core.schema.file_path import RemePath

SUMMARY = "SUMMARY.md"
CONTEXT_TYPES = ("global", "session", "project", "plugin")


def summary_identity(config, path: RemePath) -> tuple[str, dict[str, str]] | None:
    """Only a canonical entry at the configured depth identifies a memory."""
    if path.name != SUMMARY:
        return None
    folder = path.parent
    if folder == config.workspace_path("global_dir"):
        return "global", {}
    if folder.parent == config.workspace_path("project_dir"):
        return "project", {"project_name": folder.name}
    if folder.parent == config.workspace_path("plugin_dir"):
        return "plugin", {"agent_name": folder.name}
    if folder.parent.parent == config.workspace_path("session_dir"):
        return "session", {"harness": folder.parent.name, "session_id": folder.name}
    return None
