"""Helpers for preserving server-owned session attribution on daily notes."""

from ...constants import TRUSTED_SESSION_ID_KWARG
from ...utils.files.paths import normalize_posix_path
from ._daily_index import validate_session_id

_PROVENANCE_KEYS = {"session_id", "source_conversation"}


def trusted_session_provenance(context, app_context) -> dict:
    """Return authoritative attribution when a job injected a trusted session ID."""
    raw_session_id = context.get(TRUSTED_SESSION_ID_KWARG)
    if raw_session_id is None:
        return {}

    session_id = str(raw_session_id).strip()
    if err := validate_session_id(session_id):
        raise ValueError(f"invalid trusted session_id: {err}")
    app_config = getattr(app_context, "app_config", None)
    session_dir = getattr(app_config, "session_dir", "session") or "session"
    session_path = normalize_posix_path(f"{session_dir}/dialog/{session_id}.jsonl")
    return {
        "session_id": session_id,
        "source_conversation": f"[[{session_path}]]",
    }


def enforce_trusted_provenance(metadata: dict, provenance: dict) -> dict:
    """Copy user metadata and replace provenance fields with server-owned values."""
    result = dict(metadata)
    if provenance:
        for key in _PROVENANCE_KEYS:
            result.pop(key, None)
        result.update(provenance)
    return result
