"""Component enumeration module."""

from enum import Enum


class ComponentEnum(str, Enum):
    """Enumeration of component types for dependency injection and registration."""

    BASE = "base"

    AS_LLM = "as_llm"

    STORAGE = "storage"
    CONNECTOR = "connector"
    RESOURCE_STORE = "resource_store"
    FILE_SYSTEM = "file_system"

    FILE_GRAPH = "file_graph"

    KEYWORD_INDEX = "keyword_index"

    TAG_INDEX = "tag_index"

    SERVICE = "service"

    CLIENT = "client"

    STEP = "step"

    JOB = "job"

    AGENT_WRAPPER = "agent_wrapper"
    CONTEXT_INDEX = "context_index"
    INBOX = "inbox"
    SKILL_CATALOG = "skill_catalog"
    CONTEXT_AGENT = "context_agent"

    CODEX_APP_SERVER = "codex_app_server"
    ANTHROPIC_RELAY = "anthropic_relay"
