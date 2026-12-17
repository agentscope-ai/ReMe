"""Component enumeration module."""

from enum import Enum


class ComponentEnum(str, Enum):
    """Enumeration of component types for dependency injection and registration."""

    BASE = "base"

    AS_LLM = "as_llm"

    ASR = "asr"

    TTS = "tts"

    STORAGE = "storage"
    CONNECTOR = "connector"
    FILE_SYSTEM = "file_system"

    FILE_GRAPH = "file_graph"

    LOCATION = "location"

    KEYWORD_INDEX = "keyword_index"

    TAG_INDEX = "tag_index"

    SEARCH = "search"

    SERVICE = "service"

    CLIENT = "client"

    STEP = "step"

    JOB = "job"

    AGENT_WRAPPER = "agent_wrapper"
    CONTEXT_INDEX = "context_index"
    INBOX = "inbox"
    CONTEXT_AGENT = "context_agent"

    CODEX_APP_SERVER = "codex_app_server"
    ANTHROPIC_RELAY = "anthropic_relay"
