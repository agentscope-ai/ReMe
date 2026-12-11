"""Component enumeration module."""

from enum import Enum


class ComponentEnum(str, Enum):
    """Enumeration of component types for dependency injection and registration."""

    BASE = "base"

    AS_LLM = "as_llm"

    AS_DECISION_MODEL = "as_decision_model"

    AS_EMBEDDING = "as_embedding"

    ASR = "asr"

    TTS = "tts"

    EMBEDDING_STORE = "embedding_store"

    FILE_CHUNKER = "file_chunker"

    FILE_STORE = "file_store"

    FILE_SYSTEM = "file_system"

    FILE_GRAPH = "file_graph"

    FILE_CATALOG = "file_catalog"

    LOCATION = "location"

    AGENT_INBOX = "agent_inbox"

    AGENT_OUTBOX = "agent_outbox"

    AGENT_RUNTIME = "agent_runtime"

    AGENT_MANAGER = "agent_manager"
    CONNECTOR_MANAGER = "connector_manager"

    KEYWORD_INDEX = "keyword_index"

    TAG_INDEX = "tag_index"

    SERVICE = "service"

    CLIENT = "client"

    STEP = "step"

    JOB = "job"

    TOKENIZER = "tokenizer"

    AGENT_WRAPPER = "agent_wrapper"

    CODEX_APP_SERVER = "codex_app_server"
    ANTHROPIC_RELAY = "anthropic_relay"

    MAIL = "mail"

    OUTBOUND_PROXY = "outbound_proxy"
