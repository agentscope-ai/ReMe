"""Hermes Agent memory provider for the ReMe HTTP service."""

from __future__ import annotations

import atexit
import contextvars
import hashlib
import logging
import queue
import re
import threading
import time

from typing import Any

from agent.memory_provider import MemoryProvider, RecallStatus

from .client import ReMeHttpClient, ReMeServiceError
from .config import ReMeConfig, ReMeConfigError, load_config, save_config

logger = logging.getLogger(__name__)
_NON_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _slug(value: str, fallback: str, *, limit: int) -> str:
    value = _NON_FILENAME_CHARS.sub("-", str(value or "").strip()).strip("-._")
    return (value or fallback)[:limit]


def _scoped_session_id(profile_id: str, session_id: str) -> str:
    """Create a readable, filename-safe ID without allowing scope collisions."""
    profile = str(profile_id or "default")
    session = str(session_id or "session")
    digest = hashlib.sha256(f"{profile}\0{session}".encode()).hexdigest()[:12]
    return f"hermes-{_slug(profile, 'default', limit=32)}-{_slug(session, 'session', limit=64)}-{digest}"


class ReMeMemoryProvider(MemoryProvider):
    """Use ReMe for automatic cross-session recall and recording in Hermes."""

    def __init__(self) -> None:
        self._config = ReMeConfig()
        self._client: ReMeHttpClient | None = None
        self._healthy = False
        self._next_health_probe = 0.0
        self._next_recall_attempt = 0.0
        self._next_write_attempt = 0.0
        self._session_id = ""
        self._profile_id = "default"
        self._write_enabled = True
        self._write_queue: queue.SimpleQueue[dict[str, Any] | None] = queue.SimpleQueue()
        self._write_thread: threading.Thread | None = None
        self._write_thread_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._shutdown_started = False
        self._recall_status: RecallStatus | None = None
        self._unavailable_reason = ""

    @property
    def name(self) -> str:
        """Return the provider identifier used by Hermes configuration."""
        return "reme"

    def is_available(self) -> bool:
        """Check the profile configuration without making a network request."""
        try:
            load_config()
        except (ReMeConfigError, OSError) as exc:
            self._unavailable_reason = str(exc)
            return False
        self._unavailable_reason = ""
        return True

    def unavailable_reason(self) -> str:
        """Return the last local availability failure as user-facing guidance."""
        return self._unavailable_reason

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        """Connect the active profile to its ReMe service."""
        try:
            config = load_config(kwargs.get("hermes_home"))
            error = ""
        except (ReMeConfigError, OSError) as exc:
            config = None
            error = str(exc)

        with self._write_thread_lock:
            if self._write_thread is not None and self._write_thread.is_alive():
                raise RuntimeError("Cannot reinitialize ReMe while its previous writer is still running")
            with self._client_lock:
                self._client = ReMeHttpClient(config.endpoint, timeout=config.request_timeout) if config else None
                self._unavailable_reason = error
                self._healthy = False
                self._recall_status = None
                self._session_id = str(session_id or "")
                self._profile_id = str(kwargs.get("agent_identity") or "default")
                if config is None:
                    logger.warning("ReMe provider configuration is invalid: %s", error)
                    return
                self._config = config
                self._write_enabled = kwargs.get("agent_context") not in ("cron", "flush", "subagent")
                self._shutdown_started = False
                self._next_health_probe = 0.0
                self._next_recall_attempt = 0.0
                self._next_write_attempt = 0.0
                self._write_thread = None
                self._write_queue = queue.SimpleQueue()

        with self._client_lock:
            self._service_available()

    def get_config_schema(self) -> list[dict[str, Any]]:
        """Describe fields used by the terminal setup wizard."""
        defaults = ReMeConfig()
        return [
            {
                "key": "endpoint",
                "label": "HTTP endpoint",
                "description": "ReMe service URL",
                "default": defaults.endpoint,
                "required": True,
            },
            {
                "key": "recall_limit",
                "label": "Recall limit",
                "kind": "integer",
                "description": "Maximum search results injected before a model call",
                "default": defaults.recall_limit,
                "minimum": 1,
            },
            {
                "key": "recall_timeout",
                "label": "Recall timeout (seconds)",
                "kind": "number",
                "default": defaults.recall_timeout,
                "minimum": 0.1,
            },
            {
                "key": "request_timeout",
                "label": "Write timeout (seconds)",
                "kind": "number",
                "default": defaults.request_timeout,
                "minimum": 0.1,
            },
            {
                "key": "health_timeout",
                "label": "Health timeout (seconds)",
                "kind": "number",
                "default": defaults.health_timeout,
                "minimum": 0.1,
            },
            {
                "key": "health_retry_seconds",
                "label": "Health retry delay (seconds)",
                "kind": "number",
                "default": defaults.health_retry_seconds,
                "minimum": 0.1,
            },
            {
                "key": "shutdown_timeout",
                "label": "Shutdown timeout (seconds)",
                "kind": "number",
                "default": defaults.shutdown_timeout,
                "minimum": 0.1,
            },
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        """Validate and save terminal-wizard settings."""
        save_config(values, hermes_home)

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Automatic recall and capture add no model-visible tools."""
        return []

    def recall_status(self) -> RecallStatus | None:
        """Describe only the content injected by the latest prefetch call."""
        return self._recall_status

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Recall relevant memory before Hermes sends the turn to the model."""
        del session_id
        self._recall_status = None
        query = str(query or "").strip()
        if not query or self._shutdown_started:
            return ""
        timeout = self._config.recall_timeout
        deadline = time.monotonic() + timeout
        if not self._client_lock.acquire(timeout=timeout):  # pylint: disable=consider-using-with
            logger.warning("ReMe retrieval at %s timed out waiting for the service", self._config.endpoint)
            return ""
        try:
            if (
                self._shutdown_started
                or time.monotonic() < self._next_recall_attempt
                or not self._service_available(deadline=deadline)
            ):
                return ""
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return ""
            assert self._client is not None
            response = self._client.call(
                "search",
                {"query": query, "limit": self._config.recall_limit},
                timeout=remaining,
            )
            answer = response.get("answer")
            answer = answer.strip() if isinstance(answer, str) else ""
            if answer:
                self._recall_status = RecallStatus(provider_label="ReMe", count=self._result_count(response))
            return answer
        except ReMeServiceError as exc:
            self._next_recall_attempt = time.monotonic() + self._config.health_retry_seconds
            logger.warning("ReMe retrieval failed at %s: %s", self._config.endpoint, exc)
            return ""
        finally:
            self._client_lock.release()

    @staticmethod
    def _result_count(response: dict[str, Any]) -> int:
        metadata = response.get("metadata")
        if not isinstance(metadata, dict):
            return 0
        counts = metadata.get("counts")
        if isinstance(counts, dict):
            returned = counts.get("returned")
            if isinstance(returned, int) and not isinstance(returned, bool) and returned >= 0:
                return returned
        results = metadata.get("results")
        return len(results) if isinstance(results, list) else 0

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        """Queue one completed turn without blocking Hermes on memory extraction."""
        del messages
        user = str(user_content or "").strip()
        assistant = str(assistant_content or "").strip()
        if not (user or assistant):
            return
        with self._write_thread_lock:
            if not self._write_enabled or self._shutdown_started or self._client is None:
                return
            routed_session = session_id or self._session_id
            if not routed_session:
                logger.warning("ReMe skipped a completed turn because Hermes supplied no session id")
                return
            if self._write_thread is None:
                thread = threading.Thread(
                    target=contextvars.copy_context().run,
                    args=(self._write_loop,),
                    daemon=True,
                    name="reme-memory-writer",
                )
                thread.start()
                self._write_thread = thread
                atexit.register(self.shutdown)
            self._write_queue.put(
                {
                    "session_id": _scoped_session_id(self._profile_id, routed_session),
                    "messages": [
                        {"name": "user", "role": "user", "content": user},
                        {"name": "assistant", "role": "assistant", "content": assistant},
                    ],
                },
            )

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        """Route future writes to the newly active Hermes conversation."""
        del parent_session_id, reset, rewound, kwargs
        if new_session_id:
            with self._write_thread_lock:
                self._session_id = str(new_session_id)

    def shutdown(self) -> None:
        """Drain queued HTTP writes within the configured shutdown timeout."""
        with self._write_thread_lock:
            if self._shutdown_started:
                return
            self._shutdown_started = True
            thread = self._write_thread
            if thread is None:
                return
            atexit.unregister(self.shutdown)
            write_queue = self._write_queue
            timeout = self._config.shutdown_timeout
            write_queue.put(None)
        thread.join(timeout=timeout)
        if thread.is_alive():
            abandoned = 0
            while True:
                try:
                    if write_queue.get_nowait() is not None:
                        abandoned += 1
                except queue.Empty:
                    break
            write_queue.put(None)
            logger.warning("ReMe shutdown timed out after %.1fs; dropped %d queued write(s)", timeout, abandoned)

    def _write_loop(self) -> None:
        while (payload := self._write_queue.get()) is not None:
            try:
                self._record_payload(payload)
            except Exception:
                logger.exception("Unexpected ReMe recording failure for session %s", payload["session_id"])

    def _record_payload(self, payload: dict[str, Any]) -> None:
        if time.monotonic() < self._next_write_attempt:
            logger.warning(
                "ReMe write for session %s skipped during cooldown",
                payload["session_id"],
            )
            return
        with self._client_lock:
            if not self._service_available():
                logger.warning(
                    "ReMe write for session %s skipped because backend is unavailable",
                    payload["session_id"],
                )
                return
            assert self._client is not None
            try:
                self._client.call("auto_memory", payload)
            except ReMeServiceError as exc:
                self._next_write_attempt = time.monotonic() + self._config.health_retry_seconds
                logger.warning(
                    "ReMe recording failed at %s: %s",
                    self._config.endpoint,
                    exc,
                )

    def _service_available(self, *, deadline: float | None = None) -> bool:
        """Probe the service when due. The caller holds the client lock."""
        if self._client is None:
            return False
        if self._healthy:
            return True
        now = time.monotonic()
        if now < self._next_health_probe:
            return False
        timeout = self._config.health_timeout
        if deadline is not None:
            timeout = min(timeout, deadline - now)
            if timeout <= 0:
                return False
        try:
            self._client.health(timeout=timeout)
        except ReMeServiceError as exc:
            self._next_health_probe = time.monotonic() + self._config.health_retry_seconds
            logger.warning("ReMe health check failed at %s: %s", self._config.endpoint, exc)
            return False
        self._healthy = True
        return True


def register(ctx: Any) -> None:
    """Register with Hermes' memory-provider collector."""
    ctx.register_memory_provider(ReMeMemoryProvider())
