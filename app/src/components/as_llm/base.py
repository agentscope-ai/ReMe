"""Shared lifecycle for lazy AgentScope chat providers."""

import asyncio
import inspect
from typing import Any

from agentscope.credential import CredentialBase
from agentscope.model import ChatModelBase
from pydantic import SecretStr, create_model

from ...schema.config import Settings
from ...utils.concurrency import finish_cleanup
from ..base import BaseComponent


def provider_settings(name, credential, model):
    """Use the provider's declared field names without initializing SDK clients."""

    def nested(schema):
        # Leave credential lookup and provider defaults to the SDK at first use.
        fields: dict[str, Any] = {
            key: (str if field.annotation is SecretStr else field.rebuild_annotation(), None)
            for key, field in schema.model_fields.items()
        }
        return create_model(name + schema.__name__, __base__=Settings, **fields)

    options: dict[str, Any] = {
        key: (
            Any if key == "formatter" or parameter.annotation is inspect.Parameter.empty else parameter.annotation,
            None,
        )
        for key, parameter in inspect.signature(model).parameters.items()
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }
    options["credential"] = (nested(credential), None)
    options["parameters"] = (nested(model.Parameters), None)
    return create_model(name + "Settings", __base__=Settings, **options)


class BaseAsLLM(BaseComponent):
    """Base wrapper for AgentScope chat models.

    Subclasses set ``credential_cls``. Providers are constructed on first use,
    allowing local file and search jobs to run without model credentials.
    """

    component_type = "as_llm"
    credential_cls: type[CredentialBase]
    model_cls: type[ChatModelBase] | None = None
    runtime_fields = frozenset({"model"})
    _protect_owned_model_lifecycle = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if hasattr(cls, "credential_cls"):
            cls.model_cls = cls.model_cls or cls.credential_cls.get_chat_model_class()
            cls.settings_model = provider_settings(cls.__name__, cls.credential_cls, cls.model_cls)

    def _init(self) -> None:
        self.kwargs = self.settings.model_dump(exclude_unset=True)
        self._model: ChatModelBase | None = None
        self._owns_model = False
        self._closed = False
        self._closing_depth = 0
        self._lifecycle_gate = asyncio.Lock()

    async def start(self) -> None:
        """Start without cleaning up resources owned by another lifecycle call."""
        async with self._lifecycle_gate:
            await super().start()
            if not self._closing_depth:
                self._closed = False

    async def close(self) -> None:
        """Prevent lazy construction throughout started or pre-start shutdown."""
        self._closing_depth += 1
        self._closed = True
        try:
            async with self._lifecycle_gate:
                async with self._lock:
                    if not self.is_started:
                        await self._close()
                        return
                await super().close()
        finally:
            self._closing_depth -= 1
            self._closed = self._closing_depth > 0 or not self.is_started

    @property
    def model(self) -> ChatModelBase:
        """Initialize on first access, including direct Step dependency resolution."""
        self.initialize_model()
        assert self._model is not None
        return self._model

    @model.setter
    def model(self, value: ChatModelBase | None) -> None:
        """Preserve explicit model injection used by standalone consumers."""
        self._model = value
        self._owns_model = False

    def initialize_model(self) -> None:
        """Construct the configured provider once, without making a remote request."""
        if self._protect_owned_model_lifecycle and self._closed and (self._owns_model or self._model is None):
            raise RuntimeError("Start the LLM component before accessing its model after close.")
        if self._model is not None:
            return
        if self.model_cls is None:
            raise TypeError("A provider must declare its chat model")
        kwargs = dict(self.kwargs)
        credential = self.credential_cls(**kwargs.pop("credential", {}))
        params_dict = kwargs.pop("parameters", None)
        if params_dict:
            kwargs["parameters"] = self.model_cls.Parameters(**params_dict)
        self._model = self.model_cls(credential=credential, **kwargs)
        self._owns_model = True


class ClientAsLLM(BaseAsLLM):
    """Own the async client created by a provider and release it on component shutdown."""

    provider_name: str
    _protect_owned_model_lifecycle = True

    @BaseAsLLM.model.setter
    def model(self, value: ChatModelBase | None) -> None:
        """Reject replacement while an internally owned client is still live."""
        if value is self._model:
            return
        if self._owns_model:
            raise RuntimeError(f"Close the {self.provider_name} component before replacing its owned model.")
        self._model = value

    async def _close(self) -> None:
        """Close an internally owned async client without losing cancellation-safe cleanup."""
        if not self._owns_model or self._model is None:
            return
        await finish_cleanup(self._release_model())

    async def _release_model(self) -> None:
        """Release the owned model and clear state even when provider close fails."""
        model = self._model
        try:
            client = getattr(model, "client", None)
            # Closing an SDK wrapper also closes its caller-supplied HTTP client.
            options = getattr(model, "client_kwargs", None) or {}
            if client is not None and options.get("http_client") is None:
                await client.close()
        finally:
            self._model = None
            self._owns_model = False
