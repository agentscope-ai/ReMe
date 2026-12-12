"""OllamaAsLLM provider backend."""

from agentscope.credential import OllamaCredential

from ....core.registry import R
from .base import BaseAsLLM


@R.register("ollama")
class OllamaAsLLM(BaseAsLLM):
    """Ollama chat model wrapper."""

    credential_cls = OllamaCredential
