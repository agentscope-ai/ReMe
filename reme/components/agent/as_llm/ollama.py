"""OllamaAsLLM provider backend."""

from agentscope.credential import OllamaCredential

from ....core.registry import R
from .base import ClientAsLLM


@R.register("ollama")
class OllamaAsLLM(ClientAsLLM):
    """Ollama chat model wrapper."""

    credential_cls = OllamaCredential
    provider_name = "Ollama"
