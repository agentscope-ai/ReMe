"""AnthropicAsLLM provider backend."""

from agentscope.credential import AnthropicCredential

from .hosted_search import AnthropicSearchModel
from .base_as_llm import ClientAsLLM
from ...core.registry import R


@R.register("anthropic")
class AnthropicAsLLM(ClientAsLLM):
    """Anthropic chat model wrapper."""

    credential_cls = AnthropicCredential
    provider_name = "Anthropic"
    model_cls = AnthropicSearchModel
