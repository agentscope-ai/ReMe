"""AnthropicAsLLM provider backend."""

from agentscope.credential import AnthropicCredential

from ...core.registry import register
from .base import ClientAsLLM
from .hosted_search import AnthropicSearchModel


@register("anthropic")
class AnthropicAsLLM(ClientAsLLM):
    """Anthropic chat model wrapper."""

    credential_cls = AnthropicCredential
    provider_name = "Anthropic"
    model_cls = AnthropicSearchModel
