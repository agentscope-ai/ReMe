"""AnthropicAsLLM provider backend."""

from agentscope.credential import AnthropicCredential

from ....core.registry import R
from .base import ClientAsLLM
from .hosted_search import AnthropicSearchModel


@R.register("anthropic")
class AnthropicAsLLM(ClientAsLLM):
    """Anthropic chat model wrapper."""

    credential_cls = AnthropicCredential
    provider_name = "Anthropic"
    model_cls = AnthropicSearchModel
