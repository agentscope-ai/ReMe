"""OpenAIAsLLM provider backend."""

from agentscope.credential import OpenAICredential

from ....core.registry import R
from .base import ClientAsLLM
from .hosted_search import ResponsesSearchModel


@R.register("openai")
class OpenAIAsLLM(ClientAsLLM):
    """OpenAI chat model wrapper."""

    credential_cls = OpenAICredential
    provider_name = "OpenAI"


@R.register("openai_response")
class OpenAIResponseAsLLM(OpenAIAsLLM):
    """OpenAI Responses model with the same client lifecycle as OpenAI Chat."""

    model_cls = ResponsesSearchModel
