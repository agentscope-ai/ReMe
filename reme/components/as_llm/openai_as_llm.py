"""OpenAIAsLLM provider backend."""

from agentscope.credential import OpenAICredential

from .base_as_llm import ClientAsLLM
from .hosted_search import ResponsesSearchModel
from ...core.registry import R


@R.register("openai")
class OpenAIAsLLM(ClientAsLLM):
    """OpenAI chat model wrapper."""

    credential_cls = OpenAICredential
    provider_name = "OpenAI"


@R.register("openai_response")
class OpenAIResponseAsLLM(OpenAIAsLLM):
    """OpenAI Responses model with the same client lifecycle as OpenAI Chat."""

    model_cls = ResponsesSearchModel
