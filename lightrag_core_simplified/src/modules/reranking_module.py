"""Context compression through the injectable completion boundary."""

from ..completion import OpenAICompletionGateway, complete_text
from ..llm import get_llm_client
from ..prompt_templates import CONTEXT_COMPRESSION_PROMPT


def compress_context(
    config,
    client,
    query,
    context,
    *,
    completion_gateway=None,
    failure_reporter=None,
):
    prompt = CONTEXT_COMPRESSION_PROMPT.format(
        query=query,
        context=context,
    )
    gateway = completion_gateway or OpenAICompletionGateway(client)
    return complete_text(
        gateway,
        model=config.llm_model,
        messages=[{"role": "user", "content": prompt}],
        stage="lightrag.reranking.compress_context",
        temperature=0.0,
        failure_reporter=failure_reporter,
    )


def run(
    config,
    query,
    raw_context,
    *,
    completion_gateway=None,
    failure_reporter=None,
):
    """Compress structured retrieval context into a focused evidence brief."""

    client = None if completion_gateway is not None else get_llm_client(config)
    return compress_context(
        config,
        client,
        query,
        raw_context,
        completion_gateway=completion_gateway,
        failure_reporter=failure_reporter,
    )
