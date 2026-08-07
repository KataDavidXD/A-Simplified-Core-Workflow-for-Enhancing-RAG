"""Answer generation through an injectable completion boundary."""

from ..completion import OpenAICompletionGateway, complete_text
from ..llm import get_llm_client
from ..prompt_templates import ANSWER_PROMPT


def generate_answer(
    config,
    client,
    query,
    context_data,
    *,
    completion_gateway=None,
    failure_reporter=None,
):
    prompt = ANSWER_PROMPT.format(
        context_data=context_data,
        query=query,
    )
    gateway = completion_gateway or OpenAICompletionGateway(client)
    return complete_text(
        gateway,
        model=config.llm_model,
        messages=[{"role": "user", "content": prompt}],
        stage="lightrag.generation.answer",
        temperature=0.2,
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
    """Generate answer from KG-structured context."""
    client = None if completion_gateway is not None else get_llm_client(config)
    return generate_answer(
        config,
        client,
        query,
        raw_context,
        completion_gateway=completion_gateway,
        failure_reporter=failure_reporter,
    )
