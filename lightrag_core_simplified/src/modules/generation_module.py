"""Answer generation from context.

Separated from retrieval_module to conform to the rag_contracts Generation
protocol.

LLM calls go through ``rag_contracts.llm_helpers`` so:

* ``max_tokens`` is centrally configured (``OMINIRAG_LLM_MAX_TOKENS``,
  default 16384) and large enough for reasoning models like
  ``gpt-5-nano`` which spend a substantial portion of the budget on
  hidden ``reasoning_tokens`` before emitting any user-visible text.
* Empty / length-truncated responses raise ``RuntimeError`` instead of
  silently returning an empty string that downstream EM/F1 would treat
  as a "wrong but successful" prediction (the original
  ``max_tokens=800`` bug).
"""

from ..llm import get_llm_client
from ..prompt_templates import ANSWER_PROMPT


def _llm_helpers():
    from rag_contracts.llm_helpers import default_max_tokens, extract_content_or_raise
    return default_max_tokens, extract_content_or_raise


def generate_answer(config, client, query, context_data):
    default_max_tokens, extract_content_or_raise = _llm_helpers()
    prompt = ANSWER_PROMPT.format(
        context_data=context_data,
        query=query,
    )

    res = client.chat.completions.create(
        model=config.llm_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=default_max_tokens(),
        temperature=0.2,
    )

    return extract_content_or_raise(
        res,
        stage="lightrag.generation.answer",
        model=config.llm_model,
        prompt_excerpt=prompt,
    ).strip()


def run(config, query, raw_context):
    """Generate answer from KG-structured context."""
    client = get_llm_client(config)
    return generate_answer(config, client, query, raw_context)
