"""Query expansion via LLM-based keyword extraction.

Separated from retrieval_module to conform to the rag_contracts Query protocol.

LLM calls funnel through ``rag_contracts.llm_helpers`` so max_tokens is
centrally configured (``OMINIRAG_LLM_MAX_TOKENS``, default 16384) and
empty/length-truncated responses raise loudly instead of silently
producing an empty-keyword dict.
"""

from ..llm import get_llm_client, get_embedding_client
from ..prompt_templates import build_keywords_extraction_prompt
from ..utils.json_parser import safe_json


def extract_keywords(config, client, query):
    from rag_contracts.llm_helpers import safe_chat_complete_with_retry

    prompt = build_keywords_extraction_prompt(
        query=query,
        language="the same language as the user query",
    )
    content = safe_chat_complete_with_retry(
        client,
        model=config.llm_model,
        messages=[{"role": "user", "content": prompt}],
        stage="lightrag.query.extract_keywords",
        temperature=0.0,
    )
    parsed = safe_json(content)
    high_level = parsed.get("high_level_keywords", []) or []
    low_level = parsed.get("low_level_keywords", []) or []

    return {
        "high_level_keywords": [str(item).strip() for item in high_level if str(item).strip()],
        "low_level_keywords": [str(item).strip() for item in low_level if str(item).strip()],
    }


def build_retrieval_query(query, keywords):
    return " | ".join(
        [query] + keywords["high_level_keywords"] + keywords["low_level_keywords"]
    )


def embed_query(config, embed_client, retrieval_query):
    return embed_client.embeddings.create(
        model=config.embedding_model,
        input=retrieval_query,
    ).data[0].embedding


def run(config, query):
    """Full query expansion: keywords + composite query string + query vector."""
    llm_client = get_llm_client(config)
    embed_client = get_embedding_client(config)
    keywords = extract_keywords(config, llm_client, query)
    retrieval_query = build_retrieval_query(query, keywords)
    query_vec = embed_query(config, embed_client, retrieval_query)
    return {
        "keywords": keywords,
        "retrieval_query": retrieval_query,
        "query_vec": query_vec,
    }
