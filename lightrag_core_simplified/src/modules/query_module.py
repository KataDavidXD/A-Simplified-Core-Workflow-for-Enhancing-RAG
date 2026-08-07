"""Query expansion via an injectable completion boundary."""

from ..completion import OpenAICompletionGateway, complete_text
from ..llm import get_embedding_client, get_llm_client
from ..prompt_templates import build_keywords_extraction_prompt
from ..utils.json_parser import safe_json


def extract_keywords(
    config,
    client,
    query,
    *,
    completion_gateway=None,
    failure_reporter=None,
):
    prompt = build_keywords_extraction_prompt(
        query=query,
        language="the same language as the user query",
    )
    gateway = completion_gateway or OpenAICompletionGateway(client)
    content = complete_text(
        gateway,
        model=config.llm_model,
        messages=[{"role": "user", "content": prompt}],
        stage="lightrag.query.extract_keywords",
        temperature=0.0,
        failure_reporter=failure_reporter,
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


def run(
    config,
    query,
    *,
    completion_gateway=None,
    failure_reporter=None,
    embedding_client=None,
):
    """Full query expansion: keywords + composite query string + query vector."""
    llm_client = None if completion_gateway is not None else get_llm_client(config)
    embed_client = embedding_client or get_embedding_client(config)
    keywords = extract_keywords(
        config,
        llm_client,
        query,
        completion_gateway=completion_gateway,
        failure_reporter=failure_reporter,
    )
    retrieval_query = build_retrieval_query(query, keywords)
    query_vec = embed_query(config, embed_client, retrieval_query)
    return {
        "keywords": keywords,
        "retrieval_query": retrieval_query,
        "query_vec": query_vec,
    }
