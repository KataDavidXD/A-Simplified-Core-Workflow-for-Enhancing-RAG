import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")

Provider = Literal["openai", "local"]


@dataclass
class Config:
    # Default flipped from "local" to "openai" per RAGSpace project policy:
    # no local-chat-LLM endpoint is run in this deployment.  All chat goes
    # through the remote OpenRouter base URL configured in RAGSpace/.env
    # (LLM_BASE_URL + LLM_API_KEY).  Local services are limited to the
    # Qwen3-Embedding-0.6B vLLM (:8001) and the Self-RAG vLLM (:8002) -- both
    # configured explicitly by their respective adapters.  Constructing
    # Config(provider="local") will resolve to 127.0.0.1:18888 / :18889,
    # which are NOT running and produce connection-refused errors.
    provider: Provider = "openai"

    llm_base_url: str = field(init=False)
    embedding_base_url: str = field(init=False)

    llm_api_key: str = ''
    embedding_api_key: str = ''

    llm_model: str = field(init=False)
    embedding_model: str = field(init=False)

    working_dir: str = "./exp_data"

    chunk_size: int = 1200
    chunk_overlap: int = 100

    retrieval_mode: str = "hybrid"
    # Defaults aligned to LightRAG official constants
    # (lightrag/constants.py: DEFAULT_TOP_K=40, DEFAULT_CHUNK_TOP_K=20,
    # DEFAULT_RELATED_CHUNK_NUMBER=5) on 2026-05-14.
    #
    # Old RAGSpace defaults (top_k_entities=10, top_k_relations=8,
    # top_k_chunks=8) were ~4-5x SMALLER than paper, which directly caused
    # the V3 demo's pure-KG silent-failure symptoms: a small top-K KG
    # subgraph produced an equally small ``related_chunk_ids`` set, so
    # ``expand_chunks_with_graph_context``'s intersection with the
    # chunk_scores VDB came back empty for any query whose answer chunk
    # was not adjacent to a top-10 entity/relation.  Bumping to paper
    # canonical values restores the recall behaviour the LightRAG paper
    # reports for hybrid-mode chunk surfacing.  The KG-filter logic
    # itself is unchanged -- this is purely an input-size knob.
    top_k_chunks: int = 20
    top_k_entities: int = 40
    top_k_relations: int = 40
    # The subgraph caps must be big enough that 2-hop expansion from a
    # 40-entity-seed start does not get truncated below paper recall.
    # 40 entity seeds + the source/target endpoints of 40 top relations
    # already gives ~80-120 seed nodes before any hop, so the old
    # max_subgraph_nodes=40 / max_subgraph_edges=30 caps were the
    # true bottleneck for paper-defaults retrieval.
    max_subgraph_nodes: int = 120
    max_subgraph_edges: int = 80
    max_context_chunks: int = 10
    max_context_entities: int = 40
    max_context_relations: int = 40
    max_context_facts: int = 12
    subgraph_hops: int = 2

    def __post_init__(self):
        if self.provider == "local":
            self.llm_base_url = os.getenv(
                "LOCAL_LLM_BASE_URL", "http://127.0.0.1:18888/v1"
            )
            self.embedding_base_url = os.getenv(
                "LOCAL_EMBEDDING_BASE_URL", "http://127.0.0.1:18889/v1"
            )

            self.llm_model = os.getenv(
                "LOCAL_LLM_MODEL", "Qwen3-30B-A3B-Instruct-2507"
            )
            self.embedding_model = os.getenv(
                "LOCAL_EMBEDDING_MODEL", "Qwen3-Embedding-0.6B"
            )

        elif self.provider == "openai":
            base_url = os.getenv("OPENAI_BASE_URL")
            api_key = os.getenv("OPENAI_API_KEY")

            self.llm_base_url = base_url
            self.embedding_base_url = base_url
            self.llm_api_key = api_key
            self.embedding_api_key = api_key

            self.llm_model = os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
            self.embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

if __name__ == "__main__":
    config = Config("openai")
    print(config)
