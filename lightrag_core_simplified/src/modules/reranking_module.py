"""REMOVED -- legacy chunk vector enrichment as post-retrieval.

This module is no longer reached by any active pipeline.  The current
"mix"-mode chunk VDB search is implemented by
``lightrag_langgraph.adapters.LightRAGVectorEnrich`` (PostRetrieval),
which manages its own cache via ``ominirag_wtb.vdb_cache`` and uses
``numpy.ndarray`` float32 matrices instead of Python ``list[float]``
(8x more compact, with FIFO eviction).

The function bodies have been intentionally replaced with a hard
``RuntimeError``: importing the module still works (so legacy scripts
that only inspect it do not crash at import time), but invoking
:func:`run` or :func:`score_vectors` fails loudly with a clear
migration message.
"""


_REMOVED_MSG = (
    "lightrag_core_simplified.src.modules.reranking_module is REMOVED. "
    "Use lightrag_langgraph.adapters.LightRAGVectorEnrich instead "
    "(backed by ominirag_wtb.vdb_cache).  This call is a bug: nothing in "
    "the active pipeline should reach this function."
)


def score_vectors(query_vec, vectors):  # noqa: D401  -- intentional stub
    """REMOVED -- raises ``RuntimeError`` on invocation."""
    raise RuntimeError(_REMOVED_MSG)


def run(config, query, top_k=8):  # noqa: D401  -- intentional stub
    """REMOVED -- raises ``RuntimeError`` on invocation."""
    raise RuntimeError(_REMOVED_MSG)
