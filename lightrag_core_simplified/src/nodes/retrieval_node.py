"""REMOVED -- legacy LangGraph node for the standalone LightRAG CLI.

Reached only by the legacy ``lightrag_core_simplified.src.main_query``
entry point.  The OminiRAG runtime uses the LangGraph builder in
:mod:`lightrag_langgraph.main_pipeline` plus the
:class:`lightrag_langgraph.adapters.LightRAGRetrieval` adapter.

The function body has been intentionally replaced with a hard
``RuntimeError``.
"""


def build_node(config):  # noqa: D401  -- intentional stub
    """REMOVED -- raises ``RuntimeError`` on invocation."""
    raise RuntimeError(
        "lightrag_core_simplified.src.nodes.retrieval_node.build_node is "
        "REMOVED.  Use lightrag_langgraph.main_pipeline.build_query_graph "
        "instead.  This call is a bug: nothing in the active pipeline "
        "should reach this function."
    )
