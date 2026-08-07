"""LangGraph node for the standalone simplified LightRAG query path."""

from ..modules import retrieval_module


def build_node(
    config,
    *,
    completion_gateway=None,
    failure_reporter=None,
    embedding_client=None,
):
    """Build one state-update node with explicit provider dependencies."""

    async def node(state):
        result = retrieval_module.run(
            config,
            state["query"],
            mode=state.get("mode"),
            completion_gateway=completion_gateway,
            failure_reporter=failure_reporter,
            embedding_client=embedding_client,
        )
        return {"result": result}

    return node
