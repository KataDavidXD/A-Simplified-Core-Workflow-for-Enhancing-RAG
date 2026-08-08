"""Vector + Knowledge Graph retrieval.

This module now handles only Stage 4 (Retrieval). Query expansion, context
compression (reranking), and answer generation have been split into
query_module, reranking_module, and generation_module respectively.
"""

import json

import numpy as np

from ..store.chunk_store import ChunkStore
from ..store.graph_store import GraphStore
from ..store.kv_store import KVStore
from ..store.vector_store import VectorStore
from ..utils.json_file import save
from . import generation_module, query_module, reranking_module

_chunk_store_cache: dict[str, ChunkStore] = {}
_kv_store_cache: dict[str, KVStore] = {}
_graph_store_cache: dict[str, GraphStore] = {}


def _get_chunk_store(base_dir: str) -> ChunkStore:
    if base_dir not in _chunk_store_cache:
        _chunk_store_cache[base_dir] = ChunkStore(base_dir=base_dir)
    return _chunk_store_cache[base_dir]


def _get_kv_store(base_dir: str) -> KVStore:
    if base_dir not in _kv_store_cache:
        _kv_store_cache[base_dir] = KVStore(base_dir=base_dir)
    return _kv_store_cache[base_dir]


def _get_graph_store(base_dir: str) -> GraphStore:
    if base_dir not in _graph_store_cache:
        _graph_store_cache[base_dir] = GraphStore(base_dir=base_dir)
    return _graph_store_cache[base_dir]


# ---------- vector math helpers ----------

def score_vectors(query_vec, vectors):
    """Batch cosine similarity using numpy for speed."""
    if not vectors:
        return []
    keys = list(vectors.keys())
    dim = len(query_vec)
    valid_keys = []
    valid_vecs = []
    for k in keys:
        v = vectors[k]
        if v and len(v) == dim:
            valid_keys.append(k)
            valid_vecs.append(v)
    if not valid_vecs:
        return []
    mat = np.array(valid_vecs, dtype=np.float32)
    qvec = np.array(query_vec, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    qnorm = np.linalg.norm(qvec)
    denom = norms * qnorm
    denom[denom == 0] = 1.0
    sims = mat @ qvec / denom
    order = np.argsort(-sims)
    return [(valid_keys[i], float(sims[i])) for i in order]


def dedupe_scored_items(items, top_k):
    deduped = []
    seen = set()
    for item in items:
        item_id = item[0]
        if item_id in seen:
            continue
        seen.add(item_id)
        deduped.append(item)
        if len(deduped) >= top_k:
            break
    return deduped


# ---------- KG seed / expansion helpers ----------

def get_seed_nodes(top_relations):
    nodes = set()
    for rel_id, _ in top_relations:
        if "->" not in rel_id:
            continue
        source, target = rel_id.split("->", 1)
        nodes.add(source)
        nodes.add(target)
    return nodes


def _flatten_sep(values):
    """Split ``<SEP>``-joined entries (LightRAG storage convention).

    LightRAG persists multi-valued KG fields such as ``source_doc_ids`` /
    ``source_chunk_ids`` as a single list element containing ``<SEP>``-
    joined identifiers, e.g. ``["chunk-A<SEP>chunk-B<SEP>chunk-C"]``.
    Downstream code expects a flat list ``["chunk-A", "chunk-B", "chunk-C"]``
    so set intersections work; without this normalisation every
    intersection check below returns the empty set and ``top_chunks``
    falls through to an empty list, which silently masks retrieval as a
    "the KG has no relevant chunks" answer.  Traced 2026-05-14.

    Despite the misleading field name, the values are actually
    ``chunk-*`` identifiers (LightRAG's "doc_id" is per-chunk in this
    schema).  Treat the flattened output as chunk IDs.
    """
    flat = []
    for v in values or []:
        if isinstance(v, str) and "<SEP>" in v:
            flat.extend(p for p in v.split("<SEP>") if p)
        elif v:
            flat.append(v)
    return flat


def get_seed_nodes_from_chunks(graph, chunk_store, top_chunks):
    chunk_ids_in_top = {item[0] for item in top_chunks}
    nodes = set()
    for node in graph.get("nodes", []):
        node_chunk_ids = set(_flatten_sep(node.get("source_doc_ids", [])))
        if chunk_ids_in_top.intersection(node_chunk_ids):
            nodes.add(node["name"])
    return nodes


def get_seed_nodes_from_keywords(graph, keywords):
    nodes = set()
    keyword_set = {keyword.lower() for keyword in keywords}
    if not keyword_set:
        return nodes
    for node in graph.get("nodes", []):
        name = node.get("name", "")
        name_lower = name.lower()
        description = str(node.get("description", "")).lower()
        if any(keyword in name_lower or keyword in description for keyword in keyword_set):
            nodes.add(name)
    return nodes


def multi_hop_expand(graph, seed_nodes, hops=2, max_nodes=30):
    nodes = set(seed_nodes)
    if not nodes:
        return {"nodes": [], "edges": []}
    for _ in range(hops):
        expanded = set(nodes)
        for edge in graph.get("edges", []):
            if edge["source"] in nodes or edge["target"] in nodes:
                expanded.add(edge["source"])
                expanded.add(edge["target"])
        nodes = expanded
        if len(nodes) >= max_nodes:
            break
    ordered_nodes = []
    selected = set()
    for node in graph.get("nodes", []):
        name = node.get("name")
        if name in nodes and name not in selected:
            ordered_nodes.append(node)
            selected.add(name)
        if len(ordered_nodes) >= max_nodes:
            break
    selected_names = {node["name"] for node in ordered_nodes}
    edges = [
        edge
        for edge in graph.get("edges", [])
        if edge["source"] in selected_names or edge["target"] in selected_names
    ]
    return {"nodes": ordered_nodes, "edges": edges}


def filter_subgraph(subgraph, top_relations, max_edges=20):
    if not subgraph["edges"]:
        return subgraph
    important = set()
    for rel_id, _ in top_relations:
        if "->" not in rel_id:
            continue
        source, target = rel_id.split("->", 1)
        important.add(source)
        important.add(target)
    if not important:
        return {
            "nodes": subgraph["nodes"],
            "edges": subgraph["edges"][:max_edges],
        }
    edges = []
    for edge in subgraph["edges"]:
        if edge["source"] in important or edge["target"] in important:
            edges.append(edge)
        if len(edges) >= max_edges:
            break
    return {"nodes": subgraph["nodes"], "edges": edges}


def select_kv_items(kv_items, subgraph, top_chunks, chunk_store, max_facts):
    node_names = {node["name"] for node in subgraph.get("nodes", [])}
    chunk_ids = {item[0] for item in top_chunks}
    doc_ids = set()
    for chunk_id in chunk_ids:
        chunk = chunk_store.get(chunk_id) or {}
        doc_ids.update(_flatten_sep(chunk.get("doc_ids", [])))
    selected = []
    for item in kv_items:
        keys = item.get("key", [])
        item_chunk_ids = set(_flatten_sep(item.get("source_chunk_ids", [])))
        item_doc_ids = set(_flatten_sep(item.get("source_doc_ids", [])))
        if item_chunk_ids.intersection(chunk_ids):
            selected.append(item)
        elif item_doc_ids.intersection(doc_ids):
            selected.append(item)
        elif any(key in node_names for key in keys):
            selected.append(item)
        if len(selected) >= max_facts:
            break
    return selected


def collect_related_doc_ids(subgraph, top_entities, top_relations, chunk_store, top_chunks):
    """Collect ``chunk-*`` IDs related to the KG subgraph and top-k results.

    Despite the legacy "doc_ids" name, every value returned by this
    function is a chunk identifier (``chunk-...``).  The LightRAG store
    persists multi-valued KG fields as ``<SEP>``-joined strings; we
    flatten those before doing any set operation -- otherwise the
    downstream filter in :func:`expand_chunks_with_graph_context`
    always returns the empty list and the KG-path top_chunks are
    silently empty.  Traced 2026-05-14.
    """
    chunk_ids = set()
    for node in subgraph.get("nodes", []):
        chunk_ids.update(_flatten_sep(node.get("source_doc_ids", [])))
    for edge in subgraph.get("edges", []):
        chunk_ids.update(_flatten_sep(edge.get("source_doc_ids", [])))
    for entity_name, _ in top_entities:
        for node in subgraph.get("nodes", []):
            if node.get("name") == entity_name:
                chunk_ids.update(_flatten_sep(node.get("source_doc_ids", [])))
    relation_ids = {relation_id for relation_id, _ in top_relations}
    for edge in subgraph.get("edges", []):
        edge_id = f"{edge.get('source', '')}->{edge.get('target', '')}"
        if edge_id in relation_ids:
            chunk_ids.update(_flatten_sep(edge.get("source_doc_ids", [])))
    for chunk_id, _ in top_chunks:
        chunk_ids.add(chunk_id)
    return chunk_ids


def expand_chunks_with_graph_context(chunk_scores, chunk_store, related_chunk_ids, top_k):
    """Keep only ``chunk_scores`` rows whose ID belongs to the KG subgraph.

    ``related_chunk_ids`` is the set produced by
    :func:`collect_related_doc_ids` -- a set of ``chunk-*`` identifiers
    after ``<SEP>`` flattening.  We compare directly against
    ``chunk_id`` (the row key in ``chunk_scores``) rather than against
    the chunk-level ``doc_ids`` field, because the LightRAG KG records
    chunk-IDs in its ``source_doc_ids`` (the field name is a vestige
    of an earlier two-tier doc/chunk schema that never materialised).

    Design note (2026-05-14, post-architectural-audit):
    A previous revision supplemented Pass 1 with direct top-k cosine
    chunks (Pass 2) when KG linkage was sparse.  That conflated the
    paper's ``hybrid`` mode (this function) with the ``mix`` mode
    (``hybrid`` + naive top-k, implemented as ``lightrag_graph`` +
    ``lightrag_vector_enrich`` post-retrieval) and destroyed the
    AG-UCT discrimination signal between the two modes.  Reverted so
    KG-filter is the defining characteristic of ``lightrag_graph``
    again: pure-KG retrieval is honestly limited when the KG cannot
    surface chunks for a given query, and AG-UCT learns to prefer
    ``mix`` (KG + vector_enrich) over ``hybrid`` (KG-only) via the
    observed reward signal -- which is exactly what the paper claims
    and what the search is meant to verify.
    """
    if not related_chunk_ids:
        return []
    expanded = []
    for chunk_id, score in chunk_scores:
        if chunk_id in related_chunk_ids:
            expanded.append((chunk_id, score))
        if len(expanded) >= top_k:
            break
    return expanded


def build_structured_context(config, subgraph, kv_items, top_chunks, chunk_store):
    entities = []
    for node in subgraph.get("nodes", [])[:config.max_context_entities]:
        entities.append({
            "entity_name": node["name"],
            "entity_type": node.get("type", "Other"),
            "description": node.get("description", ""),
        })
    relations = []
    for edge in subgraph.get("edges", [])[:config.max_context_relations]:
        relations.append({
            "source": edge["source"],
            "target": edge["target"],
            "keywords": edge.get("keywords", []),
            "description": edge.get("description", ""),
        })
    facts = []
    for item in kv_items[:config.max_context_facts]:
        facts.append({
            "key": item.get("key", []),
            "value": item.get("value", ""),
        })
    chunks = []
    references = []
    for idx, chunk_item in enumerate(top_chunks[:config.max_context_chunks], start=1):
        chunk_id, score = chunk_item[:2]
        chunk = chunk_store.get(chunk_id) or {}
        reference_id = f"ref_{idx}"
        doc_ids = chunk.get("doc_ids", [])
        title = doc_ids[0] if doc_ids else chunk_id
        chunks.append({
            "reference_id": reference_id,
            "score": round(score, 4),
            "content": chunk.get("content", ""),
        })
        references.append(f"[{reference_id}] {title}")

    context_data = f"""
Knowledge Graph Data (Entity):

```json
{json.dumps(entities, ensure_ascii=False, indent=2)}
```

Knowledge Graph Data (Relationship):

```json
{json.dumps(relations, ensure_ascii=False, indent=2)}
```

Supporting Facts:

```json
{json.dumps(facts, ensure_ascii=False, indent=2)}
```

Document Chunks (Each entry has a reference_id refer to the Reference Document List):

```json
{json.dumps(chunks, ensure_ascii=False, indent=2)}
```

Reference Document List:

```
{chr(10).join(references)}
```
""".strip()

    return {
        "entities": entities,
        "relations": relations,
        "facts": facts,
        "chunks": chunks,
        "references": references,
        "context_data": context_data,
    }


# ---------- public API ----------

def retrieve(config, query, query_result):
    """KG retrieval (paper's hybrid mode): entity/relation VDB + source chunks.

    Always performs KG-based retrieval:
    1. Score entities and relations via embedding cosine similarity
    2. Build seed nodes from top relations, entities, and keywords
    3. Expand subgraph via multi-hop traversal
    4. Find entity/relation source chunks via doc_id metadata
    5. Assemble structured context

    Direct chunk VDB top-k is NOT included here (that is the job of
    lightrag_vector_enrich PostRetrieval, which together with this
    function implements the paper's "mix" mode).

    Parameters
    ----------
    config : Config
    query : str
    query_result : dict
        Output of query_module.run() containing keywords, retrieval_query, query_vec.

    Returns
    -------
    dict with entities, chunks, relations, subgraph, facts, raw_context, references, context_chunks.
    """
    keywords = query_result["keywords"]
    query_vec = query_result["query_vec"]

    base_dir = getattr(config, "working_dir", "./exp_data")
    chunk_vector_store = VectorStore.get("chunks", base_dir=base_dir)
    entity_vector_store = VectorStore.get("entities", base_dir=base_dir)
    relation_vector_store = VectorStore.get("relationships", base_dir=base_dir)
    chunk_store = _get_chunk_store(base_dir)
    kv_items = _get_kv_store(base_dir).data
    graph = _get_graph_store(base_dir).load()

    chunk_scores = score_vectors(query_vec, chunk_vector_store.vectors)
    entity_scores = score_vectors(query_vec, entity_vector_store.vectors)
    relation_scores = score_vectors(query_vec, relation_vector_store.vectors)

    top_entities = entity_scores[:config.top_k_entities]
    top_relations = relation_scores[:config.top_k_relations]

    keyword_seed_nodes = get_seed_nodes_from_keywords(
        graph,
        keywords["low_level_keywords"] + keywords["high_level_keywords"],
    )

    seed_nodes = get_seed_nodes(top_relations)
    seed_nodes.update(entity_id for entity_id, _ in top_entities)
    seed_nodes.update(keyword_seed_nodes)
    if not seed_nodes:
        seed_nodes = get_seed_nodes_from_chunks(graph, chunk_store,
                                                chunk_scores[:config.top_k_chunks])

    subgraph = multi_hop_expand(
        graph, seed_nodes, hops=config.subgraph_hops, max_nodes=config.max_subgraph_nodes,
    )

    subgraph = filter_subgraph(subgraph, top_relations, max_edges=config.max_subgraph_edges)
    related_doc_ids = collect_related_doc_ids(
        subgraph, top_entities, top_relations, chunk_store, [],
    )
    graph_context_chunks = expand_chunks_with_graph_context(
        chunk_scores, chunk_store, related_doc_ids, config.max_context_chunks + 2,
    )
    top_chunks = dedupe_scored_items(graph_context_chunks, config.top_k_chunks)
    selected_kv = select_kv_items(kv_items, subgraph, top_chunks, chunk_store, config.max_context_facts)
    structured_context = build_structured_context(config, subgraph, selected_kv, top_chunks, chunk_store)

    return {
        "mode": "graph",
        "query": query,
        "keywords": keywords,
        "entities": top_entities,
        "entities_structured": structured_context["entities"],
        "chunks": top_chunks,
        "relations": top_relations,
        "subgraph": subgraph,
        "facts": selected_kv,
        "raw_context": structured_context["context_data"],
        "references": structured_context["references"],
        "context_chunks": structured_context["chunks"],
    }


def run(
    config,
    query,
    mode=None,
    *,
    completion_gateway=None,
    failure_reporter=None,
    embedding_client=None,
    result_path=None,
):
    """Run query -> KG retrieval -> compression -> answer generation.

    The standalone simplified workflow owns only the graph retrieval path.
    The main RAGSpace runtime composes optional vector enrichment separately.
    Provider and embedding clients can be injected for isolated environments
    and tests; no failure is replaced by an empty answer.
    """

    if mode not in (None, "graph"):
        raise ValueError(
            "standalone LightRAG supports mode='graph' only; compose "
            "lightrag_vector_enrich in RAGSpace for graph+vector retrieval"
        )

    query_result = query_module.run(
        config,
        query,
        completion_gateway=completion_gateway,
        failure_reporter=failure_reporter,
        embedding_client=embedding_client,
    )
    retrieval_result = retrieve(config, query, query_result)
    compressed = reranking_module.run(
        config,
        query,
        retrieval_result["raw_context"],
        completion_gateway=completion_gateway,
        failure_reporter=failure_reporter,
    )
    answer = generation_module.run(
        config,
        query,
        compressed,
        completion_gateway=completion_gateway,
        failure_reporter=failure_reporter,
    )

    result = {
        **retrieval_result,
        "context": compressed,
        "answer": answer,
    }
    if result_path is not None:
        save(str(result_path), result)
    return result
