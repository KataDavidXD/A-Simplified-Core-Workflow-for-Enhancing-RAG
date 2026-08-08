# Simplified LightRAG workflow

This project contains the component-oriented LightRAG workflow.  It is a
separate distribution named `lightrag-core-simplified`; it consumes the
official `lightrag-hku==1.5.6` package instead of pretending to be that
package or relying on the empty historical `LightRAG` gitlink.

## Setup

Create an isolated environment for this child project and install it:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e .
```

Create `lightrag_core_simplified/.env` and set the OpenAI-compatible resources
read by `lightrag_core_simplified/src/config.py`:

```dotenv
OPENAI_BASE_URL=https://your-provider.example/v1
OPENAI_API_KEY=replace-me
OPENAI_LLM_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

Do not commit the populated `.env`; it is excluded by `.gitignore`.

## Run

Download the example data, build the index, and query it:

```bash
.venv/Scripts/python download.py
.venv/Scripts/python -m lightrag_core_simplified.src.main_index
.venv/Scripts/python -m lightrag_core_simplified.src.main_query
```

The standalone query command runs the simplified graph-retrieval path. The
main RAGSpace runtime composes `lightrag_vector_enrich` separately when the
search configuration requests graph-plus-vector retrieval. Both paths require
a prepared index and explicit provider/embedding configuration; installation
and import tests do not constitute a real corpus/model E2E.

The simplified chunking adapter intentionally imports
`lightrag.chunker.token_size.chunking_by_token_size`, the public location in
the pinned 1.5.6 release.
