from __future__ import annotations

import asyncio
import importlib
import sys
import tomllib
import types
import unittest
from pathlib import Path
from unittest.mock import ANY, patch

LIGHT_ROOT = Path(__file__).resolve().parents[1]
if str(LIGHT_ROOT) not in sys.path:
    sys.path.insert(0, str(LIGHT_ROOT))


def _install_import_only_upstream_stubs() -> None:
    openai = types.ModuleType("openai")
    openai.OpenAI = object
    sys.modules.setdefault("openai", openai)

    lightrag = types.ModuleType("lightrag")
    lightrag.__path__ = []
    prompt = types.ModuleType("lightrag.prompt")
    prompt.PROMPTS = {
        "DEFAULT_TUPLE_DELIMITER": "<|>",
        "DEFAULT_COMPLETION_DELIMITER": "<END>",
        "keywords_extraction_examples": [],
        "keywords_extraction": "{query} {language} {examples}",
        "summarize_entity_descriptions": "{description_type} {description_name} {description_list}",
    }
    utils = types.ModuleType("lightrag.utils")
    utils.normalize_extracted_info = lambda value, **_: value
    utils.TiktokenTokenizer = object
    utils.compute_mdhash_id = lambda value, **_: value
    chunker = types.ModuleType("lightrag.chunker")
    chunker.__path__ = []
    token_size = types.ModuleType("lightrag.chunker.token_size")
    token_size.chunking_by_token_size = lambda **_: []
    sys.modules["lightrag"] = lightrag
    sys.modules["lightrag.prompt"] = prompt
    sys.modules["lightrag.utils"] = utils
    sys.modules["lightrag.chunker"] = chunker
    sys.modules["lightrag.chunker.token_size"] = token_size

    json_repair = types.ModuleType("json_repair")
    json_repair.repair_json = lambda value, **_: value
    sys.modules["json_repair"] = json_repair

    # The standalone orchestration test patches vector math before execution;
    # only an importable module is needed in this lightweight contract suite.
    sys.modules.setdefault("numpy", types.ModuleType("numpy"))


class _Gateway:
    def __init__(self, result="answer", error=None):
        self.result = result
        self.error = error
        self.calls = []

    def complete(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


class _Reporter:
    def __init__(self):
        self.records = []

    def record(self, **kwargs):
        self.records.append(kwargs)


class _Config:
    llm_model = "test-model"


class _Response:
    def __init__(self, content="answer", finish_reason="stop"):
        self.choices = [
            types.SimpleNamespace(
                finish_reason=finish_reason,
                message=types.SimpleNamespace(content=content),
            )
        ]


class _OpenAIClient:
    def __init__(self, response):
        self.calls = []
        self.response = response
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class TestCompletionBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _install_import_only_upstream_stubs()

    def test_boundary_returns_text_and_preserves_call_signature(self) -> None:
        boundary = importlib.import_module("lightrag_core_simplified.src.completion")
        gateway = _Gateway("  usable text  ")

        result = boundary.complete_text(
            gateway,
            model="model",
            messages=[{"role": "user", "content": "hello"}],
            stage="stage",
            temperature=0.0,
            max_tokens=123,
        )

        self.assertEqual(result, "usable text")
        self.assertEqual(gateway.calls[0]["max_tokens"], 123)

    def test_boundary_uses_a_recordable_explicit_default_budget(self) -> None:
        boundary = importlib.import_module("lightrag_core_simplified.src.completion")
        gateway = _Gateway()

        boundary.complete_text(
            gateway,
            model="model",
            messages=[],
            stage="stage",
        )

        self.assertEqual(boundary.DEFAULT_MAX_TOKENS, 16384)
        self.assertEqual(gateway.calls[0]["max_tokens"], 16384)

    def test_boundary_reports_and_reraises_the_original_error(self) -> None:
        boundary = importlib.import_module("lightrag_core_simplified.src.completion")
        error = RuntimeError("provider failed")
        gateway = _Gateway(error=error)
        reporter = _Reporter()

        with self.assertRaises(RuntimeError) as raised:
            boundary.complete_text(
                gateway,
                model="model",
                messages=[],
                stage="stage",
                failure_reporter=reporter,
            )

        self.assertIs(raised.exception, error)
        self.assertIs(reporter.records[0]["error"], error)

    def test_openai_gateway_rejects_length_truncation(self) -> None:
        boundary = importlib.import_module("lightrag_core_simplified.src.completion")
        gateway = boundary.OpenAICompletionGateway(
            _OpenAIClient(_Response(finish_reason="length"))
        )

        with self.assertRaisesRegex(RuntimeError, "truncated"):
            gateway.complete(
                model="model",
                messages=[{"role": "user", "content": "hello"}],
            )

    def test_query_generation_and_graph_accept_the_injected_boundary(self) -> None:
        query_module = importlib.import_module(
            "lightrag_core_simplified.src.modules.query_module"
        )
        generation_module = importlib.import_module(
            "lightrag_core_simplified.src.modules.generation_module"
        )
        graph_module = importlib.import_module(
            "lightrag_core_simplified.src.modules.graph_module"
        )

        query_gateway = _Gateway(
            '{"high_level_keywords":["topic"],"low_level_keywords":["term"]}'
        )
        keywords = query_module.extract_keywords(
            _Config(),
            object(),
            "question",
            completion_gateway=query_gateway,
        )
        answer = generation_module.generate_answer(
            _Config(),
            object(),
            "question",
            "context",
            completion_gateway=_Gateway("answer"),
        )
        summary = graph_module._summarize_description(
            object(),
            _Config(),
            "Entity",
            "name",
            ["one", "two"],
            completion_gateway=_Gateway("summary"),
        )

        self.assertEqual(keywords["high_level_keywords"], ["topic"])
        self.assertEqual(answer, "answer")
        self.assertEqual(summary, "summary")

    def test_graph_completion_error_is_reported_and_propagated(self) -> None:
        graph_module = importlib.import_module(
            "lightrag_core_simplified.src.modules.graph_module"
        )
        error = RuntimeError("summary failed")
        reporter = _Reporter()

        with self.assertRaises(RuntimeError) as raised:
            graph_module._summarize_description(
                object(),
                _Config(),
                "Entity",
                "name",
                ["one", "two"],
                completion_gateway=_Gateway(error=error),
                failure_reporter=reporter,
            )

        self.assertIs(raised.exception, error)
        self.assertEqual(reporter.records[0]["stage"], "lightrag.graph.summarise_descriptions")

    def test_official_lightrag_156_chunking_path_and_dependency_are_explicit(self) -> None:
        token_size = sys.modules["lightrag.chunker.token_size"]
        chunking_module = importlib.import_module(
            "lightrag_core_simplified.src.modules.chunking_module"
        )
        metadata = tomllib.loads((LIGHT_ROOT / "pyproject.toml").read_text("utf-8"))

        self.assertIs(
            chunking_module.chunking_by_token_size,
            token_size.chunking_by_token_size,
        )
        self.assertEqual(metadata["project"]["name"], "lightrag-core-simplified")
        self.assertIn("lightrag-hku==1.5.6", metadata["project"]["dependencies"])

    def test_standalone_query_path_composes_injected_components(self) -> None:
        retrieval_module = importlib.import_module(
            "lightrag_core_simplified.src.modules.retrieval_module"
        )
        node_module = importlib.import_module(
            "lightrag_core_simplified.src.nodes.retrieval_node"
        )
        gateway = _Gateway("unused")
        reporter = _Reporter()
        embedding_client = object()
        retrieval_result = {
            "raw_context": "raw evidence",
            "chunks": [],
            "relations": [],
            "subgraph": {},
            "facts": [],
        }

        with (
            patch.object(
                retrieval_module.query_module,
                "run",
                return_value={"keywords": {}, "query_vec": []},
            ) as query_run,
            patch.object(
                retrieval_module,
                "retrieve",
                return_value=retrieval_result,
            ),
            patch.object(
                retrieval_module.reranking_module,
                "run",
                return_value="focused evidence",
            ) as reranking_run,
            patch.object(
                retrieval_module.generation_module,
                "run",
                return_value="answer",
            ) as generation_run,
        ):
            result = retrieval_module.run(
                _Config(),
                "question",
                completion_gateway=gateway,
                failure_reporter=reporter,
                embedding_client=embedding_client,
            )
            node = node_module.build_node(
                _Config(),
                completion_gateway=gateway,
                failure_reporter=reporter,
                embedding_client=embedding_client,
            )
            node_result = asyncio.run(node({"query": "question"}))

        self.assertEqual(result["context"], "focused evidence")
        self.assertEqual(result["answer"], "answer")
        self.assertEqual(node_result, {"result": result})
        query_run.assert_called_with(
            ANY,
            "question",
            completion_gateway=gateway,
            failure_reporter=reporter,
            embedding_client=embedding_client,
        )
        reranking_run.assert_called_with(
            ANY,
            "question",
            "raw evidence",
            completion_gateway=gateway,
            failure_reporter=reporter,
        )
        generation_run.assert_called_with(
            ANY,
            "question",
            "focused evidence",
            completion_gateway=gateway,
            failure_reporter=reporter,
        )


if __name__ == "__main__":
    unittest.main()
