"""Narrow completion and failure-reporting boundary for the Light adapter.

The simplified project owns this interface and translates its results at the
current RAGSpace adapter boundary.  Callers may inject any gateway that
implements ``complete``; the default gateway only adapts an existing
OpenAI-compatible client.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

DEFAULT_MAX_TOKENS = 16384


class CompletionGateway(Protocol):
    def complete(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str: ...


class FailureReporter(Protocol):
    def record(
        self,
        *,
        stage: str,
        error: Exception,
        extra: Mapping[str, Any] | None = None,
    ) -> None: ...


class OpenAICompletionGateway:
    """Adapt an already-configured OpenAI-compatible client."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def complete(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        request: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
        }
        if temperature is not None:
            request["temperature"] = temperature
        if max_tokens is not None:
            request["max_tokens"] = max_tokens

        response = self._client.chat.completions.create(**request)
        choices = getattr(response, "choices", None)
        if not choices:
            raise RuntimeError("completion response contains no choices")

        choice = choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise RuntimeError("completion response was truncated by max_tokens")

        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("completion response contains no usable text")
        return content


def _record_failure(
    reporter: FailureReporter | None,
    *,
    stage: str,
    error: Exception,
    extra: Mapping[str, Any] | None,
) -> None:
    if reporter is None:
        return
    try:
        reporter.record(stage=stage, error=error, extra=dict(extra or {}))
    except Exception:
        # Reporting must never mask the provider or validation error that the
        # caller needs to handle.
        return


def complete_text(
    gateway: CompletionGateway,
    *,
    model: str,
    messages: Sequence[Mapping[str, str]],
    stage: str,
    temperature: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    failure_reporter: FailureReporter | None = None,
    failure_extra: Mapping[str, Any] | None = None,
) -> str:
    """Return validated completion text, reporting and re-raising failures."""

    try:
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        content = gateway.complete(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"{stage}: completion returned no usable text")
        return content.strip()
    except Exception as error:
        _record_failure(
            failure_reporter,
            stage=stage,
            error=error,
            extra=failure_extra,
        )
        raise
