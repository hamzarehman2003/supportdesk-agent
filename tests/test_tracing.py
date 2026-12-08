"""Tracing is verified against an in-memory span exporter, so no Langfuse account is needed."""

from __future__ import annotations

import pytest

from supportdesk import tracing
from supportdesk.config import Settings
from tests.conftest import ScriptedLLM, collect

pytest.importorskip("langfuse")
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)


@pytest.fixture
def exporter():
    exporter = InMemorySpanExporter()
    settings = Settings(
        _env_file=None, langfuse_public_key="pk-test", langfuse_secret_key="sk-test"
    )
    assert tracing.setup_tracing(settings, span_exporter=exporter, tracer_provider=TracerProvider())
    yield exporter
    tracing._client = None


def test_tracing_is_off_without_keys():
    settings = Settings(_env_file=None, langfuse_public_key=None, langfuse_secret_key=None)
    assert tracing.setup_tracing(settings) is False
    with tracing.trace_turn("s1", "hello") as trace:
        trace.finish({"answer": "hi"})  # must be a harmless no-op


async def test_a_turn_becomes_one_trace_with_tool_spans_and_masked_pii(env, exporter):
    graph = env.graph(ScriptedLLM())
    with tracing.trace_turn(
        "session-42", "My email is dana@example.com, how do I enable CORS?"
    ) as t:
        _, final = await collect(graph, "session-42", message="How do I enable CORS?")
        t.finish(final)
    tracing.flush_tracing()

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert {"chat-turn", "search_docs"} <= set(spans)
    turn, tool = spans["chat-turn"], spans["search_docs"]
    assert tool.context.trace_id == turn.context.trace_id  # the tool call is inside the turn
    assert tool.parent is not None

    recorded = " ".join(str(v) for span in spans.values() for v in span.attributes.values())
    assert "dana@example.com" not in recorded
    assert "[EMAIL]" in recorded
    assert "session-42" in recorded
