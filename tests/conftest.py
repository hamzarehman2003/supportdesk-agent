"""Shared fixtures: a scripted LLM, a fake retriever and an in-memory MCP server.

The agent tests run the real graph, the real MCP server (in memory) and the real
ticket store. Only the LLM and the vector search are replaced, so no API key, model
download or network access is needed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from supportdesk.agent import prompts
from supportdesk.agent.graph import build_graph
from supportdesk.agent.llm import LLMResult, ToolCall
from supportdesk.agent.mcp_client import MCPTools
from supportdesk.config import Settings
from supportdesk.mcp_server.server import create_server
from supportdesk.mcp_server.store import TicketStore
from supportdesk.retrieval.engine import Hit

CORS_HIT = Hit(
    page_path="fastapi/tutorial/cors.md",
    page_title="CORS (Cross-Origin Resource Sharing)",
    product="FastAPI",
    section="Use CORSMiddleware",
    url="https://fastapi.tiangolo.com/tutorial/cors/#use-corsmiddleware",
    text="Import CORSMiddleware and add it with app.add_middleware(CORSMiddleware, "
    "allow_origins=origins).",
    score=0.97,
)


class FakeRetriever:
    def __init__(self, hits: list[Hit] | None = None):
        self.hits = [CORS_HIT] if hits is None else hits
        self.queries: list[tuple[str, str | None]] = []

    def search(self, query, mode=None, top_k=None, product=None):
        self.queries.append((query, mode))
        return self.hits[: top_k or 5]


@dataclass
class ScriptedLLM:
    """Answers each agent node from a script, keyed by which system prompt it receives."""

    intent: str = "docs"
    search_query: str = "how to enable CORS in FastAPI"
    grades: list[bool] = field(default_factory=lambda: [True])
    rewritten_query: str = "CORSMiddleware allow_origins"
    answer: str = "Add CORSMiddleware with app.add_middleware [1]."
    chat: str = "Hello! Ask me about the docs."
    support: list[LLMResult] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)

    async def complete(self, messages, *, tools=None, json_mode=False, on_token=None,
                       max_tokens=None) -> LLMResult:  # fmt: skip
        system = messages[0]["content"]
        node = {
            prompts.ROUTER: "route",
            prompts.GRADER: "grade",
            prompts.REWRITER: "rewrite",
            prompts.ANSWER: "answer",
            prompts.CHAT: "chat",
            prompts.SUPPORT: "support",
        }[system]
        self.calls.append({"node": node, "messages": messages, "tools": tools})
        if node == "route":
            return self._json({"intent": self.intent, "search_query": self.search_query})
        if node == "grade":
            verdict = self.grades.pop(0) if self.grades else False
            return self._json({"sufficient": verdict, "reason": "scripted"})
        if node == "rewrite":
            return self._json({"query": self.rewritten_query})
        if node == "support":
            result = self.support.pop(0)
            self._stream(result.content, on_token)
            return result
        text = self.answer if node == "answer" else self.chat
        self._stream(text, on_token)
        return LLMResult(content=text, prompt_tokens=50, completion_tokens=20, cost_usd=0.0002)

    @staticmethod
    def _json(value: dict) -> LLMResult:
        return LLMResult(content=json.dumps(value), prompt_tokens=30, completion_tokens=8,
                         cost_usd=0.0001)  # fmt: skip

    @staticmethod
    def _stream(text: str, on_token: Callable | None) -> None:
        if on_token:
            for i in range(0, len(text), 7):  # arbitrary small pieces, like real token deltas
                on_token(text[i : i + 7])

    def nodes(self) -> list[str]:
        return [call["node"] for call in self.calls]


def tool_call(name: str, **arguments) -> LLMResult:
    return LLMResult(tool_calls=[ToolCall(id=f"call_{name}", name=name, arguments=arguments)],
                     prompt_tokens=80, completion_tokens=15, cost_usd=0.0003)  # fmt: skip


def say(text: str) -> LLMResult:
    return LLMResult(content=text, prompt_tokens=90, completion_tokens=25, cost_usd=0.0003)


def tavily_transport(results: list[dict] | None = None) -> httpx.MockTransport:
    """Stands in for the Tavily and Resend HTTP APIs."""
    results = results if results is not None else [
        {"title": "Uvicorn settings", "url": "https://www.uvicorn.org/settings/",
         "content": "--limit-max-requests terminates the process after N requests."}
    ]  # fmt: skip

    def handler(request: httpx.Request) -> httpx.Response:
        if "tavily" in request.url.host:
            return httpx.Response(200, json={"results": results})
        if "resend" in request.url.host:
            return httpx.Response(200, json={"id": "re_123"})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@dataclass
class Env:
    settings: Settings
    retriever: FakeRetriever
    store: TicketStore
    server: object
    tools: MCPTools

    def graph(self, llm: ScriptedLLM, checkpointer=None):
        return build_graph(llm, self.tools, self.settings, checkpointer or InMemorySaver())


@pytest.fixture
def make_env():
    def _make(
        hits: list[Hit] | None = None,
        web_results: list[dict] | None = None,
        tavily_key: str | None = "tvly-test",
        resend_key: str | None = None,
    ) -> Env:
        settings = Settings(
            _env_file=None,
            database_url="sqlite:///:memory:",
            tavily_api_key=tavily_key,
            resend_api_key=resend_key,
            approval_secret="test-secret",
            langfuse_public_key=None,
            langfuse_secret_key=None,
        )
        retriever = FakeRetriever(hits)
        store = TicketStore(settings.database_url)
        http_client = httpx.AsyncClient(transport=tavily_transport(web_results))
        server = create_server(settings, retriever=retriever, store=store,
                               http_client=http_client)  # fmt: skip
        return Env(settings, retriever, store, server, MCPTools(server))

    return _make


@pytest.fixture
def env(make_env) -> Env:
    return make_env()


async def collect(graph, session_id: str, **turn) -> tuple[list[dict], dict]:
    """Run a turn and return (all events, the final event)."""
    from supportdesk.agent.runner import run_turn

    events = [event async for event in run_turn(graph, session_id, **turn)]
    return events, events[-1]
