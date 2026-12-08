"""The SupportDesk agent as a LangGraph state machine.

    route ─┬─ docs ───► retrieve ─► grade ─┬─ sufficient ─► answer ─► END
           │               ▲               ├─ first miss ─► rewrite ─┘ (back to retrieve)
           │               └───────────────┤
           │                               ├─ second miss ► web_search ─► grade
           │                               └─ web miss ───► refuse ─► END
           ├─ support ► support ⇄ tools ─► approve (human interrupt) ─► act ─► support
           └─ chat ───► chat ─► END

Design notes:
* Corrective RAG: retrieval is graded before answering. One query rewrite is tried,
  then web search, and if nothing supports an answer the agent refuses.
* The human approval is a LangGraph `interrupt` in a node with no side effects, so
  resuming never repeats a tool call. State is checkpointed, so a pending approval
  survives a restart.
* Tools are not implemented here. They are discovered from, and executed on, the MCP server.
"""

from __future__ import annotations

import contextlib
import json
import re
from operator import add
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from supportdesk.agent import prompts
from supportdesk.agent.llm import LLM, parse_json
from supportdesk.agent.mcp_client import MCPTools
from supportdesk.approval import sign_approval
from supportdesk.config import Settings, get_settings
from supportdesk.guardrails import neutralize_injection

HISTORY_MESSAGES = 8
MAX_REWRITES = 1
MAX_SUPPORT_STEPS = 6
SENTINEL = "INSUFFICIENT_CONTEXT"
SUPPORT_TOOLS = ("create_ticket", "get_ticket", "update_ticket", "send_email")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_CITATION_RE = re.compile(r"\[(\d{1,2})\]")


class AgentState(TypedDict, total=False):
    # Conversation memory (persists across turns through the checkpointer).
    messages: Annotated[list[dict], add]
    # Everything below is working state for the current turn; `route` resets it.
    question: str
    intent: str
    search_query: str
    rewrites: int
    documents: list[dict]
    doc_source: str  # "docs" or "web"
    sufficient: bool
    scratch: list[dict]  # tool-calling transcript of the support loop
    steps: int
    pending_email: dict | None
    email_decision: dict | None
    email_status: str  # "", "approved", "rejected"
    answer: str
    citations: list[dict]
    refused: bool
    injection_flagged: bool
    tools_called: list[str]
    usage: list[dict]


def _emit(event: dict) -> None:
    """Send a progress event to whoever is streaming this run (no-op otherwise)."""
    with contextlib.suppress(Exception):
        get_stream_writer()(event)


def _history(state: AgentState, include_current: bool = True) -> list[dict]:
    messages = state.get("messages", [])
    if not include_current and messages and messages[-1]["role"] == "user":
        messages = messages[:-1]
    return messages[-HISTORY_MESSAGES:]


def _recipient_is_known(address: str, state: AgentState, scratch: list[dict]) -> bool:
    """True if the address was typed by the user or returned by a tool in this turn."""
    seen = [m.get("content") or "" for m in state.get("messages", []) if m["role"] == "user"]
    seen += [m.get("content") or "" for m in scratch if m["role"] == "tool"]
    return address.strip().lower() in " ".join(seen).lower()


def _tool_message(call_id: str, result: Any) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, default=str)}


def build_graph(
    llm: LLM,
    tools: MCPTools,
    settings: Settings | None = None,
    checkpointer: Any = None,
):
    settings = settings or get_settings()

    def used(state: AgentState, result) -> list[dict]:
        return [*state.get("usage", []), result]

    # ------------------------------------------------------------------ routing
    async def route(state: AgentState) -> dict:
        result = await llm.complete(
            [{"role": "system", "content": prompts.ROUTER}, *_history(state)],
            json_mode=True,
            max_tokens=200,
        )
        data = parse_json(result.content)
        intent = data.get("intent")
        if intent not in ("docs", "support", "chat"):
            intent = "docs"
        query = str(data.get("search_query") or "").strip() or state["question"]
        return {
            "intent": intent,
            "search_query": query,
            "rewrites": 0,
            "documents": [],
            "doc_source": "docs",
            "sufficient": False,
            "scratch": [],
            "steps": 0,
            "pending_email": None,
            "email_decision": None,
            "email_status": "",
            "answer": "",
            "citations": [],
            "refused": False,
            "injection_flagged": False,
            "tools_called": [],
            "usage": [result.usage("route")],
        }

    # ------------------------------------------------------------- docs branch
    async def retrieve(state: AgentState, config: RunnableConfig) -> dict:
        query = state["search_query"]
        arguments: dict[str, Any] = {"query": query, "top_k": settings.top_k}
        mode = config.get("configurable", {}).get("retrieval_mode")
        if mode:
            arguments["mode"] = mode
        _emit({"type": "tool_start", "tool": "search_docs", "input": {"query": query}})
        result = await tools.call("search_docs", arguments)
        documents, flagged = [], state.get("injection_flagged", False)
        for doc in result.get("results", []):
            text, hit = neutralize_injection(doc.get("text", ""))
            flagged = flagged or hit
            documents.append({**doc, "text": text})
        _emit({"type": "tool_end", "tool": "search_docs", "summary": f"{len(documents)} passages"})
        return {
            "documents": documents,
            "doc_source": "docs",
            "injection_flagged": flagged,
            "tools_called": [*state.get("tools_called", []), "search_docs"],
        }

    async def grade(state: AgentState) -> dict:
        documents = state.get("documents", [])
        if not documents:
            return {"sufficient": False}
        _emit({"type": "status", "text": "Checking whether the results answer the question"})
        result = await llm.complete(
            [
                {"role": "system", "content": prompts.GRADER},
                {
                    "role": "user",
                    "content": f"Question: {state['question']}\n\n"
                    + prompts.format_sources(documents),
                },
            ],
            json_mode=True,
            max_tokens=120,
        )
        verdict = parse_json(result.content).get("sufficient")
        sufficient = verdict is True or str(verdict).lower() == "true"
        return {"sufficient": sufficient, "usage": used(state, result.usage("grade"))}

    def after_grade(state: AgentState) -> str:
        if state.get("sufficient"):
            return "answer"
        if state.get("doc_source") == "web":
            return "refuse"
        if state.get("rewrites", 0) < MAX_REWRITES:
            return "rewrite"
        return "web_search"

    async def rewrite(state: AgentState) -> dict:
        _emit({"type": "status", "text": "Rewriting the search query"})
        result = await llm.complete(
            [
                {"role": "system", "content": prompts.REWRITER},
                {
                    "role": "user",
                    "content": f"Question: {state['question']}\n"
                    f"Query that failed: {state['search_query']}",
                },
            ],
            json_mode=True,
            max_tokens=120,
        )
        query = str(parse_json(result.content).get("query") or "").strip()
        return {
            "search_query": query or state["question"],
            "rewrites": state.get("rewrites", 0) + 1,
            "usage": used(state, result.usage("rewrite")),
        }

    async def web_search(state: AgentState) -> dict:
        query = state["question"]
        _emit({"type": "tool_start", "tool": "web_search", "input": {"query": query}})
        result = await tools.call("web_search", {"query": query, "max_results": 5})
        documents = []
        for item in result.get("results", []):
            text, _ = neutralize_injection(item.get("content", ""))
            documents.append(
                {"page_title": item.get("title", ""), "url": item.get("url", ""), "text": text}
            )
        summary = result.get("error") or f"{len(documents)} results"
        _emit({"type": "tool_end", "tool": "web_search", "summary": summary})
        return {
            "documents": documents,
            "doc_source": "web",
            "tools_called": [*state.get("tools_called", []), "web_search"],
        }

    async def answer(state: AgentState) -> dict:
        documents = state.get("documents", [])
        held = ""
        flushed = False

        def on_token(token: str) -> None:
            # Hold back the first few characters so a bare INSUFFICIENT_CONTEXT is never shown.
            nonlocal held, flushed
            if flushed:
                _emit({"type": "token", "text": token})
                return
            held += token
            probe = held.strip()
            if SENTINEL.startswith(probe[: len(SENTINEL)]) and len(probe) <= len(SENTINEL):
                return
            if SENTINEL not in probe[: len(SENTINEL) + 2]:
                flushed = True
                _emit({"type": "token", "text": held})

        result = await llm.complete(
            [
                {"role": "system", "content": prompts.ANSWER},
                *_history(state, include_current=False),
                {
                    "role": "user",
                    "content": f"{prompts.format_sources(documents)}\n\n"
                    f"Question: {state['question']}",
                },
            ],
            on_token=on_token,
        )
        text = result.content.strip()
        usage = used(state, result.usage("answer"))
        if not text or SENTINEL in text:
            return {"sufficient": False, "usage": usage}
        if not flushed:
            _emit({"type": "token", "text": text})

        cited = sorted(
            {int(n) for n in _CITATION_RE.findall(text) if 1 <= int(n) <= len(documents)}
        )
        numbers = cited or list(range(1, min(3, len(documents)) + 1))
        citations = [
            {
                "n": n,
                "title": documents[n - 1].get("page_title", ""),
                "section": documents[n - 1].get("section", ""),
                "url": documents[n - 1].get("url", ""),
                "cited": bool(cited),
            }
            for n in numbers
        ]
        return {
            "sufficient": True,
            "answer": text,
            "citations": citations,
            "messages": [{"role": "assistant", "content": text}],
            "usage": usage,
        }

    def after_answer(state: AgentState) -> str:
        if state.get("sufficient"):
            return END
        return "web_search" if state.get("doc_source") == "docs" else "refuse"

    async def refuse(state: AgentState) -> dict:
        _emit({"type": "token", "text": prompts.REFUSAL})
        return {
            "answer": prompts.REFUSAL,
            "refused": True,
            "citations": [],
            "messages": [{"role": "assistant", "content": prompts.REFUSAL}],
        }

    # ------------------------------------------------------------- chat branch
    async def chat(state: AgentState) -> dict:
        result = await llm.complete(
            [{"role": "system", "content": prompts.CHAT}, *_history(state)],
            on_token=lambda token: _emit({"type": "token", "text": token}),
            max_tokens=200,
        )
        text = result.content.strip()
        return {
            "answer": text,
            "messages": [{"role": "assistant", "content": text}],
            "usage": used(state, result.usage("chat")),
        }

    # ---------------------------------------------------------- support branch
    async def support(state: AgentState) -> dict:
        specs = await tools.specs()
        tool_specs = [specs[name] for name in SUPPORT_TOOLS if name in specs]
        scratch = state.get("scratch", [])
        steps = state.get("steps", 0)
        result = await llm.complete(
            [{"role": "system", "content": prompts.SUPPORT}, *_history(state), *scratch],
            tools=tool_specs if steps < MAX_SUPPORT_STEPS else None,
            on_token=lambda token: _emit({"type": "token", "text": token}),
        )
        usage = used(state, result.usage("support"))
        if result.tool_calls:
            assistant = {
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in result.tool_calls
                ],
            }
            return {"scratch": [*scratch, assistant], "steps": steps + 1, "usage": usage}
        text = result.content.strip() or "Done."
        return {
            "answer": text,
            "messages": [{"role": "assistant", "content": text}],
            "usage": usage,
        }

    def after_support(state: AgentState) -> str:
        return END if state.get("answer") else "tools"

    async def run_tools(state: AgentState) -> dict:
        scratch = list(state.get("scratch", []))
        called = list(state.get("tools_called", []))
        pending: dict | None = None
        for call in scratch[-1].get("tool_calls", []):
            name = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"] or "{}")
            if name not in SUPPORT_TOOLS:
                scratch.append(_tool_message(call["id"], {"error": f"Unknown tool {name}."}))
                continue
            called.append(name)
            if name == "send_email":
                # Never executed here: it goes through the human approval node.
                if pending is not None:
                    scratch.append(
                        _tool_message(call["id"], {"error": "Only one email at a time."})
                    )
                elif not _EMAIL_RE.match(str(arguments.get("to", ""))) or not all(
                    str(arguments.get(key, "")).strip() for key in ("subject", "body")
                ):
                    scratch.append(
                        _tool_message(
                            call["id"],
                            {"error": "send_email needs a valid 'to', a subject and a body."},
                        )
                    )
                elif not _recipient_is_known(arguments["to"], state, scratch):
                    # The model may not invent an address: it has to come from the user
                    # or from a ticket it looked up in this turn.
                    scratch.append(
                        _tool_message(
                            call["id"],
                            {
                                "error": f"Recipient {arguments['to']} was not given by the user "
                                "and does not appear in any ticket you looked up. Look up the "
                                "ticket to get the requester's address, or ask the user for it."
                            },
                        )
                    )
                else:
                    pending = {
                        "tool_call_id": call["id"],
                        "to": arguments["to"].strip(),
                        "subject": arguments["subject"].strip(),
                        "body": arguments["body"].strip(),
                        "ticket_id": arguments.get("ticket_id"),
                    }
                continue
            _emit({"type": "tool_start", "tool": name, "input": arguments})
            result = await tools.call(name, arguments)
            summary = result.get("error") or result.get("ticket_id") or "ok"
            _emit({"type": "tool_end", "tool": name, "summary": str(summary)})
            scratch.append(_tool_message(call["id"], result))
        return {"scratch": scratch, "pending_email": pending, "tools_called": called}

    def after_tools(state: AgentState) -> str:
        return "approve" if state.get("pending_email") else "support"

    async def approve(state: AgentState) -> dict:
        draft = state["pending_email"]
        decision = interrupt(
            {
                "kind": "email_approval",
                "draft": {k: draft.get(k) for k in ("to", "subject", "body", "ticket_id")},
            }
        )
        return {"email_decision": decision if isinstance(decision, dict) else {}}

    async def act(state: AgentState) -> dict:
        draft = state["pending_email"]
        decision = state.get("email_decision") or {}
        scratch = list(state.get("scratch", []))
        if decision.get("approved"):
            # The reviewer may edit the draft; the signature covers what they approved.
            subject = str(decision.get("subject") or draft["subject"]).strip()
            body = str(decision.get("body") or draft["body"]).strip()
            arguments = {
                "to": draft["to"],
                "subject": subject,
                "body": body,
                "approval_token": sign_approval(
                    draft["to"], subject, body, settings.approval_secret
                ),
            }
            if draft.get("ticket_id"):
                arguments["ticket_id"] = draft["ticket_id"]
            _emit({"type": "tool_start", "tool": "send_email", "input": {"to": draft["to"]}})
            result = await tools.call("send_email", arguments)
            status = "approved" if result.get("sent") else "failed"
            _emit({"type": "tool_end", "tool": "send_email", "summary": status})
        else:
            result = {
                "sent": False,
                "error": "The human reviewer rejected this email. It was not sent.",
                "reviewer_comment": str(decision.get("reason") or ""),
            }
            status = "rejected"
        scratch.append(_tool_message(draft["tool_call_id"], result))
        return {
            "scratch": scratch,
            "pending_email": None,
            "email_decision": None,
            "email_status": status,
        }

    # -------------------------------------------------------------------- wiring
    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("web_search", web_search)
    graph.add_node("answer", answer)
    graph.add_node("refuse", refuse)
    graph.add_node("chat", chat)
    graph.add_node("support", support)
    graph.add_node("tools", run_tools)
    graph.add_node("approve", approve)
    graph.add_node("act", act)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        lambda state: state["intent"],
        {"docs": "retrieve", "support": "support", "chat": "chat"},
    )
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["answer", "rewrite", "web_search", "refuse"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("web_search", "grade")
    graph.add_conditional_edges("answer", after_answer, [END, "web_search", "refuse"])
    graph.add_edge("refuse", END)
    graph.add_edge("chat", END)
    graph.add_conditional_edges("support", after_support, [END, "tools"])
    graph.add_conditional_edges("tools", after_tools, ["approve", "support"])
    graph.add_edge("approve", "act")
    graph.add_edge("act", "support")
    return graph.compile(checkpointer=checkpointer)
