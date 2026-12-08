"""Run one conversation turn and stream it as plain events.

Used by the API (which forwards the events as server-sent events) and by the evals.
Event types: status, tool_start, tool_end, token, interrupt, final.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langgraph.types import Command

from supportdesk.config import Settings


def _config(session_id: str, retrieval_mode: str | None = None) -> dict:
    return {
        "configurable": {"thread_id": session_id, "retrieval_mode": retrieval_mode},
        "recursion_limit": 60,
    }


async def pending_approval(graph, session_id: str) -> dict | None:
    """Return the email draft waiting for a human decision in this session, if any."""
    state = await graph.aget_state(_config(session_id))
    for task in state.tasks:
        for item in task.interrupts:
            if isinstance(item.value, dict) and item.value.get("kind") == "email_approval":
                return item.value["draft"]
    return None


async def history(graph, session_id: str) -> list[dict]:
    state = await graph.aget_state(_config(session_id))
    return list(state.values.get("messages", []))


async def run_turn(
    graph,
    session_id: str,
    *,
    message: str | None = None,
    resume: dict | None = None,
    retrieval_mode: str | None = None,
) -> AsyncIterator[dict]:
    """Start a turn with `message`, or continue one after an approval with `resume`."""
    if (message is None) == (resume is None):
        raise ValueError("pass exactly one of message or resume")
    config = _config(session_id, retrieval_mode)
    payload: Any
    if resume is not None:
        payload = Command(resume=resume)
    else:
        payload = {"messages": [{"role": "user", "content": message}], "question": message}

    started = time.perf_counter()
    first_token: float | None = None
    draft: dict | None = None
    async for mode, chunk in graph.astream(payload, config, stream_mode=["custom", "updates"]):
        if mode == "custom":
            if chunk.get("type") == "token" and first_token is None:
                first_token = time.perf_counter() - started
            yield chunk
        elif mode == "updates" and "__interrupt__" in chunk:
            value = chunk["__interrupt__"][0].value
            draft = value.get("draft")
            yield {"type": "interrupt", "kind": value.get("kind"), "draft": draft}

    values = (await graph.aget_state(config)).values
    usage = values.get("usage", [])
    yield {
        "type": "final",
        "session_id": session_id,
        "awaiting_approval": draft is not None,
        "draft": draft,
        "intent": values.get("intent", ""),
        "answer": "" if draft is not None else values.get("answer", ""),
        "citations": values.get("citations", []),
        "refused": bool(values.get("refused")),
        "doc_source": values.get("doc_source", ""),
        "rewrites": values.get("rewrites", 0),
        "tools_called": values.get("tools_called", []),
        "email_status": values.get("email_status", ""),
        "injection_flagged": bool(values.get("injection_flagged")),
        "contexts": [d.get("text", "") for d in values.get("documents", [])],
        "context_pages": [d.get("page_path", "") for d in values.get("documents", [])],
        "llm_calls": len(usage),
        "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
        "completion_tokens": sum(u["completion_tokens"] for u in usage),
        "cost_usd": round(sum(u["cost_usd"] for u in usage), 6),
        "latency_s": round(time.perf_counter() - started, 3),
        "first_token_s": round(first_token, 3) if first_token is not None else None,
    }


@asynccontextmanager
async def open_checkpointer(settings: Settings):
    """Postgres when DATABASE_URL points at Postgres, otherwise a local SQLite file."""
    if settings.is_postgres:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(settings.psycopg_dsn) as saver:
            await saver.setup()
            yield saver
    else:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        Path(settings.checkpoint_sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_sqlite_path) as saver:
            yield saver
