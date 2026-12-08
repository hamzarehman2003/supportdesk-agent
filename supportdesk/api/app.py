"""HTTP API for the agent. Responses stream as server-sent events (SSE).

POST /chat           start a turn            -> SSE: status, tool_start, tool_end, token,
POST /chat/resume    approve/reject a draft            interrupt, final, error
GET  /sessions/{id}  conversation history and any draft awaiting approval
GET  /health
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from supportdesk.agent.graph import build_graph
from supportdesk.agent.llm import LiteLLMClient
from supportdesk.agent.mcp_client import MCPTools
from supportdesk.agent.runner import history, open_checkpointer, pending_approval, run_turn
from supportdesk.config import Settings, get_settings
from supportdesk.guardrails import configure_logging
from supportdesk.tracing import flush_tracing, setup_tracing, trace_turn

log = logging.getLogger("supportdesk.api")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=100)


class ResumeRequest(BaseModel):
    session_id: str = Field(max_length=100)
    approved: bool
    subject: str | None = Field(default=None, max_length=300)  # optional reviewer edits
    body: str | None = None
    reason: str | None = Field(default=None, max_length=500)


def _sse(event: dict) -> str:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None, graph=None) -> FastAPI:
    """Build the app. Pass `graph` to inject a prebuilt agent (used by tests)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if graph is not None:
            app.state.graph = graph
            yield
            return
        configure_logging()
        setup_tracing(settings)
        async with open_checkpointer(settings) as checkpointer:
            app.state.graph = build_graph(
                LiteLLMClient(settings), MCPTools(settings.mcp_url), settings, checkpointer
            )
            log.info("agent ready: model=%s mcp=%s", settings.llm_model, settings.mcp_url)
            hint = missing_llm_key(settings.llm_model)
            if hint:
                log.warning(hint)
            yield
        flush_tracing()

    app = FastAPI(title="SupportDesk Agent API", version="0.1.0", lifespan=lifespan)

    async def stream(request: Request, session_id: str, **turn) -> AsyncIterator[str]:
        user_input = turn.get("message") or "(approval decision)"
        try:
            with trace_turn(session_id, user_input) as trace:
                async for event in run_turn(request.app.state.graph, session_id, **turn):
                    if event["type"] == "final":
                        trace.finish(event)
                    yield _sse(event)
        except Exception as exc:
            log.exception("turn failed")
            # Provider errors can echo request details, so the client gets a generic message.
            detail = missing_llm_key(settings.llm_model) or _explain(exc)
            yield _sse({"type": "error", "error": type(exc).__name__, "detail": detail})

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "model": settings.llm_model}

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
        session_id = body.session_id or uuid.uuid4().hex
        draft = await pending_approval(request.app.state.graph, session_id)
        if draft is not None:
            raise HTTPException(
                status_code=409,
                detail={"message": "An email draft is waiting for approval.", "draft": draft},
            )
        return StreamingResponse(
            stream(request, session_id, message=body.message),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Session-Id": session_id},
        )

    @app.post("/chat/resume")
    async def resume(body: ResumeRequest, request: Request) -> StreamingResponse:
        if await pending_approval(request.app.state.graph, body.session_id) is None:
            raise HTTPException(status_code=409, detail="Nothing is waiting for approval.")
        decision = body.model_dump(exclude={"session_id"}, exclude_none=True)
        return StreamingResponse(
            stream(request, body.session_id, resume=decision),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Session-Id": body.session_id},
        )

    @app.get("/sessions/{session_id}")
    async def session(session_id: str, request: Request) -> dict:
        graph_ = request.app.state.graph
        return {
            "session_id": session_id,
            "messages": await history(graph_, session_id),
            "pending_approval": await pending_approval(graph_, session_id),
        }

    return app


def missing_llm_key(model: str) -> str | None:
    """Return a setup hint if the provider key for `model` is not in the environment."""
    try:
        import litellm

        check = litellm.validate_environment(model=model)
    except Exception:
        return None
    if check.get("keys_in_environment"):
        return None
    missing = ", ".join(check.get("missing_keys") or []) or "the provider's API key"
    return f"No API key is configured for {model}. Set {missing} in .env and restart."


def _explain(exc: Exception) -> str:
    name = type(exc).__name__
    if "Authentication" in name or "APIKey" in name:
        return "The LLM provider rejected the API key. Check the key for LLM_MODEL in .env."
    if "RateLimit" in name:
        return "The LLM provider's rate limit was hit. Wait a moment and try again."
    if "Connect" in name or "Timeout" in name:
        return "A backend service (LLM or MCP server) could not be reached."
    return "The request failed. See the API logs for details."


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
