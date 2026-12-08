"""SupportDesk MCP server: six tools over streamable HTTP.

It runs as its own service, so any MCP client (this agent, Claude Desktop, an IDE)
can use the same tools. The agent discovers the tools at runtime with `list_tools`.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Annotated, Literal

import httpx
from fastmcp import FastMCP
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from supportdesk.approval import verify_approval
from supportdesk.config import Settings, get_settings
from supportdesk.guardrails import configure_logging
from supportdesk.mcp_server.store import TicketStore
from supportdesk.retrieval.engine import Retriever

log = logging.getLogger("supportdesk.mcp")

Priority = Literal["low", "normal", "high", "urgent"]
Status = Literal["open", "in_progress", "resolved", "closed"]
Mode = Literal["dense", "hybrid", "hybrid_rerank"]


def create_server(
    settings: Settings | None = None,
    retriever: Retriever | None = None,
    store: TicketStore | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastMCP:
    settings = settings or get_settings()
    mcp = FastMCP(
        name="SupportDesk Tools",
        instructions=(
            "Tools for a software support desk: search the product documentation, search "
            "the web, manage support tickets, and send human-approved emails."
        ),
    )
    state: dict = {"retriever": retriever, "store": store}
    search_lock = threading.Lock()  # embedded Qdrant and the ONNX sessions are not re-entrant

    def get_retriever() -> Retriever:
        if state["retriever"] is None:
            state["retriever"] = Retriever(settings)
        return state["retriever"]

    def get_store() -> TicketStore:
        if state["store"] is None:
            state["store"] = TicketStore(settings.database_url)
        return state["store"]

    async def http() -> httpx.AsyncClient:
        return http_client or httpx.AsyncClient(timeout=20)

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": False})
    async def search_docs(
        query: Annotated[str, Field(description="A focused search query in natural language.")],
        product: Annotated[
            Literal["fastapi", "sqlmodel", "pydantic", "starlette"] | None,
            Field(description="Restrict the search to one product's documentation."),
        ] = None,
        top_k: Annotated[int, Field(ge=1, le=10)] = 5,
        mode: Annotated[
            Mode | None, Field(description="Retrieval mode. Leave unset for the server default.")
        ] = None,
    ) -> dict:
        """Search the product documentation (FastAPI, SQLModel, Pydantic, Starlette).

        Returns the most relevant passages with their page title, section and URL so the
        answer can cite them. Use this first for any how-to or troubleshooting question.
        """

        def run() -> list[dict]:
            with search_lock:
                hits = get_retriever().search(query, mode=mode, top_k=top_k, product=product)
            return [hit.to_dict() for hit in hits]

        results = await asyncio.to_thread(run)
        return {"mode": mode or settings.retrieval_mode, "results": results}

    @mcp.tool(annotations={"readOnlyHint": True, "openWorldHint": True})
    async def web_search(
        query: Annotated[str, Field(description="Search query.")],
        max_results: Annotated[int, Field(ge=1, le=8)] = 5,
    ) -> dict:
        """Search the public web. Use only when the documentation does not contain the answer."""
        if not settings.tavily_api_key:
            return {"results": [], "error": "Web search is not configured (TAVILY_API_KEY unset)."}
        client = await http()
        try:
            response = await client.post(
                "https://api.tavily.com/search",
                headers={"Authorization": f"Bearer {settings.tavily_api_key}"},
                json={"query": query, "max_results": max_results, "search_depth": "basic"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("web_search failed: %s", exc)
            return {"results": [], "error": f"Web search failed: {type(exc).__name__}"}
        finally:
            if http_client is None:
                await client.aclose()
        results = [
            {"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")}
            for r in response.json().get("results", [])
        ]
        return {"results": results, "error": None}

    @mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
    async def create_ticket(
        subject: Annotated[str, Field(min_length=3, max_length=200)],
        description: Annotated[str, Field(description="What the user tried and what went wrong.")],
        requester_email: Annotated[str, Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")],
        priority: Priority = "normal",
    ) -> dict:
        """Open a support ticket for a problem that could not be solved in the conversation."""
        ticket = await asyncio.to_thread(
            get_store().create, subject, description, requester_email, priority
        )
        log.info("created ticket %s for %s", ticket["ticket_id"], requester_email)
        return ticket

    @mcp.tool(annotations={"readOnlyHint": True})
    async def get_ticket(
        ticket_id: Annotated[str, Field(description="Ticket ID such as SD-1042.")],
    ) -> dict:
        """Look up a support ticket by its ID."""
        ticket = await asyncio.to_thread(get_store().get, ticket_id)
        return ticket or {"error": f"No ticket found with ID {ticket_id}."}

    @mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": False})
    async def update_ticket(
        ticket_id: Annotated[str, Field(description="Ticket ID such as SD-1042.")],
        status: Status | None = None,
        priority: Priority | None = None,
        note: Annotated[str | None, Field(description="A note to append to the ticket.")] = None,
    ) -> dict:
        """Change a ticket's status or priority, or append a note to it."""
        if status is None and priority is None and not note:
            return {"error": "Nothing to update: pass status, priority or note."}
        ticket = await asyncio.to_thread(get_store().update, ticket_id, status, priority, note)
        return ticket or {"error": f"No ticket found with ID {ticket_id}."}

    @mcp.tool(annotations={"readOnlyHint": False, "destructiveHint": True, "openWorldHint": True})
    async def send_email(
        to: Annotated[str, Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")],
        subject: Annotated[str, Field(min_length=1, max_length=300)],
        body: Annotated[str, Field(min_length=1)],
        approval_token: Annotated[
            str,
            Field(description="Signature issued when a human approved this exact draft."),
        ] = "",
        ticket_id: str | None = None,
    ) -> dict:
        """Send an email to a user. Requires a human approval token for this exact draft."""
        if not verify_approval(to, subject, body, approval_token, settings.approval_secret):
            log.warning("send_email refused: missing or invalid approval for %s", to)
            return {
                "sent": False,
                "error": "Refused: this email has not been approved by a human.",
            }
        store = get_store()
        if not settings.resend_api_key:
            email_id = await asyncio.to_thread(
                store.record_email, to, subject, body, ticket_id, "dry_run"
            )
            return {
                "sent": True,
                "dry_run": True,
                "outbox_id": email_id,
                "detail": "RESEND_API_KEY is unset, so the email was saved to the outbox only.",
            }
        client = await http()
        try:
            response = await client.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {settings.resend_api_key}"},
                json={"from": settings.email_from, "to": [to], "subject": subject, "text": body},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            await asyncio.to_thread(store.record_email, to, subject, body, ticket_id, "failed")
            log.warning("send_email failed: %s", exc)
            return {"sent": False, "error": f"Email provider error: {type(exc).__name__}"}
        finally:
            if http_client is None:
                await client.aclose()
        provider_id = response.json().get("id")
        email_id = await asyncio.to_thread(
            store.record_email, to, subject, body, ticket_id, "sent", provider_id
        )
        log.info("sent email %s to %s", email_id, to)
        return {"sent": True, "dry_run": False, "outbox_id": email_id}

    return mcp


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the SupportDesk MCP server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--warm-up", action="store_true", help="load the models before serving")
    args = parser.parse_args()

    configure_logging()
    settings = get_settings()
    retriever = Retriever(settings)
    if args.warm_up:
        log.info("loading retrieval models (%s) ...", settings.retrieval_mode)
        retriever.warm_up()
    server = create_server(settings, retriever=retriever)
    server.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
