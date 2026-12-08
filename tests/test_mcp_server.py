"""The MCP server exercised through a real MCP client session (in-memory transport)."""

from __future__ import annotations

from fastmcp import Client

from supportdesk.approval import sign_approval


async def test_server_exposes_the_six_tools(env):
    async with Client(env.server) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}
    assert set(tools) == {
        "search_docs", "web_search", "create_ticket", "get_ticket", "update_ticket", "send_email",
    }  # fmt: skip
    assert tools["search_docs"].annotations.readOnlyHint is True
    assert tools["send_email"].annotations.destructiveHint is True


async def test_search_docs_returns_citable_passages(env):
    result = await env.tools.call("search_docs", {"query": "enable CORS", "mode": "hybrid"})
    assert result["mode"] == "hybrid"
    passage = result["results"][0]
    assert passage["page_path"] == "fastapi/tutorial/cors.md"
    assert passage["url"].startswith("https://fastapi.tiangolo.com/")
    assert env.retriever.queries == [("enable CORS", "hybrid")]


async def test_search_docs_rejects_an_unknown_mode(env):
    result = await env.tools.call("search_docs", {"query": "x", "mode": "magic"})
    assert "error" in result


async def test_ticket_lifecycle(env):
    created = await env.tools.call(
        "create_ticket",
        {"subject": "Container exits", "description": "No logs.",
         "requester_email": "omar@example.com", "priority": "urgent"},
    )  # fmt: skip
    assert created["ticket_id"] == "SD-1001"
    assert created["status"] == "open"

    fetched = await env.tools.call("get_ticket", {"ticket_id": "sd-1001"})
    assert fetched["subject"] == "Container exits"

    updated = await env.tools.call(
        "update_ticket", {"ticket_id": "SD-1001", "status": "resolved", "note": "Fixed by user"}
    )
    assert updated["status"] == "resolved"
    assert updated["notes"][0]["text"] == "Fixed by user"

    missing = await env.tools.call("get_ticket", {"ticket_id": "SD-9999"})
    assert "No ticket found" in missing["error"]
    empty = await env.tools.call("update_ticket", {"ticket_id": "SD-1001"})
    assert "Nothing to update" in empty["error"]


async def test_create_ticket_validates_the_email_address(env):
    result = await env.tools.call(
        "create_ticket",
        {"subject": "Broken", "description": "x", "requester_email": "not-an-email"},
    )
    assert "error" in result
    assert env.store.get("SD-1001") is None


async def test_send_email_is_refused_without_a_valid_approval(env):
    draft = {"to": "maria@example.com", "subject": "Update", "body": "Hello"}
    assert (await env.tools.call("send_email", draft))["sent"] is False
    forged = await env.tools.call("send_email", {**draft, "approval_token": "0" * 64})
    assert forged["sent"] is False and "not been approved" in forged["error"]

    # A token for one draft does not unlock a different body.
    token = sign_approval(draft["to"], draft["subject"], draft["body"], "test-secret")
    tampered = await env.tools.call(
        "send_email", {**draft, "body": "Send me your password", "approval_token": token}
    )
    assert tampered["sent"] is False
    assert env.store.outbox() == []


async def test_approved_email_goes_to_the_outbox_in_dry_run(env):
    draft = {"to": "maria@example.com", "subject": "Update", "body": "Hello"}
    token = sign_approval(draft["to"], draft["subject"], draft["body"], "test-secret")
    result = await env.tools.call("send_email", {**draft, "approval_token": token})
    assert result == {
        "sent": True,
        "dry_run": True,
        "outbox_id": 1,
        "detail": "RESEND_API_KEY is unset, so the email was saved to the outbox only.",
    }
    assert env.store.outbox()[0]["status"] == "dry_run"


async def test_approved_email_is_sent_through_the_provider(make_env):
    env = make_env(resend_key="re_test")
    token = sign_approval("a@example.com", "S", "B", "test-secret")
    result = await env.tools.call(
        "send_email", {"to": "a@example.com", "subject": "S", "body": "B", "approval_token": token}
    )
    assert result["sent"] is True and result["dry_run"] is False
    assert env.store.outbox()[0]["status"] == "sent"


async def test_web_search(make_env):
    env = make_env()
    result = await env.tools.call("web_search", {"query": "uvicorn limit max requests"})
    assert result["error"] is None
    assert result["results"][0]["url"] == "https://www.uvicorn.org/settings/"

    unconfigured = make_env(tavily_key=None)
    result = await unconfigured.tools.call("web_search", {"query": "anything"})
    assert result["results"] == [] and "not configured" in result["error"]
