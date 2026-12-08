"""The HTTP API: SSE streaming, the approval round trip and session restore."""

from __future__ import annotations

import json

import httpx
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from supportdesk.api.app import create_app
from tests.conftest import ScriptedLLM, say, tool_call


def parse_sse(text: str) -> list[dict]:
    return [json.loads(line[len("data: "):]) for line in text.splitlines()
            if line.startswith("data: ")]  # fmt: skip


def client_for(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_chat_streams_events_and_a_final_summary(env):
    app = create_app(env.settings, graph=env.graph(ScriptedLLM()))
    async with app.router.lifespan_context(app), client_for(app) as client:
        response = await client.post("/chat", json={"message": "How do I enable CORS?"})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        session_id = response.headers["x-session-id"]
        events = parse_sse(response.text)

        types = [e["type"] for e in events]
        assert types[0] == "tool_start" and types[-1] == "final"
        assert "token" in types
        assert events[-1]["citations"][0]["url"].startswith("https://fastapi.tiangolo.com/")

        session = (await client.get(f"/sessions/{session_id}")).json()
        assert [m["role"] for m in session["messages"]] == ["user", "assistant"]
        assert session["pending_approval"] is None


async def test_email_approval_round_trip_over_http(env):
    llm = ScriptedLLM(
        intent="support",
        support=[tool_call("send_email", to="maria@example.com", subject="Update", body="Hello"),
                 say("Sent.")],
    )  # fmt: skip
    app = create_app(env.settings, graph=env.graph(llm))
    async with app.router.lifespan_context(app), client_for(app) as client:
        first = parse_sse(
            (
                await client.post(
                    "/chat", json={"message": "Email maria@example.com", "session_id": "s1"}
                )
            ).text
        )
        assert first[-1]["awaiting_approval"] is True
        assert any(e["type"] == "interrupt" for e in first)

        # A new message is refused while a draft is pending, and the draft is returned.
        blocked = await client.post("/chat", json={"message": "hello?", "session_id": "s1"})
        assert blocked.status_code == 409
        assert blocked.json()["detail"]["draft"]["to"] == "maria@example.com"

        done = parse_sse(
            (await client.post("/chat/resume", json={"session_id": "s1", "approved": True})).text
        )
        assert done[-1]["email_status"] == "approved"
        assert len(env.store.outbox()) == 1

        again = await client.post("/chat/resume", json={"session_id": "s1", "approved": True})
        assert again.status_code == 409  # an approval cannot be replayed
        assert len(env.store.outbox()) == 1


async def test_errors_are_reported_without_leaking_details(env):
    class BrokenLLM:
        async def complete(self, *args, **kwargs):
            raise RuntimeError("secret-key-123 was rejected by upstream")

    app = create_app(env.settings, graph=env.graph(BrokenLLM()))
    async with app.router.lifespan_context(app), client_for(app) as client:
        response = await client.post("/chat", json={"message": "hi"})
        events = parse_sse(response.text)
    assert events[-1]["type"] == "error"
    assert "secret-key-123" not in response.text


def test_missing_llm_key_is_named(monkeypatch):
    from supportdesk.api.app import missing_llm_key

    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    hint = missing_llm_key("gemini/gemini-3.5-flash-lite")
    assert hint is not None and "GEMINI_API_KEY" in hint
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert missing_llm_key("gemini/gemini-3.5-flash-lite") is None


async def test_validation_and_health(env):
    app = create_app(env.settings, graph=env.graph(ScriptedLLM()))
    async with app.router.lifespan_context(app), client_for(app) as client:
        assert (await client.get("/health")).json()["status"] == "ok"
        assert (await client.post("/chat", json={"message": ""})).status_code == 422


async def test_pending_approval_survives_a_restart(env, tmp_path):
    """Conversation state lives in the checkpoint database, not in process memory."""
    db = str(tmp_path / "checkpoints.db")

    def script() -> ScriptedLLM:
        return ScriptedLLM(
            intent="support",
            support=[tool_call("send_email", to="a@example.com", subject="S", body="B"),
                     say("Sent.")],
        )  # fmt: skip

    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        app = create_app(env.settings, graph=env.graph(script(), saver))
        async with app.router.lifespan_context(app), client_for(app) as client:
            await client.post("/chat", json={"message": "Email a@example.com", "session_id": "s1"})

    # "Restart": a brand new saver, graph and app over the same database file.
    llm = script()
    llm.support.pop(0)  # the tool call already happened before the restart
    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        app = create_app(env.settings, graph=env.graph(llm, saver))
        async with app.router.lifespan_context(app), client_for(app) as client:
            session = (await client.get("/sessions/s1")).json()
            assert session["pending_approval"]["to"] == "a@example.com"
            assert session["messages"][0]["content"] == "Email a@example.com"

            done = parse_sse(
                (
                    await client.post("/chat/resume", json={"session_id": "s1", "approved": True})
                ).text
            )
            assert done[-1]["answer"] == "Sent."
    assert len(env.store.outbox()) == 1
