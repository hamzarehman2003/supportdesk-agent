"""Chainlit chat UI. A thin client: all agent logic lives behind the FastAPI /chat stream.

Shows each tool call as a step, streams the answer token by token, lists the cited
sources, and puts Approve / Reject buttons on every email draft.
"""

from __future__ import annotations

import json
import os
import uuid

import chainlit as cl
import httpx

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TOOL_LABELS = {
    "search_docs": "Searching the documentation",
    "web_search": "Searching the web",
    "create_ticket": "Creating a support ticket",
    "get_ticket": "Looking up the ticket",
    "update_ticket": "Updating the ticket",
    "send_email": "Sending the approved email",
}


@cl.set_starters
async def starters() -> list[cl.Starter]:
    return [
        cl.Starter(
            label="Fix a CORS error",
            message="My React app on localhost:3000 is blocked when it calls my FastAPI backend. "
            "What do I add?",
        ),
        cl.Starter(
            label="Validate two fields together",
            message="How do I check that password and password_repeat match in a Pydantic model?",
        ),
        cl.Starter(
            label="Open a support ticket",
            message="My container exits on startup and the docs did not help. Please open a "
            "ticket, my email is dana@example.com.",
        ),
        cl.Starter(
            label="Email a ticket update",
            message="Email dana@example.com a short update saying we are investigating.",
        ),
    ]


@cl.on_chat_start
async def start() -> None:
    cl.user_session.set("session_id", uuid.uuid4().hex)


async def stream_turn(path: str, payload: dict) -> None:
    """POST to the API and render its server-sent events."""
    answer = cl.Message(content="")
    steps: dict[str, cl.Step] = {}
    final: dict = {}
    try:
        async with (
            httpx.AsyncClient(timeout=httpx.Timeout(180, connect=10)) as client,
            client.stream("POST", f"{API_URL}{path}", json=payload) as response,
        ):
            if response.status_code != 200:
                body = (await response.aread()).decode()
                await cl.Message(content=f"The API returned {response.status_code}: {body}").send()
                return
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                event = json.loads(line[len("data: ") :])
                kind = event["type"]
                if kind == "token":
                    await answer.stream_token(event["text"])
                elif kind == "tool_start":
                    step = cl.Step(name=TOOL_LABELS.get(event["tool"], event["tool"]), type="tool")
                    step.input = event.get("input", {})
                    await step.send()
                    steps[event["tool"]] = step
                elif kind == "tool_end":
                    step = steps.pop(event["tool"], None)
                    if step:
                        step.output = event.get("summary", "")
                        await step.update()
                elif kind == "error":
                    await cl.Message(content=f"Something went wrong: {event['detail']}").send()
                    return
                elif kind == "final":
                    final = event
    except httpx.HTTPError as exc:
        await cl.Message(
            content=f"Could not reach the API at {API_URL} ({type(exc).__name__})."
        ).send()
        return

    if final.get("awaiting_approval"):
        if answer.content:
            await answer.send()
        await ask_for_approval(final["draft"])
        return

    cited = [c for c in final.get("citations", []) if c.get("url")]
    if cited:
        sources = "\n".join(
            f"{c['n']}. [{' > '.join(p for p in (c['title'], c.get('section')) if p)}]({c['url']})"
            for c in cited
        )
        await answer.stream_token(f"\n\n**Sources**\n{sources}")
    await answer.send()


async def ask_for_approval(draft: dict) -> None:
    preview = (
        "**Email draft waiting for your approval**\n\n"
        f"**To:** {draft['to']}\n\n**Subject:** {draft['subject']}\n\n---\n\n{draft['body']}"
    )
    choice = await cl.AskActionMessage(
        content=preview,
        actions=[
            cl.Action(name="approve", payload={"approved": True}, label="Approve and send"),
            cl.Action(name="reject", payload={"approved": False}, label="Reject"),
        ],
        timeout=600,
    ).send()
    approved = bool(choice and choice.get("payload", {}).get("approved"))
    payload = {"session_id": cl.user_session.get("session_id"), "approved": approved}
    if not approved:
        payload["reason"] = "Rejected by the reviewer in the chat UI."
    await stream_turn("/chat/resume", payload)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    await stream_turn(
        "/chat", {"message": message.content, "session_id": cl.user_session.get("session_id")}
    )
