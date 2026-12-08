"""Optional Langfuse tracing. A no-op unless LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.

Each chat turn becomes one trace (grouped by session) with a child generation per LLM
call (model, tokens, cost) and a child span per MCP tool call. Emails and phone numbers
are masked before anything leaves the process.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any

from supportdesk.config import Settings
from supportdesk.guardrails import redact_pii

log = logging.getLogger("supportdesk.tracing")
_client: Any = None


def _mask(*, data: Any, **_: Any) -> Any:
    if isinstance(data, str):
        return redact_pii(data)
    if isinstance(data, dict):
        return {key: _mask(data=value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return [_mask(data=value) for value in data]
    return data


def setup_tracing(settings: Settings, **client_kwargs: Any) -> bool:
    """Create the Langfuse client if keys are configured. Returns whether tracing is on."""
    global _client
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        _client = None
        return False
    try:
        from langfuse import Langfuse
    except ImportError:
        log.warning("Langfuse keys are set but the 'tracing' extra is not installed.")
        return False
    _client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
        mask=_mask,
        **client_kwargs,
    )
    log.info("Langfuse tracing enabled (%s)", settings.langfuse_host)
    return True


def flush_tracing() -> None:
    if _client is not None:
        _client.flush()


class _Observation:
    """Wraps a Langfuse observation; every method is safe to call when tracing is off."""

    def __init__(self, observation: Any = None):
        self._observation = observation

    def update(self, **fields: Any) -> None:
        if self._observation is not None:
            try:
                self._observation.update(**fields)
            except Exception:  # tracing must never break a request
                log.debug("trace update failed", exc_info=True)

    def finish(self, final_event: dict) -> None:
        """Attach the outcome of a chat turn."""
        output = final_event.get("answer") or final_event.get("draft")
        self.update(
            output=output,
            metadata={
                key: final_event.get(key)
                for key in (
                    "intent", "tools_called", "refused", "doc_source", "rewrites",
                    "awaiting_approval", "email_status", "injection_flagged", "llm_calls",
                    "prompt_tokens", "completion_tokens", "cost_usd", "latency_s",
                    "first_token_s",
                )
            },
        )  # fmt: skip


@contextmanager
def _observe(name: str, as_type: str, **fields: Any):
    if _client is None:
        yield _Observation()
        return
    with _client.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
        yield _Observation(obs)


@contextmanager
def trace_turn(session_id: str, user_input: str):
    if _client is None:
        yield _Observation()
        return
    from langfuse import propagate_attributes

    with (
        propagate_attributes(session_id=session_id, trace_name="chat-turn"),
        _observe("chat-turn", "agent", input=user_input) as observation,
    ):
        yield observation


def trace_generation(name: str, model: str, messages: list[dict]):
    return _observe(name, "generation", model=model, input=messages)


def trace_tool(name: str, arguments: dict):
    return _observe(name, "tool", input=arguments)
