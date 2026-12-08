"""LLM access through LiteLLM, behind a small interface so tests can script it.

The provider is one config value (`LLM_MODEL`, e.g. `gemini/gemini-3.5-flash-lite` or
`groq/llama-3.3-70b-versatile`); nothing else in the code base knows which one is used.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from supportdesk.config import Settings, get_settings
from supportdesk.tracing import trace_generation

log = logging.getLogger("supportdesk.llm")

TokenCallback = Callable[[str], Awaitable[None] | None]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResult:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0

    def usage(self, node: str) -> dict:
        return {
            "node": node,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "latency_s": round(self.latency_s, 3),
        }


class LLM(Protocol):
    async def complete(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        on_token: TokenCallback | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult: ...


def parse_json(text: str) -> dict:
    """Parse a JSON object from model output, tolerating code fences and stray prose."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


class LiteLLMClient:
    def __init__(self, settings: Settings | None = None, model: str | None = None):
        self.settings = settings or get_settings()
        self.model = model or self.settings.llm_model
        self._last_call = 0.0
        self._pace = asyncio.Lock()
        self.paced_s = 0.0  # total time spent waiting for the rate-limit pacing

    async def _wait_for_slot(self) -> None:
        """Optional client-side pacing so free-tier rate limits are not hit during evals."""
        interval = self.settings.llm_min_interval_s
        if interval <= 0:
            return
        async with self._pace:
            wait = self._last_call + interval - time.monotonic()
            if wait > 0:
                self.paced_s += wait  # lets the evals subtract pacing from latency
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()

    async def complete(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        on_token: TokenCallback | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        import litellm

        # Some models reject optional parameters (e.g. temperature); drop those instead of
        # failing, so switching LLM_MODEL never needs a code change.
        litellm.drop_params = True
        await self._wait_for_slot()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "timeout": self.settings.llm_timeout_s,
            "num_retries": self.settings.llm_max_retries,
        }
        if self.model.startswith("ollama"):
            kwargs["num_ctx"] = self.settings.llm_num_ctx
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        with trace_generation("llm", self.model, messages) as span:
            result = await self._call(litellm, kwargs, messages, on_token)
            span.update(
                output=result.content or [call.name for call in result.tool_calls],
                usage_details={
                    "input": result.prompt_tokens,
                    "output": result.completion_tokens,
                },
                cost_details={"total": result.cost_usd},
            )
        return result

    async def _call(
        self, litellm: Any, kwargs: dict, messages: list[dict], on_token: TokenCallback | None
    ) -> LLMResult:
        started = time.perf_counter()
        if on_token is None:
            response = await litellm.acompletion(**kwargs)
        else:
            chunks = []
            stream = await litellm.acompletion(
                **kwargs, stream=True, stream_options={"include_usage": True}
            )
            async for chunk in stream:
                chunks.append(chunk)
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    outcome = on_token(delta)
                    if asyncio.iscoroutine(outcome):
                        await outcome
            response = litellm.stream_chunk_builder(chunks, messages=messages)

        message = response.choices[0].message
        calls: list[ToolCall] = []
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            calls.append(ToolCall(id=call.id, name=call.function.name, arguments=arguments))

        usage = getattr(response, "usage", None)
        try:
            cost = float(litellm.completion_cost(completion_response=response) or 0.0)
        except Exception:  # unknown model in the price table: report zero, do not fail
            cost = 0.0
        return LLMResult(
            content=message.content or "",
            tool_calls=calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cost_usd=cost,
            latency_s=time.perf_counter() - started,
        )
