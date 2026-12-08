"""Thin MCP client: discovers tools on the MCP server and calls them.

The agent holds no tool implementations. It talks to the server over streamable HTTP,
which is the point of MCP: the same server works with any other MCP client.
"""

from __future__ import annotations

import json
from typing import Any

from fastmcp import Client

from supportdesk.tracing import trace_tool

# Arguments the model must never fill in itself.
HIDDEN_ARGUMENTS = {"send_email": {"approval_token"}}


class MCPTools:
    def __init__(self, transport: Any):
        """`transport` is the server URL, or a FastMCP instance for in-memory tests."""
        self.transport = transport
        self._specs: dict[str, dict] | None = None

    async def specs(self) -> dict[str, dict]:
        """Tool definitions in the OpenAI function-calling format, keyed by tool name."""
        if self._specs is None:
            async with Client(self.transport) as client:
                tools = await client.list_tools()
            specs: dict[str, dict] = {}
            for tool in tools:
                raw = getattr(tool, "input_schema", None)  # named inputSchema before MCP SDK v2
                if raw is None:
                    raw = getattr(tool, "inputSchema", None)
                schema = json.loads(json.dumps(raw or {"type": "object"}))
                for hidden in HIDDEN_ARGUMENTS.get(tool.name, ()):
                    schema.get("properties", {}).pop(hidden, None)
                    if hidden in schema.get("required", []):
                        schema["required"].remove(hidden)
                specs[tool.name] = {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": (tool.description or "").strip(),
                        "parameters": schema,
                    },
                }
            self._specs = specs
        return self._specs

    async def call(self, name: str, arguments: dict[str, Any]) -> dict:
        """Call a tool and return its structured result. Tool errors come back as {"error": ...}."""
        visible = {k: v for k, v in arguments.items() if k not in HIDDEN_ARGUMENTS.get(name, ())}
        with trace_tool(name, visible) as span:
            data = await self._call(name, arguments)
            span.update(output=data)
        return data

    async def _call(self, name: str, arguments: dict[str, Any]) -> dict:
        async with Client(self.transport) as client:
            result = await client.call_tool(name, arguments, raise_on_error=False)
        if result.is_error:
            text = " ".join(getattr(block, "text", "") for block in result.content)
            return {"error": text or f"Tool {name} failed."}
        if isinstance(result.structured_content, dict):
            return result.structured_content
        for block in result.content:
            text = getattr(block, "text", None)
            if text:
                try:
                    value = json.loads(text)
                except json.JSONDecodeError:
                    return {"result": text}
                return value if isinstance(value, dict) else {"result": value}
        return {}
