"""OpenAI adapter (Chat Completions with function tools).

Same loop, different wire format: tool calls arrive as `message.tool_calls`
with JSON-string arguments, and each result goes back as its own
`role: "tool"` message. The model name has no default: set WOC_OPENAI_MODEL,
because model names change faster than this file.
"""

from __future__ import annotations

import os
import time
from typing import Any

from warehouse_copilot.agent.types import ToolCall, ToolResult, Turn, Usage


class OpenAISession:
    def __init__(
        self, client: Any, model: str, system: str, question: str, tools: list[dict[str, Any]]
    ) -> None:
        self.client, self.model = client, model
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["schema"],
                },
            }
            for t in tools
        ]
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]

    def next(self) -> Turn:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model, messages=self.messages, tools=self.tools
        )
        latency = time.perf_counter() - t0
        choice = resp.choices[0]
        msg = choice.message
        calls = [
            ToolCall(c.id, c.function.name, c.function.arguments) for c in (msg.tool_calls or [])
        ]
        assistant: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if calls:
            assistant["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in calls
            ]
        self.messages.append(assistant)
        u = resp.usage
        details = getattr(u, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        usage = Usage(
            input_tokens=(u.prompt_tokens or 0) - cached,
            output_tokens=u.completion_tokens or 0,
            cache_read_tokens=cached,
        )
        # Map OpenAI's reasons onto the loop's vocabulary (Anthropic's names).
        refusal = getattr(msg, "refusal", None)
        reason = choice.finish_reason or ""
        if refusal or reason == "content_filter":
            reason = "refusal"
        elif reason == "length":
            reason = "max_tokens"
        return Turn(
            (msg.content or refusal or "").strip(),
            calls,
            usage,
            resp.model,
            reason,
            round(latency, 3),
        )

    def add_results(self, results: list[ToolResult]) -> None:
        for r in results:
            content = f"ERROR: {r.content}" if r.is_error else r.content
            self.messages.append({"role": "tool", "tool_call_id": r.call_id, "content": content})


class OpenAIClient:
    name = "openai"

    def __init__(self, model: str | None = None, client: Any = None) -> None:
        model = model or os.environ.get("WOC_OPENAI_MODEL")
        if not model:
            raise ValueError("set WOC_OPENAI_MODEL to the OpenAI model to use")
        self.model = model
        if client is None:
            import openai  # optional dependency: uv sync --extra llm

            client = openai.OpenAI()  # reads OPENAI_API_KEY
        self.client = client

    def start(self, system: str, question: str, tools: list[dict[str, Any]]) -> OpenAISession:
        return OpenAISession(self.client, self.model, system, question, tools)
