"""Claude adapter (Anthropic Messages API, tool use, hand-written loop).

Why not the SDK's tool runner: the point of this project is to show the loop
(validation, error feedback, step limit, tracing) and to run the same loop on
other providers. The adapter is the only file that knows Claude's wire format.

Choices:
- Model from WOC_MODEL, default claude-opus-5-5. Effort from WOC_EFFORT, default
  "medium": these questions need a few tool calls, not deep reasoning.
- Thinking is always on for this model. Its blocks come back inside
  response.content; we append response.content unchanged so they are passed
  back exactly as received.
- Server-side refusal fallback is on ("default" routing): if a safety
  classifier declines, the API re-runs the request on a fallback model in the
  same call. A final stop_reason of "refusal" means every model declined.
- One cache breakpoint, on the system prompt. Tools come before the system
  prompt in the cached prefix, so that breakpoint covers both; they are
  identical on every step, so later steps read them from cache.
"""

from __future__ import annotations

import os
import time
from typing import Any

from warehouse_copilot.agent.types import ToolCall, ToolResult, Turn, Usage

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeSession:
    def __init__(
        self,
        client: Any,
        model: str,
        effort: str,
        system: str,
        question: str,
        tools: list[dict[str, Any]],
    ) -> None:
        self.client, self.model, self.effort = client, model, effort
        self.system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        self.tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["schema"]}
            for t in tools
        ]
        self.messages: list[dict[str, Any]] = [{"role": "user", "content": question}]

    def next(self) -> Turn:
        t0 = time.perf_counter()
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            tools=self.tools,
            messages=self.messages,
            output_config={"effort": self.effort},
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        latency = time.perf_counter() - t0
        # Append the whole content, thinking blocks included, never just the text.
        self.messages.append({"role": "assistant", "content": resp.content})
        u = resp.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        if resp.stop_reason == "refusal":
            return Turn(
                "I can't help with that request.", [], usage, resp.model, "refusal", latency
            )
        text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
        calls = (
            [ToolCall(b.id, b.name, b.input) for b in resp.content if b.type == "tool_use"]
            if resp.stop_reason == "tool_use"
            else []
        )
        return Turn(text, calls, usage, resp.model, resp.stop_reason, round(latency, 3))

    def add_results(self, results: list[ToolResult]) -> None:
        # All results of one step go back in one user message, so parallel calls stay parallel.
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call_id,
                        "content": r.content,
                        "is_error": r.is_error,
                    }
                    for r in results
                ],
            }
        )


class ClaudeClient:
    name = "claude"

    def __init__(self, model: str | None = None, effort: str | None = None, client: Any = None):
        self.model = model or os.environ.get("WOC_MODEL", DEFAULT_MODEL)
        self.effort = effort or os.environ.get("WOC_EFFORT", "medium")
        if client is None:
            import anthropic  # optional dependency: uv sync --extra llm

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
        self.client = client

    def start(self, system: str, question: str, tools: list[dict[str, Any]]) -> ClaudeSession:
        return ClaudeSession(self.client, self.model, self.effort, system, question, tools)
