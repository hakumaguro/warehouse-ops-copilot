"""Agent: a provider-neutral tool-calling loop plus adapters for Claude, OpenAI,
an offline rule baseline and record/replay."""

from __future__ import annotations

from pathlib import Path

from warehouse_copilot.agent.loop import AgentResult, run
from warehouse_copilot.agent.types import LLMClient
from warehouse_copilot.tools import ToolContext

PROVIDERS = ("claude", "openai", "baseline", "replay")


def make_client(provider: str, ctx: ToolContext, replay_file: Path | None = None) -> LLMClient:
    if provider == "claude":
        from warehouse_copilot.agent.providers.claude import ClaudeClient

        return ClaudeClient()
    if provider == "openai":
        from warehouse_copilot.agent.providers.openai import OpenAIClient

        return OpenAIClient()
    if provider == "baseline":
        from warehouse_copilot.agent.providers.baseline import BaselineClient

        return BaselineClient(ctx.last_day)
    if provider == "replay":
        from warehouse_copilot.agent.providers.replay import ReplayClient

        return ReplayClient(replay_file or Path("recordings/demo.jsonl"))
    raise ValueError(f"unknown provider {provider!r}; choose from {', '.join(PROVIDERS)}")


__all__ = ["PROVIDERS", "AgentResult", "make_client", "run"]
