"""The agent loop: ask the model, run the tools it asks for, repeat, stop.

    model turn -> tool calls? -> validate + run each -> results back -> next turn
                       no -> that text is the answer

Guards, in the order they matter:
- Arguments are validated by the tool's pydantic model before anything runs.
- A bad call is not an exception; the error text goes back as the tool result
  so the model can fix its own mistake.
- A step limit stops a model that keeps calling tools without answering.
- Tool output is capped in size, so one huge result cannot blow up the context.
Every step is recorded in a trace with tokens, cost and latency, which the app
shows and the eval harness scores.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from warehouse_copilot.agent.pricing import cost_usd
from warehouse_copilot.agent.prompt import system_prompt
from warehouse_copilot.agent.types import LLMClient, ToolResult, Turn, Usage
from warehouse_copilot.tools import TOOLS, ToolContext

MAX_RESULT_CHARS = 12_000


@dataclass
class AgentResult:
    question: str
    answer: str
    provider: str
    model: str
    stopped: str  # answered | max_steps | refusal
    turns: list[Turn] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    latency_s: float = 0.0

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [e for e in self.trace if e["kind"] == "tool"]


def tool_specs() -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "schema": t.json_schema()}
        for t in TOOLS.values()
    ]


def _run_tool(ctx: ToolContext, name: str, arguments: Any) -> dict[str, Any]:
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"unknown tool '{name}'; available: {', '.join(TOOLS)}"}
    return tool.run(ctx, arguments)


def run(
    question: str,
    client: LLMClient,
    ctx: ToolContext,
    *,
    max_steps: int = 8,
    eval_mode: bool = False,
) -> AgentResult:
    t_start = time.perf_counter()
    system = system_prompt(now=f"{ctx.now:%Y-%m-%d %H:%M}", eval_mode=eval_mode)
    session = client.start(system, question, tool_specs())
    result = AgentResult(question, "", client.name, client.model, "max_steps")
    for step in range(1, max_steps + 1):
        turn = session.next()
        result.turns.append(turn)
        result.usage = result.usage + turn.usage
        result.model = turn.model
        result.trace.append(
            {
                "kind": "model",
                "step": step,
                "text": turn.text,
                "calls": len(turn.calls),
                "stop_reason": turn.stop_reason,
                "usage": turn.usage.__dict__,
                "latency_s": turn.latency_s,
            }
        )
        if not turn.calls:
            result.answer = turn.text
            result.stopped = "refusal" if turn.stop_reason == "refusal" else "answered"
            break
        results = []
        for call in turn.calls:
            t0 = time.perf_counter()
            out = _run_tool(ctx, call.name, call.arguments)
            content = json.dumps(out, ensure_ascii=False, default=str)
            if len(content) > MAX_RESULT_CHARS:
                content = content[:MAX_RESULT_CHARS] + " ... [truncated; narrow the query]"
            result.trace.append(
                {
                    "kind": "tool",
                    "step": step,
                    "name": call.name,
                    "arguments": call.arguments,
                    "result": out,
                    "error": out.get("error"),
                    "latency_s": round(time.perf_counter() - t0, 3),
                }
            )
            results.append(ToolResult(call.id, content, "error" in out))
        session.add_results(results)
    else:
        result.answer = f"I stopped after {max_steps} steps without reaching an answer."
    result.cost_usd = cost_usd(result.model, result.usage)
    result.latency_s = round(time.perf_counter() - t_start, 3)
    return result
