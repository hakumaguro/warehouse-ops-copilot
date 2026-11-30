"""Provider-neutral types for one agent run.

Each provider adapter keeps its own native message list (so things like
Claude's thinking blocks are passed back exactly as received) and translates
only at the edges: a Turn comes out, tool results go in. The loop never sees
a provider's wire format.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | str  # str when the model sent JSON we have not parsed


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0  # uncached input
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(*(a + b for a, b in zip(astuple(self), astuple(other), strict=True)))


def astuple(u: Usage) -> tuple[int, int, int, int]:
    return (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens)


@dataclass(frozen=True)
class Turn:
    """One model response: some text, and zero or more tool calls."""

    text: str
    calls: list[ToolCall]
    usage: Usage
    model: str
    stop_reason: str
    latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Turn:
        return Turn(
            text=d["text"],
            calls=[ToolCall(**c) for c in d["calls"]],
            usage=Usage(**d["usage"]),
            model=d["model"],
            stop_reason=d["stop_reason"],
            latency_s=d.get("latency_s", 0.0),
        )


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str  # JSON text
    is_error: bool


class Session(Protocol):
    """One conversation with one provider."""

    def next(self) -> Turn: ...

    def add_results(self, results: list[ToolResult]) -> None: ...


class LLMClient(Protocol):
    name: str
    model: str

    def start(self, system: str, question: str, tools: list[dict[str, Any]]) -> Session: ...


@dataclass
class TraceEvent:
    kind: str  # "model" | "tool"
    data: dict[str, Any] = field(default_factory=dict)
