"""Record real runs once, replay them without an API key.

A recording keeps only the model's turns. On replay the tools run again for
real against the same seeded dataset, so the trace shows live tool output and
any drift in the tools shows up as a mismatch, not as silently stale numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from warehouse_copilot.agent.types import ToolResult, Turn


def save(path: Path, result: Any) -> None:
    """Append one AgentResult to a JSONL recording."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "question": result.question,
        "provider": result.provider,
        "model": result.model,
        "turns": [t.to_dict() for t in result.turns],
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class ReplaySession:
    def __init__(self, turns: list[Turn]) -> None:
        self.turns = list(turns)

    def next(self) -> Turn:
        if not self.turns:
            raise RuntimeError("recording ran out of turns; the tools may have changed")
        return self.turns.pop(0)

    def add_results(self, results: list[ToolResult]) -> None:
        pass


class ReplayClient:
    name = "replay"

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.runs: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.runs[row["question"]] = row  # the latest recording of a question wins
        self.model = next(iter(self.runs.values()))["model"] if self.runs else "none"

    @property
    def questions(self) -> list[str]:
        return list(self.runs)

    def start(self, system: str, question: str, tools: list[dict[str, Any]]) -> ReplaySession:
        if question not in self.runs:
            raise KeyError(f"no recording for this question in {self.path.name}")
        row = self.runs[question]
        self.model = row["model"]
        return ReplaySession([Turn.from_dict(t) for t in row["turns"]])
