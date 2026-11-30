"""Record real runs once, replay them without an API key.

A recording keeps the model's turns and the tool results it saw. On replay the
model's turns are played back, the tools run again for real against the same
seeded dataset, and each live result is compared with the recorded one. If a
tool now returns something different, the run is flagged (`tool_drift`), so a
changed tool shows up instead of a recorded answer quietly no longer matching.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from warehouse_copilot.agent.loop import result_content
from warehouse_copilot.agent.types import ToolResult, Turn


def save(path: Path, result: Any) -> None:
    """Append one AgentResult to a JSONL recording."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "question": result.question,
        "provider": result.provider,
        "model": result.model,
        "turns": [t.to_dict() for t in result.turns],
        "tool_results": [result_content(c["result"]) for c in result.tool_calls],
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class ReplaySession:
    def __init__(self, turns: list[Turn], tool_results: list[str] | None = None) -> None:
        self.turns = list(turns)
        self.expected = list(tool_results) if tool_results is not None else None
        self.drift = False

    def next(self) -> Turn:
        if not self.turns:
            raise RuntimeError("recording ran out of turns; the tools may have changed")
        return self.turns.pop(0)

    def add_results(self, results: list[ToolResult]) -> None:
        if self.expected is None:  # an older recording without tool results
            return
        for r in results:
            if not self.expected or self.expected.pop(0) != r.content:
                self.drift = True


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
        # The model most of the recording used. A single reply from a refusal
        # fallback model should not relabel the whole run.
        models = [r["model"] for r in self.runs.values()]
        self.model = max(set(models), key=models.count) if models else "none"

    @property
    def questions(self) -> list[str]:
        return list(self.runs)

    def start(self, system: str, question: str, tools: list[dict[str, Any]]) -> ReplaySession:
        if question not in self.runs:
            raise KeyError(f"no recording for this question in {self.path.name}")
        row = self.runs[question]
        return ReplaySession([Turn.from_dict(t) for t in row["turns"]], row.get("tool_results"))
