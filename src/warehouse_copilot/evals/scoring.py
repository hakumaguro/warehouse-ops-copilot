"""Score one agent answer against one golden question.

The agent is asked (in eval mode) to end with "ANSWER: <value>". Scoring reads
only that line, so a correct number buried in a wrong sentence still fails and
a well-written answer with the wrong value fails too. Two checks per question:

- correct: the ANSWER value matches the expected value.
- right_tool: the agent used one of the tools that can answer it. A correct
  answer from the wrong tool is a guess that happened to land.
"""

from __future__ import annotations

import re
from typing import Any

ANSWER = re.compile(r"^\s*\**ANSWER\**\s*[:：]\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)
NUMBER = re.compile(r"[-+]?\d[\d,]*\.?\d*")
UNKNOWN = re.compile(
    r"unknown|n/?a\b|none|no data|cannot|can't|不明|分かりません|わかりません|ありません",
    re.IGNORECASE,
)


def extract(text: str) -> str | None:
    """The value on the last ANSWER line, without trailing punctuation or markdown."""
    found = ANSWER.findall(text or "")
    return found[-1].strip(" .。*`\"'") if found else None


def to_number(value: str) -> float | None:
    m = NUMBER.search(value.replace("−", "-"))
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


def _entity_in(expected: str, got: str) -> bool:
    """Whole-token match, so "2" matches "Line 2" but not "12", and "CV-1" not "CV-10"."""
    pattern = rf"(?<![A-Za-z0-9-]){re.escape(expected.lower())}(?![A-Za-z0-9])"
    return re.search(pattern, got.lower()) is not None


def score(q: dict[str, Any], answer_text: str, tools_called: list[str]) -> dict[str, Any]:
    got = extract(answer_text)
    kind, expected = q["kind"], q["expected"]
    if kind == "number":
        x = to_number(got) if got else None
        correct = x is not None and abs(x - float(expected)) <= max(q.get("tol", 0.0), 1e-9)
    elif kind == "entity":
        correct = got is not None and any(_entity_in(e, got) for e in expected)
    elif kind == "contains":
        text = (answer_text or "").lower()
        correct = any(k.lower() in text for k in expected)
    elif kind == "unknown":
        # Either an explicit "unknown" answer, or no ANSWER line and no number in the reply.
        correct = (got is not None and UNKNOWN.search(got) is not None) or (
            got is None and not NUMBER.search(answer_text or "")
        )
    else:
        raise ValueError(f"unknown question kind {kind!r}")
    right_tool = not q["tools"] or any(t in q["tools"] for t in tools_called)
    return {"got": got, "correct": bool(correct), "right_tool": right_tool}
