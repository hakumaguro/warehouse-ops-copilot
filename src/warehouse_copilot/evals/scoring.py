"""Score one agent answer against one golden question.

The agent is asked (in eval mode) to end with "ANSWER: <value>". Number, entity
and unknown questions read only that line, so a correct number buried in a wrong
sentence still fails and a well-written answer with the wrong value fails too.
Procedure ("contains") questions check the whole reply for a key term, because
the useful part of a procedure answer is the text, not one value.
Two checks per question:

- correct: the ANSWER value matches the expected value.
- right_tool: the agent used one of the tools that can answer it. A correct
  answer from the wrong tool is a guess that happened to land.
"""

from __future__ import annotations

import re
from typing import Any

ANSWER = re.compile(r"^\s*\**ANSWER\**\s*[:：]\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)
# Not preceded by a letter, digit, hyphen or dot, so "CV-02 down 5" reads as 5, not -2.
NUMBER = re.compile(r"(?<![\w.-])[-+]?\d[\d,]*(?:\.\d+)?")
UNKNOWN = re.compile(
    r"\b(?:unknown|n/a|none|no data|cannot|can't)\b|不明|分かりません|わかりません|ありません",
    re.IGNORECASE,
)
# Entity shapes: an answer must name exactly the expected thing, not list every
# candidate of the same kind and let the scorer find the right one.
ASSET_SHAPE = re.compile(r"(?<![A-Z0-9])[A-Z]+-\d+(?![0-9])", re.IGNORECASE)
CODE_SHAPE = re.compile(r"(?<![A-Z0-9])[A-Z]+(?:_[A-Z]+)+(?![A-Z0-9])", re.IGNORECASE)
LINE_ONLY = re.compile(r"(?:line\s*)?(\d+)(?:\s*番?ライン)?", re.IGNORECASE)
OPPOSITE = {"better": "worse", "worse": "better", "higher": "lower", "lower": "higher"}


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


def entity_correct(expected: list[str], got: str) -> bool:
    """True when `got` names one of the expected entities and nothing of the same kind."""
    want = {e.upper() for e in expected}
    sample = expected[0]
    if sample.isdigit():  # a line number: the answer must be just that number
        m = LINE_ONLY.fullmatch(got.strip())
        return m is not None and m.group(1).lstrip("0") in {e.lstrip("0") for e in want}
    for shape in (ASSET_SHAPE, CODE_SHAPE):
        if shape.fullmatch(sample):
            named = {x.upper() for x in shape.findall(got)}
            return bool(named) and named <= want
    words = set(re.findall(r"\w+", got.lower()))
    hit = any(e.lower() in words for e in expected)
    clash = any(OPPOSITE.get(e.lower()) in words for e in expected)
    return hit and not clash


def score(q: dict[str, Any], answer_text: str, tools_called: list[str]) -> dict[str, Any]:
    got = extract(answer_text)
    kind, expected = q["kind"], q["expected"]
    if kind == "number":
        x = to_number(got) if got else None
        correct = x is not None and abs(x - float(expected)) <= max(q.get("tol", 0.0), 1e-9)
    elif kind == "entity":
        correct = got is not None and entity_correct(expected, got)
    elif kind == "contains":
        text = (answer_text or "").lower()
        correct = any(k.lower() in text for k in expected)
    elif kind == "unknown":
        # Either an explicit "unknown" answer with no number in it, or no ANSWER
        # line and no number anywhere in the reply.
        correct = (
            got is not None and UNKNOWN.search(got) is not None and not NUMBER.search(got)
        ) or (got is None and not NUMBER.search(answer_text or ""))
    else:
        raise ValueError(f"unknown question kind {kind!r}")
    right_tool = not q["tools"] or any(t in q["tools"] for t in tools_called)
    return {"got": got, "correct": bool(correct), "right_tool": right_tool}
