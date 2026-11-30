"""One JSON line per agent run: what it cost and how long it took.

This is the minimum you want before an LLM feature meets real users: per-run
tokens, cost, latency, tool calls and how the run ended, in a file any log
pipeline can ingest. The app writes it; `summary()` reads it back.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_LOG = Path("logs/runs.jsonl")


def log_run(result: Any, path: Path = DEFAULT_LOG, source: str = "app") -> dict[str, Any]:
    row = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "provider": result.provider,
        "model": result.model,
        "question": result.question,
        "stopped": result.stopped,
        "tool_calls": [c["name"] for c in result.tool_calls],
        "tool_errors": sum(1 for c in result.tool_calls if c["error"]),
        "input_tokens": result.usage.input_tokens,
        "output_tokens": result.usage.output_tokens,
        "cache_read_tokens": result.usage.cache_read_tokens,
        "cost_usd": result.cost_usd,
        "latency_s": result.latency_s,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def summary(path: Path = DEFAULT_LOG) -> dict[str, Any]:
    if not path.exists():
        return {"runs": 0}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        return {"runs": 0}
    lat = sorted(r["latency_s"] for r in rows)
    return {
        "runs": len(rows),
        "cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 4),
        "latency_p50_s": lat[len(lat) // 2],
        "latency_max_s": lat[-1],
        "tool_errors": sum(r["tool_errors"] for r in rows),
    }
