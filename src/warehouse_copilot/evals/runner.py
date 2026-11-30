"""Run the golden set through the agent and summarise the scores."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from warehouse_copilot.agent import run
from warehouse_copilot.agent.providers.replay import save
from warehouse_copilot.agent.types import LLMClient
from warehouse_copilot.evals.scoring import score
from warehouse_copilot.tools import ToolContext


def load(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_dataset(golden: dict[str, Any], data_dir: Path) -> None:
    """Refuse to score against a different dataset than the golden set was built from."""
    manifest = json.loads((data_dir / "manifest.json").read_text())
    have = {k: manifest["config"][k] for k in ("seed", "days")}
    want = {k: golden["dataset"][k] for k in ("seed", "days")}
    if have != want:
        raise ValueError(
            f"golden set is for {want} but {data_dir} holds {have}; "
            f"run `uv run woc-generate --days {want['days']} --seed {want['seed']}`"
        )


def _pct(rows: list[dict[str, Any]], key: str) -> float:
    return round(100 * sum(r[key] for r in rows) / len(rows), 1) if rows else 0.0


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, dict[str, list[dict[str, Any]]]] = {
        "category": defaultdict(list),
        "lang": defaultdict(list),
    }
    for r in rows:
        by["category"][r["category"]].append(r)
        by["lang"][r["lang"]].append(r)
    lat = sorted(r["latency_s"] for r in rows)
    costs = [r["cost_usd"] for r in rows]
    return {
        "questions": len(rows),
        "accuracy_pct": _pct(rows, "correct"),
        "right_tool_pct": _pct(rows, "right_tool"),
        "by_category": {k: _pct(v, "correct") for k, v in sorted(by["category"].items())},
        "by_lang": {k: _pct(v, "correct") for k, v in sorted(by["lang"].items())},
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in rows), 2),
        "tool_errors": sum(r["tool_errors"] for r in rows),
        "tool_drift": sum(bool(r.get("tool_drift")) for r in rows),
        "stopped": dict(
            sorted(
                {
                    s: sum(r["stopped"] == s for r in rows) for s in {r["stopped"] for r in rows}
                }.items()
            )
        ),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "cache_read_tokens": sum(r["cache_read_tokens"] for r in rows),
        # Sum of the questions with a known price. A reply from a model with no
        # listed price (a refusal fallback, say) has no cost; it is counted in
        # cost_unpriced so the total is never mistaken for the full bill.
        "cost_usd": round(sum(c for c in costs if c is not None), 4)
        if any(c is not None for c in costs)
        else None,
        "cost_unpriced": sum(c is None for c in costs),
        "latency_p50_s": round(lat[len(lat) // 2], 2),
        "latency_p95_s": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2),
    }


def run_eval(
    golden: dict[str, Any],
    client: LLMClient,
    ctx: ToolContext,
    *,
    max_steps: int = 8,
    record: Path | None = None,
    only: set[str] | None = None,
) -> dict[str, Any]:
    rows = []
    for q in golden["questions"]:
        if only and q["id"] not in only:
            continue
        r = run(q["question"], client, ctx, max_steps=max_steps, eval_mode=True)
        if record:
            save(record, r)
        names = [c["name"] for c in r.tool_calls]
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "lang": q["lang"],
                "question": q["question"],
                "expected": q["expected"],
                **score(q, r.answer, names),
                "answer": r.answer,
                "tools": names,
                "tool_calls": len(names),
                "tool_errors": sum(1 for c in r.tool_calls if c["error"]),
                "stopped": r.stopped,
                "input_tokens": r.usage.input_tokens,
                "output_tokens": r.usage.output_tokens,
                "cache_read_tokens": r.usage.cache_read_tokens,
                "cost_usd": r.cost_usd,
                # Rounded so a re-run on the same code gives the same file.
                "latency_s": round(r.latency_s, 2),
                "tool_drift": r.tool_drift,
            }
        )
    return {
        "provider": client.name,
        "model": getattr(client, "model", ""),
        "dataset": golden["dataset"],
        "summary": summarise(rows),
        "results": rows,
    }


def table(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"{report['provider']} / {report['model']}: {s['accuracy_pct']}% correct, "
        f"{s['right_tool_pct']}% right tool, {s['questions']} questions",
        "",
        "| category | correct % |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in s["by_category"].items()],
        *[f"| lang: {k} | {v} |" for k, v in s["by_lang"].items()],
    ]
    cost = "n/a" if s["cost_usd"] is None else f"${s['cost_usd']:.4f}"
    if s["cost_usd"] is not None and s.get("cost_unpriced"):
        cost += f" ({s['cost_unpriced']} unpriced)"
    lines += [
        "",
        f"tool calls/question {s['mean_tool_calls']}, tool errors {s['tool_errors']}, "
        f"cost {cost}, latency p50 {s['latency_p50_s']} s, p95 {s['latency_p95_s']} s",
    ]
    misses = [r for r in report["results"] if not r["correct"]]
    if misses:
        lines += ["", "Misses:"]
        lines += [f"- {r['id']} expected {r['expected']}, got {r['got']!r}" for r in misses]
    return "\n".join(lines)
