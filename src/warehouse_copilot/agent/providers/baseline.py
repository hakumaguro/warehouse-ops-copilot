"""Offline baseline: keyword rules, not a language model.

It exists for two reasons. It lets the app and the eval harness run with no
API key, and it gives the eval a floor: if an LLM agent does not clearly beat
a page of regular expressions, the LLM is not earning its cost.

It maps a question to at most one tool call with simple rules (asset IDs,
dates, metric words in English and Japanese), then fills a fixed template with
the result. It does not reason, combine tools or understand phrasing it was
not written for, and it says so when it cannot map a question.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any

from warehouse_copilot.agent.types import ToolCall, ToolResult, Turn, Usage

MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
ASSET = re.compile(r"\b(AMR|CV|ST)-(\d{2})\b", re.I)
CODE = re.compile(
    r"\b(CV_JAM|CV_OVERCURRENT|CV_SENSOR|AMR_BATT_LOW|AMR_OBSTACLE|ST_CONGESTION)\b", re.I
)
ISO = re.compile(r"\b(20\d\d)-(\d{2})-(\d{2})\b")
MONTH_DAY = re.compile(r"\b(" + "|".join(MONTHS) + r")[a-z]*\.?\s+(\d{1,2})\b", re.I)
JA_DATE = re.compile(r"(\d{1,2})月(\d{1,2})日")
JA = re.compile(r"[぀-ヿ一-鿿]")

METRIC_WORDS: list[tuple[str, tuple[str, ...]]] = [
    ("downtime_min", ("downtime", "停止時間", "ダウンタイム")),
    ("avg_wait_min", ("wait", "待ち")),
    ("avg_pick_min", ("pick time", "picking time", "ピッキング時間")),
    ("avg_cycle_min", ("cycle", "サイクル")),
    ("sensor_blips", ("blip", "false stop", "photo-eye", "誤停止")),
    ("battery_drain_pct_per_min", ("drain", "バッテリー消費")),
    ("max_temp_c", ("hottest", "temperature", "温度", "hot")),
    ("mean_current_a", ("current", "電流")),
    ("faults", ("how many faults", "number of faults", "fault count", "故障件数", "何件")),
    ("totes", ("totes", "throughput", "delivered", "処理数", "出荷", "トート")),
]
GROUP_WORDS: list[tuple[str, tuple[str, ...]]] = [
    ("line", ("by line", "per line", "which line", "each line", "ライン別", "どのライン")),
    (
        "station",
        (
            "by station",
            "per station",
            "which station",
            "each station",
            "ステーション別",
            "どのステーション",
        ),
    ),
    ("hour_of_day", ("hour of day", "by hour", "per hour", "which hour", "時間帯")),
    ("day", ("by day", "per day", "daily", "each day", "which day", "日別", "どの日")),
    ("fault_code", ("by fault code", "by code", "by type", "種類別")),
    (
        "asset",
        ("which asset", "which conveyor", "which amr", "which robot", "hottest", "most", "どの"),
    ),
]
FAULT_WORDS = {
    "CV_JAM": ("jam", "詰まり"),
    "CV_SENSOR": ("photo-eye", "sensor", "センサー"),
    "AMR_BATT_LOW": ("battery", "バッテリー"),
    "ST_CONGESTION": ("congestion", "queue", "滞留"),
}


def _has(q: str, words: tuple[str, ...]) -> bool:
    return any(w in q for w in words)


class Router:
    def __init__(self, today: date) -> None:
        self.today = today

    def dates(self, q: str) -> tuple[str | None, str | None]:
        found: list[date] = []
        for y, m, d in ISO.findall(q):
            found.append(date(int(y), int(m), int(d)))
        for mon, d in MONTH_DAY.findall(q):
            found.append(date(self.today.year, MONTHS[mon[:3].lower()], int(d)))
        for m, d in JA_DATE.findall(q):
            found.append(date(self.today.year, int(m), int(d)))
        if found:
            found.sort()
            end = found[-1]
            if len(found) == 1 and _has(q, ("since", "from", "after", "以降", "から")):
                end = self.today
            return found[0].isoformat(), end.isoformat()
        if "yesterday" in q or "昨日" in q:
            d = (self.today - timedelta(days=1)).isoformat()
            return d, d
        if "today" in q or "今日" in q:
            return self.today.isoformat(), self.today.isoformat()
        if "30 days" in q or "month" in q or "30日" in q or "今月" in q:
            return (self.today - timedelta(days=29)).isoformat(), self.today.isoformat()
        return None, None

    def route(self, question: str) -> tuple[str, dict[str, Any]] | None:
        q = question.lower()
        asset = ASSET.search(question)
        asset_id = f"{asset.group(1).upper()}-{asset.group(2)}" if asset else None
        code = CODE.search(question)
        start, end = self.dates(q)
        lang = "ja" if JA.search(question) else "en"
        kind = next(
            (
                k
                for k, words in (
                    ("conveyor", ("conveyor", "コンベヤ")),
                    ("amr", ("amr", "robot")),
                    ("station", ("station", "ステーション")),
                )
                if _has(q, words)
            ),
            None,
        )
        if _has(q, ("procedure", "how do i fix", "how to fix", "steps", "手順", "対処", "直し")):
            fc = (
                code.group(1).upper()
                if code
                else next((c for c, words in FAULT_WORDS.items() if _has(q, words)), None)
            )
            return ("get_procedure", {"fault_code": fc, "lang": lang}) if fc else None
        if _has(q, ("risk", "likely to fail", "at risk", "fail next", "リスク", "故障しそう")):
            args: dict[str, Any] = {"top_n": 5}
            if asset_id:
                args["asset_id"] = asset_id
            elif kind:
                args["kind"] = kind
            return "asset_risk", args
        if _has(
            q,
            (
                "this week vs last week",
                "compared with last week",
                "than last week",
                "先週と比べ",
                "先週比",
            ),
        ):
            metric = next((m for m, words in METRIC_WORDS if _has(q, words)), "totes")
            b_end = self.today
            b_start = b_end - timedelta(days=6)
            a_end = b_start - timedelta(days=1)
            a_start = a_end - timedelta(days=6)
            return "compare_periods", {
                "metric": metric,
                "a_start": a_start.isoformat(),
                "a_end": a_end.isoformat(),
                "b_start": b_start.isoformat(),
                "b_end": b_end.isoformat(),
            }
        metric = next((m for m, words in METRIC_WORDS if _has(q, words)), None)
        if metric is None and _has(q, ("fault", "failure", "breakdown", "故障", "停止")):
            args = {
                "start_date": start,
                "end_date": end,
                "asset_id": asset_id,
                "fault_code": code.group(1).upper() if code else None,
            }
            return "list_faults", {k: v for k, v in args.items() if v is not None}
        if metric is None:
            return None
        group = next((g for g, words in GROUP_WORDS if _has(q, words)), "none")
        args = {
            "metric": metric,
            "start_date": start,
            "end_date": end,
            "group_by": group,
            "asset_id": asset_id,
        }
        if metric in ("max_temp_c", "mean_current_a") and kind and not asset_id:
            args["kind"] = kind
        if _has(q, ("lowest", "least", "fewest", "coolest", "最も少ない", "最小")):
            args["order"] = "value_asc"
        return "query_metric", {k: v for k, v in args.items() if v is not None}


def _fmt(v: Any) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def answer(tool: str, out: dict[str, Any]) -> str:
    if "error" in out:
        return f"The tool returned an error: {out['error']}\nANSWER: unknown"
    if tool == "get_procedure":
        return f"{out['procedure']}\nANSWER: {out['fault_code']}"
    if tool == "asset_risk":
        rows = out["assets"]
        if not rows:
            return "No assets matched.\nANSWER: none"
        top = rows[0]
        lines = [
            f"- {r['asset_id']}: risk {r['risk']:.2f}"
            + (f" ({r['reasons']})" if r["reasons"] else "")
            for r in rows
        ]
        return (
            f"Highest failure risk as of {out['as_of_local']}: {top['asset_id']} "
            f"({top['risk']:.2f}).\n" + "\n".join(lines) + f"\nANSWER: {top['asset_id']}"
        )
    if tool == "compare_periods":
        a, b = out["a"], out["b"]
        return (
            f"{out['metric']}: {a['value']} ({a['start_date']} to {a['end_date']}) vs "
            f"{b['value']} ({b['start_date']} to {b['end_date']}), change {out['change']} "
            f"({out['change_pct']}%), {out['b_vs_a']}.\nANSWER: {out['change']}"
        )
    if tool == "list_faults":
        rows = out["faults"]
        lines = [
            f"- {f['fault_local']} {f['asset_id']} {f['fault_code']}, down {f['downtime_min']} min"
            for f in rows
        ]
        return (
            f"{out['total']} faults from {out['start_date']} to {out['end_date']}.\n"
            + "\n".join(lines)
            + f"\nANSWER: {out['total']}"
        )
    # query_metric
    period = f"{out['start_date']} to {out['end_date']}"
    if "value" in out:
        v = _fmt(out["value"])
        return f"{out['metric']} ({period}): {v} {out['unit']}.\nANSWER: {v}"
    rows = out["rows"]
    if not rows:
        return f"No data for {out['metric']} in {period}.\nANSWER: none"
    key = out["group_by"]
    lines = [f"- {r[key]}: {_fmt(r['value'])}" for r in rows]
    return (
        f"{out['metric']} by {key} ({period}), top: {rows[0][key]} = {_fmt(rows[0]['value'])} "
        f"{out['unit']}.\n" + "\n".join(lines) + f"\nANSWER: {rows[0][key]}"
    )


class BaselineSession:
    def __init__(self, router: Router, question: str) -> None:
        self.routed = router.route(question)
        self.step = 0
        self.result: dict[str, Any] | None = None

    def next(self) -> Turn:
        self.step += 1
        if self.step == 1 and self.routed:
            name, args = self.routed
            return Turn("", [ToolCall("b1", name, args)], Usage(), "rules", "tool_use")
        if self.routed is None:
            text = (
                "The offline baseline could not map this question to a tool. "
                "Try an LLM provider.\nANSWER: unknown"
            )
        else:
            text = answer(self.routed[0], self.result or {"error": "no result"})
        return Turn(text, [], Usage(), "rules", "end_turn")

    def add_results(self, results: list[ToolResult]) -> None:
        self.result = (
            json.loads(results[0].content.split(" ... [truncated")[0]) if results else None
        )


class BaselineClient:
    name = "baseline"
    model = "rules"

    def __init__(self, today: date) -> None:
        self.router = Router(today)

    def start(self, system: str, question: str, tools: list[dict[str, Any]]) -> BaselineSession:
        return BaselineSession(self.router, question)
