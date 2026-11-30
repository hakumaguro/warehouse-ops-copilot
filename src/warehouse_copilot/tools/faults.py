"""list_faults and asset_risk."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

import pandas as pd
from pydantic import Field

from warehouse_copilot.model import build_features, load
from warehouse_copilot.tools.base import Args, ToolContext, ToolError, records

FaultCodeArg = Literal[
    "CV_JAM", "CV_OVERCURRENT", "CV_SENSOR", "AMR_BATT_LOW", "AMR_OBSTACLE", "ST_CONGESTION"
]


class ListFaultsArgs(Args):
    start_date: date | None = Field(
        None, description="First local day. Default: 7 days before end_date."
    )
    end_date: date | None = Field(
        None, description="Last local day. Default: latest day in the data."
    )
    asset_id: str | None = Field(None, pattern=r"^(AMR|CV|ST)-\d{2}$")
    fault_code: FaultCodeArg | None = None
    line: int | None = Field(None, ge=1, le=9)
    limit: int = Field(20, ge=1, le=100)


def list_faults(ctx: ToolContext, a: ListFaultsArgs) -> dict[str, Any]:
    start, end = ctx.period(a.start_date, a.end_date)
    clauses, params = ["CAST(fault_local AS DATE) BETWEEN ? AND ?"], [start, end]
    for col, value in (("asset_id", a.asset_id), ("fault_code", a.fault_code), ("line", a.line)):
        if value is not None:
            clauses.append(f"{col} = ?")
            params.append(value)
    df = ctx.store.df(
        "SELECT incident_id, asset_id, kind, line, fault_code, fault_local, repair_local, "
        f"downtime_min FROM v_faults WHERE {' AND '.join(clauses)} ORDER BY fault_local LIMIT ?",
        [*params, a.limit],
    )
    total = ctx.store.df(
        f"SELECT count(*) AS n FROM v_faults WHERE {' AND '.join(clauses)}", params
    )["n"].iloc[0]
    return {
        "start_date": str(start),
        "end_date": str(end),
        "total": int(total),
        "faults": records(df),
    }


class AssetRiskArgs(Args):
    asset_id: str | None = Field(
        None, pattern=r"^(AMR|CV|ST)-\d{2}$", description="Score one asset. Default: rank all."
    )
    kind: Literal["amr", "conveyor", "station"] | None = None
    as_of: datetime | None = Field(
        None,
        description="Local time to score at, e.g. 2026-11-20T09:00. Default: the latest hour.",
    )
    top_n: int = Field(5, ge=1, le=40)


def _features(ctx: ToolContext) -> pd.DataFrame:
    if "features" not in ctx._cache:
        tel = ctx.store.df(
            "SELECT ts, asset_id, kind, motor_current_a, temperature_c, speed_mps, battery_pct, "
            "queue_len, error_code FROM telemetry ORDER BY asset_id, ts"
        )
        feats = build_features(tel)
        feats["hour"] = feats["hour"].dt.tz_convert("Asia/Tokyo")
        ctx._cache["features"] = feats
    return ctx._cache["features"]


def asset_risk(ctx: ToolContext, a: AssetRiskArgs) -> dict[str, Any]:
    feats = _features(ctx)
    model = load()
    last = feats["hour"].max()
    if a.as_of is None:
        hour = last
    else:
        at = pd.Timestamp(a.as_of)
        at = at.tz_localize("Asia/Tokyo") if at.tzinfo is None else at.tz_convert("Asia/Tokyo")
        # The score for hour H uses data up to H+1h, so "as of 09:00" is the 08:00 row.
        hour = at.floor("h") - pd.Timedelta(hours=1)
        if hour < feats["hour"].min() or hour > last:
            raise ToolError(
                f"as_of must be between {feats['hour'].min():%Y-%m-%d %H:%M} and "
                f"{last + pd.Timedelta(hours=1):%Y-%m-%d %H:%M} local time"
            )
    rows = feats[feats["hour"] == hour]
    if a.asset_id:
        rows = rows[rows["asset_id"] == a.asset_id]
        if rows.empty:
            raise ToolError(f"unknown asset_id {a.asset_id}")
    if a.kind:
        rows = rows[rows["kind"] == a.kind]
    scored = model.scores(rows).sort_values("risk", ascending=False).head(a.top_n)
    out = scored.drop(columns=["hour"]).assign(reasons=scored["reasons"].map("; ".join))
    as_of = min((hour + pd.Timedelta(hours=1)).tz_localize(None), ctx.now)
    return {
        "as_of_local": f"{as_of:%Y-%m-%d %H:%M}",
        "meaning": "risk = model probability of a fault in the next 24 h",
        "alert_threshold": model.threshold,
        "note": "station overload gives only 2-4 h of warning; the model rarely flags it early",
        "assets": records(out),
    }
