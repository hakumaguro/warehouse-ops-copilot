"""query_metric and compare_periods: one catalogue of metrics, two tools.

Each metric is a fixed SQL fragment over a fixed view. The model picks a metric
name and a group_by name from closed lists; dates and IDs are passed as query
parameters. No text from the model ever becomes SQL.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import Field

from warehouse_copilot.tools.base import Args, ToolContext, ToolError, records

Metric = Literal[
    "totes",
    "avg_wait_min",
    "avg_cycle_min",
    "avg_pick_min",
    "faults",
    "downtime_min",
    "max_temp_c",
    "mean_current_a",
    "sensor_blips",
    "battery_drain_pct_per_min",
]
GroupBy = Literal["none", "day", "hour_of_day", "line", "station", "asset", "fault_code"]


@dataclass(frozen=True)
class MetricDef:
    source: str  # view
    expr: str  # aggregate
    date_col: str  # local DATE column
    group_cols: dict[str, str]  # allowed group_by -> column expression
    unit: str
    higher_is_worse: bool


_TASK_GROUPS = {
    "day": "date_local",
    "hour_of_day": "hour(end_local)",
    "line": "line",
    "station": "station_id",
}
_FAULT_GROUPS = {
    "day": "CAST(fault_local AS DATE)",
    "line": "line",
    "asset": "asset_id",
    "fault_code": "fault_code",
}
_HEALTH_GROUPS = {"day": "date_local", "asset": "asset_id"}

METRICS: dict[str, MetricDef] = {
    "totes": MetricDef("v_tasks", "count(*)", "date_local", _TASK_GROUPS, "totes", False),
    "avg_wait_min": MetricDef("v_tasks", "avg(wait_min)", "date_local", _TASK_GROUPS, "min", True),
    "avg_cycle_min": MetricDef(
        "v_tasks", "avg(cycle_min)", "date_local", _TASK_GROUPS, "min", True
    ),
    "avg_pick_min": MetricDef("v_tasks", "avg(pick_min)", "date_local", _TASK_GROUPS, "min", True),
    "faults": MetricDef(
        "v_faults", "count(*)", "CAST(fault_local AS DATE)", _FAULT_GROUPS, "faults", True
    ),
    "downtime_min": MetricDef(
        "v_faults",
        "coalesce(sum(downtime_min), 0)",
        "CAST(fault_local AS DATE)",
        _FAULT_GROUPS,
        "min",
        True,
    ),
    "max_temp_c": MetricDef(
        "v_asset_daily", "max(max_temp_c)", "date_local", _HEALTH_GROUPS, "°C", True
    ),
    "mean_current_a": MetricDef(
        "v_asset_daily",
        "avg(mean_current_running_a)",
        "date_local",
        _HEALTH_GROUPS,
        "A",
        True,
    ),
    "sensor_blips": MetricDef(
        "v_asset_daily", "sum(sensor_blips)", "date_local", _HEALTH_GROUPS, "blips", True
    ),
    "battery_drain_pct_per_min": MetricDef(
        "v_asset_daily",
        "avg(drain_pct_per_moving_min)",
        "date_local",
        _HEALTH_GROUPS,
        "%/moving min",
        True,
    ),
}

# Which kind of asset each health metric applies to, so "hottest asset" means conveyors and AMRs.
_HEALTH_KIND = {
    "sensor_blips": "conveyor",
    "battery_drain_pct_per_min": "amr",
}


class MetricFilters(Args):
    line: int | None = Field(None, ge=1, le=9, description="Only this conveyor line (1-3).")
    station_id: str | None = Field(None, pattern=r"^ST-\d{2}$", description="e.g. ST-02")
    asset_id: str | None = Field(
        None, pattern=r"^(AMR|CV|ST)-\d{2}$", description="e.g. CV-04, AMR-12"
    )
    kind: Literal["amr", "conveyor", "station"] | None = Field(
        None, description="Only this kind of asset (for fault and health metrics)."
    )


class QueryMetricArgs(MetricFilters):
    metric: Metric
    start_date: date | None = Field(
        None, description="First local day, inclusive. Default: 7 days before end_date."
    )
    end_date: date | None = Field(
        None, description="Last local day, inclusive. Default: the latest day in the data."
    )
    group_by: GroupBy = "none"
    top_n: int = Field(10, ge=1, le=50, description="Max rows when grouped.")
    order: Literal["value_desc", "value_asc", "key"] = Field(
        "value_desc", description="Sort grouped rows by value, or by the group key (time order)."
    )


def _where(
    m: MetricDef, metric: str, f: MetricFilters, start: date, end: date
) -> tuple[str, list[Any]]:
    clauses, params = [f"{m.date_col} BETWEEN ? AND ?"], [start, end]
    cols = {
        "line": ("line", f.line),
        "station_id": ("station_id", f.station_id),
        "asset_id": ("asset_id", f.asset_id),
        "kind": ("kind", f.kind or _HEALTH_KIND.get(metric)),
    }
    available = {
        "v_tasks": {"line", "station_id", "asset_id"},
        "v_faults": {"line", "asset_id", "kind"},
        "v_asset_daily": {"asset_id", "kind"},
    }[m.source]
    for key, (col, value) in cols.items():
        if value is None:
            continue
        if key not in available:
            raise ToolError(f"filter '{key}' does not apply to metric '{metric}'")
        # tasks are done by AMRs: asset_id on a task metric means that AMR
        clauses.append(f"{'amr_id' if (m.source == 'v_tasks' and col == 'asset_id') else col} = ?")
        params.append(value)
    return " AND ".join(clauses), params


def compute(ctx: ToolContext, a: QueryMetricArgs) -> dict[str, Any]:
    m = METRICS[a.metric]
    start, end = ctx.period(a.start_date, a.end_date)
    where, params = _where(m, a.metric, a, start, end)
    value_sql = f"round(CAST({m.expr} AS DOUBLE), 2)"
    base = {"metric": a.metric, "unit": m.unit, "start_date": str(start), "end_date": str(end)}
    if a.group_by == "none":
        value = ctx.store.df(f"SELECT {value_sql} AS value FROM {m.source} WHERE {where}", params)
        v = value["value"].iloc[0]
        return {**base, "value": None if v is None or v != v else round(float(v), 2)}
    if a.group_by not in m.group_cols:
        raise ToolError(
            f"metric '{a.metric}' cannot be grouped by '{a.group_by}'; "
            f"options: none, {', '.join(m.group_cols)}"
        )
    key = m.group_cols[a.group_by]
    order = {
        "value_desc": "value DESC NULLS LAST",
        "value_asc": "value ASC NULLS LAST",
        "key": "key",
    }[a.order]
    df = ctx.store.df(
        f"SELECT {key} AS key, {value_sql} AS value FROM {m.source} WHERE {where} "
        f"GROUP BY key ORDER BY {order}, key LIMIT ?",
        [*params, a.top_n],
    )
    df = df.rename(columns={"key": a.group_by})
    return {**base, "group_by": a.group_by, "rows": records(df)}


def query_metric(ctx: ToolContext, a: QueryMetricArgs) -> dict[str, Any]:
    return compute(ctx, a)


class ComparePeriodsArgs(MetricFilters):
    metric: Metric
    a_start: date = Field(description="Period A first local day (usually the earlier one).")
    a_end: date
    b_start: date = Field(description="Period B first local day (usually the later one).")
    b_end: date


def compare_periods(ctx: ToolContext, a: ComparePeriodsArgs) -> dict[str, Any]:
    filters = a.model_dump(include={"line", "station_id", "asset_id", "kind"})

    def one(start: date, end: date) -> dict[str, Any]:
        q = QueryMetricArgs(metric=a.metric, start_date=start, end_date=end, **filters)
        return compute(ctx, q)

    pa, pb = one(a.a_start, a.a_end), one(a.b_start, a.b_end)
    va, vb = pa["value"], pb["value"]
    change = None if va is None or vb is None else round(vb - va, 2)
    pct = None if change is None or not va else round(100 * change / va, 1)
    m = METRICS[a.metric]
    verdict = None
    if change:
        worse = (change > 0) == m.higher_is_worse
        verdict = "worse" if worse else "better"
    return {
        "metric": a.metric,
        "unit": m.unit,
        "a": {"start_date": pa["start_date"], "end_date": pa["end_date"], "value": va},
        "b": {"start_date": pb["start_date"], "end_date": pb["end_date"], "value": vb},
        "change": change,
        "change_pct": pct,
        "b_vs_a": verdict or "same",
    }
