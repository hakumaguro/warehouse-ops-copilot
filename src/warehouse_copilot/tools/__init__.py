"""The five read-only tools the agent can call.

Descriptions are written for the model: what the tool answers, what the
arguments mean, and the traps (local time, inclusive dates, units).
"""

from __future__ import annotations

from warehouse_copilot.tools.base import Tool, ToolContext, ToolError
from warehouse_copilot.tools.faults import AssetRiskArgs, ListFaultsArgs, asset_risk, list_faults
from warehouse_copilot.tools.metrics import (
    ComparePeriodsArgs,
    QueryMetricArgs,
    compare_periods,
    query_metric,
)
from warehouse_copilot.tools.procedures import GetProcedureArgs, get_procedure

TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "query_metric",
            "Compute one operations metric over a range of local (JST) days, optionally grouped. "
            "Metrics: totes (delivered to stations), avg_wait_min (task created to AMR start), "
            "avg_cycle_min (AMR start to done), avg_pick_min (at the station), faults (count), "
            "downtime_min (fault to repair), max_temp_c / mean_current_a (motors, per asset-day), "
            "sensor_blips (conveyor photo-eye false stops), battery_drain_pct_per_min (AMRs). "
            "group_by: none, day, hour_of_day, line, station, asset, fault_code (not every metric "
            "supports every group). Dates are inclusive; default is the last 7 days.",
            QueryMetricArgs,
            query_metric,
        ),
        Tool(
            "compare_periods",
            "Compare one metric between two date ranges (A and B, local days, inclusive). "
            "Returns both values, the change B minus A, the % change, and whether B is better "
            "or worse. Use for 'this week vs last week' questions.",
            ComparePeriodsArgs,
            compare_periods,
        ),
        Tool(
            "list_faults",
            "List faults from the event log with asset, fault code, local fault and repair "
            "time and downtime in minutes. Filter by date range, asset_id, fault_code or line.",
            ListFaultsArgs,
            list_faults,
        ),
        Tool(
            "asset_risk",
            "Failure-risk scores from the trained model: probability that an asset faults in "
            "the next 24 h, with the main reasons. Default ranks all assets at the latest hour; "
            "pass asset_id for one asset, kind to filter, as_of (local time) for a past moment.",
            AssetRiskArgs,
            asset_risk,
        ),
        Tool(
            "get_procedure",
            "The maintenance procedure for a fault code, in English (en) or Japanese (ja).",
            GetProcedureArgs,
            get_procedure,
        ),
    ]
}

__all__ = ["TOOLS", "Tool", "ToolContext", "ToolError"]
