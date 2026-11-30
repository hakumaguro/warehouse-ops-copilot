"""Metrics that a maintenance manager would actually ask about.

PR-AUC (average precision) is the standard score for rare events, but nobody
on a warehouse floor thinks in PR-AUC. So we also report, at the chosen alert
threshold: how many real faults got an alert beforehand, how much warning that
gave, and how many alerts per week were for nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the precision-recall curve, step-wise (same as sklearn's definition)."""
    y = np.asarray(y, dtype=bool)
    if not y.any():
        return float("nan")
    order = np.argsort(-np.asarray(score), kind="stable")
    hits = y[order]
    tp = np.cumsum(hits)
    precision = tp / np.arange(1, len(hits) + 1)
    return float(precision[hits].sum() / hits.sum())


def alert_report(
    scored: pd.DataFrame, labels: pd.DataFrame, threshold: float, horizon_h: int = 24
) -> dict[str, object]:
    """Incident-level view of an hourly score.

    scored: asset_id, hour, y, score. A false alert is counted once per asset per
    local day, because that is how a technician experiences it: "I was sent to
    CV-04 on Tuesday and it was fine".
    """
    alerts = scored[scored["score"] >= threshold]
    per_incident = []
    for row in labels.itertuples():
        window = alerts[
            (alerts["asset_id"] == row.asset_id)
            & (alerts["hour"] + pd.Timedelta(hours=1) <= row.fault_ts)
            & (alerts["hour"] >= row.fault_ts - pd.Timedelta(hours=horizon_h + 1))
        ]
        lead = (
            (row.fault_ts - window["hour"].min()).total_seconds() / 3600 - 1
            if len(window)
            else None
        )
        per_incident.append(
            {
                "incident_id": row.incident_id,
                "asset_id": row.asset_id,
                "failure_mode": row.failure_mode,
                "caught": lead is not None,
                "lead_h": None if lead is None else round(lead, 1),
            }
        )
    inc = pd.DataFrame(per_incident)
    false = alerts[alerts["y"] == 0]
    false_days = false.assign(day=false["hour"].dt.tz_convert("Asia/Tokyo").dt.date)[
        ["asset_id", "day"]
    ].drop_duplicates()
    weeks = (scored["hour"].max() - scored["hour"].min()).total_seconds() / (7 * 24 * 3600)
    caught = inc[inc["caught"]] if len(inc) else inc
    by_mode = (
        inc.groupby("failure_mode")
        .agg(
            incidents=("caught", "size"),
            caught=("caught", "sum"),
            median_lead_h=("lead_h", "median"),
        )
        .reset_index()
        .astype(object)
        .where(lambda d: d.notna(), None)
        .to_dict("records")
        if len(inc)
        else []
    )
    return {
        "threshold": round(float(threshold), 4),
        "incidents": len(inc),
        "caught": int(inc["caught"].sum()) if len(inc) else 0,
        "recall": round(float(inc["caught"].mean()), 3) if len(inc) else float("nan"),
        "median_lead_h": round(float(caught["lead_h"].median()), 1) if len(caught) else None,
        "false_alert_days_per_week": round(len(false_days) / max(weeks, 1e-9), 2),
        "by_mode": by_mode,
    }
