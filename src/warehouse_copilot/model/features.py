"""Hourly per-asset features for the failure-risk model.

One row per asset per hour. Every feature uses only telemetry up to the end of
that hour, so a score for 14:00 could really have been computed at 15:00.

The key idea is "compared with the fleet": raw motor current swings with the
daily load curve, so a busy afternoon looks like a sick motor. Subtracting the
median of the same kind of asset for the same hour removes the load curve and
leaves what is specific to this asset (`d_` features below).

Error codes and fault windows are deliberately not features. A fault code is
the outcome we are predicting; using it would be label leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KIND_CODE = {"amr": 0, "conveyor": 1, "station": 2}

# name -> plain-English description, used by the agent to explain a score
FEATURES: dict[str, str] = {
    "kind_code": "asset type",
    "run_min": "minutes running this hour",
    "d_current_6h": "motor current vs fleet, last 6 h",
    "d_current_24h": "motor current vs fleet, last 24 h",
    "d_temp_6h": "temperature vs fleet, last 6 h",
    "d_temp_24h": "temperature vs fleet, last 24 h",
    "d_temp_trend": "temperature vs fleet, change over the last day",
    "blips_6h": "photo-eye false stops, last 6 h",
    "blips_24h": "photo-eye false stops, last 24 h",
    "blips_trend": "photo-eye false stops, change over the last day",
    "d_drain_24h": "battery drain per moving minute vs fleet, last 24 h",
    "d_drain_72h": "battery drain per moving minute vs fleet, last 72 h",
    "d_queue_3h": "station queue vs other stations, last 3 h",
    "queue_max_3h": "longest station queue, last 3 h",
}
FEATURE_NAMES = list(FEATURES)


def _hourly(telemetry: pd.DataFrame) -> pd.DataFrame:
    tel = telemetry[
        [
            "ts",
            "asset_id",
            "kind",
            "motor_current_a",
            "temperature_c",
            "speed_mps",
            "battery_pct",
            "queue_len",
            "error_code",
        ]
    ].copy()
    tel["hour"] = tel["ts"].dt.floor("h")
    running = tel["speed_mps"].to_numpy() > 0
    tel["cur_run"] = tel["motor_current_a"].where(running)
    tel["temp_run"] = tel["temperature_c"].where(running)
    tel["run"] = running.astype("int16")
    tel["blip"] = (tel["error_code"] == "CV_SENSOR").fillna(False).astype("int16")
    # Battery change per minute, only while moving. Telemetry is asset-major and
    # time-sorted, so a groupby diff is the per-minute delta.
    drain = -tel.groupby("asset_id", sort=False)["battery_pct"].diff()
    tel["drain_run"] = drain.where(running)
    tel["queue"] = tel["queue_len"].astype("float64")
    return (
        tel.groupby(["asset_id", "kind", "hour"], observed=True, sort=True)
        .agg(
            cur_run=("cur_run", "mean"),
            temp_run=("temp_run", "mean"),
            run_min=("run", "sum"),
            blips=("blip", "sum"),
            drain_run=("drain_run", "mean"),
            queue_mean=("queue", "mean"),
            queue_max=("queue", "max"),
        )
        .reset_index()
    )


def build_features(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Telemetry (one row per asset-minute) -> features (one row per asset-hour)."""
    h = _hourly(telemetry)
    for col in ("cur_run", "temp_run", "drain_run", "queue_mean"):
        fleet = h.groupby(["kind", "hour"], observed=True)[col].transform("median")
        h[f"d_{col}"] = h[col] - fleet

    def roll(col: str, hours: int, how: str = "mean") -> pd.Series:
        g = h.groupby("asset_id", sort=False)[col]
        return g.transform(lambda s: getattr(s.rolling(hours, min_periods=1), how)())

    out = pd.DataFrame(
        {
            "asset_id": h["asset_id"].astype("string"),
            "kind": h["kind"].astype("string"),
            "hour": h["hour"],
            "kind_code": h["kind"].map(KIND_CODE).astype("int8"),
            "run_min": h["run_min"].astype("float32"),
            "d_current_6h": roll("d_cur_run", 6),
            "d_current_24h": roll("d_cur_run", 24),
            "d_temp_6h": roll("d_temp_run", 6),
            "d_temp_24h": roll("d_temp_run", 24),
            "blips_6h": roll("blips", 6, "sum"),
            "blips_24h": roll("blips", 24, "sum"),
            "d_drain_24h": roll("d_drain_run", 24),
            "d_drain_72h": roll("d_drain_run", 72),
            "d_queue_3h": roll("d_queue_mean", 3),
            "queue_max_3h": roll("queue_max", 3, "max"),
        }
    )
    prev = out.groupby("asset_id", sort=False)
    out["d_temp_trend"] = out["d_temp_24h"] - prev["d_temp_24h"].shift(24)
    out["blips_trend"] = out["blips_24h"] - prev["blips_24h"].shift(24)
    # Non-conveyors have no photo-eye: make that missing rather than zero.
    not_conv = out["kind"] != "conveyor"
    out.loc[not_conv, ["blips_6h", "blips_24h", "blips_trend"]] = np.nan
    return out[["asset_id", "kind", "hour", *FEATURE_NAMES]].reset_index(drop=True)


def add_labels(features: pd.DataFrame, labels: pd.DataFrame, horizon_h: int = 24) -> pd.DataFrame:
    """Label each asset-hour: does this asset fault within `horizon_h` hours after it?

    Hours while the asset is down (fault to repair) are dropped: nobody needs a
    risk score for a machine that is already broken, and their telemetry would
    teach the model what a fault looks like rather than what comes before one.
    """
    df = features.copy()
    df["y"] = 0
    keep = np.ones(len(df), dtype=bool)
    end_of_hour = df["hour"] + pd.Timedelta(hours=1)
    for row in labels.itertuples():
        mine = (df["asset_id"] == row.asset_id).to_numpy()
        ahead = (row.fault_ts - end_of_hour).dt.total_seconds() / 3600
        df.loc[mine & (ahead > 0).to_numpy() & (ahead <= horizon_h).to_numpy(), "y"] = 1
        down = (end_of_hour > row.fault_ts) & (df["hour"] < row.repair_ts)
        keep &= ~(mine & down.to_numpy())
    return df[keep].reset_index(drop=True)
