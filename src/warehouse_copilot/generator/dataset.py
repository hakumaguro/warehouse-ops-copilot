"""Assemble a dataset in memory, and write it to disk.

generate() is pure: config in, DataFrames out, no files touched. write() is the
only function that does I/O. Keeping them apart means tests can check the data
without a temp folder, and the agent's tools can later reuse generate() for
small fixtures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from warehouse_copilot.domain import EventType
from warehouse_copilot.generator.config import GENERATOR_VERSION, GeneratorConfig
from warehouse_copilot.generator.failures import Incident, plan_incidents
from warehouse_copilot.generator.layout import build_layout
from warehouse_copilot.generator.sim import Task, simulate
from warehouse_copilot.generator.telemetry import build_telemetry


@dataclass(frozen=True)
class Dataset:
    config: GeneratorConfig
    assets: pd.DataFrame
    telemetry: pd.DataFrame
    events: pd.DataFrame
    tasks: pd.DataFrame
    labels: pd.DataFrame  # ground truth: one row per injected incident


def _ts(cfg: GeneratorConfig, minutes: pd.Series) -> pd.Series:
    base = pd.Timestamp(cfg.start).tz_convert("UTC")
    return base + pd.to_timedelta(minutes, unit="min")


def _tasks_frame(cfg: GeneratorConfig, tasks: list[Task]) -> pd.DataFrame:
    finished = [t for t in tasks if t.end_min >= 0]
    df = pd.DataFrame(
        {
            "task_id": [t.task_id for t in finished],
            "amr_id": [f"AMR-{t.amr + 1:02d}" for t in finished],
            "line": [t.line + 1 for t in finished],
            "station_id": [f"ST-{t.station + 1:02d}" for t in finished],
            "created_min": [t.created_min for t in finished],
            "start_min": [t.start_min for t in finished],
            "served_min": [t.served_min for t in finished],
            "end_min": [t.end_min for t in finished],
        }
    )
    out = pd.DataFrame(
        {
            "task_id": df["task_id"].astype("string"),
            "amr_id": df["amr_id"].astype("string"),
            "line": df["line"].astype("int8"),
            "station_id": df["station_id"].astype("string"),
            "created_ts": _ts(cfg, df["created_min"]),
            "start_ts": _ts(cfg, df["start_min"]),
            "served_ts": _ts(cfg, df["served_min"]),
            "end_ts": _ts(cfg, df["end_min"]),
        }
    )
    out["wait_min"] = (df["start_min"] - df["created_min"]).astype("int32")
    out["cycle_min"] = (df["end_min"] - df["start_min"]).astype("int32")
    return out


def _labels_frame(cfg: GeneratorConfig, incidents: list[Incident]) -> pd.DataFrame:
    done = [i for i in incidents if i.fault_min >= 0]
    df = pd.DataFrame(
        {
            "incident_id": pd.Series([i.incident_id for i in done], dtype="string"),
            "asset_id": pd.Series([i.asset_id for i in done], dtype="string"),
            "failure_mode": pd.Series([i.mode.value for i in done], dtype="string"),
            "fault_code": pd.Series([i.fault_code.value for i in done], dtype="string"),
            "severity": pd.Series([round(i.severity, 3) for i in done], dtype="float64"),
            "precursor_start_ts": _ts(cfg, pd.Series([i.precursor_start_min for i in done])),
            "fault_ts": _ts(cfg, pd.Series([i.fault_min for i in done])),
            "repair_ts": _ts(cfg, pd.Series([i.repair_min for i in done])),
        }
    )
    df["downtime_min"] = (
        pd.Series([i.repair_min - i.fault_min for i in done], dtype="int32")
        if done
        else pd.Series(dtype="int32")
    )
    return df


def _events_frame(tasks: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    def block(ts_col: str, event_type: EventType) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ts": tasks[ts_col],
                "asset_id": tasks["amr_id"],
                "event_type": event_type.value,
                "fault_code": pd.Series(pd.NA, index=tasks.index, dtype="string"),
                "task_id": tasks["task_id"],
                "note": pd.Series(pd.NA, index=tasks.index, dtype="string"),
            }
        )

    def faults(ts_col: str, event_type: EventType) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ts": labels[ts_col],
                "asset_id": labels["asset_id"],
                "event_type": event_type.value,
                "fault_code": labels["fault_code"],
                "task_id": pd.Series(pd.NA, index=labels.index, dtype="string"),
                "note": labels["incident_id"],
            }
        )

    events = pd.concat(
        [
            block("start_ts", EventType.TASK_START),
            block("end_ts", EventType.TASK_END),
            faults("fault_ts", EventType.FAULT),
            faults("repair_ts", EventType.REPAIR),
        ],
        ignore_index=True,
    )
    events["event_type"] = events["event_type"].astype("string")
    # Stable sort: at the same minute a task_start stays after the previous task_end.
    return events.sort_values(["ts", "asset_id"], kind="stable").reset_index(drop=True)


def _assets_frame(cfg: GeneratorConfig) -> pd.DataFrame:
    rows = [a.model_dump(mode="json") for a in build_layout(cfg)]
    return pd.DataFrame(rows).convert_dtypes()


def generate(cfg: GeneratorConfig | None = None) -> Dataset:
    cfg = cfg or GeneratorConfig()
    # Two independent streams from one seed: changing how telemetry noise is drawn
    # does not reshuffle the task sequence, and vice versa.
    sim_seed, sensor_seed, failure_seed = np.random.SeedSequence(cfg.seed).spawn(3)
    incidents = plan_incidents(cfg, np.random.default_rng(failure_seed))
    sim = simulate(cfg, np.random.default_rng(sim_seed), incidents)
    telemetry = build_telemetry(cfg, sim, np.random.default_rng(sensor_seed))
    tasks = _tasks_frame(cfg, sim.tasks)
    labels = _labels_frame(cfg, sim.incidents)
    return Dataset(
        config=cfg,
        assets=_assets_frame(cfg),
        telemetry=telemetry,
        events=_events_frame(tasks, labels),
        tasks=tasks,
        labels=labels,
    )


def write(ds: Dataset, out_dir: Path) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "assets": ds.assets,
        "telemetry": ds.telemetry,
        "events": ds.events,
        "tasks": ds.tasks,
        "labels": ds.labels,
    }
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False, compression="zstd")
    manifest: dict[str, object] = {
        "generator_version": GENERATOR_VERSION,
        "config": ds.config.model_dump(mode="json"),
        "rows": {name: len(df) for name, df in tables.items()},
        "time_range_utc": [
            str(ds.telemetry["ts"].min()),
            str(ds.telemetry["ts"].max()),
        ],
        "synthetic": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
