"""DuckDB over the generated Parquet files, exposed as a fixed set of views.

Why fixed views instead of letting the agent write SQL: the agent's tools only
ever pick a view and pass parameters. Nothing an LLM says is pasted into a SQL
string, so a prompt-injected question cannot drop a table or read a file. It
also makes answers consistent: "throughput" means one query everywhere.

Times: Parquet stores UTC. Every view adds local (JST) columns with
timezone('Asia/Tokyo', ts), because operators think in local shifts and
"last Tuesday" means a Japanese Tuesday.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

TZ = "Asia/Tokyo"
BASE_TABLES = ("assets", "telemetry", "events", "tasks", "labels")

VIEWS: dict[str, str] = {
    # Completed tasks with local time columns.
    "v_tasks": f"""
        SELECT t.*,
               timezone('{TZ}', t.end_ts)                  AS end_local,
               CAST(timezone('{TZ}', t.end_ts) AS DATE)    AS date_local,
               date_trunc('hour', timezone('{TZ}', t.end_ts)) AS hour_local,
               date_diff('minute', t.served_ts, t.end_ts)  AS pick_min
        FROM tasks t
    """,
    # Totes delivered per local hour, per line and station.
    "v_throughput_hourly": """
        SELECT hour_local, date_local, line, station_id,
               count(*)            AS totes,
               avg(wait_min)       AS avg_wait_min,
               avg(cycle_min)      AS avg_cycle_min,
               avg(pick_min)       AS avg_pick_min
        FROM v_tasks
        GROUP BY ALL
    """,
    # One row per fault, paired with its repair. Built from the event log only:
    # the agent never sees the ground-truth labels (precursor start, severity).
    "v_faults": f"""
        WITH f AS (SELECT note AS incident_id, asset_id, fault_code, ts AS fault_ts
                   FROM events WHERE event_type = 'fault'),
             r AS (SELECT note AS incident_id, ts AS repair_ts
                   FROM events WHERE event_type = 'repair')
        SELECT f.incident_id, f.asset_id, a.kind, a.line, f.fault_code,
               timezone('{TZ}', f.fault_ts)  AS fault_local,
               timezone('{TZ}', r.repair_ts) AS repair_local,
               date_diff('minute', f.fault_ts, r.repair_ts) AS downtime_min
        FROM f JOIN r USING (incident_id) JOIN assets a USING (asset_id)
    """,
    "v_fault_pareto": """
        SELECT fault_code, count(*) AS faults, sum(downtime_min) AS downtime_min
        FROM v_faults GROUP BY fault_code ORDER BY downtime_min DESC
    """,
    # Mean time between failures over the whole dataset, in operating hours (16 h/day).
    "v_mtbf": """
        WITH span AS (
            SELECT date_diff('day', min(ts), max(ts)) + 1 AS days FROM telemetry
        )
        SELECT a.asset_id, a.kind, a.line,
               count(f.incident_id) AS faults,
               CASE WHEN count(f.incident_id) = 0 THEN NULL
                    ELSE (SELECT days FROM span) * 16.0 / count(f.incident_id) END AS mtbf_h
        FROM assets a LEFT JOIN v_faults f USING (asset_id)
        GROUP BY ALL
    """,
    # Daily health summary per asset: the raw material for risk and for questions
    # like "which conveyor ran hottest yesterday?".
    # A photo-eye blip is a CV_SENSOR run of at most 5 minutes; the long run of a
    # real outage is not counted. Runs are found by the classic gaps-and-islands
    # trick: within one run, both row numbers grow together, so their difference
    # is constant.
    "v_asset_daily": f"""
        WITH s AS (
            SELECT *, CAST(timezone('{TZ}', ts) AS DATE) AS date_local,
                   battery_pct - lag(battery_pct) OVER (PARTITION BY asset_id ORDER BY ts)
                       AS battery_delta,
                   coalesce(error_code, '') AS code,
                   row_number() OVER (PARTITION BY asset_id ORDER BY ts)
                     - row_number() OVER (PARTITION BY asset_id, coalesce(error_code, '')
                                          ORDER BY ts) AS run_grp
            FROM telemetry
        ),
        t AS (
            SELECT *, count(*) OVER (PARTITION BY asset_id, code, run_grp) AS run_len FROM s
        )
        SELECT asset_id, kind, date_local,
               avg(motor_current_a) FILTER (WHERE speed_mps > 0)  AS mean_current_running_a,
               max(temperature_c)                                  AS max_temp_c,
               avg(temperature_c) FILTER (WHERE speed_mps > 0)    AS mean_temp_running_c,
               count(*) FILTER (WHERE code = 'CV_SENSOR' AND run_len <= 5) AS sensor_blips,
               -avg(battery_delta) FILTER (WHERE speed_mps > 0)   AS drain_pct_per_moving_min,
               avg(queue_len)                                      AS mean_queue,
               max(queue_len)                                      AS max_queue
        FROM t GROUP BY ALL
    """,
}


class Store:
    """DuckDB connection over one generated dataset, limited to its five Parquet files."""

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        if not (self.data_dir / "telemetry.parquet").exists():
            raise FileNotFoundError(
                f"no dataset in {self.data_dir}; run `uv run woc-generate` first"
            )
        self.con = duckdb.connect(database=":memory:")
        self.con.execute(f"SET TimeZone = '{TZ}'")
        for name in BASE_TABLES:
            path = (self.data_dir / f"{name}.parquet").as_posix().replace("'", "''")
            self.con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{path}')")
        for name, sql in VIEWS.items():
            self.con.execute(f"CREATE VIEW {name} AS {sql}")
        # Once the views exist, lock the connection down: the five Parquet files are
        # the only paths it may touch (no other reads, no COPY ... TO anywhere,
        # including the dataset folder), no extensions, no setting changes.
        # DDL on the in-memory catalog (DROP VIEW, CREATE TABLE) is still possible,
        # which is fine because no model-written SQL ever reaches this connection.
        allowed = ", ".join(
            "'" + (self.data_dir / f"{n}.parquet").resolve().as_posix().replace("'", "''") + "'"
            for n in BASE_TABLES
        )
        self.con.execute(f"SET allowed_paths = [{allowed}]")
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")

    def df(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        """Run a parameterised query. Callers pass values as params, never by f-string."""
        return self.con.execute(sql, params or []).df()

    def data_end_local(self) -> pd.Timestamp:
        """The dataset's 'now': the last telemetry minute, in local time."""
        return self.df(f"SELECT timezone('{TZ}', max(ts)) AS t FROM telemetry")["t"].iloc[0]

    def close(self) -> None:
        self.con.close()
