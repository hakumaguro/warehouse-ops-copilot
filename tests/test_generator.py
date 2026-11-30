import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from warehouse_copilot.domain import Event, TelemetryReading
from warehouse_copilot.generator import GeneratorConfig, generate, write
from warehouse_copilot.generator.cli import main as cli_main

SMALL = GeneratorConfig(days=3, seed=7)


@pytest.fixture(scope="module")
def ds():
    return generate(SMALL)


@pytest.fixture(scope="module")
def week():
    return generate(GeneratorConfig(days=7, seed=11))


# --------------------------------------------------------------- reproducibility


def test_same_seed_gives_identical_data(ds) -> None:
    again = generate(SMALL)
    pd.testing.assert_frame_equal(ds.telemetry, again.telemetry)
    pd.testing.assert_frame_equal(ds.events, again.events)


def test_different_seed_gives_different_data(ds) -> None:
    other = generate(SMALL.model_copy(update={"seed": 8}))
    assert not ds.telemetry["motor_current_a"].equals(other.telemetry["motor_current_a"])


# ------------------------------------------------------------------- shape


def test_one_row_per_asset_per_minute(ds) -> None:
    tel = ds.telemetry
    assert len(ds.assets) == 20 + 12 + 5
    assert len(tel) == len(ds.assets) * SMALL.n_minutes
    counts = tel.groupby("asset_id").size()
    assert (counts == SMALL.n_minutes).all()
    assert str(tel["ts"].dt.tz) == "UTC"
    one = tel[tel["asset_id"] == "CV-01"]["ts"]
    assert (one.diff().dropna() == pd.Timedelta(minutes=1)).all()


def test_fields_only_present_for_their_asset_kind(ds) -> None:
    tel = ds.telemetry
    by_kind = {k: g for k, g in tel.groupby("kind")}
    assert by_kind["amr"]["battery_pct"].notna().all()
    assert by_kind["conveyor"]["battery_pct"].isna().all()
    assert by_kind["station"]["queue_len"].notna().all()
    assert by_kind["amr"]["queue_len"].isna().all()
    # 3 days is too short for any incident: only background photo-eye blips on conveyors
    codes = tel.dropna(subset=["error_code"])
    assert set(codes["error_code"]) <= {"CV_SENSOR"}
    assert (codes["kind"] == "conveyor").all()


def test_rows_satisfy_the_domain_contract(ds) -> None:
    """Sample rows must validate against the pydantic models from day 1."""
    sample = ds.telemetry.groupby("kind").sample(n=50, random_state=0)
    for row in sample.to_dict("records"):
        clean = {k: (None if pd.isna(v) else v) for k, v in row.items() if k != "kind"}
        clean["ts"] = clean["ts"].to_pydatetime()
        TelemetryReading(**clean)
    for row in ds.events.sample(n=50, random_state=0).to_dict("records"):
        clean = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        clean["ts"] = clean["ts"].to_pydatetime()
        Event(**clean)


# ------------------------------------------------------------- task logic


def test_every_task_has_start_and_end_in_order(ds) -> None:
    tasks = ds.tasks
    assert len(tasks) > 0
    assert (tasks["created_ts"] <= tasks["start_ts"]).all()
    assert (tasks["start_ts"] < tasks["served_ts"]).all()
    assert (tasks["served_ts"] < tasks["end_ts"]).all()
    per_task = ds.events.groupby("task_id")["event_type"].apply(sorted)
    assert (per_task.apply(lambda x: x == ["task_end", "task_start"])).all()


def test_an_amr_never_runs_two_tasks_at_once(ds) -> None:
    for _, g in ds.tasks.sort_values("start_ts").groupby("amr_id"):
        assert (g["start_ts"].iloc[1:].to_numpy() >= g["end_ts"].iloc[:-1].to_numpy()).all()


def test_no_new_tasks_outside_operating_hours(ds) -> None:
    hours = ds.tasks["created_ts"].dt.tz_convert("Asia/Tokyo").dt.hour
    assert hours.between(SMALL.operating_start_hour, SMALL.operating_end_hour - 1).all()


def test_sunday_is_quieter_than_weekdays(week) -> None:
    day = week.tasks["created_ts"].dt.tz_convert("Asia/Tokyo").dt.day_of_week
    per_day = day.value_counts()
    assert per_day[6] < 0.6 * per_day[[0, 1, 2, 3, 4]].mean()


def test_afternoon_is_busier_than_early_morning(week) -> None:
    hour = week.tasks["created_ts"].dt.tz_convert("Asia/Tokyo").dt.hour
    assert (hour == 15).sum() > 2 * (hour == 6).sum()


# --------------------------------------------------------- physical sanity


def test_battery_stays_in_range_and_never_runs_flat(ds) -> None:
    bat = ds.telemetry.loc[ds.telemetry["kind"] == "amr", "battery_pct"]
    assert bat.between(0, 100).all()
    assert bat.min() > SMALL.battery_low_pct - 5


def test_conveyors_stop_at_night(ds) -> None:
    conv = ds.telemetry[ds.telemetry["kind"] == "conveyor"]
    hour = conv["ts"].dt.tz_convert("Asia/Tokyo").dt.hour
    night = conv[(hour < SMALL.operating_start_hour) | (hour >= SMALL.operating_end_hour)]
    assert (night["speed_mps"] == 0).all()
    assert (night["motor_current_a"] == 0).all()


def test_moving_amrs_draw_more_current_than_parked_ones(ds) -> None:
    amr = ds.telemetry[ds.telemetry["kind"] == "amr"]
    moving = amr["speed_mps"] > 0
    assert (
        amr.loc[moving, "motor_current_a"].mean() > 3 * amr.loc[~moving, "motor_current_a"].mean()
    )


# ------------------------------------------------------------- config and I/O


def test_config_rejects_naive_start() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        GeneratorConfig(start=datetime(2026, 11, 2))


def test_full_month_writes_in_under_a_minute(tmp_path) -> None:
    """Day 2 'done when': 30 days of Parquet in under a minute."""
    t0 = time.perf_counter()
    manifest = write(generate(GeneratorConfig(days=30)), tmp_path)
    elapsed = time.perf_counter() - t0
    assert elapsed < 60
    assert manifest["rows"]["telemetry"] == 37 * 30 * 24 * 60
    back = pd.read_parquet(tmp_path / "telemetry.parquet")
    assert len(back) == manifest["rows"]["telemetry"]


def test_cli_writes_files_and_manifest(tmp_path, capsys) -> None:
    cli_main(["--days", "1", "--seed", "3", "--out", str(tmp_path)])
    names = {p.name for p in tmp_path.iterdir()}
    assert names == {
        "assets.parquet",
        "telemetry.parquet",
        "events.parquet",
        "tasks.parquet",
        "labels.parquet",
        "manifest.json",
    }
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["config"]["seed"] == 3
    assert manifest["synthetic"] is True
    assert "telemetry" in capsys.readouterr().out
    tel = pd.read_parquet(tmp_path / "telemetry.parquet")
    motors = tel[tel["kind"] != "station"]  # stations have no motor, so no temperature
    assert np.isfinite(motors["temperature_c"]).all()
