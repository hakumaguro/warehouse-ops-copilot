import pandas as pd
import pytest

from warehouse_copilot.domain import FAULT_KIND, FaultCode, asset_kind_of
from warehouse_copilot.generator import GeneratorConfig, generate
from warehouse_copilot.generator.failures import FailureMode

CFG = GeneratorConfig(days=20, seed=5, incidents_per_mode=1)
H = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def ds():
    return generate(CFG)


def _incident(ds, mode: FailureMode) -> pd.Series:
    rows = ds.labels[ds.labels["failure_mode"] == mode.value]
    assert len(rows) == 1
    return rows.iloc[0]


def _series(ds, asset_id: str) -> pd.DataFrame:
    tel = ds.telemetry
    return tel[tel["asset_id"] == asset_id].set_index("ts")


def test_one_incident_per_mode_with_ordered_times(ds) -> None:
    labels = ds.labels
    assert sorted(labels["failure_mode"]) == sorted(m.value for m in FailureMode)
    assert (labels["precursor_start_ts"] < labels["fault_ts"]).all()
    assert (labels["fault_ts"] < labels["repair_ts"]).all()
    for _, r in labels.iterrows():
        assert asset_kind_of(r.asset_id) is FAULT_KIND[FaultCode(r.fault_code)]


def test_faults_happen_in_working_hours(ds) -> None:
    hours = ds.labels["fault_ts"].dt.tz_convert("Asia/Tokyo").dt.hour
    assert hours.between(8, 19).all()


def test_each_incident_has_fault_and_repair_events(ds) -> None:
    ev = ds.events[ds.events["event_type"].isin(["fault", "repair"])]
    assert len(ev) == 2 * len(ds.labels)
    for _, r in ds.labels.iterrows():
        mine = ev[ev["note"] == r.incident_id].set_index("event_type")
        assert mine.loc["fault", "ts"] == r.fault_ts
        assert mine.loc["repair", "ts"] == r.repair_ts
        assert mine.loc["fault", "fault_code"] == r.fault_code


def test_error_codes_only_inside_fault_windows(ds) -> None:
    for _, r in ds.labels.iterrows():
        s = _series(ds, r.asset_id)
        coded = s[s["error_code"] == r.fault_code].index
        inside = (coded >= r.fault_ts) & (coded < r.repair_ts)
        if r.failure_mode != FailureMode.SENSOR_FLAP:  # blips carry CV_SENSOR any time
            assert inside.all()
        window = s.loc[r.fault_ts : r.repair_ts - pd.Timedelta(minutes=1)]
        assert (window["error_code"] == r.fault_code).all()


def test_bearing_wear_raises_current_and_temperature_before_the_jam(ds) -> None:
    r = _incident(ds, FailureMode.BEARING_WEAR)
    s = _series(ds, r.asset_id)
    s = s[s["speed_mps"] > 0]
    before = s.loc[r.precursor_start_ts - 24 * H : r.precursor_start_ts]
    late = s.loc[r.fault_ts - 8 * H : r.fault_ts - pd.Timedelta(minutes=1)]
    assert late["motor_current_a"].mean() > 1.10 * before["motor_current_a"].mean()
    assert late["temperature_c"].mean() > before["temperature_c"].mean() + 3


def test_sensor_flapping_gets_more_frequent(ds) -> None:
    r = _incident(ds, FailureMode.SENSOR_FLAP)
    s = _series(ds, r.asset_id)
    blips = s["error_code"] == "CV_SENSOR"
    early = blips.loc[r.precursor_start_ts - 24 * H : r.precursor_start_ts].sum()
    late = blips.loc[r.fault_ts - 24 * H : r.fault_ts - pd.Timedelta(minutes=1)].sum()
    assert late > 3 * max(early, 1)
    others = ds.telemetry[
        (ds.telemetry["kind"] == "conveyor") & (ds.telemetry["asset_id"] != r.asset_id)
    ]
    per_segment_per_day = (others["error_code"] == "CV_SENSOR").sum() / 11 / CFG.days
    assert late > 5 * per_segment_per_day  # stands out from background false stops


def test_battery_fade_drains_faster_per_moving_minute(ds) -> None:
    r = _incident(ds, FailureMode.BATTERY_FADE)
    s = _series(ds, r.asset_id)
    drain = s["battery_pct"].diff()[s["speed_mps"] > 0]
    before = drain.loc[r.precursor_start_ts - 48 * H : r.precursor_start_ts].mean()
    late = drain.loc[r.fault_ts - 24 * H : r.fault_ts].mean()
    assert late < 1.25 * before  # both negative: late drains at least 25% faster


def test_station_overload_slows_picks_before_the_stop(ds) -> None:
    r = _incident(ds, FailureMode.STATION_OVERLOAD)
    tasks = ds.tasks[ds.tasks["station_id"] == r.asset_id]
    pick_min = (tasks["end_ts"] - tasks["served_ts"]).dt.total_seconds() / 60
    late = pick_min[(tasks["served_ts"] > r.fault_ts - H) & (tasks["served_ts"] < r.fault_ts)]
    normal = pick_min[tasks["served_ts"] < r.precursor_start_ts]
    assert late.mean() > normal.mean() + 1


def test_a_conveyor_fault_stops_its_whole_line(ds) -> None:
    r = _incident(ds, FailureMode.BEARING_WEAR)
    line = ds.assets.set_index("asset_id").loc[r.asset_id, "line"]
    window = slice(r.fault_ts, r.repair_ts - pd.Timedelta(minutes=1))
    seg_ids = ds.assets[ds.assets["line"] == line]["asset_id"]
    for seg in seg_ids:
        assert (_series(ds, seg).loc[window, "speed_mps"] == 0).all()
    t = ds.tasks
    started = t[(t["line"] == line) & (t["start_ts"] >= r.fault_ts) & (t["start_ts"] < r.repair_ts)]
    assert started.empty


def test_no_incidents_when_disabled() -> None:
    ds = generate(GeneratorConfig(days=10, seed=5, incidents_per_mode=0))
    assert ds.labels.empty
    assert set(ds.telemetry["error_code"].dropna()) <= {"CV_SENSOR"}  # background blips only
    assert not ds.events["event_type"].isin(["fault", "repair"]).any()
