from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import TypeAdapter, ValidationError

from warehouse_copilot.domain import (
    Amr,
    Asset,
    AssetKind,
    Event,
    EventType,
    FaultCode,
    Segment,
    Station,
    TelemetryReading,
    asset_kind_of,
)

JST = timezone(timedelta(hours=9))
T0 = datetime(2026, 11, 2, 8, 0, tzinfo=JST)


# ------------------------------------------------------------------ assets


def test_assets_build_with_defaults() -> None:
    amr = Amr(asset_id="AMR-01")
    seg = Segment(asset_id="CV-03", line=1)
    st = Station(asset_id="ST-05")
    assert (amr.kind, seg.kind, st.kind) == (
        AssetKind.AMR,
        AssetKind.CONVEYOR,
        AssetKind.STATION,
    )


@pytest.mark.parametrize(
    ("model", "kwargs"),
    [
        (Amr, {"asset_id": "CV-01"}),  # wrong prefix for the kind
        (Amr, {"asset_id": "AMR-1"}),  # needs two digits
        (Segment, {"asset_id": "CV-01", "line": 0}),  # lines start at 1
        (Station, {"asset_id": "ST-01", "queue_capacity": 0}),
    ],
)
def test_assets_reject_bad_values(model: type, kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        model(**kwargs)


def test_assets_are_frozen() -> None:
    amr = Amr(asset_id="AMR-01")
    with pytest.raises(ValidationError):
        amr.max_speed_mps = 9.0


def test_asset_union_picks_class_from_kind() -> None:
    adapter = TypeAdapter(list[Asset])
    assets = adapter.validate_python(
        [
            {"kind": "amr", "asset_id": "AMR-02"},
            {"kind": "conveyor", "asset_id": "CV-07", "line": 2},
            {"kind": "station", "asset_id": "ST-01"},
        ]
    )
    assert [type(a) for a in assets] == [Amr, Segment, Station]


def test_asset_round_trips_through_json() -> None:
    seg = Segment(asset_id="CV-07", line=2)
    again = TypeAdapter(Asset).validate_json(seg.model_dump_json())
    assert again == seg


@pytest.mark.parametrize(
    ("asset_id", "kind"),
    [("AMR-12", AssetKind.AMR), ("CV-07", AssetKind.CONVEYOR), ("ST-02", AssetKind.STATION)],
)
def test_asset_kind_of(asset_id: str, kind: AssetKind) -> None:
    assert asset_kind_of(asset_id) is kind


# --------------------------------------------------------------- telemetry


def test_telemetry_accepts_amr_reading() -> None:
    r = TelemetryReading(ts=T0, asset_id="AMR-01", battery_pct=81.5, speed_mps=1.2)
    assert r.battery_pct == 81.5


def test_telemetry_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        TelemetryReading(ts=datetime(2026, 11, 2, 8, 0), asset_id="CV-01", motor_current_a=3.1)


def test_telemetry_rejects_field_for_wrong_kind() -> None:
    with pytest.raises(ValidationError, match="battery_pct only applies"):
        TelemetryReading(ts=T0, asset_id="CV-01", battery_pct=50)
    with pytest.raises(ValidationError, match="queue_len only applies"):
        TelemetryReading(ts=T0, asset_id="AMR-01", queue_len=3)


def test_telemetry_rejects_unknown_asset_id() -> None:
    with pytest.raises(ValidationError, match="unknown asset id"):
        TelemetryReading(ts=T0, asset_id="ROBOT-1")


# ------------------------------------------------------------------ events


def test_fault_event_valid() -> None:
    e = Event(ts=T0, asset_id="CV-04", event_type=EventType.FAULT, fault_code=FaultCode.CV_JAM)
    assert e.fault_code is FaultCode.CV_JAM


def test_task_event_valid_in_utc() -> None:
    e = Event(ts=T0.astimezone(UTC), asset_id="AMR-03", event_type="task_start", task_id="T-1")
    assert e.event_type is EventType.TASK_START


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"asset_id": "CV-04", "event_type": "fault"}, "need a fault_code"),
        ({"asset_id": "CV-04", "event_type": "repair"}, "need a fault_code"),
        (
            {
                "asset_id": "AMR-01",
                "event_type": "task_end",
                "task_id": "T-1",
                "fault_code": "AMR_OBSTACLE",
            },
            "must not carry a fault_code",
        ),
        ({"asset_id": "AMR-01", "event_type": "task_start"}, "need a task_id"),
        (
            {"asset_id": "AMR-01", "event_type": "fault", "fault_code": "CV_JAM"},
            "belongs to conveyor assets",
        ),
    ],
)
def test_event_rules(kwargs: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Event(ts=T0, **kwargs)
