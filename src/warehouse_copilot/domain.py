"""Domain model for a small goods-to-person warehouse.

Everything here is a plain data shape. The generator (day 2) produces these,
the DuckDB views (day 4) store them, and the agent's tools (day 6) return them,
so the whole system agrees on one vocabulary.

Design notes:
- Models are frozen: telemetry and events are facts that already happened,
  so nothing downstream should mutate them.
- Asset ids carry their kind as a prefix (AMR-03, CV-07, ST-02). A human or an
  LLM can read an id and know what it is, and a typo fails validation early.
- Timestamps must be timezone-aware. Naive datetimes are the classic source of
  off-by-nine-hours bugs when JST logs meet UTC logs.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- ids

ID_PATTERNS: dict[str, re.Pattern[str]] = {
    "amr": re.compile(r"^AMR-\d{2}$"),
    "conveyor": re.compile(r"^CV-\d{2}$"),
    "station": re.compile(r"^ST-\d{2}$"),
}


def _check_any_asset_id(value: str) -> str:
    if not any(p.match(value) for p in ID_PATTERNS.values()):
        raise ValueError(f"unknown asset id format: {value!r} (expected AMR-NN, CV-NN or ST-NN)")
    return value


AssetId = Annotated[str, AfterValidator(_check_any_asset_id)]


def asset_kind_of(asset_id: str) -> AssetKind:
    """Return the kind encoded in an asset id, e.g. 'CV-07' -> AssetKind.CONVEYOR."""
    for kind, pattern in ID_PATTERNS.items():
        if pattern.match(asset_id):
            return AssetKind(kind)
    raise ValueError(f"unknown asset id format: {asset_id!r}")


# ------------------------------------------------------------------------- enums


class AssetKind(StrEnum):
    AMR = "amr"
    CONVEYOR = "conveyor"
    STATION = "station"


class FaultCode(StrEnum):
    """Fault codes, one per injected failure mode plus generic ones.

    Each failure mode has a physical precursor the model can learn from:
    - CV_JAM:        bearing wear -> motor current and temperature drift up before the jam
    - AMR_BATT_LOW:  battery degradation -> charge drops faster per task over days
    - CV_SENSOR:     flapping photo-eye -> bursts of short on/off blips before it is replaced
    - ST_CONGESTION: station overload -> queue length and wait time grow before a stop
    """

    CV_JAM = "CV_JAM"
    CV_OVERCURRENT = "CV_OVERCURRENT"
    CV_SENSOR = "CV_SENSOR"
    AMR_BATT_LOW = "AMR_BATT_LOW"
    AMR_OBSTACLE = "AMR_OBSTACLE"
    ST_CONGESTION = "ST_CONGESTION"


FAULT_KIND: dict[FaultCode, AssetKind] = {
    FaultCode.CV_JAM: AssetKind.CONVEYOR,
    FaultCode.CV_OVERCURRENT: AssetKind.CONVEYOR,
    FaultCode.CV_SENSOR: AssetKind.CONVEYOR,
    FaultCode.AMR_BATT_LOW: AssetKind.AMR,
    FaultCode.AMR_OBSTACLE: AssetKind.AMR,
    FaultCode.ST_CONGESTION: AssetKind.STATION,
}


class EventType(StrEnum):
    TASK_START = "task_start"
    TASK_END = "task_end"
    FAULT = "fault"
    REPAIR = "repair"


# ------------------------------------------------------------------------ assets


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Amr(_Frozen):
    """An autonomous mobile robot that carries totes between conveyors and stations."""

    kind: Literal[AssetKind.AMR] = AssetKind.AMR
    asset_id: str = Field(pattern=ID_PATTERNS["amr"].pattern)
    model: str = "AMR-S1"
    battery_capacity_wh: float = Field(default=1200.0, gt=0)
    max_speed_mps: float = Field(default=1.5, gt=0, le=3.0)


class Segment(_Frozen):
    """One conveyor segment, driven by a single motor."""

    kind: Literal[AssetKind.CONVEYOR] = AssetKind.CONVEYOR
    asset_id: str = Field(pattern=ID_PATTERNS["conveyor"].pattern)
    line: int = Field(ge=1, description="Conveyor line the segment belongs to")
    length_m: float = Field(default=6.0, gt=0)
    nominal_speed_mps: float = Field(default=0.8, gt=0)
    rated_current_a: float = Field(default=4.0, gt=0)


class Station(_Frozen):
    """A goods-to-person pick station where an operator picks from delivered totes."""

    kind: Literal[AssetKind.STATION] = AssetKind.STATION
    asset_id: str = Field(pattern=ID_PATTERNS["station"].pattern)
    queue_capacity: int = Field(default=6, ge=1)
    target_picks_per_hour: int = Field(default=300, ge=1)


# A discriminated union: pydantic reads `kind` and builds the right class,
# like a JSON polymorphic converter in C#.
Asset = Annotated[Amr | Segment | Station, Field(discriminator="kind")]


# ---------------------------------------------------------------- facts in time


class TelemetryReading(_Frozen):
    """One-minute sample from one asset. Fields that do not apply to a kind stay None."""

    ts: datetime
    asset_id: AssetId
    motor_current_a: float | None = Field(default=None, ge=0)
    temperature_c: float | None = Field(default=None, ge=-20, le=150)
    speed_mps: float | None = Field(default=None, ge=0)
    battery_pct: float | None = Field(default=None, ge=0, le=100)
    queue_len: int | None = Field(default=None, ge=0)
    error_code: FaultCode | None = None

    @model_validator(mode="after")
    def _check(self) -> TelemetryReading:
        _require_aware(self.ts)
        kind = asset_kind_of(self.asset_id)
        if self.battery_pct is not None and kind is not AssetKind.AMR:
            raise ValueError("battery_pct only applies to AMRs")
        if self.queue_len is not None and kind is not AssetKind.STATION:
            raise ValueError("queue_len only applies to stations")
        return self


class Event(_Frozen):
    """Something that happened to an asset: a task started or ended, a fault, a repair."""

    ts: datetime
    asset_id: AssetId
    event_type: EventType
    fault_code: FaultCode | None = None
    task_id: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Event:
        _require_aware(self.ts)
        is_fault_like = self.event_type in (EventType.FAULT, EventType.REPAIR)
        if is_fault_like and self.fault_code is None:
            raise ValueError(f"{self.event_type} events need a fault_code")
        if not is_fault_like and self.fault_code is not None:
            raise ValueError(f"{self.event_type} events must not carry a fault_code")
        if self.event_type in (EventType.TASK_START, EventType.TASK_END) and not self.task_id:
            raise ValueError(f"{self.event_type} events need a task_id")
        if self.fault_code is not None:
            expected = FAULT_KIND[self.fault_code]
            actual = asset_kind_of(self.asset_id)
            if expected is not actual:
                raise ValueError(
                    f"fault {self.fault_code} belongs to {expected} assets, not {actual}"
                )
        return self


def _require_aware(ts: datetime) -> None:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
