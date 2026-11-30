"""Generator settings.

One pydantic model holds every knob, and it is written into the dataset's
manifest. Anyone holding the manifest can regenerate the exact same data,
which is what makes the eval answers (computed later from ground truth)
reproducible.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from pydantic import BaseModel, ConfigDict, Field, field_validator

JST = timezone(timedelta(hours=9), name="JST")

GENERATOR_VERSION = "1"


class GeneratorConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    start: datetime = datetime(2026, 11, 2, 0, 0, tzinfo=JST)  # a Monday
    days: int = Field(default=30, ge=1, le=366)

    # Fleet layout
    n_amrs: int = Field(default=20, ge=1, le=99)
    n_lines: int = Field(default=3, ge=1, le=9)
    segments_per_line: int = Field(default=4, ge=1, le=9)
    n_stations: int = Field(default=5, ge=1, le=99)

    # Demand: tasks per minute at the busiest hour of a normal weekday
    peak_tasks_per_min: float = Field(default=1.8, gt=0)
    operating_start_hour: int = Field(default=6, ge=0, le=23)
    operating_end_hour: int = Field(default=22, ge=1, le=24)

    # AMR battery policy (percent)
    battery_low_pct: float = Field(default=25.0, ge=5, le=60)
    battery_full_pct: float = Field(default=90.0, ge=60, le=100)
    battery_night_top_up_pct: float = Field(default=80.0, ge=30, le=100)
    # Opportunity charging: an idle AMR with nothing to do plugs in below this level,
    # and a charging AMR above `battery_dispatchable_pct` can still be sent on a task.
    battery_opportunity_pct: float = Field(default=60.0, ge=20, le=100)
    battery_dispatchable_pct: float = Field(default=45.0, ge=10, le=100)

    # Failure injection: incidents per failure mode. None means one per six days.
    incidents_per_mode: int | None = Field(default=None, ge=0, le=20)

    @field_validator("start")
    @classmethod
    def _aware_midnight(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("start must be timezone-aware")
        if (v.hour, v.minute, v.second, v.microsecond) != (0, 0, 0, 0):
            raise ValueError("start must be at local midnight")
        return v

    @property
    def n_minutes(self) -> int:
        return self.days * 24 * 60

    @property
    def n_segments(self) -> int:
        return self.n_lines * self.segments_per_line
