"""Failure modes with physical precursors.

Four modes, each chosen because it shows up in real AMR and conveyor sites and
because it leaves a different kind of trace before it happens:

| mode             | fault code    | precursor                                 | lead      |
|------------------|---------------|-------------------------------------------|-----------|
| bearing wear     | CV_JAM        | motor current and temperature creep up    | 36-72 h   |
| battery fade     | AMR_BATT_LOW  | the AMR drains its battery faster         | 7-12 days |
| sensor flapping  | CV_SENSOR     | one-minute false stops, more and more     | 24-48 h   |
| station overload | ST_CONGESTION | pick time rises and the queue builds      | 2-4 h     |

The precursor ramps are quadratic: degradation is slow at first and speeds up
near the end, which is the shape maintenance engineers actually see. A linear
ramp would make the risk model's job unrealistically easy.

Incidents are planned up front from the seed, so the ground truth (when the
precursor started, when the fault hit, when it was repaired) is known exactly.
The eval set and the model labels are both computed from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from warehouse_copilot.domain import FaultCode
from warehouse_copilot.generator.config import GeneratorConfig

MIN_PER_HOUR = 60
MIN_PER_DAY = 24 * 60


class FailureMode(StrEnum):
    BEARING_WEAR = "bearing_wear"
    BATTERY_FADE = "battery_fade"
    SENSOR_FLAP = "sensor_flap"
    STATION_OVERLOAD = "station_overload"


MODE_CODE: dict[FailureMode, FaultCode] = {
    FailureMode.BEARING_WEAR: FaultCode.CV_JAM,
    FailureMode.BATTERY_FADE: FaultCode.AMR_BATT_LOW,
    FailureMode.SENSOR_FLAP: FaultCode.CV_SENSOR,
    FailureMode.STATION_OVERLOAD: FaultCode.ST_CONGESTION,
}

# (precursor length range in minutes, repair duration range in minutes)
MODE_TIMING: dict[FailureMode, tuple[tuple[int, int], tuple[int, int]]] = {
    FailureMode.BEARING_WEAR: ((36 * MIN_PER_HOUR, 72 * MIN_PER_HOUR), (45, 150)),
    FailureMode.BATTERY_FADE: ((7 * MIN_PER_DAY, 12 * MIN_PER_DAY), (120, 360)),
    FailureMode.SENSOR_FLAP: ((24 * MIN_PER_HOUR, 48 * MIN_PER_HOUR), (20, 60)),
    FailureMode.STATION_OVERLOAD: ((2 * MIN_PER_HOUR, 4 * MIN_PER_HOUR), (30, 90)),
}


@dataclass
class Incident:
    incident_id: str
    mode: FailureMode
    asset_id: str
    asset_index: int  # 0-based index within its own kind (segment, AMR or station)
    precursor_start_min: int
    planned_fault_min: int
    repair_minutes: int
    severity: float  # 0..1, scales how strong the precursor is
    fault_min: int = -1  # actual, filled in by the simulation
    repair_min: int = -1

    @property
    def fault_code(self) -> FaultCode:
        return MODE_CODE[self.mode]


def ramp(n_minutes: int, inc: Incident, until: int | None = None) -> np.ndarray:
    """0 before the precursor, rising quadratically to 1 at the planned fault, then held.

    `until` (default: the actual repair) is where the ramp drops back to 0.
    """
    t = np.arange(n_minutes)
    span = max(inc.planned_fault_min - inc.precursor_start_min, 1)
    x = np.clip((t - inc.precursor_start_min) / span, 0.0, 1.0) ** 2
    end = inc.repair_min if until is None else until
    if end >= 0:
        x[end:] = 0.0
    x[: inc.precursor_start_min] = 0.0
    return x


def _fault_minute(cfg: GeneratorConfig, rng: np.random.Generator, earliest: int) -> int | None:
    """A random minute during a busy part of the day (08:00-19:00 local), on or after `earliest`."""
    last_day = cfg.days - 1  # keep a day after the fault so the repair is visible
    first_day = -(-earliest // MIN_PER_DAY)  # ceil
    if first_day >= last_day:
        return None
    day = int(rng.integers(first_day, last_day))
    return day * MIN_PER_DAY + int(rng.integers(8 * MIN_PER_HOUR, 19 * MIN_PER_HOUR))


def plan_incidents(cfg: GeneratorConfig, rng: np.random.Generator) -> list[Incident]:
    per_mode = cfg.incidents_per_mode
    if per_mode is None:
        per_mode = cfg.days // 6
    segment_pool = list(rng.permutation(cfg.n_segments))
    amr_pool = list(rng.permutation(cfg.n_amrs))
    station_pool = list(rng.permutation(cfg.n_stations))
    pools = {
        FailureMode.BEARING_WEAR: (segment_pool, "CV"),
        FailureMode.SENSOR_FLAP: (segment_pool, "CV"),
        FailureMode.BATTERY_FADE: (amr_pool, "AMR"),
        FailureMode.STATION_OVERLOAD: (station_pool, "ST"),
    }
    incidents: list[Incident] = []
    for _ in range(per_mode):
        for mode in FailureMode:
            pool, prefix = pools[mode]
            if not pool:
                continue
            (p_lo, p_hi), (r_lo, r_hi) = MODE_TIMING[mode]
            precursor = int(rng.integers(p_lo, p_hi + 1))
            fault = _fault_minute(cfg, rng, earliest=precursor + MIN_PER_DAY)
            if fault is None:
                continue
            idx = int(pool.pop())
            incidents.append(
                Incident(
                    incident_id="",
                    mode=mode,
                    asset_id=f"{prefix}-{idx + 1:02d}",
                    asset_index=idx,
                    precursor_start_min=fault - precursor,
                    planned_fault_min=fault,
                    repair_minutes=int(rng.integers(r_lo, r_hi + 1)),
                    severity=float(rng.uniform(0.6, 1.0)),
                )
            )
    incidents.sort(key=lambda i: i.planned_fault_min)
    for n, inc in enumerate(incidents, start=1):
        inc.incident_id = f"INC-{n:03d}"
    return incidents
