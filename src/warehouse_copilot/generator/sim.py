"""Minute-by-minute simulation of AMR tasks and station queues.

This is a small discrete-time state machine, not a physics model. Each AMR is
in one state per minute:

    IDLE -> TO_PICKUP -> TO_STATION -> QUEUED -> SERVING -> IDLE
      \\-> CHARGING -> IDLE

A task is "bring a tote from a conveyor line to a pick station". Stations serve
one AMR at a time, so at peak hours a queue forms on its own, without being
scripted. That emergent queueing is what later lets the agent explain a
throughput drop with a real cause.

The loop is plain Python on purpose: about one million cheap steps for 30 days,
which runs in a few seconds and stays readable. Telemetry, which is the large
part, is then built with vectorised numpy in telemetry.py.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from warehouse_copilot.generator.config import GeneratorConfig
from warehouse_copilot.generator.demand import is_operating, task_rate_per_minute
from warehouse_copilot.generator.layout import travel_minutes


class AmrState(IntEnum):
    IDLE = 0
    TO_PICKUP = 1
    TO_STATION = 2
    QUEUED = 3
    SERVING = 4
    CHARGING = 5


MOVING_STATES = (AmrState.TO_PICKUP, AmrState.TO_STATION)

# Battery change per minute in each state (percent of capacity).
BATTERY_DELTA: dict[AmrState, float] = {
    AmrState.IDLE: -0.03,
    AmrState.TO_PICKUP: -0.30,
    AmrState.TO_STATION: -0.32,  # carrying a tote
    AmrState.QUEUED: -0.05,
    AmrState.SERVING: -0.05,
    AmrState.CHARGING: +1.20,
}


@dataclass
class Task:
    task_id: str
    created_min: int
    line: int  # 0-based
    station: int  # 0-based
    amr: int = -1
    start_min: int = -1
    served_min: int = -1
    end_min: int = -1


@dataclass
class SimResult:
    amr_state: np.ndarray  # (minutes, amrs) int8
    amr_battery: np.ndarray  # (minutes, amrs) float32, true value before sensor noise
    amr_line: np.ndarray  # (minutes, amrs) int8, line of the current task or -1
    station_queue: np.ndarray  # (minutes, stations) int16, queued + being served
    tasks: list[Task] = field(default_factory=list)


def _travel(rng: np.random.Generator, mean: float) -> int:
    # Gamma noise keeps travel times positive with a realistic long tail
    # (blocked aisles, slow turns), then round up to whole minutes.
    return max(1, round(rng.gamma(shape=8.0, scale=mean / 8.0)))


def simulate(cfg: GeneratorConfig, rng: np.random.Generator) -> SimResult:
    n_t, n_a, n_s = cfg.n_minutes, cfg.n_amrs, cfg.n_stations
    rate = task_rate_per_minute(cfg, rng)
    operating = is_operating(cfg)
    to_pickup_mean, to_station_mean = travel_minutes(cfg)

    out_state = np.zeros((n_t, n_a), dtype=np.int8)
    out_battery = np.zeros((n_t, n_a), dtype=np.float32)
    out_line = np.full((n_t, n_a), -1, dtype=np.int8)
    out_queue = np.zeros((n_t, n_s), dtype=np.int16)

    state = [AmrState.IDLE] * n_a
    remaining = [0] * n_a
    battery = rng.uniform(50, 95, size=n_a).tolist()
    current: list[Task | None] = [None] * n_a

    pending: deque[Task] = deque()
    station_queue: list[deque[int]] = [deque() for _ in range(n_s)]
    station_serving: list[int] = [-1] * n_s
    station_remaining = [0] * n_s

    tasks: list[Task] = []
    arrivals = rng.poisson(rate)

    for t in range(n_t):
        # 1. New tasks arrive.
        for _ in range(arrivals[t]):
            task = Task(
                task_id=f"T{len(tasks) + 1:06d}",
                created_min=t,
                line=int(rng.integers(cfg.n_lines)),
                station=int(rng.integers(n_s)),
            )
            tasks.append(task)
            pending.append(task)

        # 2. Advance AMRs that are driving or charging.
        for a in range(n_a):
            s = state[a]
            if s is AmrState.TO_PICKUP:
                remaining[a] -= 1
                if remaining[a] <= 0:
                    task = current[a]
                    assert task is not None
                    state[a] = AmrState.TO_STATION
                    remaining[a] = _travel(rng, to_station_mean[task.line, task.station])
            elif s is AmrState.TO_STATION:
                remaining[a] -= 1
                if remaining[a] <= 0:
                    task = current[a]
                    assert task is not None
                    state[a] = AmrState.QUEUED
                    station_queue[task.station].append(a)
            elif s is AmrState.CHARGING and battery[a] >= cfg.battery_full_pct:
                state[a] = AmrState.IDLE

        # 3. Stations serve one AMR at a time, first come first served.
        for st in range(n_s):
            a = station_serving[st]
            if a >= 0:
                station_remaining[st] -= 1
                if station_remaining[st] <= 0:
                    task = current[a]
                    assert task is not None
                    task.end_min = t
                    current[a] = None
                    state[a] = AmrState.IDLE
                    station_serving[st] = -1
            if station_serving[st] < 0 and station_queue[st]:
                a = station_queue[st].popleft()
                task = current[a]
                assert task is not None
                task.served_min = t
                state[a] = AmrState.SERVING
                station_serving[st] = a
                station_remaining[st] = int(rng.choice([1, 1, 2, 2, 2, 3]))

        # 4. Dispatch waiting tasks to the fullest available AMRs. Charging AMRs count
        #    as available once they are above the dispatchable level, which is how
        #    fleets avoid every robot running flat at the same time.
        if pending:
            available = [
                a
                for a in range(n_a)
                if state[a] is AmrState.IDLE
                or (state[a] is AmrState.CHARGING and battery[a] >= cfg.battery_dispatchable_pct)
            ]
            available.sort(key=lambda a: -battery[a])
            for a in available:
                if not pending:
                    break
                task = pending.popleft()
                task.amr = a
                task.start_min = t
                current[a] = task
                state[a] = AmrState.TO_PICKUP
                remaining[a] = _travel(rng, to_pickup_mean[task.line])

        # 5. Idle AMRs go and charge: always when low, at night to top up, and
        #    during the day whenever there is nothing waiting (opportunity charging).
        for a in range(n_a):
            if state[a] is not AmrState.IDLE:
                continue
            low = battery[a] < cfg.battery_low_pct
            night = not operating[t] and battery[a] < cfg.battery_night_top_up_pct
            opportunity = not pending and battery[a] < cfg.battery_opportunity_pct
            if low or night or opportunity:
                state[a] = AmrState.CHARGING

        # 6. Battery and record.
        for a in range(n_a):
            battery[a] = min(100.0, max(0.0, battery[a] + BATTERY_DELTA[state[a]]))
            out_state[t, a] = state[a]
            out_battery[t, a] = battery[a]
            task = current[a]
            out_line[t, a] = task.line if task is not None else -1
        for st in range(n_s):
            out_queue[t, st] = len(station_queue[st]) + (1 if station_serving[st] >= 0 else 0)

    return SimResult(
        amr_state=out_state,
        amr_battery=out_battery,
        amr_line=out_line,
        station_queue=out_queue,
        tasks=tasks,
    )
