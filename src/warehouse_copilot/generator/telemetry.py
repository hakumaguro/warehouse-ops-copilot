"""Turn simulated states into sensor-like telemetry.

Everything here is vectorised over (minutes, assets) arrays, because this is
where the row count lives: 37 assets x 43,200 minutes is about 1.6 million rows.

Temperatures use an exponential moving average of motor current. A motor does
not jump to a new temperature when load changes; it warms up over tens of
minutes. That lag is also why bearing wear (day 3) shows up in temperature
before the jam does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from warehouse_copilot.domain import AssetKind, FaultCode
from warehouse_copilot.generator.config import GeneratorConfig
from warehouse_copilot.generator.demand import is_operating
from warehouse_copilot.generator.failures import FailureMode, ramp
from warehouse_copilot.generator.sim import AmrState, SimResult

TELEMETRY_COLUMNS = [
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


def _ambient_c(cfg: GeneratorConfig, rng: np.random.Generator) -> np.ndarray:
    """Building air temperature: warmer mid-afternoon, a little day-to-day drift."""
    minute_of_day = np.arange(cfg.n_minutes) % (24 * 60)
    daily = 2.5 * np.sin(2 * np.pi * (minute_of_day / 60 - 9) / 24)
    drift = np.repeat(rng.normal(0, 0.8, size=cfg.days), 24 * 60)
    return 21.0 + daily + drift


def _lagged(signal: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average along time (axis 0), column by column."""
    return pd.DataFrame(signal).ewm(alpha=alpha, adjust=False).mean().to_numpy()


def _frame(
    ts: pd.DatetimeIndex,
    ids: list[str],
    kind: AssetKind,
    columns: dict[str, np.ndarray],
) -> pd.DataFrame:
    n_t, n_assets = len(ts), len(ids)
    data: dict[str, object] = {
        "ts": np.tile(ts.to_numpy(), n_assets),
        "asset_id": np.repeat(ids, n_t),
        "kind": kind.value,
    }
    for name, values in columns.items():
        data[name] = np.asarray(values).T.reshape(
            -1
        )  # asset-major order: one asset's series is contiguous
    return pd.DataFrame(data)


def build_telemetry(
    cfg: GeneratorConfig,
    sim: SimResult,
    rng: np.random.Generator,
) -> pd.DataFrame:
    n_t, n_a = sim.amr_state.shape
    ts = pd.date_range(cfg.start, periods=n_t, freq="min").tz_convert("UTC")
    ambient = _ambient_c(cfg, rng)[:, None]
    operating = is_operating(cfg)[:, None]

    # ---- AMRs
    state = sim.amr_state
    moving = np.isin(state, [AmrState.TO_PICKUP, AmrState.TO_STATION])
    carrying = state == AmrState.TO_STATION
    speed = np.where(moving, np.clip(rng.normal(1.2, 0.08, size=state.shape), 0.6, 1.5), 0.0)
    faulted = state == AmrState.FAULT
    current = np.select(
        [moving, state == AmrState.CHARGING, faulted],
        [3.8 + 1.2 * speed + 0.8 * carrying, 0.15, 0.05],
        default=0.6,
    ) + rng.normal(0, 0.12, size=state.shape)
    amr_codes = np.where(faulted, FaultCode.AMR_BATT_LOW.value, None)
    amr_temp = ambient + 4.0 + _lagged(2.2 * current, alpha=0.04) + rng.normal(0, 0.15, state.shape)
    battery = np.clip(sim.amr_battery + rng.normal(0, 0.2, size=state.shape), 0, 100)
    amr_ids = [f"AMR-{i:02d}" for i in range(1, n_a + 1)]
    amr = _frame(
        ts,
        amr_ids,
        AssetKind.AMR,
        {
            "motor_current_a": np.clip(current, 0, None),
            "temperature_c": amr_temp,
            "speed_mps": speed,
            "battery_pct": battery,
            "error_code": amr_codes,
        },
    )

    # ---- Conveyor segments
    # Line load = AMRs currently heading to that line's pickup (each one pulls a tote
    # down the line) plus background inbound flow from replenishment.
    heading = (sim.amr_line[:, :, None] == np.arange(cfg.n_lines)[None, None, :]) & (
        state == AmrState.TO_PICKUP
    )[:, :, None]
    line_load = heading.sum(axis=1)  # (minutes, lines)
    seg_line = np.repeat(np.arange(cfg.n_lines), cfg.segments_per_line)
    seg_load = line_load[:, seg_line] + rng.poisson(0.6, size=(n_t, cfg.n_segments)) * operating
    running = operating & ~sim.line_down[:, seg_line]
    rated = 4.0
    seg_speed = np.where(running, 0.8 * (1 + rng.normal(0, 0.01, seg_load.shape)), 0.0)
    seg_current = np.where(
        running,
        0.35 * rated + 0.25 * seg_load + rng.normal(0, 0.08, seg_load.shape),
        0.0,
    )
    extra_heat = np.zeros_like(seg_current)
    seg_codes = np.full(seg_current.shape, None, dtype=object)
    # Every photo-eye gives the odd false stop (dust, a tote edge); a failing one
    # gives many. The background rate keeps a single blip from being a giveaway.
    blips = (rng.random(seg_current.shape) < 0.0005) & running
    for inc in sim.incidents:
        col = inc.asset_index
        if inc.mode is FailureMode.BEARING_WEAR:
            # Friction: current up 15-30%, plus heat the bearing itself makes.
            r = ramp(n_t, inc, until=inc.fault_min)
            seg_current[:, col] *= 1 + (0.15 + 0.15 * inc.severity) * r
            extra_heat[:, col] += (5 + 3 * inc.severity) * r
            seg_current[inc.fault_min, col] = 2.5 * rated  # stall spike as it jams
        elif inc.mode is FailureMode.SENSOR_FLAP:
            # A dirty or loose photo-eye: one-minute false stops, more and more often.
            r = ramp(n_t, inc, until=inc.fault_min)
            blips[:, col] |= (rng.random(n_t) < 0.05 * inc.severity * r) & running[:, col]
        else:
            continue
    seg_speed[blips] = 0.0
    seg_current[blips] *= 0.3
    seg_codes[blips] = FaultCode.CV_SENSOR.value
    for inc in sim.incidents:
        if inc.mode in (FailureMode.BEARING_WEAR, FailureMode.SENSOR_FLAP):
            seg_codes[inc.fault_min : inc.repair_min, inc.asset_index] = inc.fault_code.value
    seg_temp = (
        ambient
        + 2.0
        + _lagged(3.0 * seg_current + extra_heat, alpha=0.03)
        + rng.normal(0, 0.15, seg_load.shape)
    )
    seg_ids = [f"CV-{i:02d}" for i in range(1, cfg.n_segments + 1)]
    conveyor = _frame(
        ts,
        seg_ids,
        AssetKind.CONVEYOR,
        {
            "motor_current_a": np.clip(seg_current, 0, None),
            "temperature_c": seg_temp,
            "speed_mps": seg_speed,
            "error_code": seg_codes,
        },
    )

    # ---- Stations
    st_ids = [f"ST-{i:02d}" for i in range(1, cfg.n_stations + 1)]
    st_codes = np.where(sim.station_down, FaultCode.ST_CONGESTION.value, None)
    station = _frame(
        ts,
        st_ids,
        AssetKind.STATION,
        {"queue_len": sim.station_queue, "error_code": st_codes},
    )

    df = pd.concat([amr, conveyor, station], ignore_index=True)
    for col in ("motor_current_a", "temperature_c", "speed_mps", "battery_pct"):
        df[col] = df[col].astype("float32").round(2)
    df["queue_len"] = df["queue_len"].astype("Int16")
    df["error_code"] = df["error_code"].astype("string")
    df["asset_id"] = df["asset_id"].astype("string")
    df["kind"] = df["kind"].astype("string")
    return df[TELEMETRY_COLUMNS]
