"""Fleet layout: which assets exist and where they sit."""

from __future__ import annotations

import numpy as np

from warehouse_copilot.domain import Amr, Asset, Segment, Station
from warehouse_copilot.generator.config import GeneratorConfig


def build_layout(cfg: GeneratorConfig) -> list[Asset]:
    amrs: list[Asset] = [Amr(asset_id=f"AMR-{i:02d}") for i in range(1, cfg.n_amrs + 1)]
    segments: list[Asset] = [
        Segment(asset_id=f"CV-{i:02d}", line=(i - 1) // cfg.segments_per_line + 1)
        for i in range(1, cfg.n_segments + 1)
    ]
    stations: list[Asset] = [Station(asset_id=f"ST-{i:02d}") for i in range(1, cfg.n_stations + 1)]
    return amrs + segments + stations


def travel_minutes(cfg: GeneratorConfig) -> tuple[np.ndarray, np.ndarray]:
    """Mean AMR travel times in minutes.

    Returns (to_pickup[line], to_station[line, station]). Lines further from the
    stations take longer, so line choice shows up in cycle time, as it does in a
    real building.
    """
    lines = np.arange(cfg.n_lines)
    stations = np.arange(cfg.n_stations)
    to_pickup = 1.5 + 0.5 * lines
    to_station = 1.5 + 0.6 * np.abs(
        lines[:, None] - stations[None, :] * (cfg.n_lines - 1) / max(cfg.n_stations - 1, 1)
    )
    return to_pickup, to_station
