"""Order demand over time.

Real warehouses are not uniform: a morning ramp, a lunch dip, an afternoon
peak, a lighter Saturday and a quiet Sunday. Getting this shape right matters
because "throughput dropped at 14:00" only means something if 14:00 is
normally busy.
"""

from __future__ import annotations

import numpy as np

from warehouse_copilot.generator.config import GeneratorConfig

# Relative demand by local hour inside operating hours (06:00-22:00).
HOUR_PROFILE: dict[int, float] = {
    6: 0.35, 7: 0.60, 8: 0.85, 9: 1.00, 10: 1.00, 11: 0.90,
    12: 0.65, 13: 0.85, 14: 1.00, 15: 1.00, 16: 0.95, 17: 0.85,
    18: 0.70, 19: 0.55, 20: 0.45, 21: 0.35,
}  # fmt: skip

# Monday=0 ... Sunday=6
WEEKDAY_FACTOR: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.4)


def local_hour_and_weekday(cfg: GeneratorConfig) -> tuple[np.ndarray, np.ndarray]:
    """Local hour (0-23) and weekday (0-6) for every simulated minute."""
    minute = np.arange(cfg.n_minutes)
    hour = (minute // 60) % 24
    weekday = (cfg.start.weekday() + minute // (24 * 60)) % 7
    return hour, weekday


def is_operating(cfg: GeneratorConfig) -> np.ndarray:
    hour, _ = local_hour_and_weekday(cfg)
    return (hour >= cfg.operating_start_hour) & (hour < cfg.operating_end_hour)


def task_rate_per_minute(cfg: GeneratorConfig, rng: np.random.Generator) -> np.ndarray:
    """Expected new tasks per minute (Poisson rate) for every simulated minute."""
    hour, weekday = local_hour_and_weekday(cfg)
    profile = np.array([HOUR_PROFILE.get(h, 0.0) for h in range(24)])
    weekday_factor = np.array(WEEKDAY_FACTOR)
    # Each day gets a little random volume swing, like real order intake.
    day_noise = rng.lognormal(mean=0.0, sigma=0.08, size=cfg.days)
    day_index = np.arange(cfg.n_minutes) // (24 * 60)
    rate = cfg.peak_tasks_per_min * profile[hour] * weekday_factor[weekday] * day_noise[day_index]
    return np.where(is_operating(cfg), rate, 0.0)
