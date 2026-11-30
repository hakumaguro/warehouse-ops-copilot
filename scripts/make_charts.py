"""Render the README charts from a generated dataset.

uv run python scripts/make_charts.py --data data/generated --out docs/img
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from warehouse_copilot.data import Store

INK, MUTED, ACCENT, WARN = "#1f2933", "#7b8794", "#2563eb", "#d97706"


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#e4e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


def throughput(store: Store, out: Path) -> None:
    df = store.df(
        """
        SELECT hour(hour_local) AS h, sum(totes) / count(DISTINCT date_local) AS totes
        FROM v_throughput_hourly
        WHERE dayofweek(date_local) BETWEEN 1 AND 5
        GROUP BY h ORDER BY h
        """
    )
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(df["h"], df["totes"], color=ACCENT, width=0.8)
    _style(ax, "Totes delivered per hour, weekday average (JST)")
    ax.set_xticks(range(6, 23, 2))
    fig.tight_layout()
    fig.savefig(out / "throughput.png", dpi=150)
    plt.close(fig)


def pareto(store: Store, out: Path) -> None:
    df = store.df("SELECT * FROM v_fault_pareto ORDER BY downtime_min")
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh(df["fault_code"], df["downtime_min"] / 60, color=WARN)
    for y, (h, n) in enumerate(zip(df["downtime_min"] / 60, df["faults"], strict=True)):
        ax.text(h, y, f"  {h:.1f} h, {n} faults", va="center", color=INK, fontsize=9)
    _style(ax, "Downtime by fault code (30 days)")
    ax.grid(axis="x", color="#e4e7eb")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fault_pareto.png", dpi=150)
    plt.close(fig)


def drift(store: Store, out: Path) -> None:
    """Current and temperature of the jammed segment minus the median of the other segments.

    Raw values swing with the daily load cycle, which hides the drift. Subtracting the
    fleet median for the same hour removes that cycle and leaves the wear.
    """
    jam = store.df(
        "SELECT asset_id, fault_local FROM v_faults WHERE fault_code = 'CV_JAM' "
        "ORDER BY fault_local LIMIT 1"
    ).iloc[0]
    df = store.df(
        """
        WITH h AS (
            SELECT asset_id, date_trunc('hour', timezone('Asia/Tokyo', ts)) AS t,
                   avg(motor_current_a) FILTER (WHERE speed_mps > 0) AS current_a,
                   avg(temperature_c)  FILTER (WHERE speed_mps > 0) AS temp_c
            FROM telemetry
            WHERE kind = 'conveyor'
              AND timezone('Asia/Tokyo', ts) BETWEEN ? - INTERVAL 4 DAY AND ?
            GROUP BY ALL
        ),
        fleet AS (
            SELECT t, median(current_a) AS current_a, median(temp_c) AS temp_c
            FROM h WHERE asset_id <> ? GROUP BY t
        )
        SELECT h.t, h.current_a - f.current_a AS d_current, h.temp_c - f.temp_c AS d_temp
        FROM h JOIN fleet f USING (t)
        WHERE h.asset_id = ?
        ORDER BY h.t
        """,
        [jam.fault_local, jam.fault_local, jam.asset_id, jam.asset_id],
    ).set_index("t")
    # Reindex to every hour so the lines break over nights instead of joining across them.
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full)
    hours = (df.index - jam.fault_local).total_seconds() / 3600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True)
    a1.plot(hours, df["d_current"], color=ACCENT, linewidth=1.5)
    a2.plot(hours, df["d_temp"], color=WARN, linewidth=1.5)
    _style(a1, f"{jam.asset_id} before its jam, compared with the other conveyors")
    _style(a2, "")
    a1.set_ylabel("current vs fleet (A)", color=MUTED, fontsize=9)
    a2.set_ylabel("temp vs fleet (°C)", color=MUTED, fontsize=9)
    a2.set_xlabel("hours before the fault (running hours only)", color=MUTED, fontsize=9)
    for ax in (a1, a2):
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(0, color=INK, linestyle="--", linewidth=1)
    a1.annotate(
        "jam",
        (0, 1),
        xycoords=("data", "axes fraction"),
        xytext=(-4, -2),
        textcoords="offset points",
        ha="right",
        va="top",
        color=INK,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "drift_before_jam.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--out", type=Path, default=Path("docs/img"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    store = Store(args.data)
    throughput(store, args.out)
    pareto(store, args.out)
    drift(store, args.out)
    print(f"charts written to {args.out}/")


if __name__ == "__main__":
    main()
