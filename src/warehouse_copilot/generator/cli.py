"""Command line entry point: `uv run woc-generate --days 30 --seed 42`."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from warehouse_copilot.generator.config import GeneratorConfig
from warehouse_copilot.generator.dataset import generate, write


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic warehouse dataset.")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/generated"))
    args = parser.parse_args(argv)

    cfg = GeneratorConfig(days=args.days, seed=args.seed)
    t0 = time.perf_counter()
    ds = generate(cfg)
    t1 = time.perf_counter()
    manifest = write(ds, args.out)
    t2 = time.perf_counter()

    print(f"Wrote {args.out}/ (seed {cfg.seed}, {cfg.days} days)")
    # write() returns dict[str, object]; "rows" is always a dict of table -> row count.
    rows: dict[str, int] = manifest["rows"]  # type: ignore[assignment]
    for name, n in rows.items():
        print(f"  {name:<10} {n:>10,} rows")
    print(f"  generate {t1 - t0:.1f}s, write {t2 - t1:.1f}s")


if __name__ == "__main__":
    main()
