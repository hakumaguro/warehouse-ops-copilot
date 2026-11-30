"""Train the failure-risk model.

    uv run woc-train

Data: four synthetic months from seeds that the demo dataset does not use.
  - seeds 101-103: training
  - seed 104: validation, used only to pick the alert threshold
  - seed 42 (the dataset the agent answers questions about): test, touched once

Why separate seeds rather than one long time series: the generator gives each
asset at most one incident per month, so a longer single run would run out of
assets to break. Separate seeds are separate fleet-months from the same
process, which is a fair stand-in for "next month at the same site".

The model is saved as LightGBM's own text format, not pickle. Loading a pickle
runs arbitrary code; loading the text format only parses numbers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from warehouse_copilot.generator import GeneratorConfig, generate
from warehouse_copilot.model.features import FEATURE_NAMES, add_labels, build_features
from warehouse_copilot.model.metrics import alert_report, average_precision

ARTIFACTS = Path(__file__).parent / "artifacts"
TRAIN_SEEDS = (101, 102, 103)
VALID_SEED = 104
TEST_SEED = 42
MAX_FALSE_ALERT_DAYS_PER_WEEK = 3.0

PARAMS: dict[str, object] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 2,
    "verbose": -1,
}
ROUNDS = 300


def labelled(seed: int, days: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds = generate(GeneratorConfig(seed=seed, days=days))
    return add_labels(build_features(ds.telemetry), ds.labels), ds.labels


def fit(train: pd.DataFrame, rounds: int = ROUNDS) -> lgb.Booster:
    data = lgb.Dataset(
        train[FEATURE_NAMES],
        label=train["y"],
        categorical_feature=["kind_code"],
        free_raw_data=False,
    )
    return lgb.train(PARAMS, data, num_boost_round=rounds)


def score(model: lgb.Booster, df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(score=model.predict(df[FEATURE_NAMES]))


def pick_threshold(valid: pd.DataFrame, labels: pd.DataFrame) -> float:
    """Highest incident recall with no more than N false alert-days a week; ties -> higher."""
    best = (-1.0, 1.0)
    for t in np.round(np.arange(0.05, 0.96, 0.025), 3):
        rep = alert_report(valid, labels, float(t))
        if rep["false_alert_days_per_week"] <= MAX_FALSE_ALERT_DAYS_PER_WEEK:
            best = max(best, (float(rep["recall"]), float(t)))
    return best[1]


def evaluate(scored: pd.DataFrame, labels: pd.DataFrame, threshold: float) -> dict[str, object]:
    return {
        "rows": len(scored),
        "positive_rate": round(float(scored["y"].mean()), 4),
        "pr_auc": round(average_precision(scored["y"].to_numpy(), scored["score"].to_numpy()), 3),
        **alert_report(scored, labels, threshold),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the failure-risk model.")
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    args = parser.parse_args(argv)
    t0 = time.perf_counter()
    train = pd.concat([labelled(s)[0] for s in TRAIN_SEEDS], ignore_index=True)
    valid, valid_labels = labelled(VALID_SEED)
    test, test_labels = labelled(TEST_SEED)
    model = fit(train)
    threshold = pick_threshold(score(model, valid), valid_labels)
    metrics = {
        "valid": evaluate(score(model, valid), valid_labels, threshold),
        "test": evaluate(score(model, test), test_labels, threshold),
    }
    importance = dict(
        zip(FEATURE_NAMES, model.feature_importance("gain").round(1).tolist(), strict=True)
    )
    meta = {
        "model": "LightGBM binary classifier",
        "target": "asset has a fault within the next 24 h",
        "features": FEATURE_NAMES,
        "threshold": threshold,
        "train_seeds": list(TRAIN_SEEDS),
        "valid_seed": VALID_SEED,
        "test_seed": TEST_SEED,
        "train_rows": len(train),
        "train_positive_rate": round(float(train["y"].mean()), 4),
        "params": PARAMS,
        "rounds": ROUNDS,
        "lightgbm_version": lgb.__version__,
        "metrics": metrics,
        "importance_gain": importance,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.out / "risk_lgbm.txt"))
    (args.out / "risk_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(json.dumps(metrics, indent=2, default=str))
    print(f"saved to {args.out} in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
