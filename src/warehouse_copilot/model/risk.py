"""Load the trained model and score assets, with a reason for each score.

The reason comes from LightGBM's pred_contrib (TreeSHAP): for one prediction it
splits the score into one contribution per feature. We keep the top few
positive ones and turn them into plain words, so the agent can say "CV-09 is
running 1.4 °C hotter than the other conveyors" instead of just "risk 0.81".
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from warehouse_copilot.model.features import FEATURE_NAMES, FEATURES

ARTIFACTS = Path(__file__).parent / "artifacts"

# Context features: they shift a score but are not something a technician can check.
NOT_REASONS = {"kind_code", "since_down_h"}

UNITS = {
    "d_current_6h": "A",
    "d_current_24h": "A",
    "d_temp_6h": "°C",
    "d_temp_24h": "°C",
    "d_temp_trend": "°C",
    "d_drain_24h": "%/min",
    "d_drain_72h": "%/min",
}


@dataclass(frozen=True)
class RiskModel:
    booster: lgb.Booster
    threshold: float
    meta: dict[str, object]

    def scores(self, features: pd.DataFrame, top_reasons: int = 2) -> pd.DataFrame:
        X = features[FEATURE_NAMES]
        prob = self.booster.predict(X)
        contrib = self.booster.predict(X, pred_contrib=True)[:, :-1]  # last column = bias
        reasons = []
        for i in range(len(X)):
            order = np.argsort(-contrib[i])
            picked = [
                _describe(FEATURE_NAMES[j], X.iloc[i, j])
                for j in order[:top_reasons]
                if contrib[i, j] > 0.05
                and FEATURE_NAMES[j] not in NOT_REASONS
                and not pd.isna(X.iloc[i, j])  # a missing value is not a reason
            ]
            reasons.append(picked)
        return features[["asset_id", "kind", "hour"]].assign(
            risk=np.round(prob, 3), alert=prob >= self.threshold, reasons=reasons
        )


def _describe(name: str, value: float) -> str:
    if name not in UNITS:  # counts and minutes
        return f"{FEATURES[name]}: {value:.0f}"
    sign = "+" if value > 0 else ""
    return f"{FEATURES[name]}: {sign}{value:.2f} {UNITS[name]}"


@cache
def load(path: Path = ARTIFACTS) -> RiskModel:
    meta = json.loads((path / "risk_meta.json").read_text(encoding="utf-8"))
    # Read the text ourselves and drop any "\r": LightGBM's parser fails on CRLF
    # line endings, which a Windows checkout can produce.
    model_text = (path / "risk_lgbm.txt").read_text(encoding="utf-8").replace("\r", "")
    booster = lgb.Booster(model_str=model_text)
    return RiskModel(booster=booster, threshold=float(meta["threshold"]), meta=meta)
