import json

import numpy as np
import pandas as pd
import pytest

from warehouse_copilot.generator import GeneratorConfig, generate
from warehouse_copilot.model import FEATURE_NAMES, build_features, load
from warehouse_copilot.model.features import add_labels
from warehouse_copilot.model.metrics import alert_report, average_precision
from warehouse_copilot.model.risk import ARTIFACTS
from warehouse_copilot.model.train import fit, score


@pytest.fixture(scope="module")
def ds():
    return generate(GeneratorConfig(days=20, seed=5, incidents_per_mode=1))


@pytest.fixture(scope="module")
def labelled(ds):
    return add_labels(build_features(ds.telemetry), ds.labels)


def test_one_row_per_asset_hour(ds) -> None:
    f = build_features(ds.telemetry)
    assert len(f) == 37 * 20 * 24
    assert not f.duplicated(["asset_id", "hour"]).any()


def test_no_fault_codes_in_features() -> None:
    """Error codes are the outcome; a feature built on them would be label leakage."""
    assert not any(
        "error" in name or "code" in name.replace("kind_code", "") for name in FEATURE_NAMES
    )


def test_labels_cover_24h_before_each_fault_and_drop_downtime(ds, labelled) -> None:
    for row in ds.labels.itertuples():
        mine = labelled[labelled["asset_id"] == row.asset_id]
        pos = mine[mine["y"] == 1]
        assert 23 <= len(pos) <= 25
        assert (pos["hour"] < row.fault_ts).all()
        down = mine[(mine["hour"] >= row.fault_ts.floor("h")) & (mine["hour"] < row.repair_ts)]
        assert down.empty


def test_features_show_the_precursors(labelled) -> None:
    conv = labelled[labelled["kind"] == "conveyor"]
    assert (
        conv.loc[conv["y"] == 1, "d_temp_24h"].mean()
        > conv.loc[conv["y"] == 0, "d_temp_24h"].mean() + 0.5
    )
    amr = labelled[labelled["kind"] == "amr"]
    assert (
        amr.loc[amr["y"] == 1, "d_drain_72h"].mean() > amr.loc[amr["y"] == 0, "d_drain_72h"].mean()
    )


def test_average_precision_matches_hand_computed() -> None:
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1])
    # hits at ranks 1 and 3: (1/1 + 2/3) / 2
    assert average_precision(y, s) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision(np.array([1, 1, 0]), np.array([0.9, 0.8, 0.1])) == 1.0


def test_alert_report_counts_lead_time() -> None:
    hours = pd.date_range("2026-11-02 00:00", periods=48, freq="h", tz="UTC")
    fault = hours[30]
    scored = pd.DataFrame({"asset_id": "CV-01", "hour": hours, "score": 0.0, "y": 0})
    scored.loc[(hours >= fault - pd.Timedelta(hours=24)) & (hours < fault), "y"] = 1
    scored.loc[hours == fault - pd.Timedelta(hours=10), "score"] = 0.9
    labels = pd.DataFrame(
        {
            "incident_id": ["INC-001"],
            "asset_id": ["CV-01"],
            "failure_mode": ["bearing_wear"],
            "fault_ts": [fault],
        }
    )
    rep = alert_report(scored, labels, 0.5)
    assert rep["caught"] == 1
    assert rep["median_lead_h"] == 9.0  # scored at end of the hour that starts 10 h before
    assert rep["false_alert_days_per_week"] == 0


def test_training_is_deterministic(labelled) -> None:
    a = score(fit(labelled, rounds=20), labelled)["score"]
    b = score(fit(labelled, rounds=20), labelled)["score"]
    assert np.array_equal(a.to_numpy(), b.to_numpy())


def test_saved_model_loads_from_text_and_meets_its_card() -> None:
    meta = json.loads((ARTIFACTS / "risk_meta.json").read_text())
    assert (ARTIFACTS / "risk_lgbm.txt").read_text().startswith("tree")
    model = load()
    assert model.booster.feature_name() == FEATURE_NAMES
    test = meta["metrics"]["test"]
    assert test["pr_auc"] > 5 * test["positive_rate"]  # much better than random
    assert test["recall"] >= 0.6


def test_model_loads_from_a_crlf_checkout(tmp_path, ds) -> None:
    # Git for Windows can check text files out with CRLF line endings, and
    # LightGBM's own file parser rejects that ("expect a tree here").
    for name in ("risk_lgbm.txt", "risk_meta.json"):
        text = (ARTIFACTS / name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(text.replace(b"\n", b"\r\n"))
    assert b"\r\n" in (tmp_path / "risk_lgbm.txt").read_bytes()
    crlf = load.__wrapped__(tmp_path)
    X = build_features(ds.telemetry).head(200)[FEATURE_NAMES]
    assert np.array_equal(crlf.booster.predict(X), load().booster.predict(X))
    assert crlf.threshold == load().threshold


def test_scores_come_with_reasons_for_a_worn_bearing(ds) -> None:
    jam = ds.labels[ds.labels["failure_mode"] == "bearing_wear"].iloc[0]
    feats = build_features(ds.telemetry)
    at = feats[feats["hour"] == jam.fault_ts.floor("h") - pd.Timedelta(hours=4)]
    ranked = load().scores(at).sort_values("risk", ascending=False)
    top = ranked.iloc[0]
    assert top["asset_id"] == jam.asset_id
    assert any("temperature" in r or "current" in r for r in top["reasons"])


def test_code_runs_split_blips_from_outages() -> None:
    from warehouse_copilot.model.features import code_runs

    codes = [None, "CV_SENSOR", None, *["CV_SENSOR"] * 30, None, "CV_JAM", "CV_SENSOR"]
    tel = pd.DataFrame({"asset_id": ["CV-01"] * (len(codes) - 1) + ["CV-02"], "error_code": codes})
    blip, down = code_runs(tel)
    assert blip.tolist() == [False, True, False, *[False] * 30, False, False, True]
    assert down.tolist() == [False, False, False, *[True] * 30, False, True, False]


def test_fault_outages_do_not_feed_the_blip_features(ds) -> None:
    """Blanking every outage minute's code must leave the blip features unchanged."""
    from warehouse_copilot.model.features import code_runs

    tel = ds.telemetry
    _, down = code_runs(tel)
    blanked = tel.assign(error_code=tel["error_code"].where(~down))
    cols = ["blips_6h", "blips_24h", "blips_trend"]
    a, b = build_features(tel)[cols], build_features(blanked)[cols]
    pd.testing.assert_frame_equal(a, b)
