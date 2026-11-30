# Model card: asset failure risk

**What it predicts.** For each asset (AMR, conveyor segment, pick station) and each hour:
the probability that the asset has a fault in the next 24 hours.

**Model.** LightGBM binary classifier, 300 rounds, 15 leaves, deterministic training.
Saved in LightGBM's text format (`src/warehouse_copilot/model/artifacts/risk_lgbm.txt`),
not pickle, so loading it cannot run code. Retrain with `uv run woc-train` (about 15 s).

**Data.** All synthetic, from this repo's generator. Train: seeds 101-103 (three fleet-months,
79,766 asset-hours, 1.8% positive). Validation: seed 104, used only to pick the alert
threshold. Test: seed 42, the dataset the agent answers questions about, scored once.

**Features.** 15 per asset-hour, all from telemetry up to the end of that hour: motor current
and temperature compared with the median of the same kind of asset at the same hour,
photo-eye false stops, battery drain per moving minute compared with the fleet, station
queue length, and hours since the asset was last down (capped at 72). Fault codes are not
features: they are the outcome, and using them would be label leakage. A photo-eye blip is a
CV_SENSOR run of at most 5 minutes, so the long run of a real outage is not counted as blips.
Hours when the asset is already down are dropped.

The "hours since last down" feature was added after review: without it, the rolling windows
still held the pre-fault signal for a day after a repair, and 9 of 24 false alert-days on the
test month were the asset that had just been fixed.

**Alert threshold.** 0.625, chosen on validation as the highest incident recall with at most
3 false alert-days per week.

## Results on the test month (seed 42)

| | |
|---|---|
| PR-AUC (hourly) | 0.55, against a 0.018 base rate |
| Faults with an alert beforehand | 15 of 20 |
| Median warning before the fault | 21 h |
| False alerts | 3.7 asset-days per week, across 37 assets |

| Failure mode | Caught | Median warning |
|---|---|---|
| Bearing wear (conveyor jam) | 5 / 5 | 23 h |
| Battery fade (AMR) | 5 / 5 | 23 h |
| Sensor flapping (conveyor) | 5 / 5 | 5 h |
| Station overload | 0 / 5 | none |

## Limits, stated plainly

- **Station overload is not caught.** It gives 2-4 hours of warning, and a 24-hour target
  label marks 20 hours with no signal as positive, so the model learns that station risk is
  low. The fix is a separate short-horizon rule (queue and pick time over 3 hours), not a
  better model.
- **False alerts rose from validation to test** (2.1 to 3.7 per week). With 5 incidents per
  mode per month the threshold is tuned on very few events; a real site would set it with the
  maintenance team and revisit it monthly.
- **Synthetic data is kinder than real data.** The precursors were designed to exist. Real
  sensors drift, get replaced and go missing, and real labels come from free-text work orders.
  The numbers above show the pipeline works, not what a real site would get.
- **Separate seeds, not a time split.** Each seed is an independent fleet-month from the same
  process. On real data the honest test is a later time period, plus drift monitoring.
