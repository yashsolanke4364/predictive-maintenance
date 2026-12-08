# Model Card — Calibrated LightGBM Failure Classifier

## Intended Use
Shift-level preventive maintenance triage and decision support for CNC milling/turning equipment when paired with SHAP root-cause diagnostics and HiGHS MILP scheduling.

## Out-of-Scope Use
- Autonomous machine shutdown without human operator verification.
- Direct deployment to real-world industrial plants without retraining on site-specific telemetry and calibrating per-shift hazard rates.

## Training Data & Synthetic Origin
- **Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset (`data/ai4i2020.csv`, 10,000 rows, 3.39% positive `Machine failure` rate).
- **Split:** Stratified `6,400` train / `1,600` Platt calibration / `2,000` hold-out test.
- **Important Caveat:** AI4I 2020 is a synthetic benchmark where `Machine failure` is largely a deterministic function of the sensor readings (`TWF`, `HDF`, `PWF`, `OSF`). High hold-out AUC reflects faithful learning of those synthetic rules and **will not transfer unchanged** to noisy real-world plant sensors.

## Features (9)
- `Type_Encoded` (`L`: 0, `M`: 1, `H`: 2)
- `Air_Temperature_K`, `Process_Temperature_K`, `Rotational_Speed_RPM`, `Torque_Nm`, `Tool_Wear_Min`
- `Temp_Delta_K` = `Process_Temperature_K - Air_Temperature_K`
- `Power_W` = `Torque_Nm * Rotational_Speed_RPM * 2π / 60`
- `Wear_Torque_Nm_min` = `Tool_Wear_Min * Torque_Nm`

## Evaluation Metrics (2,000-Row Hold-Out Test Split)
Reproduce the following metrics with `python -m src.train --data data/ai4i2020.csv --out models/`.

| Metric | Hold-out result |
|---|---:|
| ROC-AUC | 0.9746 |
| PR-AUC | 0.8881 |
| Brier score | 0.0077 |
| Expected Calibration Error | 0.0042 |
| F1 at 0.50 | 0.8571 |

The split is stratified: 6,400 training rows, 1,600 calibration rows, and 2,000 hold-out test
rows. The test-set reliability bins and the metrics are stored in `models/metrics.json`.

## Known Limitations
1. **Per-Reading vs. Per-Shift Hazard:** Predicted probabilities estimate whether a sensor snapshot resembles a failure state, not the cumulative failure hazard over an 8-hour shift.
2. **Out-of-Distribution Inputs:** Rows outside 1st–99th training quantiles or with `Process temperature < Air temperature` are flagged with `⚠ Outside training support`.
3. **Synthetic label construction:** AI4I's failure label is largely a deterministic function of
   sensor readings and failure modes; high AUC is not evidence that these metrics transfer to a
   real plant unchanged.
