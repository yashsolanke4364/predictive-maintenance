# Predictive Maintenance & Shift Optimizer

A decision-support demo for CNC maintenance teams: **predict** failure-state likelihoods from a
telemetry snapshot, **explain** a result with calibrated SHAP attributions, then **optimize** a
technician-constrained repair queue using a HiGHS mixed-integer solver.

**Live demo:** [Predictive Maintenance & Shift Optimizer](https://predictive-maintenance-yash4364.streamlit.app/)

**Deployment:** Public Streamlit Community Cloud app, deployed from `main` using
`streamlit_app.py` and Python 3.12. GitHub Actions runs lint, type, security, and test checks
for Python 3.12 and 3.13; [view workflow runs](https://github.com/yashsolanke4364/predictive-maintenance/actions/workflows/ci.yml).

## 1. Vertical

Discrete manufacturing and industrial operations: CNC milling/turning equipment monitoring and
shift-level preventive-maintenance scheduling.

## 2. Problem

Supervisors need traceable machine IDs, a readable explanation of each risk score, and a feasible
repair queue under technician-hour and concurrent-bay constraints. A risk score is not itself a
repair decision; the optimizer uses repair economics and capacity.

## 3. Solution

- **Predict:** Validate uploaded telemetry and score it with a Platt-calibrated LightGBM model.
- **Explain:** Show calibrated log-odds SHAP contributions and a table alternative.
- **Optimize:** Maximize net benefit with a 0-1 MILP, subject to available hours, bays, and optional
  mandatory-critical constraints.
- **Export:** Download a formula-injection-neutralized schedule CSV.

The app places a visible warning above all tabs: scores are per-reading, not per-shift hazards, and
the schedule uses operator-configured scenario assumptions rather than validated plant economics.

## 4. Method

```mermaid
flowchart LR
    A["AI4I sample / telemetry CSV"] --> B["Schema, size, and physical bounds"]
    B --> C["Calibrated LightGBM"]
    C --> D["Calibrated SHAP diagnostics"]
    C --> E["Net-benefit HiGHS MILP"]
```

### Features and model

The training file is UCI's AI4I 2020 synthetic predictive-maintenance benchmark. The training
command reports its train/calibration/test split and metrics. Features include sensor readings,
`Temp_Delta_K = Process temperature - Air temperature`, `Power_W = Torque * rpm * 2π / 60`, and
`Wear_Torque_Nm_min = Tool wear * Torque`. The model artifact stores a plain versioned dictionary
and its SHA-256 digest; it does not pickle the custom model wrapper.

### Risk bands and economic objective

The fixed risk bands (low below 20%, moderate from 20%, high from 45%, critical from 75%) are for
triage display. The optional mandatory-repair threshold is 85%. These thresholds are centralized in
`src/core/constants.py`; the optimizer does not use display bands to value repairs.
Verify the configured thresholds with
`python -c "from src.core.constants import RISK_THRESHOLDS; print(RISK_THRESHOLDS)"`.

The scheduler maximizes
`Σ (pᵢ * cᵢ * eᵢ - rᵢ) * xᵢ`, where `pᵢ` is the model score, `cᵢ` is the configured failure-cost
assumption, `eᵢ` is repair effectiveness, and `rᵢ` is configured repair cost. It reports gross
avoided cost, repair cost, and net benefit separately. Negative-net-benefit optional repairs are
excluded; a mandatory repair can make the problem infeasible if capacity cannot accommodate it.

**Hazard-horizon limitation:** AI4I scores describe a per-reading failure state, not the probability
that a machine will fail during the upcoming shift. The app does not convert the score into a
per-shift hazard.

## 5. Evaluation

Reproduce the model and metrics with:

```bash
python -m src.train --data data/ai4i2020.csv --out models/
```

The committed metrics are from the stratified test split and can be checked in
`models/metrics.json`. Re-running the command regenerates the values for the installed dependency
versions.

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9746 |
| PR-AUC | 0.8881 |
| Brier score | 0.0077 |
| Expected Calibration Error | 0.0042 |
| Test rows | 2,000 |
| Positive rate in dataset | 3.39% |

These are synthetic-benchmark results, not expected real-plant performance. The AI4I failure label
is largely determined from the same sensor readings, so high discrimination does not demonstrate
transfer to real operating conditions. See [MODEL_CARD.md](MODEL_CARD.md).

The local non-slow suite reports **95.53% combined line-and-branch coverage** using:

```powershell
.\.venv\Scripts\pytest.exe -m "not slow"
```

### Performance sample

One local run (`python --version` reported Python 3.15.2; Windows; hardware-dependent) measured:

| Workload | Rows | Time |
|---|---:|---:|
| Model and explainer initialization | — | 0.187 s |
| Fleet prediction | 10,000 | 0.074 s |
| MILP schedule | 20,000 | 0.068 s |

Re-measure on the current machine with `.\.venv\Scripts\pytest.exe -m slow -s --no-cov`.
The benchmark asserts prediction under 5 seconds and MILP under 2 seconds; displayed timings above
are the measured local sample, not portable guarantees.

## 6. Run and verify

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The local gate and focused performance benchmark are:

```powershell
.\scripts\check.ps1
.\.venv\Scripts\pytest.exe -m slow -s --no-cov
```

The slow test reports timings for model-plus-explainer initialization, inference, and MILP
scheduling. Actual measurements vary by hardware. The app's cached model/explainer is initialized
once per Streamlit server process.

## 7. Assumptions and limitations

- AI4I is synthetic. Cost, repair-time, and effectiveness values are configurable demo assumptions,
  not plant-specific estimates. Inspect `src/core/constants.py` for defaults.
- Risk bands support triage display; economic breakeven is computed per machine type as
  `repair_cost / (failure_cost * repair_effectiveness)`.
- Scores are per-reading failure-state likelihoods, not per-shift failure hazards.
- Rows outside the training feature ranges, or with process temperature below air temperature, are
  visibly flagged as outside training support.
- This is a public demonstration app without authentication or multi-tenant isolation; uploaded
  data must not be sensitive. See [SECURITY.md](SECURITY.md).
- CI workflow results are available on
  [GitHub Actions](https://github.com/yashsolanke4364/predictive-maintenance/actions/workflows/ci.yml).
- The app is deployed at
  [predictive-maintenance-yash4364.streamlit.app](https://predictive-maintenance-yash4364.streamlit.app/).

## Related audits

- [SECURITY.md](SECURITY.md)
- [ACCESSIBILITY.md](ACCESSIBILITY.md)
- [MODEL_CARD.md](MODEL_CARD.md)
