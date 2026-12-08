from __future__ import annotations

import time

import pandas as pd
import pytest

from src.core.explainer import build_explainer
from src.core.optimizer import optimize_maintenance_schedule
from src.core.predictor import DEFAULT_DATA_PATH, load_model, predict_fleet_risk


@pytest.mark.slow
def test_performance_benchmarks() -> None:
    cold_start_t0 = time.perf_counter()
    model = load_model()
    build_explainer(model)
    cold_start_elapsed = time.perf_counter() - cold_start_t0
    raw_df = pd.read_csv(DEFAULT_DATA_PATH)

    t0 = time.perf_counter()
    fleet_10k = predict_fleet_risk(raw_df, model)
    pred_elapsed = time.perf_counter() - t0
    assert pred_elapsed < 5.0

    fleet_20k = pd.concat([fleet_10k, fleet_10k], ignore_index=True)
    t1 = time.perf_counter()
    res = optimize_maintenance_schedule(
        fleet_df=fleet_20k,
        max_hours=120.0,
        max_concurrent=30,
        min_risk_threshold=0.20,
    )
    milp_elapsed = time.perf_counter() - t1
    assert res.is_optimal
    assert milp_elapsed < 2.0
    print(f"cold_start_model_and_explainer_seconds={cold_start_elapsed:.3f}")
    print(f"prediction_10000_rows_seconds={pred_elapsed:.3f}")
    print(f"milp_20000_rows_seconds={milp_elapsed:.3f}")
