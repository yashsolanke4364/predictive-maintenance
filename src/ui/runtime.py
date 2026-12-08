"""Cached model, sample-data, and inference resources for the Streamlit app."""

from __future__ import annotations

import json

import pandas as pd
import shap
import streamlit as st

from src.core.explainer import build_explainer
from src.core.predictor import (
    DEFAULT_DATA_PATH,
    DEFAULT_METRICS_PATH,
    CalibratedLGBM,
    load_model,
    predict_fleet_with_features,
)


@st.cache_resource
def get_model_and_explainer() -> tuple[CalibratedLGBM, shap.TreeExplainer]:
    """Load calibrated model and SHAP explainer once per server process."""
    model = load_model()
    explainer = build_explainer(model)
    return model, explainer


@st.cache_data(ttl=3600, max_entries=8)
def load_sample_batch(sample_size: int = 250) -> pd.DataFrame:
    """Load a balanced sample batch from AI4I 2020."""
    df = pd.read_csv(DEFAULT_DATA_PATH)
    if len(df) <= sample_size:
        return df
    failed = df[df["Machine failure"] == 1].head(25)
    healthy = df[df["Machine failure"] == 0].head(sample_size - len(failed))
    return pd.concat([failed, healthy], ignore_index=True)


@st.cache_data(ttl=3600, max_entries=4, show_spinner=False)
def predict_fleet_cached(
    raw_df: pd.DataFrame,
    _model: CalibratedLGBM,
    cost_by_type: dict[str, float],
    hours_by_type: dict[str, float],
    repair_cost_by_type: dict[str, float],
    repair_effectiveness: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run cached fleet inference and feature engineering."""
    return predict_fleet_with_features(
        df=raw_df,
        model=_model,
        cost_by_type=cost_by_type,
        hours_by_type=hours_by_type,
        repair_cost_by_type=repair_cost_by_type,
        repair_effectiveness=repair_effectiveness,
    )


@st.cache_data(ttl=3600, max_entries=2)
def load_metrics_summary() -> dict[str, object]:
    """Load persisted model validation and calibration metrics."""
    if DEFAULT_METRICS_PATH.exists():
        data: dict[str, object] = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
        return data
    return {}
