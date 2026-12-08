"""SHAP TreeExplainer attribution with exact Platt-calibrated log-odds scaling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from numpy.typing import NDArray

from src.core.predictor import FEATURE_COLUMNS, CalibratedLGBM


@dataclass(frozen=True)
class FeatureContribution:
    """Single-feature SHAP attribution on both raw and calibrated log-odds scales."""

    feature: str
    value: float
    raw_shap_value: float
    calibrated_shap_value: float
    direction: str


@dataclass(frozen=True)
class MachineExplanation:
    """Structured SHAP explanation for a single machine prediction."""

    raw_base_value: float
    calibrated_base_value: float
    contributions: list[FeatureContribution]
    top_drivers: list[FeatureContribution]
    summary: str


def build_explainer(model: CalibratedLGBM) -> shap.TreeExplainer:
    """Create a SHAP TreeExplainer for the underlying LightGBM booster."""
    return shap.TreeExplainer(model.booster)


def _extract_positive_class_shap(raw_values: object) -> NDArray[np.float64]:
    """Normalize SHAP output shapes across LightGBM/SHAP versions for binary class 1."""
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[1], dtype=np.float64)
    else:
        arr = np.asarray(raw_values, dtype=np.float64)
        if arr.ndim == 3:  # noqa: PLR2004
            arr = arr[:, :, 1]
    return np.asarray(arr[0], dtype=np.float64)


def explain_machine(
    explainer: shap.TreeExplainer,
    features_row: pd.DataFrame,
    calibrator_coef: float,
    calibrator_intercept: float,
    top_k: int = 3,
) -> MachineExplanation:
    """Compute exact Platt-calibrated SHAP values and a concise maintenance insight.

    ``calibrator_coef`` and ``calibrator_intercept`` are deliberately required rather than
    defaulted to the identity transform (1.0, 0.0). Defaulting them would let a caller silently
    receive attributions on the *uncalibrated* booster scale, which do not sum to the calibrated
    probability shown in the UI -- the exact defect this scaling exists to fix. Pass
    ``model.calibrator_coef`` and ``model.calibrator_intercept`` from the loaded
    :class:`~src.core.predictor.CalibratedLGBM`.
    """
    if len(features_row) != 1:
        raise ValueError("explain_machine expects a single-row DataFrame.")

    ordered = features_row[FEATURE_COLUMNS]
    shap_explanation = explainer(ordered)
    shap_vec = _extract_positive_class_shap(shap_explanation.values)

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        raw_base = float(np.asarray(expected, dtype=np.float64).ravel()[-1])
    else:
        raw_base = float(expected)

    calibrated_base = calibrator_coef * raw_base + calibrator_intercept

    contributions: list[FeatureContribution] = []
    for feat, val, s_val in zip(
        FEATURE_COLUMNS, ordered.iloc[0].to_numpy(dtype=np.float64), shap_vec, strict=True
    ):
        cal_s = float(calibrator_coef * float(s_val))
        direction = "increases risk" if cal_s >= 0.0 else "reduces risk"
        contributions.append(
            FeatureContribution(
                feature=feat,
                value=round(float(val), 3),
                raw_shap_value=float(s_val),
                calibrated_shap_value=cal_s,
                direction=direction,
            )
        )

    contributions.sort(key=lambda c: abs(c.calibrated_shap_value), reverse=True)
    top_drivers = contributions[:top_k]

    driver_phrases = [f"{d.feature} ({d.value:g}, {d.direction})" for d in top_drivers]
    summary = "Primary calibrated risk drivers: " + "; ".join(driver_phrases) + "."

    return MachineExplanation(
        raw_base_value=raw_base,
        calibrated_base_value=calibrated_base,
        contributions=contributions,
        top_drivers=top_drivers,
        summary=summary,
    )
