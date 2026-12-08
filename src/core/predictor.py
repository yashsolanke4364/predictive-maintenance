"""Telemetry validation, feature engineering, calibrated LightGBM inference, and CSV sanitization."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.core.constants import (
    COST_BY_TYPE,
    DEFAULT_REPAIR_EFFECTIVENESS,
    MAX_TELEMETRY_COLUMNS,
    MAX_TELEMETRY_ROWS,
    REPAIR_COST_BY_TYPE,
    REPAIR_HOURS_BY_TYPE,
    RISK_THRESHOLDS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "lgbm_failure.joblib"
DEFAULT_SHA_PATH = PROJECT_ROOT / "models" / "lgbm_failure.sha256"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"

SCHEMA_VERSION = 2

REQUIRED_SENSOR_COLUMNS: list[str] = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "Air temperature [K]": (200.0, 450.0),
    "Process temperature [K]": (200.0, 500.0),
    "Rotational speed [rpm]": (0.0, 10000.0),
    "Torque [Nm]": (0.0, 500.0),
    "Tool wear [min]": (0.0, 1000.0),
}

FEATURE_COLUMNS: list[str] = [
    "Type_Encoded",
    "Air_Temperature_K",
    "Process_Temperature_K",
    "Rotational_Speed_RPM",
    "Torque_Nm",
    "Tool_Wear_Min",
    "Temp_Delta_K",
    "Power_W",
    "Wear_Torque_Nm_min",
]

TYPE_MAPPING: dict[str, int] = {"L": 0, "M": 1, "H": 2}
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
PREDICTION_THRESHOLD = 0.5


@dataclass(frozen=True)
class CalibratedLGBM:
    """LightGBM booster paired with Platt scaling parameters for calibrated probabilities."""

    booster: lgb.Booster
    calibrator_coef: float
    calibrator_intercept: float
    features: list[str]
    feature_support: dict[str, tuple[float, float]]

    def predict_raw_logits(self, features_df: pd.DataFrame) -> NDArray[np.float64]:
        """Compute raw uncalibrated log-odds from the LightGBM booster."""
        raw_probs = np.asarray(self.booster.predict(features_df[self.features]), dtype=np.float64)
        clipped = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)
        return np.asarray(np.log(clipped / (1.0 - clipped)), dtype=np.float64)

    def predict_proba(self, features_df: pd.DataFrame) -> NDArray[np.float64]:
        """Compute Platt-calibrated 2-class probabilities [[p0, p1], ...]."""
        raw_logits = self.predict_raw_logits(features_df)
        cal_logits = self.calibrator_coef * raw_logits + self.calibrator_intercept
        p1 = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -50.0, 50.0)))
        p0 = 1.0 - p1
        return np.asarray(np.column_stack([p0, p1]), dtype=np.float64)


def _compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_calibration_metrics(
    y_true: NDArray[np.int64], probs: NDArray[np.float64], n_bins: int = 10
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute Expected Calibration Error (ECE) and reliability curve bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve: list[dict[str, float | int]] = []
    n_total = len(y_true)
    for idx in range(n_bins):
        low, high = float(bins[idx]), float(bins[idx + 1])
        mask = (probs >= low) & (probs <= high if idx == n_bins - 1 else probs < high)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(probs[mask].mean())
        frac_pos = float(y_true[mask].mean())
        ece += (count / n_total) * abs(frac_pos - mean_pred)
        curve.append(
            {
                "bin_low": round(low, 2),
                "bin_high": round(high, 2),
                "mean_pred": round(mean_pred, 4),
                "frac_pos": round(frac_pos, 4),
                "count": count,
            }
        )
    return round(float(ece), 4), curve


def validate_telemetry_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate shape limits, column uniqueness, schema, types, and physical bounds."""
    if df.empty:
        raise ValueError("Input telemetry dataset is empty.")
    if len(df.columns) > MAX_TELEMETRY_COLUMNS:
        raise ValueError(
            f"Dataset has {len(df.columns)} columns, exceeding the {MAX_TELEMETRY_COLUMNS}-column cap."
        )
    if len(df) > MAX_TELEMETRY_ROWS:
        raise ValueError(
            f"Dataset has {len(df):,} rows, exceeding the {MAX_TELEMETRY_ROWS:,}-row cap."
        )
    if df.columns.duplicated().any():
        raise ValueError("Dataset contains duplicated column names.")

    missing = [col for col in REQUIRED_SENSOR_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required telemetry columns: {', '.join(missing)}")

    cleaned = df.copy()
    cleaned["Type"] = cleaned["Type"].astype(str).str.strip().str.upper()
    invalid_types = set(cleaned["Type"].unique()) - set(TYPE_MAPPING.keys())
    if invalid_types:
        raise ValueError(
            f"Invalid machine Type values: {sorted(invalid_types)}. Expected L, M, or H."
        )

    for col, (low, high) in NUMERIC_BOUNDS.items():
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[col].isna().any() or not np.isfinite(cleaned[col]).all():
            raise ValueError(f"Column '{col}' contains non-numeric, NaN, or infinite values.")
        if (cleaned[col] < low).any() or (cleaned[col] > high).any():
            raise ValueError(f"Column '{col}' has values outside physical bounds [{low}, {high}].")

    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic domain features for LightGBM inference and SHAP."""
    features = pd.DataFrame(index=df.index)
    features["Type_Encoded"] = df["Type"].map(TYPE_MAPPING).astype(int)
    features["Air_Temperature_K"] = df["Air temperature [K]"].astype(float)
    features["Process_Temperature_K"] = df["Process temperature [K]"].astype(float)
    features["Rotational_Speed_RPM"] = df["Rotational speed [rpm]"].astype(float)
    features["Torque_Nm"] = df["Torque [Nm]"].astype(float)
    features["Tool_Wear_Min"] = df["Tool wear [min]"].astype(float)
    features["Temp_Delta_K"] = features["Process_Temperature_K"] - features["Air_Temperature_K"]
    features["Power_W"] = (
        features["Torque_Nm"] * features["Rotational_Speed_RPM"] * (2.0 * math.pi / 60.0)
    )
    features["Wear_Torque_Nm_min"] = features["Tool_Wear_Min"] * features["Torque_Nm"]
    return features[FEATURE_COLUMNS]


def train_and_save_model(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    sha_path: Path | None = None,
) -> dict[str, object]:
    """Train LightGBM failure classifier with Platt calibration and persist portable artifact."""
    resolved_sha_path = sha_path or model_path.with_suffix(".sha256")
    raw_df = pd.read_csv(data_path)
    if "Machine failure" not in raw_df.columns:
        raise ValueError("Training dataset must include 'Machine failure' target column.")

    validated = validate_telemetry_df(raw_df)
    features_all = engineer_features(validated)
    target_all = raw_df["Machine failure"].astype(int)

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        features_all, target_all, test_size=0.2, random_state=42, stratify=target_all
    )
    x_train, x_cal, y_train, y_cal = train_test_split(
        x_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )

    base_model = lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=5000,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    base_model.fit(x_train, y_train)

    cal_raw = np.asarray(base_model.predict_proba(x_cal), dtype=np.float64)[:, 1]
    cal_clipped = np.clip(cal_raw, 1e-6, 1.0 - 1e-6)
    cal_logits = np.log(cal_clipped / (1.0 - cal_clipped)).reshape(-1, 1)
    calibrator = LogisticRegression(random_state=42)
    calibrator.fit(cal_logits, y_cal)

    feature_support: dict[str, tuple[float, float]] = {
        col: (
            round(float(np.quantile(x_train[col], 0.01)), 4),
            round(float(np.quantile(x_train[col], 0.99)), 4),
        )
        for col in FEATURE_COLUMNS
        if col != "Type_Encoded"
    }

    coef = float(calibrator.coef_[0][0])
    intercept = float(calibrator.intercept_[0])
    booster_str: str = base_model.booster_.model_to_string()

    artifact: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "booster": booster_str,
        "calibrator_coef": coef,
        "calibrator_intercept": intercept,
        "features": FEATURE_COLUMNS,
        "feature_support": feature_support,
        "trained_at": datetime.now(UTC).isoformat(),
        "lib_versions": {"lightgbm": lgb.__version__, "joblib": joblib.__version__},
    }

    model = CalibratedLGBM(
        booster=lgb.Booster(model_str=booster_str),
        calibrator_coef=coef,
        calibrator_intercept=intercept,
        features=FEATURE_COLUMNS,
        feature_support=feature_support,
    )

    probs = model.predict_proba(x_test)[:, 1]
    preds = (probs >= PREDICTION_THRESHOLD).astype(int)
    ece, reliability_curve = _compute_calibration_metrics(y_test.to_numpy(dtype=np.int64), probs)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path, compress=3)
    model_sha256 = _compute_sha256(model_path)
    resolved_sha_path.write_text(model_sha256, encoding="utf-8")

    metrics: dict[str, object] = {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "ece": ece,
        "f1_at_0_5": round(float(f1_score(y_test, preds)), 4),
        "train_rows": len(x_train),
        "cal_rows": len(x_cal),
        "test_rows": len(x_test),
        "positive_rate": round(float(target_all.mean()), 4),
        "features": FEATURE_COLUMNS,
        "model_sha256": model_sha256,
        "reliability_curve": reliability_curve,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    sha_path: Path | None = None,
) -> CalibratedLGBM:
    """Load persisted model dict after verifying SHA-256 integrity and schema version."""
    resolved_sha_path = sha_path or model_path.with_suffix(".sha256")
    if not model_path.exists():
        if not DEFAULT_DATA_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path} and default dataset missing at {DEFAULT_DATA_PATH}."
            )
        train_and_save_model(DEFAULT_DATA_PATH, model_path, metrics_path, resolved_sha_path)

    if not resolved_sha_path.exists():
        raise ValueError(
            f"Model artifact digest is missing at {resolved_sha_path}. "
            "Refusing to unpickle an unverified artifact."
        )
    expected_sha = resolved_sha_path.read_text(encoding="utf-8").strip()
    if _compute_sha256(model_path) != expected_sha:
        raise ValueError(
            "Model artifact SHA-256 mismatch. Refusing to unpickle untrusted artifact."
        )

    loaded = joblib.load(model_path)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected dict model artifact, got {type(loaded).__name__}.")
    if loaded.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported model schema_version {loaded.get('schema_version')}; expected {SCHEMA_VERSION}."
        )

    booster_str = str(loaded["booster"])
    raw_support = loaded.get("feature_support", {})
    support: dict[str, tuple[float, float]] = {
        str(k): (float(v[0]), float(v[1])) for k, v in dict(raw_support).items()
    }
    return CalibratedLGBM(
        booster=lgb.Booster(model_str=booster_str),
        calibrator_coef=float(loaded["calibrator_coef"]),
        calibrator_intercept=float(loaded["calibrator_intercept"]),
        features=[str(f) for f in list(loaded["features"])],
        feature_support=support,
    )


def assign_risk_badge(prob: float) -> str:
    """Return an accessible text + icon badge so risk never relies on color alone."""
    if prob >= RISK_THRESHOLDS.critical:
        return "🔴 CRITICAL"
    if prob >= RISK_THRESHOLDS.high:
        return "🟠 HIGH"
    if prob >= RISK_THRESHOLDS.moderate:
        return "🟡 MODERATE"
    return "🟢 LOW"


def _deduplicate_ids(raw_ids: pd.Series[str]) -> list[str]:
    """Leave unique IDs byte-identical and suffix only members of duplicate groups."""
    str_ids = raw_ids.astype(str)
    counts = str_ids.groupby(str_ids).transform("count")
    cum = str_ids.groupby(str_ids).cumcount() + 1
    return [
        pid if int(cnt) == 1 else f"{pid}#{int(idx)}"
        for pid, cnt, idx in zip(str_ids, counts, cum, strict=True)
    ]


def _check_out_of_distribution(
    features_df: pd.DataFrame, feature_support: dict[str, tuple[float, float]]
) -> pd.Series[bool]:
    """Flag rows outside 1st-99th training quantiles or with Process T < Air T."""
    ood_mask = features_df["Temp_Delta_K"] < 0.0
    for col, (low, high) in feature_support.items():
        if col in features_df.columns:
            ood_mask = ood_mask | (features_df[col] < low) | (features_df[col] > high)
    return ood_mask


def predict_fleet_with_features(  # noqa: PLR0913, PLR0917  # explicit economic override dicts
    df: pd.DataFrame,
    model: CalibratedLGBM,
    cost_by_type: dict[str, float] | None = None,
    hours_by_type: dict[str, float] | None = None,
    repair_cost_by_type: dict[str, float] | None = None,
    repair_effectiveness: float = DEFAULT_REPAIR_EFFECTIVENESS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate telemetry, run calibrated inference, flag OOD rows, and return engineered features."""
    validated = validate_telemetry_df(df)
    features_df = engineer_features(validated)
    probs = np.clip(model.predict_proba(features_df)[:, 1], 0.0, 1.0)

    costs = cost_by_type or COST_BY_TYPE
    hours = hours_by_type or REPAIR_HOURS_BY_TYPE
    rep_costs = repair_cost_by_type or REPAIR_COST_BY_TYPE

    result = validated.copy()
    if "Product ID" not in result.columns:
        result["Product ID"] = [f"M-{idx:04d}" for idx in range(len(result))]
    elif result["Product ID"].duplicated().any():
        result["Product ID"] = _deduplicate_ids(result["Product ID"].astype(str))

    ood_mask = _check_out_of_distribution(features_df, model.feature_support)

    result["Failure_Probability"] = np.round(probs, 6)
    result["Risk_Badge"] = [assign_risk_badge(float(p)) for p in probs]
    result["Outside_Training_Support"] = ood_mask.to_numpy(dtype=bool)
    result["Support_Flag"] = ["⚠ Outside training support" if flag else "OK" for flag in ood_mask]
    result["Failure_Cost_USD"] = result["Type"].map(costs).astype(float)
    result["Repair_Hours"] = result["Type"].map(hours).astype(float)
    result["Repair_Cost_USD"] = result["Type"].map(rep_costs).astype(float)
    result["Gross_Avoided_USD"] = np.round(
        result["Failure_Probability"] * result["Failure_Cost_USD"] * float(repair_effectiveness),
        2,
    )
    result["Net_Benefit_USD"] = np.round(
        result["Gross_Avoided_USD"] - result["Repair_Cost_USD"],
        2,
    )
    result["Expected_Loss_USD"] = np.round(
        result["Failure_Probability"] * result["Failure_Cost_USD"], 2
    )
    return result, features_df


def predict_fleet_risk(  # noqa: PLR0913, PLR0917  # explicit economic override dicts
    df: pd.DataFrame,
    model: CalibratedLGBM,
    cost_by_type: dict[str, float] | None = None,
    hours_by_type: dict[str, float] | None = None,
    repair_cost_by_type: dict[str, float] | None = None,
    repair_effectiveness: float = DEFAULT_REPAIR_EFFECTIVENESS,
) -> pd.DataFrame:
    """Validate telemetry, run calibrated risk inference, and compute economic metadata."""
    fleet_df, _ = predict_fleet_with_features(
        df=df,
        model=model,
        cost_by_type=cost_by_type,
        hours_by_type=hours_by_type,
        repair_cost_by_type=repair_cost_by_type,
        repair_effectiveness=repair_effectiveness,
    )
    return fleet_df


def _is_numeric_string(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def sanitize_df_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralize spreadsheet formula-injection prefixes while preserving nulls and negative numbers."""
    safe_df = df.copy()
    for col in safe_df.select_dtypes(include=["object", "string"]).columns:
        safe_df[col] = safe_df[col].apply(
            lambda v: (
                f"'{v}"
                if isinstance(v, str)
                and v.startswith(FORMULA_PREFIXES)
                and not _is_numeric_string(v)
                else v
            )
        )
    return safe_df
