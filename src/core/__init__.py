"""Core domain modules for prediction, explainability, and MILP optimization."""

from __future__ import annotations

from src.core.constants import (
    COST_BY_TYPE,
    DEFAULT_REPAIR_EFFECTIVENESS,
    MAX_TELEMETRY_COLUMNS,
    MAX_TELEMETRY_ROWS,
    MAX_UPLOAD_BYTES,
    OKABE_ITO_INCREASE,
    OKABE_ITO_REDUCE,
    OKABE_ITO_SEQUENCE,
    REPAIR_COST_BY_TYPE,
    REPAIR_HOURS_BY_TYPE,
    RISK_THRESHOLDS,
)
from src.core.explainer import MachineExplanation, build_explainer, explain_machine
from src.core.optimizer import (
    OptimizationResult,
    compute_capacity_frontier,
    optimize_maintenance_schedule,
)
from src.core.predictor import (
    FEATURE_COLUMNS,
    REQUIRED_SENSOR_COLUMNS,
    CalibratedLGBM,
    assign_risk_badge,
    load_model,
    predict_fleet_risk,
    predict_fleet_with_features,
    sanitize_df_for_csv,
    train_and_save_model,
    validate_telemetry_df,
)

__all__ = [
    "COST_BY_TYPE",
    "DEFAULT_REPAIR_EFFECTIVENESS",
    "FEATURE_COLUMNS",
    "MAX_TELEMETRY_COLUMNS",
    "MAX_TELEMETRY_ROWS",
    "MAX_UPLOAD_BYTES",
    "OKABE_ITO_INCREASE",
    "OKABE_ITO_REDUCE",
    "OKABE_ITO_SEQUENCE",
    "REPAIR_COST_BY_TYPE",
    "REPAIR_HOURS_BY_TYPE",
    "REQUIRED_SENSOR_COLUMNS",
    "RISK_THRESHOLDS",
    "CalibratedLGBM",
    "MachineExplanation",
    "OptimizationResult",
    "assign_risk_badge",
    "build_explainer",
    "compute_capacity_frontier",
    "explain_machine",
    "load_model",
    "optimize_maintenance_schedule",
    "predict_fleet_risk",
    "predict_fleet_with_features",
    "sanitize_df_for_csv",
    "train_and_save_model",
    "validate_telemetry_df",
]
