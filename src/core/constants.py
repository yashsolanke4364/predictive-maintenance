"""Centralized domain constants, risk thresholds, and economic defaults."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskThresholds:
    """Risk classification thresholds for triage display and mandatory scheduling."""

    critical: float = 0.75
    high: float = 0.45
    moderate: float = 0.20
    mandatory: float = 0.85


RISK_THRESHOLDS = RiskThresholds()

COST_BY_TYPE: dict[str, float] = {"L": 1500.0, "M": 2800.0, "H": 4500.0}
REPAIR_HOURS_BY_TYPE: dict[str, float] = {"L": 2.0, "M": 3.5, "H": 5.0}
REPAIR_COST_BY_TYPE: dict[str, float] = {"L": 250.0, "M": 450.0, "H": 750.0}
DEFAULT_REPAIR_EFFECTIVENESS: float = 0.90

MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024
MAX_TELEMETRY_ROWS: int = 50_000
MAX_TELEMETRY_COLUMNS: int = 64

# Okabe-Ito colorblind-safe palette
OKABE_ITO_INCREASE: str = "#D55E00"
OKABE_ITO_REDUCE: str = "#0072B2"
OKABE_ITO_SEQUENCE: list[str] = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
]
