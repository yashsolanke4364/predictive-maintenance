"""HiGHS MILP shift maintenance scheduler maximizing net economic benefit."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, milp

from src.core.constants import DEFAULT_REPAIR_EFFECTIVENESS, RISK_THRESHOLDS

BINARY_SOLUTION_THRESHOLD = 0.5


@dataclass(frozen=True)
class OptimizationResult:
    """Structured output from the HiGHS MILP shift maintenance scheduler."""

    status: int
    status_label: str
    is_optimal: bool
    selected_df: pd.DataFrame
    gross_avoided_cost_usd: float
    total_repair_cost_usd: float
    net_benefit_usd: float
    total_hours_used: float
    utilization_pct: float
    machines_scheduled: int
    message: str
    mandatory_included: list[str] = field(default_factory=list)
    mandatory_excluded_by_filter: list[str] = field(default_factory=list)
    dropped_negative_net_benefit_count: int = 0


def _solve_knapsack_milp(  # noqa: PLR0913, PLR0917  # pre-extracted MILP arrays and bounds
    net_benefits: NDArray[np.float64],
    hours: NDArray[np.float64],
    probs: NDArray[np.float64],
    max_hours: float,
    max_concurrent: int,
    mandatory_critical_threshold: float | None,
) -> tuple[int, str, NDArray[np.bool_] | None]:
    """Run HiGHS 0-1 MILP on pre-extracted arrays."""
    n = len(net_benefits)
    c = -net_benefits
    integrality = np.ones(n, dtype=int)

    lb = np.zeros(n, dtype=np.float64)
    ub = np.ones(n, dtype=np.float64)
    if mandatory_critical_threshold is not None:
        mandatory_mask = probs >= mandatory_critical_threshold
        lb[mandatory_mask] = 1.0

    bounds = Bounds(lb=lb, ub=ub)
    a_matrix = np.vstack([hours, np.ones(n, dtype=np.float64)])
    constraints = LinearConstraint(
        A=a_matrix,
        lb=np.array([-np.inf, -np.inf], dtype=np.float64),
        ub=np.array([float(max_hours), float(max_concurrent)], dtype=np.float64),
    )
    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    if res.status == 0 and res.x is not None:
        return 0, str(res.message), np.asarray(res.x > BINARY_SOLUTION_THRESHOLD, dtype=np.bool_)
    return int(res.status), str(res.message), None


def optimize_maintenance_schedule(  # noqa: PLR0913, PLR0917  # public scheduler API parameters
    fleet_df: pd.DataFrame,
    max_hours: float,
    max_concurrent: int,
    min_risk_threshold: float = RISK_THRESHOLDS.moderate,
    mandatory_critical_threshold: float | None = None,
    repair_effectiveness: float = DEFAULT_REPAIR_EFFECTIVENESS,
    excluded_mandatory_ids: list[str] | None = None,
) -> OptimizationResult:
    """Solve a 0-1 knapsack MILP via HiGHS maximizing net economic benefit.

    Objective: maximize sum((p_i * c_i * e_i - r_i) * x_i).
    Mandatory critical machines (p_i >= mandatory_critical_threshold) are always
    included in the candidate set BEFORE applying min_risk_threshold or net-benefit pruning.
    """
    excluded_ids = list(excluded_mandatory_ids or [])

    if max_hours <= 0 or max_concurrent <= 0:
        return OptimizationResult(
            status=2,
            status_label="Infeasible",
            is_optimal=False,
            selected_df=fleet_df.iloc[0:0].copy(),
            gross_avoided_cost_usd=0.0,
            total_repair_cost_usd=0.0,
            net_benefit_usd=0.0,
            total_hours_used=0.0,
            utilization_pct=0.0,
            machines_scheduled=0,
            message=(
                "Infeasible constraints: Technician Hours and Max Concurrent Bays "
                "must both be greater than 0."
            ),
            mandatory_excluded_by_filter=excluded_ids,
        )

    working_df = fleet_df.copy()
    if "Repair_Cost_USD" not in working_df.columns:
        working_df["Repair_Cost_USD"] = 0.0
    if "Gross_Avoided_USD" not in working_df.columns:
        working_df["Gross_Avoided_USD"] = (
            working_df["Failure_Probability"]
            * working_df["Failure_Cost_USD"]
            * float(repair_effectiveness)
        )
    if "Net_Benefit_USD" not in working_df.columns:
        working_df["Net_Benefit_USD"] = (
            working_df["Gross_Avoided_USD"] - working_df["Repair_Cost_USD"]
        )

    is_mandatory = (
        working_df["Failure_Probability"] >= mandatory_critical_threshold
        if mandatory_critical_threshold is not None
        else pd.Series(False, index=working_df.index)
    )
    mandatory_included = working_df.loc[is_mandatory, "Product ID"].astype(str).tolist()

    risk_eligible = working_df["Failure_Probability"] >= min_risk_threshold
    positive_net = working_df["Net_Benefit_USD"] > 0.0
    dropped_neg_count = int((risk_eligible & ~is_mandatory & ~positive_net).sum())

    # Mandatory critical machines are ALWAYS included regardless of min_risk_threshold or net_benefit
    candidate_mask = (risk_eligible & positive_net) | is_mandatory
    candidates = working_df[candidate_mask].copy()

    if candidates.empty:
        return OptimizationResult(
            status=0,
            status_label="Optimal (No Candidates)",
            is_optimal=True,
            selected_df=candidates,
            gross_avoided_cost_usd=0.0,
            total_repair_cost_usd=0.0,
            net_benefit_usd=0.0,
            total_hours_used=0.0,
            utilization_pct=0.0,
            machines_scheduled=0,
            message=(
                f"No machines meet the minimum risk threshold ({min_risk_threshold:.0%}) "
                "with positive net benefit."
            ),
            mandatory_included=mandatory_included,
            mandatory_excluded_by_filter=excluded_ids,
            dropped_negative_net_benefit_count=dropped_neg_count,
        )

    probs = candidates["Failure_Probability"].to_numpy(dtype=np.float64)
    net_benefits = candidates["Net_Benefit_USD"].to_numpy(dtype=np.float64)
    hours = candidates["Repair_Hours"].to_numpy(dtype=np.float64)

    status, msg, chosen_mask = _solve_knapsack_milp(
        net_benefits=net_benefits,
        hours=hours,
        probs=probs,
        max_hours=max_hours,
        max_concurrent=max_concurrent,
        mandatory_critical_threshold=mandatory_critical_threshold,
    )

    if status == 0 and chosen_mask is not None:
        selected = candidates[chosen_mask].copy().sort_values(by="Net_Benefit_USD", ascending=False)
        hours_used = float(selected["Repair_Hours"].sum())
        gross_avoided = float(selected["Gross_Avoided_USD"].sum())
        repair_cost = float(selected["Repair_Cost_USD"].sum())
        net_benefit = float(selected["Net_Benefit_USD"].sum())
        util = round((hours_used / float(max_hours)) * 100.0, 1)
        return OptimizationResult(
            status=0,
            status_label="Optimal",
            is_optimal=True,
            selected_df=selected,
            gross_avoided_cost_usd=round(gross_avoided, 2),
            total_repair_cost_usd=round(repair_cost, 2),
            net_benefit_usd=round(net_benefit, 2),
            total_hours_used=round(hours_used, 2),
            utilization_pct=util,
            machines_scheduled=len(selected),
            message=(
                f"Optimal schedule found: {len(selected)} machine(s) scheduled, "
                f"${net_benefit:,.2f} net benefit "
                f"(${gross_avoided:,.2f} gross avoided - ${repair_cost:,.2f} repair cost)."
            ),
            mandatory_included=mandatory_included,
            mandatory_excluded_by_filter=excluded_ids,
            dropped_negative_net_benefit_count=dropped_neg_count,
        )

    if status == 2:  # noqa: PLR2004
        return OptimizationResult(
            status=2,
            status_label="Infeasible",
            is_optimal=False,
            selected_df=candidates.iloc[0:0].copy(),
            gross_avoided_cost_usd=0.0,
            total_repair_cost_usd=0.0,
            net_benefit_usd=0.0,
            total_hours_used=0.0,
            utilization_pct=0.0,
            machines_scheduled=0,
            message=(
                f"INFEASIBLE (Solver status 2): {len(mandatory_included)} mandatory critical "
                f"machine(s) exceed Technician Hours ({max_hours}h) or Max Concurrent Bays ({max_concurrent}). "
                "Increase hours/bays or disable the mandatory critical constraint."
            ),
            mandatory_included=mandatory_included,
            mandatory_excluded_by_filter=excluded_ids,
            dropped_negative_net_benefit_count=dropped_neg_count,
        )

    return OptimizationResult(
        status=status,
        status_label=f"Solver Status {status}",
        is_optimal=False,
        selected_df=candidates.iloc[0:0].copy(),
        gross_avoided_cost_usd=0.0,
        total_repair_cost_usd=0.0,
        net_benefit_usd=0.0,
        total_hours_used=0.0,
        utilization_pct=0.0,
        machines_scheduled=0,
        message=f"Optimization did not converge cleanly: {msg}",
        mandatory_included=mandatory_included,
        mandatory_excluded_by_filter=excluded_ids,
        dropped_negative_net_benefit_count=dropped_neg_count,
    )


def compute_capacity_frontier(  # noqa: PLR0913, PLR0917  # public sensitivity sweep API parameters
    fleet_df: pd.DataFrame,
    max_hours: float,
    max_concurrent: int,
    min_risk_threshold: float = RISK_THRESHOLDS.moderate,
    mandatory_critical_threshold: float | None = None,
    repair_effectiveness: float = DEFAULT_REPAIR_EFFECTIVENESS,
    steps: int = 8,
) -> pd.DataFrame:
    """Sweep technician hour budgets under identical constraints to plot capacity sensitivity."""
    working_df = fleet_df.copy()
    if "Repair_Cost_USD" not in working_df.columns:
        working_df["Repair_Cost_USD"] = 0.0
    if "Gross_Avoided_USD" not in working_df.columns:
        working_df["Gross_Avoided_USD"] = (
            working_df["Failure_Probability"]
            * working_df["Failure_Cost_USD"]
            * float(repair_effectiveness)
        )
    if "Net_Benefit_USD" not in working_df.columns:
        working_df["Net_Benefit_USD"] = (
            working_df["Gross_Avoided_USD"] - working_df["Repair_Cost_USD"]
        )

    is_mandatory = (
        working_df["Failure_Probability"] >= mandatory_critical_threshold
        if mandatory_critical_threshold is not None
        else pd.Series(False, index=working_df.index)
    )
    candidate_mask = (
        (working_df["Failure_Probability"] >= min_risk_threshold)
        & (working_df["Net_Benefit_USD"] > 0.0)
    ) | is_mandatory
    candidates = working_df[candidate_mask]

    upper = max(max_hours * 1.5, max_hours + 8.0)
    budgets = np.linspace(max(2.0, max_hours * 0.25), upper, steps)
    rows: list[dict[str, float | int | bool]] = []

    if candidates.empty:
        for budget in budgets:
            rows.append(
                {
                    "Technician_Hours_Budget": round(float(budget), 1),
                    "Net_Benefit_USD": 0.0,
                    "Gross_Avoided_USD": 0.0,
                    "Repair_Cost_USD": 0.0,
                    "Machines_Scheduled": 0,
                    "Feasible": True,
                }
            )
        return pd.DataFrame(rows)

    probs = candidates["Failure_Probability"].to_numpy(dtype=np.float64)
    net_benefits = candidates["Net_Benefit_USD"].to_numpy(dtype=np.float64)
    gross_avoided = candidates["Gross_Avoided_USD"].to_numpy(dtype=np.float64)
    repair_costs = candidates["Repair_Cost_USD"].to_numpy(dtype=np.float64)
    hours = candidates["Repair_Hours"].to_numpy(dtype=np.float64)

    for budget in budgets:
        b_val = round(float(budget), 1)
        status, _, chosen = _solve_knapsack_milp(
            net_benefits=net_benefits,
            hours=hours,
            probs=probs,
            max_hours=b_val,
            max_concurrent=max_concurrent,
            mandatory_critical_threshold=mandatory_critical_threshold,
        )
        if status == 0 and chosen is not None:
            rows.append(
                {
                    "Technician_Hours_Budget": b_val,
                    "Net_Benefit_USD": round(float(net_benefits[chosen].sum()), 2),
                    "Gross_Avoided_USD": round(float(gross_avoided[chosen].sum()), 2),
                    "Repair_Cost_USD": round(float(repair_costs[chosen].sum()), 2),
                    "Machines_Scheduled": int(chosen.sum()),
                    "Feasible": True,
                }
            )
        else:
            rows.append(
                {
                    "Technician_Hours_Budget": b_val,
                    "Net_Benefit_USD": 0.0,
                    "Gross_Avoided_USD": 0.0,
                    "Repair_Cost_USD": 0.0,
                    "Machines_Scheduled": 0,
                    "Feasible": False,
                }
            )
    return pd.DataFrame(rows)
