"""Shift Maintenance Scheduler (HiGHS MILP) tab renderer."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.core.constants import OKABE_ITO_SEQUENCE, RISK_THRESHOLDS
from src.core.optimizer import compute_capacity_frontier, optimize_maintenance_schedule
from src.core.predictor import sanitize_df_for_csv


@st.cache_data(ttl=600, max_entries=16, show_spinner=False)
def _cached_capacity_frontier(
    opt_pool_df: pd.DataFrame,
    max_hours: float,
    max_bays: int,
    min_opt_risk: float,
    mandatory_thresh: float | None,
    repair_effectiveness: float,
) -> pd.DataFrame:
    return compute_capacity_frontier(
        fleet_df=opt_pool_df,
        max_hours=max_hours,
        max_concurrent=max_bays,
        min_risk_threshold=min_opt_risk,
        mandatory_critical_threshold=mandatory_thresh,
        repair_effectiveness=repair_effectiveness,
    )


def render_optimize_tab(
    filtered_df: pd.DataFrame,
    fleet_df: pd.DataFrame,
    cost_by_type: dict[str, float],
    hours_by_type: dict[str, float],
    repair_cost_by_type: dict[str, float],
    repair_effectiveness: float,
) -> None:
    """Render shift capacity controls, MILP schedule, economic breakdown, and sensitivity curve."""
    st.subheader("Shift Capacity & Risk Constraints")

    # Show economic breakeven thresholds p* = r_i / (c_i * e_i)
    breakeven_parts = [
        f"Type {t}: **{repair_cost_by_type[t] / (cost_by_type[t] * repair_effectiveness):.1%}**"
        for t in ("L", "M", "H")
    ]
    st.caption(
        "Economic breakeven probability p* = r_i / (c_i · e_i) — "
        + " · ".join(breakeven_parts)
        + ". These are scenario estimates from operator-entered costs and effectiveness; "
        "AI4I probabilities are per-reading failure-state likelihoods, not per-shift hazards."
    )

    opt_c1, opt_c2, opt_c3 = st.columns(3)
    with opt_c1:
        max_hours = st.number_input(
            "Available Technician Hours",
            min_value=1.0,
            max_value=500.0,
            value=24.0,
            step=1.0,
            help="Total technician labor hours available in the upcoming shift.",
        )
    with opt_c2:
        max_bays = st.number_input(
            "Max Concurrent Machines / Bays",
            min_value=1,
            max_value=100,
            value=6,
            step=1,
            help="Maximum number of machines that can be serviced in the shift.",
        )
    with opt_c3:
        min_opt_risk = st.number_input(
            "Optimizer Eligibility Risk Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            help="Minimum failure probability for optional preventive repairs (mandatory criticals bypass this).",
        )

    mandatory_thresh_val = RISK_THRESHOLDS.mandatory
    enforce_critical = st.checkbox(
        f"Mandatory repair for CRITICAL machines (>= {mandatory_thresh_val:.0%} risk)",
        value=False,
        help=(
            f"Evaluated BEFORE the eligibility threshold. All machines >= {mandatory_thresh_val:.0%} "
            "must be scheduled (returns Infeasible if capacity is too low)."
        ),
    )

    # Identify any mandatory critical machines excluded by upstream sidebar filters
    active_types = (
        set(filtered_df["Type"].unique())
        if not filtered_df.empty
        else set(fleet_df["Type"].unique())
    )
    opt_pool_df = fleet_df[fleet_df["Type"].isin(active_types)]
    excluded_mandatory_ids: list[str] = []
    if enforce_critical:
        all_mandatory = fleet_df[fleet_df["Failure_Probability"] >= mandatory_thresh_val]
        visible_ids = set(filtered_df["Product ID"].astype(str))
        excluded_mandatory_ids = [
            str(pid) for pid in all_mandatory["Product ID"].astype(str) if pid not in visible_ids
        ]
        if excluded_mandatory_ids:
            st.warning(
                "Mandatory critical machine(s) excluded by upstream sidebar filters "
                f"(included in MILP from active tiers where applicable): {', '.join(excluded_mandatory_ids)}"
            )

    mandatory_thresh = mandatory_thresh_val if enforce_critical else None

    current_sig = (
        len(opt_pool_df),
        float(max_hours),
        int(max_bays),
        float(min_opt_risk),
        bool(enforce_critical),
        cost_by_type,
        hours_by_type,
        repair_cost_by_type,
        float(repair_effectiveness),
    )

    if st.button(
        "Optimize Shift Schedule", type="primary", help="Solve the HiGHS MILP shift schedule."
    ):
        st.session_state["last_opt_result"] = optimize_maintenance_schedule(
            fleet_df=opt_pool_df,
            max_hours=float(max_hours),
            max_concurrent=int(max_bays),
            min_risk_threshold=float(min_opt_risk),
            mandatory_critical_threshold=mandatory_thresh,
            repair_effectiveness=repair_effectiveness,
            excluded_mandatory_ids=excluded_mandatory_ids,
        )
        st.session_state["last_frontier_df"] = _cached_capacity_frontier(
            opt_pool_df=opt_pool_df,
            max_hours=float(max_hours),
            max_bays=int(max_bays),
            min_opt_risk=float(min_opt_risk),
            mandatory_thresh=mandatory_thresh,
            repair_effectiveness=repair_effectiveness,
        )
        st.session_state["last_opt_sig"] = current_sig

    opt_res = st.session_state.get("last_opt_result")
    if opt_res is None:
        return

    if st.session_state.get("last_opt_sig") != current_sig:
        st.warning(
            "Constraints or filters changed since the last optimization run. "
            "Click **Optimize Shift Schedule** to refresh."
        )

    if opt_res.mandatory_included:
        st.info(
            "Mandatory critical machine(s) included in the optimization model: "
            + ", ".join(opt_res.mandatory_included)
        )
    if opt_res.mandatory_excluded_by_filter:
        st.warning(
            "Mandatory critical machine(s) excluded by upstream filters: "
            + ", ".join(opt_res.mandatory_excluded_by_filter)
        )

    if not opt_res.is_optimal:
        st.error(opt_res.message)
        return

    st.success(opt_res.message)
    if opt_res.dropped_negative_net_benefit_count > 0:
        st.info(
            f"{opt_res.dropped_negative_net_benefit_count} eligible machine(s) with non-positive "
            "net benefit (p_i·c_i·e_i - r_i <= 0) were excluded from optional scheduling."
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Machines Scheduled", f"{opt_res.machines_scheduled}")
    k2.metric("Gross Avoided Cost", f"${opt_res.gross_avoided_cost_usd:,.2f}")
    k3.metric("Repair Cost", f"${opt_res.total_repair_cost_usd:,.2f}")
    k4.metric("Net Benefit", f"${opt_res.net_benefit_usd:,.2f}")
    k5.metric("Shift Utilization", f"{opt_res.utilization_pct:.1f}%")

    if not opt_res.selected_df.empty:
        schedule_cols = [
            "Product ID",
            "Type",
            "Risk_Badge",
            "Failure_Probability",
            "Gross_Avoided_USD",
            "Repair_Cost_USD",
            "Net_Benefit_USD",
            "Repair_Hours",
        ]
        st.dataframe(opt_res.selected_df[schedule_cols], width="stretch", hide_index=True)
        safe_export_df = sanitize_df_for_csv(opt_res.selected_df[schedule_cols])
        csv_bytes = safe_export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Optimal Shift Schedule (CSV)",
            data=csv_bytes,
            file_name="optimal_maintenance_schedule.csv",
            mime="text/csv",
            help="Export the optimal shift repair queue with formula-injection protection.",
        )

    frontier_df = st.session_state.get("last_frontier_df")
    if frontier_df is not None and not frontier_df.empty:
        fig_frontier = px.line(
            frontier_df,
            x="Technician_Hours_Budget",
            y="Net_Benefit_USD",
            markers=True,
            color_discrete_sequence=OKABE_ITO_SEQUENCE,
            title="Capacity Sensitivity: Technician Hours Budget vs. Net Benefit",
            hover_data=["Gross_Avoided_USD", "Repair_Cost_USD", "Machines_Scheduled", "Feasible"],
        )
        fig_frontier.update_layout(margin={"l": 20, "r": 20, "t": 40, "b": 20})
        st.plotly_chart(
            fig_frontier,
            width="stretch",
            alt=(
                "Line chart showing optimal net maintenance benefit across technician hour budgets "
                f"from {frontier_df['Technician_Hours_Budget'].min():.1f}h to "
                f"{frontier_df['Technician_Hours_Budget'].max():.1f}h."
            ),
        )
        with st.expander("View chart data as a table"):
            st.dataframe(frontier_df, width="stretch", hide_index=True)
