"""Fleet Risk Monitor tab renderer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.core.constants import OKABE_ITO_SEQUENCE, RISK_THRESHOLDS


def render_monitor_tab(filtered_df: pd.DataFrame) -> None:
    """Render fleet KPI metrics, risk distribution histogram, and interactive table."""
    high_thresh = RISK_THRESHOLDS.high
    crit_thresh = RISK_THRESHOLDS.critical
    high_risk_count = int((filtered_df["Failure_Probability"] >= high_thresh).sum())
    critical_count = int((filtered_df["Failure_Probability"] >= crit_thresh).sum())
    ood_count = int(filtered_df["Outside_Training_Support"].sum()) if not filtered_df.empty else 0
    total_exposure = float(filtered_df["Expected_Loss_USD"].sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Machines Monitored", f"{len(filtered_df)}")
    col2.metric(f"High-Risk (>={high_thresh:.0%})", f"{high_risk_count}")
    col3.metric(f"Critical (>={crit_thresh:.0%})", f"{critical_count}")
    col4.metric("Gross Failure Exposure", f"${total_exposure:,.2f}")

    if ood_count > 0:
        st.warning(
            f"⚠ {ood_count} machine(s) fall outside 1st-99th training percentiles or have "
            "Process temperature < Air temperature. Predictions are flagged in the table."
        )

    if filtered_df.empty:
        st.warning("No machines match the current sidebar filters.")
        return

    fig_hist = px.histogram(
        filtered_df,
        x="Failure_Probability",
        color="Type",
        nbins=20,
        title="Fleet Failure Probability Distribution",
        color_discrete_sequence=OKABE_ITO_SEQUENCE,
        labels={"Failure_Probability": "Calibrated Failure Probability"},
    )
    fig_hist.update_layout(margin={"l": 20, "r": 20, "t": 40, "b": 20})
    st.plotly_chart(
        fig_hist,
        width="stretch",
        alt=(
            f"Histogram of calibrated failure probabilities across {len(filtered_df)} machines "
            f"grouped by quality tier; {high_risk_count} machines exceed {high_thresh:.0%} risk."
        ),
    )

    with st.expander("View chart data as a table"):
        counts, edges = np.histogram(filtered_df["Failure_Probability"], bins=10, range=(0.0, 1.0))
        bin_df = pd.DataFrame(
            {
                "Probability_Bin": [
                    f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(len(counts))
                ],
                "Machine_Count": counts,
            }
        )
        st.dataframe(bin_df, width="stretch", hide_index=True)

    display_cols = [
        "Product ID",
        "Type",
        "Risk_Badge",
        "Failure_Probability",
        "Net_Benefit_USD",
        "Repair_Hours",
        "Support_Flag",
        "Tool wear [min]",
        "Torque [Nm]",
        "Rotational speed [rpm]",
    ]
    st.caption("Select a row below to inspect its SHAP diagnostics in Tab 2.")
    event = st.dataframe(
        filtered_df[display_cols],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    selected_rows = event.selection.get("rows", []) if hasattr(event, "selection") else []
    if selected_rows:
        row_idx = int(selected_rows[0])
        if 0 <= row_idx < len(filtered_df):
            st.session_state["selected_machine_id"] = str(filtered_df.iloc[row_idx]["Product ID"])
