"""Streamlit entrypoint wiring core intelligence modules and UI tabs."""

from __future__ import annotations

import streamlit as st

from src.ui.explain import render_explain_tab
from src.ui.monitor import render_monitor_tab
from src.ui.optimize import render_optimize_tab
from src.ui.runtime import (
    get_model_and_explainer,
    load_metrics_summary,
    load_sample_batch,
    predict_fleet_cached,
)
from src.ui.sidebar import render_sidebar

st.set_page_config(
    page_title="Predictive Maintenance & Shift Optimizer",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    """Wire sidebar state, fleet inference, and the three interactive tabs."""
    st.title("⚙️ Predictive Maintenance & Shift Optimizer")
    st.caption(
        "Calibrated LightGBM failure prediction · Calibrated SHAP diagnostics · "
        "What-if sensor simulation · HiGHS MILP net-benefit scheduler"
    )
    st.warning(
        "Decision-support demo only: model scores describe a per-reading failure state, not the "
        "probability of failure during this shift. The repair queue is a scenario based on "
        "operator-configured costs and repair effectiveness, not a verified plant recommendation."
    )
    st.session_state["sample_loader_fn"] = load_sample_batch

    model, explainer = get_model_and_explainer()
    metrics = load_metrics_summary()
    sample_10 = load_sample_batch(10)
    sidebar_state = render_sidebar(sample_10, sample_10, metrics)

    if sidebar_state.raw_df is None:
        st.stop()

    try:
        fleet_df, features_df = predict_fleet_cached(
            sidebar_state.raw_df,
            model,
            sidebar_state.cost_by_type,
            sidebar_state.hours_by_type,
            sidebar_state.repair_cost_by_type,
            sidebar_state.repair_effectiveness,
        )
    except ValueError as exc:
        st.error(f"Telemetry Validation Error: {exc}")
        st.stop()

    filtered_df = fleet_df[
        fleet_df["Type"].isin(sidebar_state.selected_types)
        & (fleet_df["Failure_Probability"] >= sidebar_state.risk_filter)
    ].sort_values(by="Failure_Probability", ascending=False)

    tab_monitor, tab_explain, tab_optimize = st.tabs(
        [
            "1. Fleet Risk Monitor (Predict)",
            "2. Root-Cause Diagnostics (Explain)",
            "3. Shift Maintenance Scheduler (Optimize)",
        ],
        key="workflow_tabs",
        on_change="rerun",
    )
    with tab_monitor:
        if tab_monitor.open:
            render_monitor_tab(filtered_df)
    with tab_explain:
        if tab_explain.open:
            render_explain_tab(filtered_df, features_df, model, explainer)
    with tab_optimize:
        if tab_optimize.open:
            render_optimize_tab(
                filtered_df=filtered_df,
                fleet_df=fleet_df,
                cost_by_type=sidebar_state.cost_by_type,
                hours_by_type=sidebar_state.hours_by_type,
                repair_cost_by_type=sidebar_state.repair_cost_by_type,
                repair_effectiveness=sidebar_state.repair_effectiveness,
            )


if __name__ == "__main__":
    main()
