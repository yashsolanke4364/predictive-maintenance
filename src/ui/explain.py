"""Root-Cause Diagnostics (SHAP) and What-If Sensor Simulator tab renderer."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import shap
import streamlit as st

from src.core.constants import OKABE_ITO_INCREASE, OKABE_ITO_REDUCE
from src.core.explainer import MachineExplanation, explain_machine
from src.core.predictor import FEATURE_COLUMNS, CalibratedLGBM, predict_fleet_risk

TOP_DROPDOWN_LIMIT = 100


@st.cache_data(ttl=600, max_entries=64, show_spinner=False)
def _cached_explain_row(
    _explainer: shap.TreeExplainer,
    calibrator_coef: float,
    calibrator_intercept: float,
    type_encoded: int,
    air_temp: float,
    proc_temp: float,
    rpm: float,
    torque: float,
    wear: float,
    temp_delta: float,
    power_w: float,
    wear_torque: float,
) -> MachineExplanation:
    row = pd.DataFrame(
        [
            {
                "Type_Encoded": type_encoded,
                "Air_Temperature_K": air_temp,
                "Process_Temperature_K": proc_temp,
                "Rotational_Speed_RPM": rpm,
                "Torque_Nm": torque,
                "Tool_Wear_Min": wear,
                "Temp_Delta_K": temp_delta,
                "Power_W": power_w,
                "Wear_Torque_Nm_min": wear_torque,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    return explain_machine(
        explainer=_explainer,
        features_row=row,
        calibrator_coef=calibrator_coef,
        calibrator_intercept=calibrator_intercept,
        top_k=3,
    )


@st.cache_data(ttl=600, max_entries=64, show_spinner=False)
def _cached_what_if_prob(
    _model: CalibratedLGBM,
    machine_type: str,
    air_temp: float,
    proc_temp: float,
    rpm: float,
    torque: float,
    wear: float,
) -> float:
    sim_df = pd.DataFrame(
        [
            {
                "Product ID": "WHATIF-SIM",
                "Type": machine_type,
                "Air temperature [K]": air_temp,
                "Process temperature [K]": proc_temp,
                "Rotational speed [rpm]": rpm,
                "Torque [Nm]": torque,
                "Tool wear [min]": wear,
            }
        ]
    )
    pred = predict_fleet_risk(sim_df, _model)
    return float(pred["Failure_Probability"].iloc[0])


def render_explain_tab(
    filtered_df: pd.DataFrame,
    features_df: pd.DataFrame,
    model: CalibratedLGBM,
    explainer: shap.TreeExplainer,
) -> None:
    """Render calibrated SHAP diagnostics, table alternative, and What-If simulator."""
    if filtered_df.empty:
        st.warning("No machines available to explain under current filters.")
        return

    top_ids = filtered_df["Product ID"].head(TOP_DROPDOWN_LIMIT).tolist()
    default_id = st.session_state.get("selected_machine_id")
    if (
        isinstance(default_id, str)
        and default_id in filtered_df["Product ID"].values
        and default_id not in top_ids
    ):
        top_ids = [default_id, *top_ids[:-1]]

    c_sel, c_override = st.columns([2, 1])
    with c_sel:
        default_idx = (
            top_ids.index(default_id)
            if isinstance(default_id, str) and default_id in top_ids
            else 0
        )
        selected_id = st.selectbox(
            f"Select Machine (Top {len(top_ids)} by Risk)",
            options=top_ids,
            index=default_idx,
            help="Select a machine from the highest-risk queue or enter an exact Product ID on the right.",
        )
    with c_override:
        id_override = st.text_input(
            "Or Enter Exact Product ID",
            value="",
            help="Override the dropdown with any Product ID present in the filtered fleet.",
        ).strip()
        if id_override:
            if id_override in filtered_df["Product ID"].values:
                selected_id = id_override
            else:
                st.warning(f"Product ID '{id_override}' not found in filtered fleet.")

    row_df = filtered_df[filtered_df["Product ID"] == selected_id].iloc[[0]]
    feat_row = features_df.loc[row_df.index].iloc[0]

    explanation = _cached_explain_row(
        _explainer=explainer,
        calibrator_coef=model.calibrator_coef,
        calibrator_intercept=model.calibrator_intercept,
        type_encoded=int(feat_row["Type_Encoded"]),
        air_temp=float(feat_row["Air_Temperature_K"]),
        proc_temp=float(feat_row["Process_Temperature_K"]),
        rpm=float(feat_row["Rotational_Speed_RPM"]),
        torque=float(feat_row["Torque_Nm"]),
        wear=float(feat_row["Tool_Wear_Min"]),
        temp_delta=float(feat_row["Temp_Delta_K"]),
        power_w=float(feat_row["Power_W"]),
        wear_torque=float(feat_row["Wear_Torque_Nm_min"]),
    )
    baseline_prob = float(row_df["Failure_Probability"].iloc[0])

    if bool(row_df["Outside_Training_Support"].iloc[0]):
        st.warning(
            f"⚠ {selected_id} is outside 1st-99th training percentiles or has Process T < Air T. "
            "Treat this prediction with caution."
        )

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Risk Tier", str(row_df["Risk_Badge"].iloc[0]))
    m_col2.metric("Calibrated Probability", f"{baseline_prob:.1%}")
    m_col3.metric("Tool Wear", f"{float(row_df['Tool wear [min]'].iloc[0]):.0f} min")
    m_col4.metric("Torque", f"{float(row_df['Torque [Nm]'].iloc[0]):.1f} Nm")

    st.info(explanation.summary)

    contrib_df = pd.DataFrame(
        [
            {
                "Feature": c.feature,
                "Calibrated_SHAP_LogOdds": round(c.calibrated_shap_value, 4),
                "Raw_SHAP_LogOdds": round(c.raw_shap_value, 4),
                "Direction": c.direction,
                "Observed_Value": c.value,
            }
            for c in explanation.contributions
        ]
    ).sort_values(by="Calibrated_SHAP_LogOdds", ascending=True)

    fig_shap = px.bar(
        contrib_df,
        x="Calibrated_SHAP_LogOdds",
        y="Feature",
        color="Direction",
        orientation="h",
        title=f"Calibrated SHAP Feature Contributions (Log-Odds) — {selected_id}",
        hover_data=["Observed_Value", "Raw_SHAP_LogOdds"],
        color_discrete_map={
            "increases risk": OKABE_ITO_INCREASE,
            "reduces risk": OKABE_ITO_REDUCE,
        },
        labels={"Calibrated_SHAP_LogOdds": "Calibrated SHAP Contribution (Log-Odds)"},
    )
    fig_shap.update_layout(margin={"l": 20, "r": 20, "t": 40, "b": 20})
    st.plotly_chart(
        fig_shap,
        width="stretch",
        alt=(
            f"Horizontal bar chart of calibrated SHAP log-odds contributions for {selected_id}. "
            f"{explanation.summary}"
        ),
    )

    st.dataframe(
        contrib_df.sort_values(
            by="Calibrated_SHAP_LogOdds", key=lambda s: s.abs(), ascending=False
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Simulate Sensor Intervention (What-If Analysis)", expanded=False):
        sim_c1, sim_c2, sim_c3 = st.columns(3)
        sim_wear = sim_c1.number_input(
            "Simulated Tool Wear [min]",
            min_value=0.0,
            max_value=300.0,
            value=float(row_df["Tool wear [min]"].iloc[0]),
            step=5.0,
            help="Adjust tool wear minutes to simulate tool replacement or continued wear.",
        )
        sim_torque = sim_c2.number_input(
            "Simulated Torque [Nm]",
            min_value=5.0,
            max_value=90.0,
            value=float(row_df["Torque [Nm]"].iloc[0]),
            step=1.0,
            help="Adjust spindle torque in Nm to simulate load reduction.",
        )
        sim_rpm = sim_c3.number_input(
            "Simulated Rotational Speed [rpm]",
            min_value=1000.0,
            max_value=3000.0,
            value=float(row_df["Rotational speed [rpm]"].iloc[0]),
            step=20.0,
            help="Adjust rotational speed in rpm to simulate feed-rate tuning.",
        )
        sim_prob = _cached_what_if_prob(
            _model=model,
            machine_type=str(row_df["Type"].iloc[0]),
            air_temp=float(row_df["Air temperature [K]"].iloc[0]),
            proc_temp=float(row_df["Process temperature [K]"].iloc[0]),
            rpm=float(sim_rpm),
            torque=float(sim_torque),
            wear=float(sim_wear),
        )
        delta_pp = (sim_prob - baseline_prob) * 100.0
        st.metric(
            label="Simulated Post-Intervention Risk",
            value=f"{sim_prob:.1%}",
            delta=f"{delta_pp:+.1f} pp",
            delta_color="inverse",
        )

    failure_mode_cols = [c for c in ["TWF", "HDF", "PWF", "OSF", "RNF"] if c in row_df.columns]
    if failure_mode_cols:
        active_modes = [c for c in failure_mode_cols if int(row_df[c].iloc[0]) == 1]
        mode_text = ", ".join(active_modes) if active_modes else "None flagged in telemetry"
        st.write(f"**Recorded Failure Modes (AI4I 2020):** {mode_text}")
