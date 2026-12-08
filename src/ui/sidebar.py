"""Sidebar telemetry input, filters, economic assumptions, and model calibration summary."""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass

import pandas as pd
import plotly.express as px
import streamlit as st

from src.core.constants import (
    COST_BY_TYPE,
    DEFAULT_REPAIR_EFFECTIVENESS,
    MAX_TELEMETRY_COLUMNS,
    MAX_TELEMETRY_ROWS,
    MAX_UPLOAD_BYTES,
    OKABE_ITO_SEQUENCE,
    REPAIR_COST_BY_TYPE,
    REPAIR_HOURS_BY_TYPE,
    RISK_THRESHOLDS,
)
from src.core.predictor import REQUIRED_SENSOR_COLUMNS

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SidebarState:
    """Validated user inputs from the sidebar."""

    raw_df: pd.DataFrame | None
    selected_types: list[str]
    risk_filter: float
    cost_by_type: dict[str, float]
    hours_by_type: dict[str, float]
    repair_cost_by_type: dict[str, float]
    repair_effectiveness: float


def render_sidebar(
    sample_df_10: pd.DataFrame, sample_loader: pd.DataFrame, metrics: dict[str, object]
) -> SidebarState:
    """Render sidebar controls and return validated telemetry and economic parameters."""
    del sample_loader
    with st.sidebar:
        st.header("Plant Telemetry Input")
        data_source = st.radio(
            "Telemetry Source",
            options=["Sample Plant Batch (AI4I 2020)", "Upload Custom CSV"],
            index=0,
            help="Choose the built-in AI4I 2020 sample or upload your own plant telemetry CSV.",
        )

        raw_df: pd.DataFrame | None = None
        if data_source == "Sample Plant Batch (AI4I 2020)":
            batch_size = st.number_input(
                "Sample Batch Size",
                min_value=20,
                max_value=2000,
                value=250,
                step=50,
                help="Number of machines to load from the AI4I 2020 dataset.",
            )
            raw_df = st.session_state["sample_loader_fn"](int(batch_size))
        else:
            template_df = sample_df_10[["Product ID", *REQUIRED_SENSOR_COLUMNS]]
            st.download_button(
                label="Download Sample CSV Template",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="telemetry_template.csv",
                mime="text/csv",
                help="Download a valid 10-row CSV template with required telemetry headers.",
            )
            uploaded = st.file_uploader(
                "Upload Telemetry CSV",
                type=["csv"],
                help=(
                    f"Required columns: {', '.join(REQUIRED_SENSOR_COLUMNS)}. "
                    f"Max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB / {MAX_TELEMETRY_ROWS:,} rows / {MAX_TELEMETRY_COLUMNS} columns."
                ),
            )
            if uploaded is not None:
                if uploaded.size > MAX_UPLOAD_BYTES:
                    st.error("Uploaded file exceeds the 25 MB safety limit.")
                    st.stop()
                try:
                    csv_text = uploaded.getvalue().decode("utf-8-sig")
                    headers = next(csv.reader(io.StringIO(csv_text)), [])
                    if len(headers) != len(set(headers)):
                        raise pd.errors.ParserError("CSV contains duplicated column names.")
                    uploaded.seek(0)
                    raw_df = pd.read_csv(uploaded)
                except (
                    UnicodeDecodeError,
                    pd.errors.ParserError,
                    pd.errors.EmptyDataError,
                    ValueError,
                ) as exc:
                    LOGGER.exception("CSV parse failure for uploaded file")
                    st.error(
                        f"Could not parse CSV file ({type(exc).__name__}). "
                        "Verify UTF-8 encoding and valid comma-separated formatting."
                    )
                    st.stop()
                if len(raw_df) > MAX_TELEMETRY_ROWS:
                    st.error(
                        f"Uploaded CSV has {len(raw_df):,} rows, exceeding the {MAX_TELEMETRY_ROWS:,}-row cap."
                    )
                    st.stop()
                if len(raw_df.columns) > MAX_TELEMETRY_COLUMNS:
                    st.error(
                        f"Uploaded CSV has {len(raw_df.columns)} columns, exceeding the {MAX_TELEMETRY_COLUMNS}-column cap."
                    )
                    st.stop()
            else:
                st.info("Upload a CSV file or switch to Sample Plant Batch.")

        st.divider()
        st.subheader("Fleet Display Filters")
        selected_types = st.multiselect(
            "Machine Quality Tier",
            options=["L", "M", "H"],
            default=["L", "M", "H"],
            help="Filter displayed machines by product quality tier (Low, Medium, High).",
        )
        risk_filter = float(
            st.number_input(
                "Sidebar Minimum Risk Filter",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                help="Hide machines below this calibrated failure probability from the monitor and diagnostics tabs.",
            )
        )

        with st.expander("Risk Tier Legend"):
            st.markdown(
                f"- 🔴 **CRITICAL**: >= {RISK_THRESHOLDS.critical:.0%}\n"
                f"- 🟠 **HIGH**: {RISK_THRESHOLDS.high:.0%} - {RISK_THRESHOLDS.critical:.0%}\n"
                f"- 🟡 **MODERATE**: {RISK_THRESHOLDS.moderate:.0%} - {RISK_THRESHOLDS.high:.0%}\n"
                f"- 🟢 **LOW**: < {RISK_THRESHOLDS.moderate:.0%}\n"
                f"- ⚠️ **Mandatory Threshold**: >= {RISK_THRESHOLDS.mandatory:.0%}"
            )

        with st.expander("Illustrative Cost & Repair Scenarios"):
            st.caption(
                "Defaults are demonstration assumptions, not validated plant costs. "
                "Set them from your site's maintenance and downtime records."
            )
            repair_eff = float(
                st.number_input(
                    "Repair Effectiveness (e_i)",
                    min_value=0.1,
                    max_value=1.0,
                    value=DEFAULT_REPAIR_EFFECTIVENESS,
                    step=0.05,
                    help="Fraction of failure risk removed by preventive maintenance (0.90 = 90% effective).",
                )
            )
            cost_l = st.number_input(
                "Type L Failure Cost ($)",
                min_value=100.0,
                value=COST_BY_TYPE["L"],
                step=100.0,
                help="Unplanned downtime and scrap cost for Type L machines.",
            )
            cost_m = st.number_input(
                "Type M Failure Cost ($)",
                min_value=100.0,
                value=COST_BY_TYPE["M"],
                step=100.0,
                help="Unplanned downtime and scrap cost for Type M machines.",
            )
            cost_h = st.number_input(
                "Type H Failure Cost ($)",
                min_value=100.0,
                value=COST_BY_TYPE["H"],
                step=100.0,
                help="Unplanned downtime and scrap cost for Type H machines.",
            )
            rep_l = st.number_input(
                "Type L Repair Cost ($)",
                min_value=0.0,
                value=REPAIR_COST_BY_TYPE["L"],
                step=50.0,
                help="Direct parts and labor cost to service a Type L machine.",
            )
            rep_m = st.number_input(
                "Type M Repair Cost ($)",
                min_value=0.0,
                value=REPAIR_COST_BY_TYPE["M"],
                step=50.0,
                help="Direct parts and labor cost to service a Type M machine.",
            )
            rep_h = st.number_input(
                "Type H Repair Cost ($)",
                min_value=0.0,
                value=REPAIR_COST_BY_TYPE["H"],
                step=50.0,
                help="Direct parts and labor cost to service a Type H machine.",
            )
            hrs_l = st.number_input(
                "Type L Repair Hours",
                min_value=0.5,
                value=REPAIR_HOURS_BY_TYPE["L"],
                step=0.5,
                help="Technician hours required to service a Type L machine.",
            )
            hrs_m = st.number_input(
                "Type M Repair Hours",
                min_value=0.5,
                value=REPAIR_HOURS_BY_TYPE["M"],
                step=0.5,
                help="Technician hours required to service a Type M machine.",
            )
            hrs_h = st.number_input(
                "Type H Repair Hours",
                min_value=0.5,
                value=REPAIR_HOURS_BY_TYPE["H"],
                step=0.5,
                help="Technician hours required to service a Type H machine.",
            )

        cost_by_type = {"L": float(cost_l), "M": float(cost_m), "H": float(cost_h)}
        hours_by_type = {"L": float(hrs_l), "M": float(hrs_m), "H": float(hrs_h)}
        repair_cost_by_type = {"L": float(rep_l), "M": float(rep_m), "H": float(rep_h)}

        if metrics:
            st.divider()
            st.subheader("Calibrated Model (Test Split)")
            st.write(f"ROC-AUC: **{metrics.get('roc_auc', 'N/A')}**")
            st.write(f"PR-AUC: **{metrics.get('pr_auc', 'N/A')}**")
            st.write(f"Brier Score: **{metrics.get('brier_score', 'N/A')}**")
            st.write(f"ECE: **{metrics.get('ece', 'N/A')}**")
            st.write(f"F1 @ 0.50: **{metrics.get('f1_at_0_5', 'N/A')}**")

            curve = metrics.get("reliability_curve")
            if isinstance(curve, list) and curve:
                reliability_expander = st.expander(
                    "Calibration Reliability Curve",
                    key="calibration_reliability_curve",
                    on_change="rerun",
                )
                with reliability_expander:
                    if reliability_expander.open:
                        rel_df = pd.DataFrame(curve)
                        fig_rel = px.line(
                            rel_df,
                            x="mean_pred",
                            y="frac_pos",
                            markers=True,
                            color_discrete_sequence=OKABE_ITO_SEQUENCE,
                            labels={
                                "mean_pred": "Mean Predicted Probability",
                                "frac_pos": "Observed Failure Fraction",
                            },
                        )
                        fig_rel.add_shape(
                            type="line",
                            x0=0,
                            y0=0,
                            x1=1,
                            y1=1,
                            line={"dash": "dash", "color": "gray"},
                        )
                        st.plotly_chart(
                            fig_rel,
                            width="stretch",
                            alt=(
                                "Calibration reliability curve comparing predicted failure probabilities "
                                "against observed failure rates across probability bins."
                            ),
                        )
                        st.dataframe(rel_df, width="stretch", hide_index=True)

    return SidebarState(
        raw_df=raw_df,
        selected_types=selected_types,
        risk_filter=risk_filter,
        cost_by_type=cost_by_type,
        hours_by_type=hours_by_type,
        repair_cost_by_type=repair_cost_by_type,
        repair_effectiveness=repair_eff,
    )
