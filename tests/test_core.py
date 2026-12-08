from __future__ import annotations

import inspect
import io
import json
import math
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.core.explainer import (
    _extract_positive_class_shap,
    build_explainer,
    explain_machine,
)
from src.core.optimizer import compute_capacity_frontier, optimize_maintenance_schedule
from src.core.predictor import (
    FEATURE_COLUMNS,
    NUMERIC_BOUNDS,
    REQUIRED_SENSOR_COLUMNS,
    _compute_calibration_metrics,
    assign_risk_badge,
    engineer_features,
    load_model,
    predict_fleet_risk,
    sanitize_df_for_csv,
    train_and_save_model,
    validate_telemetry_df,
)


def _sample_telemetry_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Product ID": "M-1001",
                "Type": "L",
                "Air temperature [K]": 298.5,
                "Process temperature [K]": 308.9,
                "Rotational speed [rpm]": 1420,
                "Torque [Nm]": 52.0,
                "Tool wear [min]": 215,
            },
            {
                "Product ID": "M-1002",
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 10,
            },
            {
                "Product ID": "M-1003",
                "Type": "H",
                "Air temperature [K]": 302.0,
                "Process temperature [K]": 310.2,
                "Rotational speed [rpm]": 1290,
                "Torque [Nm]": 68.5,
                "Tool wear [min]": 230,
            },
        ]
    )


def test_validate_telemetry_rejects_bad_inputs_and_normalizes_type() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_telemetry_df(_sample_telemetry_df().iloc[0:0])

    # Every required column checked individually
    for col in REQUIRED_SENSOR_COLUMNS:
        missing_df = _sample_telemetry_df().drop(columns=[col])
        with pytest.raises(ValueError, match="Missing required telemetry columns"):
            validate_telemetry_df(missing_df)

    # Duplicated column names
    dup_cols = _sample_telemetry_df()
    dup_cols = pd.concat([dup_cols, dup_cols[["Type"]]], axis=1)
    with pytest.raises(ValueError, match="duplicated column names"):
        validate_telemetry_df(dup_cols)

    # 10,000 columns cap
    wide_df = pd.DataFrame(np.zeros((1, 10_000)))
    with pytest.raises(ValueError, match="column cap"):
        validate_telemetry_df(wide_df)

    # 60,000 rows cap
    tall_df = pd.concat([_sample_telemetry_df().iloc[[0]]] * 60_000, ignore_index=True)
    with pytest.raises(ValueError, match="row cap"):
        validate_telemetry_df(tall_df)

    # Invalid Type
    bad_type = _sample_telemetry_df()
    bad_type.loc[0, "Type"] = "X"
    with pytest.raises(ValueError, match="Invalid machine Type"):
        validate_telemetry_df(bad_type)

    # Lowercase + trailing space must normalize, not reject
    ws_type = _sample_telemetry_df()
    ws_type.loc[0, "Type"] = "l "
    cleaned = validate_telemetry_df(ws_type)
    assert cleaned.loc[0, "Type"] == "L"

    # Scientific notation strings parse cleanly
    sci_df = _sample_telemetry_df()
    sci_df["Torque [Nm]"] = sci_df["Torque [Nm]"].astype(object)
    sci_df.loc[0, "Torque [Nm]"] = "5.2e1"
    assert validate_telemetry_df(sci_df).loc[0, "Torque [Nm]"] == pytest.approx(52.0)

    # NaN, inf, -inf
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_num = _sample_telemetry_df()
        bad_num["Torque [Nm]"] = bad_num["Torque [Nm]"].astype(float)
        bad_num.loc[0, "Torque [Nm]"] = bad_val
        with pytest.raises(ValueError, match="non-numeric, NaN, or infinite"):
            validate_telemetry_df(bad_num)

    # Exact bounds: low - eps, low, high, high + eps
    eps = 1e-3
    for col, (low, high) in NUMERIC_BOUNDS.items():
        at_bounds = _sample_telemetry_df()
        at_bounds[col] = at_bounds[col].astype(float)
        at_bounds.loc[0, col] = low
        at_bounds.loc[1, col] = high
        validate_telemetry_df(at_bounds)

        below = at_bounds.copy()
        below.loc[0, col] = low - eps
        with pytest.raises(ValueError, match="outside physical bounds"):
            validate_telemetry_df(below)

        above = at_bounds.copy()
        above.loc[0, col] = high + eps
        with pytest.raises(ValueError, match="outside physical bounds"):
            validate_telemetry_df(above)


def test_validate_telemetry_bom_utf8_and_utf16_csv() -> None:
    df = _sample_telemetry_df()
    bom_bytes = df.to_csv(index=False).encode("utf-8-sig")
    parsed_bom = pd.read_csv(io.BytesIO(bom_bytes))
    assert len(validate_telemetry_df(parsed_bom)) == 3

    utf16_bytes = df.to_csv(index=False).encode("utf-16")
    with pytest.raises(UnicodeDecodeError):
        pd.read_csv(io.BytesIO(utf16_bytes))


def test_engineer_features_physics_formulas() -> None:
    df = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.5,
                "Rotational speed [rpm]": 1500.0,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100.0,
            },
            {
                "Type": "M",
                "Air temperature [K]": 295.0,
                "Process temperature [K]": 305.0,
                "Rotational speed [rpm]": 0.0,  # zero-rpm row
                "Torque [Nm]": 50.0,
                "Tool wear [min]": 20.0,
            },
            {
                "Type": "H",
                "Air temperature [K]": 302.0,
                "Process temperature [K]": 314.0,
                "Rotational speed [rpm]": 1200.0,
                "Torque [Nm]": 60.0,
                "Tool wear [min]": 200.0,
            },
        ]
    )
    feats = engineer_features(validate_telemetry_df(df))

    assert feats["Type_Encoded"].tolist() == [0, 1, 2]
    assert feats["Temp_Delta_K"].tolist() == pytest.approx([10.5, 10.0, 12.0], rel=1e-6)
    expected_powers = [
        40.0 * 1500.0 * (2.0 * math.pi / 60.0),
        0.0,
        60.0 * 1200.0 * (2.0 * math.pi / 60.0),
    ]
    assert feats["Power_W"].tolist() == pytest.approx(expected_powers, rel=1e-6)
    assert feats["Wear_Torque_Nm_min"].tolist() == pytest.approx(
        [4000.0, 1000.0, 12000.0], rel=1e-6
    )


@pytest.mark.parametrize(
    ("prob", "expected"),
    [
        (0.0, "🟢 LOW"),
        (0.1999, "🟢 LOW"),
        (0.20, "🟡 MODERATE"),
        (0.4499, "🟡 MODERATE"),
        (0.45, "🟠 HIGH"),
        (0.7499, "🟠 HIGH"),
        (0.75, "🔴 CRITICAL"),
        (1.0, "🔴 CRITICAL"),
    ],
)
def test_assign_risk_badge_boundaries(prob: float, expected: str) -> None:
    assert assign_risk_badge(prob) == expected


def test_extract_positive_class_shap_shapes() -> None:
    list_shap = [np.array([[0.1, 0.2]]), np.array([[0.3, -0.4]])]
    vec_list = _extract_positive_class_shap(list_shap)
    assert np.allclose(vec_list, [0.3, -0.4])

    arr_3d = np.array([[[0.1, 0.3], [0.2, -0.4]]])
    vec_3d = _extract_positive_class_shap(arr_3d)
    assert np.allclose(vec_3d, [0.3, -0.4])


def test_calibration_metrics_skip_empty_bins() -> None:
    ece, curve = _compute_calibration_metrics(
        np.array([0, 1], dtype=np.int64),
        np.array([0.1, 0.9], dtype=np.float64),
    )
    assert ece == pytest.approx(0.1)
    assert len(curve) == 2


def test_explainer_scalar_base_value() -> None:
    class FakeExplainer:
        expected_value = 0.25

        def __call__(self, _features: pd.DataFrame) -> SimpleNamespace:
            return SimpleNamespace(values=np.zeros((1, len(FEATURE_COLUMNS))))

    explanation = explain_machine(
        FakeExplainer(),  # type: ignore[arg-type]
        pd.DataFrame([[0.0] * len(FEATURE_COLUMNS)], columns=FEATURE_COLUMNS),
        calibrator_coef=1.0,
        calibrator_intercept=0.0,
    )
    assert explanation.raw_base_value == 0.25


def test_calibrated_shap_local_accuracy_exact() -> None:
    """Section 0.2 regression: sigmoid(calibrated_base + sum(calibrated_shap)) == displayed prob."""
    model = load_model()
    explainer = build_explainer(model)
    df = _sample_telemetry_df()
    risk_df = predict_fleet_risk(df, model)
    feats = engineer_features(validate_telemetry_df(df))

    for idx in range(len(df)):
        row_feat = feats.iloc[[idx]]
        exp = explain_machine(
            explainer=explainer,
            features_row=row_feat,
            calibrator_coef=model.calibrator_coef,
            calibrator_intercept=model.calibrator_intercept,
            top_k=3,
        )
        assert len(exp.contributions) == len(FEATURE_COLUMNS)
        assert len(exp.top_drivers) == 3

        cal_logit = exp.calibrated_base_value + sum(
            c.calibrated_shap_value for c in exp.contributions
        )
        reconstructed_prob = 1.0 / (1.0 + math.exp(-cal_logit))
        displayed_prob = float(risk_df["Failure_Probability"].iloc[idx])
        assert abs(reconstructed_prob - displayed_prob) < 1e-6


def test_explainer_requires_a_single_row() -> None:
    explainer = build_explainer(load_model())
    with pytest.raises(ValueError, match="single-row"):
        explain_machine(
            explainer,
            pd.DataFrame([{}, {}]),
            calibrator_coef=1.0,
            calibrator_intercept=0.0,
        )


def test_explain_machine_refuses_to_default_the_calibration_scale() -> None:
    """Section 0.2 guard: the Platt parameters must stay required, never identity-defaulted.

    If a future edit gives ``calibrator_coef``/``calibrator_intercept`` defaults, callers that
    omit them get attributions on the uncalibrated booster scale with no error -- silently
    reintroducing the mismatch between the SHAP decomposition and the probability on screen.
    """
    params = inspect.signature(explain_machine).parameters
    for name in ("calibrator_coef", "calibrator_intercept"):
        assert params[name].default is inspect.Parameter.empty, (
            f"{name} must remain a required argument"
        )


def test_ood_flag_on_implausible_delta_and_extremes() -> None:
    model = load_model()
    ood_df = pd.DataFrame(
        [
            {
                "Product ID": "OOD-1",
                "Type": "H",
                "Air temperature [K]": 440.0,
                "Process temperature [K]": 210.0,  # Process < Air
                "Rotational speed [rpm]": 9000.0,
                "Torque [Nm]": 490.0,
                "Tool wear [min]": 200.0,
            }
        ]
    )
    res = predict_fleet_risk(ood_df, model)
    assert bool(res["Outside_Training_Support"].iloc[0]) is True
    assert "Outside training support" in str(res["Support_Flag"].iloc[0])


def test_optimizer_mandatory_before_filter_and_net_benefit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Section 0.1 regression: mandatory machine below min_risk_threshold is still scheduled."""
    fleet = pd.DataFrame(
        [
            {
                "Product ID": "CRIT-1",
                "Type": "H",
                "Failure_Probability": 0.90,
                "Risk_Badge": "🔴 CRITICAL",
                "Failure_Cost_USD": 4500.0,
                "Repair_Cost_USD": 750.0,
                "Repair_Hours": 5.0,
                "Gross_Avoided_USD": 3645.0,
                "Net_Benefit_USD": 2895.0,
            },
            {
                "Product ID": "LOW-1",
                "Type": "M",
                "Failure_Probability": 0.96,
                "Risk_Badge": "🔴 CRITICAL",
                "Failure_Cost_USD": 2800.0,
                "Repair_Cost_USD": 450.0,
                "Repair_Hours": 3.5,
                "Gross_Avoided_USD": 2419.2,
                "Net_Benefit_USD": 1969.2,
            },
            {
                "Product ID": "NEG-1",
                "Type": "L",
                "Failure_Probability": 0.05,
                "Risk_Badge": "🟢 LOW",
                "Failure_Cost_USD": 1500.0,
                "Repair_Cost_USD": 250.0,
                "Repair_Hours": 2.0,
                "Gross_Avoided_USD": 67.5,
                "Net_Benefit_USD": -182.5,
            },
        ]
    )

    # Mandatory CRIT-1 (90%) must NOT be dropped even though min_risk_threshold=0.95
    res = optimize_maintenance_schedule(
        fleet_df=fleet,
        max_hours=10.0,
        max_concurrent=2,
        min_risk_threshold=0.95,
        mandatory_critical_threshold=0.85,
        excluded_mandatory_ids=["FILTERED-CRIT"],
    )
    assert res.is_optimal
    assert "CRIT-1" in res.selected_df["Product ID"].tolist()
    assert "CRIT-1" in res.mandatory_included
    assert res.mandatory_excluded_by_filter == ["FILTERED-CRIT"]
    assert res.net_benefit_usd == pytest.approx(
        res.gross_avoided_cost_usd - res.total_repair_cost_usd
    )

    # Zero capacity
    zero = optimize_maintenance_schedule(fleet, max_hours=0.0, max_concurrent=1)
    assert not zero.is_optimal
    assert zero.status == 2
    no_bays = optimize_maintenance_schedule(fleet, max_hours=1.0, max_concurrent=0)
    assert not no_bays.is_optimal
    assert no_bays.status == 2

    missing_costs = pd.DataFrame(
        [
            {
                "Product ID": "DEFAULT-COST",
                "Failure_Probability": 0.8,
                "Failure_Cost_USD": 1000.0,
                "Repair_Hours": 1.0,
            }
        ]
    )
    defaults_res = optimize_maintenance_schedule(
        missing_costs, max_hours=2.0, max_concurrent=1, min_risk_threshold=0.1
    )
    assert defaults_res.is_optimal

    with monkeypatch.context() as nonconvergent:
        nonconvergent.setattr(
            "src.core.optimizer.milp",
            lambda **_kwargs: SimpleNamespace(status=1, message="time limit", x=None),
        )
        failed_res = optimize_maintenance_schedule(
            missing_costs, max_hours=2.0, max_concurrent=1, min_risk_threshold=0.1
        )
        assert not failed_res.is_optimal
        assert failed_res.status == 1
        failed_frontier = compute_capacity_frontier(
            missing_costs,
            max_hours=2.0,
            max_concurrent=1,
            min_risk_threshold=0.1,
            steps=2,
        )
        assert not failed_frontier["Feasible"].any()

    # No positive-net-benefit candidates
    none_res = optimize_maintenance_schedule(
        fleet.iloc[[2]], max_hours=10.0, max_concurrent=1, min_risk_threshold=0.01
    )
    assert none_res.is_optimal
    assert none_res.machines_scheduled == 0
    assert none_res.dropped_negative_net_benefit_count == 1

    # Infeasible when mandatory criticals exceed capacity
    inf_res = optimize_maintenance_schedule(
        fleet_df=fleet,
        max_hours=4.0,
        max_concurrent=1,
        min_risk_threshold=0.25,
        mandatory_critical_threshold=0.85,
    )
    assert not inf_res.is_optimal
    assert inf_res.status == 2

    frontier = compute_capacity_frontier(
        fleet_df=fleet,
        max_hours=10.0,
        max_concurrent=2,
        min_risk_threshold=0.25,
        mandatory_critical_threshold=0.85,
        steps=4,
    )
    assert len(frontier) == 4
    assert "Net_Benefit_USD" in frontier.columns

    # Empty-candidates frontier
    empty_frontier = compute_capacity_frontier(
        fleet_df=fleet.iloc[[2]],
        max_hours=10.0,
        max_concurrent=2,
        min_risk_threshold=0.99,
        steps=3,
    )
    assert len(empty_frontier) == 3
    assert (empty_frontier["Machines_Scheduled"] == 0).all()

    # Infeasible budget inside frontier
    inf_frontier = compute_capacity_frontier(
        fleet_df=fleet,
        max_hours=2.0,
        max_concurrent=1,
        min_risk_threshold=0.25,
        mandatory_critical_threshold=0.85,
        steps=3,
    )
    assert (~inf_frontier["Feasible"]).any()


@settings(max_examples=25)
@given(
    probs=st.lists(st.floats(min_value=0.01, max_value=0.99), min_size=2, max_size=8),
    budget=st.floats(min_value=2.0, max_value=30.0),
    max_bays=st.integers(min_value=1, max_value=6),
)
def test_optimizer_property_invariants(probs: list[float], budget: float, max_bays: int) -> None:
    fleet = pd.DataFrame(
        [
            {
                "Product ID": f"P-{i}",
                "Type": "M",
                "Failure_Probability": p,
                "Failure_Cost_USD": 3000.0,
                "Repair_Cost_USD": 300.0,
                "Repair_Hours": 2.5,
            }
            for i, p in enumerate(probs)
        ]
    )
    res = optimize_maintenance_schedule(
        fleet_df=fleet,
        max_hours=budget,
        max_concurrent=max_bays,
        min_risk_threshold=0.10,
        mandatory_critical_threshold=0.85,
    )
    if res.is_optimal:
        assert res.total_hours_used <= budget + 1e-6
        assert res.machines_scheduled <= max_bays
        assert res.net_benefit_usd == pytest.approx(
            float(res.selected_df["Net_Benefit_USD"].sum()), abs=1e-2
        )
        assert res.gross_avoided_cost_usd == pytest.approx(
            float(res.selected_df["Gross_Avoided_USD"].sum()), abs=1e-2
        )
        for pid in res.mandatory_included:
            assert pid in res.selected_df["Product ID"].tolist()
    higher_budget_res = optimize_maintenance_schedule(
        fleet_df=fleet,
        max_hours=budget + 10.0,
        max_concurrent=max_bays,
        min_risk_threshold=0.10,
        mandatory_critical_threshold=0.85,
    )
    if res.is_optimal and higher_budget_res.is_optimal:
        assert higher_budget_res.net_benefit_usd >= res.net_benefit_usd


def test_duplicate_product_ids_leave_unique_ids_byte_identical() -> None:
    """Section 0.5 regression: unique IDs untouched, only duplicates suffixed."""
    model = load_model()
    df = pd.concat([_sample_telemetry_df(), _sample_telemetry_df().iloc[[0]]], ignore_index=True)
    df["Product ID"] = ["M14860", "UNIQ-A", "UNIQ-B", "M14860"]
    risk_df = predict_fleet_risk(df, model)
    assert risk_df["Product ID"].tolist() == ["M14860#1", "UNIQ-A", "UNIQ-B", "M14860#2"]
    generated = predict_fleet_risk(df.drop(columns=["Product ID"]), model)
    assert generated["Product ID"].tolist() == [f"M-{i:04d}" for i in range(len(df))]


def test_sanitize_df_for_csv_preserves_negative_numbers_and_nulls() -> None:
    df = pd.DataFrame(
        [
            {"Product ID": "=CMD|'/C calc'!A0", "Delta": "-12.5", "Note": "+cmd", "Safe": "M-1001"},
            {"Product ID": "@SUM(A1:A2)", "Delta": "-3.14", "Note": None, "Safe": "OK"},
        ]
    )
    safe = sanitize_df_for_csv(df)
    assert safe.loc[0, "Product ID"].startswith("'")
    assert safe.loc[0, "Note"].startswith("'")
    assert safe.loc[1, "Product ID"].startswith("'")
    assert safe.loc[0, "Delta"] == "-12.5"
    assert safe.loc[1, "Delta"] == "-3.14"
    assert pd.isna(safe.loc[1, "Note"])
    assert safe.loc[0, "Safe"] == "M-1001"


def test_train_and_load_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    sha_path = tmp_path / "model.sha256"

    # File absent -> trains
    loaded_auto = load_model(model_path=model_path, metrics_path=metrics_path, sha_path=sha_path)
    assert model_path.exists()
    assert sha_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert float(metrics["roc_auc"]) > 0.90
    assert "ece" in metrics and "reliability_curve" in metrics

    # Happy path -> does not retrain (assert mtime unchanged)
    mtime_before = model_path.stat().st_mtime
    loaded_cached = load_model(model_path=model_path, metrics_path=metrics_path, sha_path=sha_path)
    assert model_path.stat().st_mtime == mtime_before
    assert loaded_cached.calibrator_coef == loaded_auto.calibrator_coef

    # Schema-version mismatch -> raises
    art = joblib.load(model_path)
    art["schema_version"] = 999
    joblib.dump(art, model_path)
    sha_path.write_text(
        __import__("hashlib").sha256(model_path.read_bytes()).hexdigest(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsupported model schema_version"):
        load_model(model_path=model_path, metrics_path=metrics_path, sha_path=sha_path)

    # Digest mismatch -> raises without overwriting
    sha_path.write_text("0" * 64, encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_model(model_path=model_path, metrics_path=metrics_path, sha_path=sha_path)

    unverified_model = tmp_path / "unverified.joblib"
    unverified_model.write_bytes(b"not a trusted model")
    with pytest.raises(ValueError, match="digest is missing"):
        load_model(
            model_path=unverified_model,
            metrics_path=metrics_path,
            sha_path=tmp_path / "missing.sha256",
        )

    invalid_type_model = tmp_path / "invalid-type.joblib"
    joblib.dump([], invalid_type_model)
    invalid_type_sha = tmp_path / "invalid-type.sha256"
    invalid_type_sha.write_text(
        sha256(invalid_type_model.read_bytes()).hexdigest(), encoding="utf-8"
    )
    with pytest.raises(TypeError, match="Expected dict model artifact"):
        load_model(
            model_path=invalid_type_model,
            metrics_path=metrics_path,
            sha_path=invalid_type_sha,
        )

    monkeypatch.setattr(
        "src.core.predictor.DEFAULT_DATA_PATH", tmp_path / "missing-training-data.csv"
    )
    with pytest.raises(FileNotFoundError, match="default dataset missing"):
        load_model(
            model_path=tmp_path / "absent-model.joblib",
            metrics_path=metrics_path,
            sha_path=tmp_path / "absent-model.sha256",
        )

    # Direct train_and_save_model missing target raises
    bad_csv = tmp_path / "bad.csv"
    _sample_telemetry_df().to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Machine failure"):
        train_and_save_model(data_path=bad_csv, model_path=model_path, metrics_path=metrics_path)
