from __future__ import annotations

import io
import warnings
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.core.predictor import sanitize_df_for_csv
from src.train import main as train_cli_main

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def _select_tab(at: AppTest, label: str) -> None:
    at.session_state["workflow_tabs"] = label
    at.run()


def test_app_boots_zero_deprecations_and_drives_workflows() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception
        assert any("per-reading failure state" in w.value for w in at.warning)

        # Run optimizer
        _select_tab(at, "3. Shift Maintenance Scheduler (Optimize)")
        opt_btn = next(b for b in at.button if b.label == "Optimize Shift Schedule")
        opt_btn.click().run()
        assert not at.exception
        assert len(at.success) >= 1

        # Toggle mandatory critical and set 1h -> infeasible error & excluded warning
        mand_cb = next(c for c in at.checkbox if "Mandatory repair" in c.label)
        mand_cb.set_value(True)
        hours_ni = next(ni for ni in at.number_input if ni.label == "Available Technician Hours")
        hours_ni.set_value(1.0).run()
        assert not at.exception
        assert any("Constraints or filters changed" in w.value for w in at.warning)
        opt_btn = next(b for b in at.button if b.label == "Optimize Shift Schedule")
        opt_btn.click().run()
        assert not at.exception
        assert any("INFEASIBLE" in e.value for e in at.error)

        # Enter valid and invalid Product ID override in Explain tab
        _select_tab(at, "2. Root-Cause Diagnostics (Explain)")
        id_input = next(ti for ti in at.text_input if ti.label == "Or Enter Exact Product ID")
        id_input.set_value("NONEXISTENT-999").run()
        assert any("not found" in w.value for w in at.warning)

        # Move What-If simulator number input
        wear_ni = next(ni for ni in at.number_input if ni.label == "Simulated Tool Wear [min]")
        wear_ni.set_value(50.0).run()
        assert not at.exception

        # Filter out all quality tiers -> empty warnings
        _select_tab(at, "1. Fleet Risk Monitor (Predict)")
        tier_ms = next(ms for ms in at.multiselect if ms.label == "Machine Quality Tier")
        tier_ms.set_value([]).run()
        assert not at.exception
        assert any("No machines match" in w.value for w in at.warning)

        # Switch to Upload Custom CSV -> shows upload prompt
        source_radio = next(r for r in at.radio if r.label == "Telemetry Source")
        source_radio.set_value("Upload Custom CSV").run()
        assert not at.exception
        assert any("Upload a CSV file" in info.value for info in at.info)

        deprecations = [
            f"{w.category.__name__}: {w.message}"
            for w in caught
            if issubclass(w.category, DeprecationWarning)
        ]
        assert deprecations == []


def test_calibration_chart_renders_only_when_expanded() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1

    at.session_state["calibration_reliability_curve"] = True
    at.run()

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2


class _FakeUpload(io.BytesIO):
    def __init__(self, data: bytes, size_override: int | None = None) -> None:
        super().__init__(data)
        self.size = size_override if size_override is not None else len(data)


def test_app_upload_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    valid_csv = (
        b"Product ID,Type,Air temperature [K],Process temperature [K],"
        b"Rotational speed [rpm],Torque [Nm],Tool wear [min]\n"
        b"M-1,L,298.5,308.9,1420,52.0,215\n"
    )

    # 1. Valid upload
    monkeypatch.setattr("streamlit.file_uploader", lambda *_a, **_kw: _FakeUpload(valid_csv))
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    next(r for r in at.radio if r.label == "Telemetry Source").set_value("Upload Custom CSV").run()
    assert not at.exception
    assert not at.error

    # 2. Out-of-bounds upload -> clean Telemetry Validation Error
    oob_csv = (
        b"Product ID,Type,Air temperature [K],Process temperature [K],"
        b"Rotational speed [rpm],Torque [Nm],Tool wear [min]\n"
        b"M-1,L,999.0,308.9,1420,52.0,215\n"
    )
    monkeypatch.setattr("streamlit.file_uploader", lambda *_a, **_kw: _FakeUpload(oob_csv))
    at.run()
    assert any("Telemetry Validation Error" in e.value for e in at.error)

    # 3. Malformed UTF-16 upload -> clean parse error
    monkeypatch.setattr(
        "streamlit.file_uploader",
        lambda *_a, **_kw: _FakeUpload(valid_csv.decode().encode("utf-16")),
    )
    at.run()
    assert any("Could not parse CSV file" in e.value for e in at.error)

    # 4. Duplicate CSV headers must be rejected before pandas normalizes their names.
    duplicate_header = valid_csv.replace(b"Type,", b"Type,Type,")
    monkeypatch.setattr("streamlit.file_uploader", lambda *_a, **_kw: _FakeUpload(duplicate_header))
    at.run()
    assert any("Could not parse CSV file" in e.value for e in at.error)

    # 5. Oversized upload -> 25 MB safety limit error
    monkeypatch.setattr(
        "streamlit.file_uploader",
        lambda *_a, **_kw: _FakeUpload(valid_csv, size_override=30 * 1024 * 1024),
    )
    at.run()
    assert any("25 MB safety limit" in e.value for e in at.error)


def test_train_cli_entry_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["src.train", "--data", "data/ai4i2020.csv", "--out", str(tmp_path)],
    )
    train_cli_main()
    assert (tmp_path / "lgbm_failure.joblib").exists()
    assert (tmp_path / "lgbm_failure.sha256").exists()
    assert (tmp_path / "metrics.json").exists()


def test_golden_schedule_csv_export_header_and_sanitization() -> None:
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
    df = pd.DataFrame(
        [
            {
                "Product ID": "=cmd|'/C calc'!A0",
                "Type": "H",
                "Risk_Badge": "🔴 CRITICAL",
                "Failure_Probability": 0.91,
                "Gross_Avoided_USD": 3685.5,
                "Repair_Cost_USD": 750.0,
                "Net_Benefit_USD": 2935.5,
                "Repair_Hours": 5.0,
            }
        ]
    )
    csv_text = sanitize_df_for_csv(df[schedule_cols]).to_csv(index=False)
    lines = csv_text.strip().splitlines()
    assert lines[0] == ",".join(schedule_cols)
    assert lines[1].startswith("'=cmd")
    parsed = pd.read_csv(io.StringIO(csv_text))
    assert len(parsed) == 1
