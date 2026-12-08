$ErrorActionPreference = "Stop"
.\.venv\Scripts\ruff.exe check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\ruff.exe format --check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\mypy.exe src streamlit_app.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\bandit.exe -r src streamlit_app.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\pip-audit.exe -r requirements.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\pytest.exe -m "not slow"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
