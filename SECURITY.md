# Security Policy & Threat Model

## Threat Model
This is a public, single-tenant decision-support demonstration app with **no authentication** and **no multi-tenant persistence**.

The **only attacker-controlled input** is the user-uploaded telemetry CSV in the sidebar.

## Implemented Controls
1. **Upload Size & Shape Caps:**
   - `server.maxUploadSize = 25` (MB) in `.streamlit/config.toml` prevents Streamlit from buffering oversized uploads into memory.
   - Defense-in-depth in `src/ui/sidebar.py` enforces `MAX_UPLOAD_BYTES` (25 MB), `MAX_TELEMETRY_ROWS = 50,000`, and `MAX_TELEMETRY_COLUMNS = 64`.
2. **Strict Schema & Physical Bounds Validation:**
   - Uploaded CSV headers are checked for duplicates before pandas parsing can rename them. `validate_telemetry_df` rejects duplicated DataFrame columns, missing required columns, invalid `Type` values (only `L`/`M`/`H` after whitespace/case normalization), `NaN`/`inf`/`-inf`, and values outside physical sensor bounds.
3. **CSV Formula-Injection Neutralization:**
   - `sanitize_df_for_csv` prefixes non-numeric string cells starting with `=`, `+`, `-`, `@`, `\t`, or `\r` with `'` before CSV export while preserving nulls and negative numbers.
4. **Model Artifact Integrity (Pickle Boundary):**
   - `models/lgbm_failure.joblib` is a `joblib` (pickle) file containing only a plain Python dictionary (`schema_version: 2`, LightGBM booster text, and float scalars)—never a custom class.
   - Because `joblib.load` deserializes pickle streams and is therefore a code-execution boundary, `load_model` verifies the SHA-256 digest against `models/lgbm_failure.sha256` **before** calling `joblib.load` and fails closed (`ValueError`) when the digest is missing or mismatched. It never silently overwrites an existing artifact.
5. **Bounded Caches & Safe Error Messages:**
   - `@st.cache_data` decorators set explicit `ttl` and `max_entries` caps.
   - CSV parse exceptions are logged server-side and never echoed verbatim to the UI.
6. **Automated Security Scanning:**
   - CI runs `bandit -r src streamlit_app.py` and `pip-audit`.
7. **Browser transport/privacy defaults:**
   - XSRF protection and CORS checks are enabled; browser usage-stat collection is disabled in `.streamlit/config.toml`.

## Explicitly Out of Scope
- User authentication, role-based access control, and multi-tenant data isolation.
- End-to-end TLS termination (handled by Streamlit Community Cloud).
