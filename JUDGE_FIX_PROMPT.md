# Remediation Prompt — Predictive Maintenance & Shift Optimizer

Paste everything below the line into your coding agent, in this repository.

---

You are a senior ML platform engineer preparing this repository for an international-level
hackathon judging panel. The panel scores six parameters: **Code Quality, Security, Efficiency,
Testing, Accessibility, Problem Statement Alignment.** A prior audit scored this project 6.9/10
overall. Your job is to raise every parameter to full marks.

**Project:** `predictive-maintenance` — a Streamlit app that scores CNC machine failure risk with a
Platt-calibrated LightGBM model, explains each prediction with SHAP, and selects a shift repair
queue with a `scipy.optimize.milp` (HiGHS) 0-1 knapsack MILP. Data: UCI AI4I 2020 (10,000 rows).
Layout: `streamlit_app.py` (UI), `src/core/{predictor,explainer,optimizer}.py`, `tests/`,
`models/lgbm_failure.joblib`, `data/ai4i2020.csv`.

## Ground rules

1. **Work in dependency order: Section 0 first, then 1 through 6.** Section 0 contains confirmed
   defects — until they are fixed, the app is giving operators wrong answers, and no amount of
   polish elsewhere recovers those points.
2. **Every claim in the README must be verifiable by a judge in under five minutes.** Delete any
   claim you cannot back with a command, a test, or a URL. An honest smaller claim beats an
   unverifiable large one.
3. **Do not break what already works.** `ruff check`, `ruff format --check`, `mypy src
   streamlit_app.py` and `pytest` are all currently clean. They must stay clean at every commit.
4. **Commit in logical units** with messages naming the parameter addressed, e.g.
   `fix(optimizer): apply mandatory-critical constraint before risk filter`.
5. **Report honestly at the end.** List what you changed, what you verified and how, and anything
   you could not complete. Do not describe an unverified change as done.

---

## SECTION 0 — Confirmed defects (blocking)

Each of these was reproduced by running code. Fix all five, and add a regression test for each.

### 0.1 The "mandatory critical repair" constraint is silently discarded

`src/core/optimizer.py` filters the fleet by `min_risk_threshold` (line ~57) **before** setting
`lb=1` on mandatory machines (line ~85). Any machine above the mandatory threshold but excluded by
the risk filter, or by the sidebar's `Minimum Risk Filter`, is never seen by the solver. Reproduced:

```
Fleet: CRIT-1 at 90% risk (mandatory, threshold 85%), LOW-1 at 96%
min_risk_threshold=0.95, max_hours=2.0, max_concurrent=1
Result: status 0, is_optimal True, scheduled ['LOW-1']
Message: "Optimal schedule found..."
```

A must-repair machine was dropped and the app reported **Optimal** with a green banner. For a
safety-adjacent tool this is the single most serious defect in the submission.

**Required fix:** build the candidate set as
`(risk >= min_risk_threshold) OR (mandatory enabled AND risk >= mandatory_threshold)`, so mandatory
machines are always in the model. If a mandatory machine was excluded by any upstream UI filter
(tier multiselect or sidebar risk filter), surface an explicit `st.warning` naming those machine IDs
— never silently proceed. Add `mandatory_included: list[str]` and
`mandatory_excluded_by_filter: list[str]` to `OptimizationResult` and display both.

### 0.2 SHAP explains the uncalibrated model, not the probability on screen

`build_explainer` attaches `shap.TreeExplainer` to `model.base_model` (uncalibrated), while the UI
shows the Platt-calibrated probability. The additive explanation does not reconstruct the number it
sits beside. Reproduced:

```
displayed calibrated prob : 0.9795  (logit +3.867)
base_value + sum(shap)    : +7.970  -> implies prob 0.9997
```

**Required fix — this is exact, not an approximation.** Platt scaling is
`calibrated_logit = a * raw_logit + b`, with `a = calibrator.coef_[0][0]` and
`b = calibrator.intercept_[0]` (currently `a = 0.61134227`, `b = -1.00321635`). Since
`raw_logit = base_value + Σ shap_i`, the calibrated decomposition is:

```
calibrated_base = a * base_value + b
calibrated_shap_i = a * shap_i
```

These satisfy local accuracy against the displayed probability exactly. Verify:
`0.61134227 * 7.970 - 1.00321635 = 3.869`, matching the displayed logit of `+3.867` to rounding.

Scale the contributions this way in `explain_machine`, and add a test asserting
`abs(sigmoid(calibrated_base + sum(calibrated_shap)) - displayed_probability) < 1e-6`. Keep both
scales on `MachineExplanation` (`raw_shap_value` and `calibrated_shap_value`) and plot the
calibrated one. State the scale in the chart's axis title.

### 0.3 `use_container_width` is past its removal date

Five call sites in `streamlit_app.py`. Streamlit 1.68 emits: *"`use_container_width` will be removed
after 2025-12-31."* That date has passed, and `requirements.txt` says `streamlit>=1.41.0`, so
Streamlit Community Cloud installs the newest release.

**Required fix:** replace all five with `width='stretch'`. Then run the app under `AppTest` and
assert zero deprecation output — see 4.6. Do **not** silence this with
`global.suppressDeprecationWarnings`.

### 0.4 The 25 MB upload cap does not exist

`streamlit_app.py` checks `uploaded.size` **after** Streamlit has buffered the whole file into
memory, and `.streamlit/config.toml` has no `server.maxUploadSize`, so the real limit is Streamlit's
200 MB default — 8× the stated cap. On Community Cloud's ~1 GB container that is an
unauthenticated denial of service against a public app.

**Required fix:** add to `.streamlit/config.toml`:

```toml
[server]
headless = true
maxUploadSize = 25
enableXsrfProtection = true
enableCORS = false
```

Keep the in-code `uploaded.size` check as defense in depth, and add a post-parse row and column cap
(`MAX_TELEMETRY_ROWS = 50_000`, `MAX_TELEMETRY_COLUMNS = 64`) that raises a `ValueError` the app
renders as a clean validation error.

### 0.5 `predict_fleet_risk` mangles every machine ID when any one duplicates

`src/core/predictor.py` line ~222: if *any* `Product ID` repeats, **all** IDs are rewritten to
`{pid}#{idx}`, so one duplicate row turns `M14860` into `M14860#0` across the whole fleet, in the UI
and in the exported schedule. For a tool whose purpose is telling a supervisor which physical asset
to pull, this destroys traceability to the plant's asset tags.

**Required fix:** suffix only the members of duplicate groups, using
`groupby(...).cumcount()`, and leave unique IDs untouched. Test: a frame with one duplicated ID and
two unique ones leaves both unique IDs byte-identical.

---

## SECTION 1 — Code Quality → 10/10

1. **Eliminate `Any` at module seams.** `load_model() -> CalibratedLGBM`,
   `build_explainer(model: CalibratedLGBM) -> shap.TreeExplainer`,
   `get_model_and_explainer() -> tuple[CalibratedLGBM, shap.TreeExplainer]`. Replace every
   `model: Any` and `explainer: Any` parameter annotation. Define a `Protocol` if a looser contract
   is genuinely needed — but do not use bare `Any`.
2. **Turn on real type checking.** In `mypy.ini` add `strict = True`,
   `disallow_untyped_defs = True`, `disallow_any_explicit = True`, `warn_unreachable = True`,
   `no_implicit_reexport = True`. Keep `ignore_missing_imports` only for `shap`, `lightgbm` and
   `plotly` via per-module `[mypy-shap.*]` sections — not globally.
3. **Centralize every threshold.** Create `src/core/constants.py` with a frozen dataclass holding
   `CRITICAL = 0.75`, `HIGH = 0.45`, `MODERATE = 0.20`, `MANDATORY = 0.85`, plus `COST_BY_TYPE`,
   `REPAIR_HOURS_BY_TYPE`, `REPAIR_COST_BY_TYPE`, `REPAIR_EFFECTIVENESS`. Import it everywhere.
   There must be exactly one definition of each number in the codebase; grep to prove it.
4. **Remove the dead return value** in `_extract_positive_class_shap` — it returns a hardcoded
   `0.0` that every caller discards with `shap_vec, _ = ...`. Return only the array, or return the
   real base value and use it.
5. **Split the UI.** `streamlit_app.py` is 460 lines mixing page config, caching, sidebar state and
   three tab renderers. Move to `src/ui/{sidebar,monitor,explain,optimize}.py`, each exposing one
   `render_*` function, leaving `streamlit_app.py` under ~80 lines of wiring. The core is already
   well-factored; hold the UI to the same standard.
6. **Make the model artifact robust.** Stop pickling the custom `CalibratedLGBM` class — the pickle
   hardcodes the module path `src.core.predictor.CalibratedLGBM`, so renaming that module makes the
   committed artifact unloadable. Persist a plain dict: `{"schema_version": 2, "booster": <LightGBM
   booster string or model>, "calibrator_coef": float, "calibrator_intercept": float, "features":
   [...], "trained_at": iso8601, "lib_versions": {...}}`, and reconstruct on load. Raise a clear
   error on a schema-version mismatch.
7. **Add real packaging.** A `pyproject.toml` with `[project]`, `[tool.ruff]`, `[tool.mypy]`,
   `[tool.pytest.ini_options]` consolidated from the scattered `ruff.toml` / `mypy.ini` /
   `pytest.ini`. Keep `line-length = 100`.
8. **Widen the lint rule set** to `["E","F","I","W","UP","B","ANN","S","C4","SIM","RET","ARG","PTH","N","PL","TID","RUF","D"]`
   with `[lint.pydocstyle] convention = "google"`. Fix every finding rather than extending the
   ignore list; if you must ignore one, add a `# noqa: RULE` with a one-line reason.
9. **Add a training entry point.** `python -m src.train --data data/ai4i2020.csv --out models/`
   with `argparse`, so a judge can reproduce the model without opening a REPL. Print the metrics
   table on completion.
10. **Add `pre-commit`** with ruff, ruff-format, mypy and `check-added-large-files`, and a
    `make lint test` or `scripts/check.ps1` one-liner that runs the full gate locally.

## SECTION 2 — Security → 10/10

1. **Fail closed on the model artifact.** `load_model` currently retrains and *overwrites* the file
   whenever the loaded object fails its type check — which is exactly the path a tampered artifact
   takes, so tampering is silently treated as a routine upgrade. Replace with: compute SHA-256,
   compare against a pinned digest in `models/lgbm_failure.sha256`, and **raise** on mismatch. Only
   train when the file is genuinely absent, and never auto-overwrite an existing artifact. Document
   in `SECURITY.md` that the artifact is a pickle and therefore a code-execution boundary.
2. **Bound the caches.** `@st.cache_data` on `predict_fleet_cached` and `load_sample_batch` has no
   `ttl` or `max_entries`, so every distinct upload is cached forever and memory grows until the
   container dies. Set `ttl=3600, max_entries=8` on both and `max_entries=4` on anything keyed by
   user-supplied data.
3. **Stop echoing raw exception text.** `f"Could not parse CSV file: {exc}"` can surface filesystem
   paths from pandas. Log the full exception server-side via `logging`, show the user a fixed
   message plus a short error class name.
4. **Fix the CSV sanitizer's false positives.** `sanitize_df_for_csv` prefixes any cell starting
   with `-`, mangling legitimate negative values, and `.astype(str)` turns `NaN` into the literal
   `"nan"`. Quote only when the cell starts with a dangerous prefix **and** does not parse as a
   number; preserve nulls as empty cells. Keep the existing injection test and add these two cases.
5. **Pin and audit dependencies.** Replace every `>=` in `requirements.txt` with `==` at the exact
   versions you test against, and commit a fully resolved `requirements.lock` (`pip freeze` or
   `uv pip compile`). Add `pip-audit` and `bandit -r src streamlit_app.py` as CI steps that fail the
   build. Add `.github/dependabot.yml` for pip, weekly.
6. **Add `SECURITY.md`** stating the threat model in plain terms: untrusted CSV upload is the only
   attacker-controlled input; the controls are schema validation, physical-bounds validation, size
   and row caps, formula-injection neutralization on export, and a pinned model digest. Name what is
   explicitly out of scope (no auth, no multi-tenancy, public demo app).
7. **Verify the validator can't be bypassed.** Add tests for: NaN, `inf`, `-inf`, scientific
   notation strings, a CSV with 10,000 columns, a 60,000-row frame, a BOM-prefixed UTF-8 file, a
   UTF-16 file, duplicated column names, and a column named `Type` containing `"l "` (lowercase +
   trailing space — must normalize, not reject).

## SECTION 3 — Efficiency → 10/10

The MILP is already fast — **20,000 binary variables solve in 0.11 s** — so do not rewrite the
solver. Record that measured number in the README and keep it true.

1. **Cache the Explain tab.** `explain_machine` and the what-if `predict_fleet_risk` re-run on every
   rerun, so every keystroke in the simulator re-validates, re-engineers features and re-runs SHAP.
   Wrap both in `@st.cache_data(ttl=600, max_entries=64)` keyed on the scalar sensor values, not the
   DataFrame.
2. **Compute features once.** `engineer_features` runs in `predict_fleet_risk` and again in the
   Explain tab for the same row. Return the engineered frame from `predict_fleet_risk` (or cache it)
   and reuse it.
3. **Replace the 2,000-option `selectbox`.** At default sample size the Explain tab renders a
   2,000-entry dropdown. Use `st.dataframe(..., on_select="rerun", selection_mode="single-row")` on
   the monitor table, or restrict the dropdown to the top-N by risk with a numeric override.
4. **Make the frontier sweep cheap and correct.** `compute_capacity_frontier` solves 8 full MILPs
   per click; extract the candidate arrays once outside the loop instead of re-filtering the frame 8
   times, and cache the result with `ttl=600`.
5. **Add a performance test with real numbers.** `tests/test_performance.py` asserting: 20,000-row
   fleet solves in under 2 s, a 10,000-row `predict_fleet_risk` completes in under 5 s, and
   `build_explainer` is called at most once per session. Mark it `@pytest.mark.slow` and run it in CI
   on a separate job so the main gate stays fast.
6. **Document the measured numbers** in a small README table: rows, MILP time, prediction time,
   cold-start time. Judges reward measured over asserted.

## SECTION 4 — Testing → 10/10

Current state: 7 tests, all passing, no coverage tooling installed, CI pinned to Python 3.12 while
the working interpreter is 3.15.2. Target: **≥95% line and branch coverage on `src/`, enforced.**

1. **Install and gate coverage.** Add `pytest-cov`; set
   `addopts = -q --cov=src --cov=streamlit_app --cov-branch --cov-report=term-missing
   --cov-fail-under=95`. Commit the resulting percentage into the README only once it is real.
2. **Test the physics.** `Power_W = torque * rpm * 2π/60` and `Temp_Delta_K` have **no numeric
   assertions** — a factor-of-60 error or a swapped operand would pass the entire current suite.
   Assert exact expected values for at least three hand-computed rows, including a zero-rpm row.
3. **Test the validator exhaustively** — the cases listed in 2.7, plus the empty-DataFrame branch,
   each missing column individually, and each `NUMERIC_BOUNDS` limit at `low - ε`, `low`, `high`,
   `high + ε`.
4. **Parametrize `assign_risk_badge` boundaries**: exactly 0.0, 0.1999, 0.20, 0.4499, 0.45, 0.7499,
   0.75, 1.0. Off-by-one-tier errors at a boundary are the most likely silent bug here.
5. **Test both SHAP output shapes.** `_extract_positive_class_shap` exists *solely* to absorb
   SHAP/LightGBM output-shape drift, and neither branch is covered — while your test run emits
   exactly that shape-change `UserWarning`. Feed it a `list[ndarray]` and a 3-D `ndarray` fake and
   assert identical results.
6. **Assert the app is warning-free.** An `AppTest` test that runs the app and fails if any
   deprecation or exception is emitted — this is what stops 0.3 from regressing on the next
   Streamlit release.
7. **Cover `train_and_save_model`** with `tmp_path`: it is the longest function in the project and
   has zero coverage. Assert the artifact round-trips, metrics keys exist and are in range, and
   `roc_auc > 0.90` on the real dataset.
8. **Cover `load_model` branches**: file absent (trains), digest mismatch (raises), schema-version
   mismatch (raises), happy path (no retrain, asserted via a file-mtime check).
9. **Cover every optimizer branch**: `max_hours <= 0`, `max_concurrent <= 0`, no candidates,
   mandatory-feasible, mandatory-infeasible, and the **0.1 regression test** — a mandatory machine
   below `min_risk_threshold` must still be scheduled or the result must not claim optimality.
10. **Add property-based tests** with `hypothesis`: for random fleets and budgets, the returned
    schedule never exceeds `max_hours` or `max_concurrent`; `total_avoided_cost` equals the sum over
    selected rows; avoided cost is monotonically non-decreasing in the hours budget; and no
    mandatory machine is ever absent from a feasible result.
11. **Drive the UI properly** via `AppTest`: switch to the upload source, simulate a valid upload, a
    malformed CSV, an oversized file, an out-of-bounds value; open the Explain tab and move a
    what-if slider; toggle mandatory-critical and assert the warning appears; click optimize with
    filters that exclude a mandatory machine.
12. **Golden-file test the export.** Assert the schedule CSV's exact header order and that an
    injected `=cmd` ID is neutralized in the bytes actually written.
13. **Fix the CI/runtime mismatch.** Pick one Python version that Streamlit Community Cloud
    actually offers (check the deploy UI — it is **not** 3.15), build the local venv on it, set it in
    CI, and state it in the README. Run a matrix over that version plus one newer. Add pip caching.

## SECTION 5 — Accessibility → 10/10

The text-plus-icon risk badges (`🔴 CRITICAL` / `🟠 HIGH` / `🟡 MODERATE` / `🟢 LOW`) are already a
deliberate win — risk never depends on color perception. Keep them. Close these gaps:

1. **Give every chart a text alternative.** `st.plotly_chart` accepts `alt=` in your Streamlit
   version and you pass it nowhere. Add a specific one-sentence `alt` to all four charts describing
   the actual shape of the data, not the chart type.
2. **The SHAP numbers are chart-only.** `contrib_df` is built and handed straight to Plotly, never
   rendered as a table — so the core explainability output of the app is unreachable by a screen
   reader. Render it with `st.dataframe` beside or beneath the chart. Do the same for the histogram
   (binned counts) and the frontier (budget/cost/count rows) inside a
   `st.expander("View chart data as a table")`.
3. **Stop pinning the theme to light.** `.streamlit/config.toml` sets `base = "light"`, overriding
   OS dark-mode preference for users who need reduced brightness. Provide both and verify contrast in
   each.
4. **Verify contrast numerically.** Document measured WCAG 2.2 ratios for every
   foreground/background pair in `ACCESSIBILITY.md`, targeting AA (4.5:1 body, 3:1 large text and UI
   components) in both themes. Current light theme is roughly 17:1 for body text — keep that
   standard in dark mode.
5. **Use a colorblind-safe palette.** Replace the ad-hoc `#B91C1C` / `#1D4ED8` pair and Plotly's
   default categorical sequence with Okabe-Ito, and state in `ACCESSIBILITY.md` that it is safe for
   deuteranopia, protanopia and tritanopia.
6. **Add `help=` to every widget.** Only two have it. A plant supervisor should not have to guess
   what "Min Risk Threshold to Schedule" does differently from "Minimum Risk Filter" — and those two
   names are genuinely confusable, so rename one.
7. **Make charts responsive.** Replace fixed `height=300/340` with `use_container_height` or a
   viewport-relative value so they don't clip on narrow screens; verify at 375 px width.
8. **Add a badge legend** in the sidebar explaining the four tiers and their numeric thresholds, so
   the icons are self-documenting.
9. **Check keyboard-only operation** end to end: every control reachable by Tab in a sensible order,
   no focus trap in the expander, visible focus ring. Note the result in `ACCESSIBILITY.md`.
10. **Write `ACCESSIBILITY.md`** as a short self-audit: what WCAG 2.2 AA criteria you meet, how you
    verified each, and what Streamlit itself prevents you from controlling. Judges reward a stated
    limitation far more than they punish one.

## SECTION 6 — Problem Statement Alignment → 10/10

This is where the remaining points are, and 6.1 is the deepest critique in the audit.

1. **Make the objective a net benefit, not a gross one.** The current objective is
   `max Σ pᵢ·cᵢ·xᵢ` — expected downtime cost avoided. It contains **no repair cost**, **no residual
   risk after repair** (repair is assumed 100% effective), and **no deferral penalty** for machines
   pushed to a later shift. So "Avoided Failure Cost" is a gross figure presented as a net benefit.
   Reformulate as:

   ```
   maximize  Σ [ pᵢ · cᵢ · eᵢ  −  rᵢ ] · xᵢ
   ```

   where `eᵢ` is repair effectiveness (fraction of risk removed, default 0.9, exposed in the
   sidebar) and `rᵢ` is the repair cost for that machine type (new constant). Report **gross avoided
   cost, repair cost, and net benefit as three separate metrics** so the arithmetic is auditable.
   Drop any machine whose net benefit is negative from the candidate set and say so in the UI.

2. **Be explicit about the hazard horizon.** AI4I probabilities are *per-reading* failure-state
   probabilities, not *per-shift hazards*. Multiplying a snapshot probability by a downtime cost
   conflates "this reading looks like a failure state" with "this machine will fail during the next
   8 hours." Either convert explicitly — expose a `shift_hours` input and document the conversion
   assumption — or state the limitation in one unambiguous sentence in both the README and the UI.
   An OR-literate judge will go straight here; a stated assumption scores, a hidden one does not.

3. **Derive the thresholds from the cost model.** You have `cᵢ`, `hᵢ` and now `rᵢ`, yet the decision
   bands (0.20 / 0.45 / 0.75 / 0.85) are hardcoded. Compute the breakeven threshold
   `p* = rᵢ / (cᵢ · eᵢ)` per machine type, show it in the UI beside the fixed bands, and explain in
   the README that the bands are for triage display while the optimizer uses the economics. A
   hardcoded threshold next to a MILP reads as a cost model not taken seriously.

4. **Fix the frontier, then rename it.** `compute_capacity_frontier` hardcodes
   `mandatory_critical_threshold=None`, so when the operator enables mandatory repairs the chart
   below the result describes a **different optimization problem** than the one that produced the
   result above it. Pass the parameter through. Then either rename it to **"Capacity Sensitivity"**
   (it sweeps one parameter against one objective — that is a sensitivity curve, not a Pareto
   frontier, which requires ≥2 competing objectives) or make it a genuine two-objective frontier by
   plotting net benefit against technician hours with the non-dominated set marked. Fix the term in
   the README too.

5. **Warn on out-of-distribution input.** The bounds validator accepts physically absurd
   combinations and the model answers with false confidence. Reproduced: air 440 K with process
   210 K (a **−230 K** temperature delta) and 490 Nm at 9,000 rpm (**461 kW**) returns
   **98.2% CRITICAL** with no caveat. Persist the training feature ranges (1st–99th percentile) in
   the model artifact and flag any row outside them with a visible `⚠ Outside training support`
   marker in the monitor table and the Explain tab. Also add a cross-field rule: process temperature
   below air temperature is physically implausible for this process — reject or flag it explicitly.

6. **Report calibration, since you claim it.** Add reliability-curve data and Expected Calibration
   Error to `models/metrics.json`, plot the reliability curve in the sidebar or an
   "About the model" expander, and keep the existing ROC-AUC / PR-AUC / Brier figures. Current
   metrics are genuinely good — PR-AUC 0.888 at a 3.4% positive rate, Brier 0.0077 against a
   0.0328 base-rate reference — so show the evidence rather than asserting "calibrated."

7. **Write a `MODEL_CARD.md`**: intended use, out-of-scope use, training data and its synthetic
   origin, features, metrics with the test split size, known failure modes, the
   per-reading-vs-per-shift caveat from 6.2, and the fact that AI4I's `Machine failure` label is
   largely a deterministic function of the same sensors — which is why AUC is high and why these
   numbers will not transfer to a real plant unchanged. Saying this yourself is worth more than
   hoping no judge notices.

8. **Ship it, and prove it shipped.** There is currently **no `.git` directory**, so
   `.github/workflows/ci.yml` has never executed and cannot have — "CI configured" is an
   unverifiable claim. Do:
   `git init` → `.gitignore` check (`.venv/` must not be committed) → commit → push to GitHub →
   deploy on share.streamlit.io → **replace the literal placeholder
   `<your-app-name>.streamlit.app` in README line 20 with the real URL** → confirm the CI badge is
   green and embed it. Add a `LICENSE` (MIT). Several rubrics score a missing live URL as an
   automatic zero on that criterion, and a placeholder URL reads worse than no URL.

9. **Make the README judge-ready.** Keep the existing structure (vertical / problem / solution /
   diagram / stack / methodology / limitations — it is already good). Add: the live URL, the CI
   badge, the coverage percentage, a 20-second screen recording or three screenshots of the three
   tabs, the measured performance table from 3.6, a metrics table, and an **expanded §7** stating
   plainly that the objective now includes repair cost and residual risk, that probabilities are
   per-reading, and that the dataset is synthetic. Every number in the README must be reproducible by
   a command shown in the README.

---

## Acceptance checklist

Do not report completion until every line is true and you have run the command that proves it.

- [ ] `ruff check .` and `ruff format --check .` clean under the widened rule set
- [ ] `mypy src streamlit_app.py` clean under `strict = True`, zero `Any` at module seams
- [ ] `pytest` green with `--cov-fail-under=95` on branch coverage
- [ ] `bandit -r src streamlit_app.py` and `pip-audit` clean in CI
- [ ] `AppTest` run emits zero deprecation warnings and zero exceptions
- [ ] A mandatory-critical machine below the risk filter is scheduled, or the result does not claim optimality
- [ ] `sigmoid(calibrated_base + Σ calibrated_shap)` equals the displayed probability to 1e-6
- [ ] Uploading a 30 MB CSV is refused by the server, not just by Python
- [ ] One duplicated `Product ID` leaves all other IDs byte-identical
- [ ] Every chart has `alt` text and a table equivalent
- [ ] Contrast measured and documented AA-compliant in both light and dark themes
- [ ] Objective reports gross avoided cost, repair cost and net benefit separately
- [ ] Out-of-training-support rows carry a visible warning
- [ ] `requirements.txt` fully `==` pinned, `requirements.lock` committed, CI Python matches the deploy target
- [ ] Repository initialized, pushed, CI green, app deployed, real URL in the README
- [ ] `SECURITY.md`, `ACCESSIBILITY.md`, `MODEL_CARD.md`, `LICENSE` present and specific
- [ ] Every numeric claim in the README reproducible by a command shown in the README

## Final report

Produce a table of the six parameters: what you changed, the command that verifies it, and anything
left undone with the reason. Flag any change you could not verify. An honest gap costs one point; an
unverified claim a judge discovers costs the whole parameter.
