# Multi-Crop Sell-Timing Advisor for Rwanda

**Course:** 04-652 Artificial Intelligence System Design<br>
**Current deliverable:** Technical & Cloud Audit -- modelling, evaluation and deployed advisor (API + mobile app)<br>
**Live API:** [multicrop-advisor-api.onrender.com](https://multicrop-advisor-api.onrender.com/api/health) · **Interactive docs:** [multicrop-advisor-api.onrender.com/docs](https://multicrop-advisor-api.onrender.com/docs) · [![CI](https://github.com/Gabriel-mdv/sell-time-estimation-aisd/actions/workflows/ci.yml/badge.svg)](https://github.com/Gabriel-mdv/sell-time-estimation-aisd/actions/workflows/ci.yml)<br>
**Author:** Jean Gabriel Mpuhwezimana

## Project Overview

Smallholder farmers must decide whether to sell harvested crops immediately or wait for potentially higher prices. Waiting can increase revenue, but storage costs and crop deterioration may offset the price gain.

This project develops a decision-support system that combines short-term crop price forecasts with crop-specific storage-loss estimates and costs to compare selling opportunities.

## Machine Learning Task

The prediction task is **regression**. The model will predict crop prices in **Rwandan francs per kilogram (RWF/kg)** at horizons of **1, 2 and 3 calendar days**.

A shared tree-regression model will use crop identity, region, market, historical prices, calendar features and forecast horizon. The completed Phase 2 notebook implements the leakage-safe preprocessing and diagnostic pipeline. Its XGBoost fit is used only for validation-set permutation importance; final forecasting model selection will compare:

- **Persistence baseline:** the future price equals the latest observed price.
- **Histogram gradient boosting:** an alternative tree-based regression model.

**Selected model (Phase 3):** histogram gradient boosting with absolute-error loss, predicting the *change* from today's price. It is the deployed default; persistence is kept as the benchmark it is tested against.

Training targets will come from observed market prices. Storage losses will be represented separately through crop-specific assumptions in the revenue calculation.

## Dataset

The dataset contains historical farmgate price observations for agricultural products sold in Rwandan markets. Each row represents the reported price of one product at one market on one observation date. The current project includes tomato and carrot exports from [TangaBid](https://tangabid.com/data-access/), with **Esoko Rwanda** identified as the source. Prices are recorded in Rwandan francs per kilogram (RWF/kg).

| Column | Meaning |
| --- | --- |
| `observed_date` | Date on which the market price was observed. |
| `product` | Crop/product name, such as Tomato or Carrot. |
| `unit` | Measurement unit for the price, expected to be kilograms. |
| `variety` | Crop variety; currently missing in the available exports. |
| `grade` | Product quality grade; currently missing in the available exports. |
| `channel` | Market channel for the reported price, such as farmgate. |
| `location` | Name of the market location. |
| `region` | District or wider region containing the location. |
| `currency` | Currency of the price, expected to be RWF. |
| `source` | Organisation identified as the source of the observation. |
| `scraped_at` | Timestamp when the record was collected from the source. |
| `price` | Observed selling price in RWF per unit. |

The `price` column is the target feature: the model predicts its future value for each crop and market.

### Example records

The table below shows four observations in a simplified form. Each row is one reported crop price at a particular market and date.

| Observed date | Product | Market location | Region | Price (RWF/kg) |
| --- | --- | --- | --- | ---: |
| 2026-10-14 | Tomato | Kirambo | BURERA | 833.00 |
| 2026-10-14 | Tomato | Kibuye | KARONGI | 800.00 |
| 2026-10-14 | Tomato | Nyagahinga | BURERA | 600.00 |
| 2026-10-13 | Tomato | Birambo | KARONGI | 567.00 |

The initial audit covers tomatoes and carrots. Cabbage, red onions and Irish potato Kinigi Grade 2 are planned extensions, subject to historical data availability and quality.

| Crop | Raw observations | Raw columns | Observations after duplicate and conflict handling | Scope |
| --- | ---: | ---: | ---: | --- |
| Tomatoes | 3,524 | 12 | 3,106 | Initial dataset |
| Carrots | 3,552 | 12 | 3,160 | Initial dataset |
| Cabbage | - | - | - | Planned extension |
| Red onions | - | - | - | Planned extension |
| Irish potato Kinigi Grade 2 | - | - | - | Planned extension |

### Initial Audit Findings

- **Combined raw dataset:** 7,076 rows and 12 columns.
- **Date range:** 1 January 2025 to 14 October 2026.
- **Missing metadata:** `variety` and `grade` are entirely missing in both exports; all other columns contain no missing values.
- **Overall missingness:** 16.67% of cells.
- **Reporting gap:** no observations from August through October 2025.
- **Retained observations:** 6,266 after duplicate removal and isolation of conflicting records.
- **Forecast examples:** 6,329 observed origin-target pairs across the three horizons, before eligibility filtering and temporal boundary exclusions.

The 12 raw columns include price, date, product, market and provenance fields. They are distinct from the engineered model inputs.

The target variable is the price observed on the exact future date for the same crop and market. Missing future prices will not be interpolated.

## Preprocessing and Feature Engineering Strategy

1. **Validate records:** check dates, product identities, units, currency, market identifiers and positive numerical prices.
2. **Resolve duplicates:** collapse repeated equal-price records and isolate conflicting prices for review.
3. **Construct historical features:** calculate lagged prices, observation ages, rolling statistics and price changes separately for each crop-market series.
4. **Create targets:** match each forecast origin with an observed price exactly 1, 2 or 3 calendar days later.
5. **Partition chronologically:** allocate distinct forecast-origin dates into 70% training, 15% validation and 15% test periods.
6. **Prevent leakage:** exclude examples whose target dates cross partition boundaries and fit preprocessing transformations only on training data.
7. **Evaluate models:** compare MAE and RMSE by crop and forecast horizon, with observation counts reported alongside the metrics.

Three expanding-window folds within the training period are planned for model selection. Numerical imputation will use training-derived medians, while crop and market identifiers will be one-hot encoded. Tree-model inputs will remain unscaled.

Preliminary tomato experiments have already examined part of the available evaluation period. Results that reuse this period will be treated as exploratory; independent confirmation will require new future observations.

## Repository Contents

| Path | Purpose |
| --- | --- |
| `data/raw/` | Original tomato and carrot CSV exports |
| `data/processed/` | Output location for processed datasets |
| `phase1_strategy/Phase1_Strategy_Report.pdf` | Phase 1 audit and preprocessing strategy |
| `phase1_strategy/Phase1_Strategy_Report.tex` | Editable LaTeX report source |
| `phase1_strategy/audit/` | Audit summaries, missingness tables and conflicting records |
| `phase2_implementation/notebooks/` | Reproducible Phase 2 preprocessing and diagnostics notebook |
| `phase2_implementation/Assignment3_Phase2.pdf` | Final IEEE two-column Phase 2 reflection report |
| `phase2_implementation/Assignment 3 Data Preprocessing Phase 2-1.pdf` | Assignment brief retained for project reference |
| `src/` | Reusable validation, as-of feature, temporal-split and pipeline modules |
| `figures/` | Eight generated 300-DPI Phase 2 diagnostic figures |
| `data/processed/` | Regenerated Phase 2 evidence tables, summary metrics and decision log |
| `mobile_app/` | Mobile app (Expo/React Native) and FastAPI backend serving the advisor; see `mobile_app/README.md` |
| `render.yaml` | Render blueprint for deploying the backend |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Exclusions for environments, caches and generated files |

## Environment Setup

Use **Python 3.11 or 3.12**. Run the following commands from the repository root.

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```bat
.venv\Scripts\activate.bat
```

**Linux or macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The archived Phase 1 audit outputs are in `phase1_strategy/audit/`. They document dimensions, missingness, duplicate records, conflicting-price records and available exact-date forecast pairs.

## Compiling the Strategy Report

The report is written in LaTeX and uses black-and-white formatting. Compile it with pdfLaTeX through TeX Live, MiKTeX or Overleaf.

```bash
cd phase1_strategy
pdflatex -interaction=nonstopmode -halt-on-error Phase1_Strategy_Report.tex
```

The LaTeX source requires no external figures or bibliography files.

## Running the Phase 2 Notebook

After installing the requirements, open `phase2_implementation/notebooks/phase2_data_analysis.ipynb` in VS Code and select the repository's `.venv` interpreter as its Jupyter kernel. Run all cells from top to bottom. The notebook locates the repository whether VS Code starts it from the root or from the notebook directory.

It will:

- validate and clean the raw exports without changing them;
- create exact-date labels, calendar-aware historical features and leakage-safe temporal partitions;
- fit crop-specific median imputation, missingness indicators and categorical encoding on the training partition only;
- display and save eight 300-DPI figures in `figures/`; and
- write reproducibility tables, final matrix dimensions and the Phase 2 decision-log evidence to `data/processed/`.

The notebook's XGBoost model is a validation-only feature-importance diagnostic. Final model selection, price-forecast metrics and scenario-based sell-timing evaluation are the next project stage.

### Verified Phase 2 output

Running the notebook with the committed raw exports produces:

- 7,076 raw rows and 6,266 clean observations after duplicate handling and quarantine of five conflicting rows;
- 6,329 exact-date origin-target examples;
- chronological cut-offs of 30 January 2026 (training) and 8 May 2026 (validation);
- 4,734 training, 657 validation and 314 test examples across 81 eligible crop-market-horizon series;
- a 59-column training design matrix; and
- PCA cut-offs of 11 components for 90% variance and 13 for 95% variance.

The generated tables are intentionally excluded from version control because the notebook regenerates them from the committed raw data. The eight diagnostic figures are committed as submission artifacts.

## Planned Crop Expansion

Additional crop histories will be assessed using the same audit procedure:

- [Cabbage](https://www.tangabid.com/market/prices/?product=62)
- [Red onions](https://www.tangabid.com/market/prices/?product=5)
- [Irish potato Kinigi Grade 2](https://www.tangabid.com/market/prices/?product=3)

Crop inclusion will depend on reporting frequency, historical coverage, record consistency and sufficient observed forecast pairs. Potato varieties and grades will remain separate product categories.

## Current Project Stage

- **Phase 1:** complete. Dataset audit, preprocessing decisions, feature engineering plan and validation strategy.
- **Phase 2:** complete. Reusable leakage-safe pipeline, executed notebook, eight diagnostic figures and an IEEE reflection report.
- **Phase 3:** complete. Model tournament, ablation, rule-based selection, one-shot test evaluation and sell/wait economics (see below).
- **Phase 3b:** complete. Confidence intervals, calibrated prediction intervals, probability calibration and decision-threshold tests (see below).
- **Phase 3c:** complete. Error slicing, temporal and cohort shift, stress tests and concrete deployment limits enforced as API warnings (see below).
- **Phase 3d:** complete. Unit/cost framing, formal missingness tests (Little's MCAR, Cramér's V, IPW, MNAR sensitivity), multiple imputation, formal outlier tests, collinearity (|ρ|, VIF, PCA), mutual information and a shortcut screen (see below).
- **Phase 3e:** complete. Executable leakage proofs: split isolation with row hashes, md5 hash-bucketed market hold-out, future-scramble and truncation tests with a positive control, training-only fitting, inner-CV edge cases, real-time data availability and training-serving parity (see below).
- **Deployment:** complete. A containerised FastAPI service and an Expo mobile app serve the selected model (see [Deployed System](#deployed-system)).

## Assignment 3 Submission Contents

- `phase2_implementation/Assignment3_Phase2.pdf` -- IEEE two-column reflection report.
- Public GitHub repository URL -- this repository, including source modules, executed notebook, raw data, figures and documentation.

Before submission, rerun the notebook from top to bottom in the selected `.venv` kernel, confirm that all eight figures are present in `figures/`, and verify that the repository is publicly accessible.

## Phase 3: Model Selection, Ablation and Sell-Timing

- `phase3_modeling/notebooks/phase3_model_selection.ipynb` -- executed notebook (explanations included): baselines, 10-model tournament with 3-fold expanding-window CV, ablation study, rule-based selection, one-shot test evaluation and sell/wait economics.
- `src/modeling.py` -- market-context features, candidate models, CV folds and sell-timing simulation.
- `phase3_modeling/MultiCrop_Sell_Timing_Advisor_Slides.pptx` -- 9-slide non-technical presentation.
- `figures/phase3/` and `data/processed/phase3_*` -- figures and evidence tables written by the notebook.

**Outcome:** the selected model is **HistGB with absolute-error loss, predicting the change** from today's price. It is the best of the eight trained models on cross-validation and validation, and it is statistically tied with the persistence benchmark ("future price = today's price") on the untouched test period: test MAE 41.7 vs 41.2 RWF/kg, paired difference +0.49 (95 % CI −0.25 to +1.37).

**Why this model:**
- **The course requires a trained model**, and this one costs no measurable accuracy.
- **It generalises as well as the benchmark to unseen data:** it ties persistence on later months, on markets held out entirely (Phase 3e) and in all 40 subgroups (Phase 3c), and it was chosen without the test period.
- **It learns from data, so it can pick up patterns a fixed rule cannot:** for example, a small pull-back after unusually high prices. It adapts automatically when retrained on new seasons, markets or crops.

It does **not** beat persistence on this data: 95 % of its forecasts are within 1 RWF/kg of today's price, because short-horizon farmgate prices rarely move. The selection rule was revised once, without test data, to require a trained model; the notebook prints the outcome under both rules.

Blindly waiting loses about 23 RWF/kg under the assumed storage economics (assumptions, not measurements), so the advisor recommends selling now unless a forecast gain clearly exceeds storage cost.

## Phase 3b: Uncertainty, Calibration and Thresholds

- `phase3_modeling/notebooks/phase3b_calibration_uncertainty.ipynb` -- executed notebook: fold and paired date-block bootstrap confidence intervals for every model, split-conformal prediction intervals (calibrated on validation, coverage checked on test), calibration of the app's "chance waiting pays" probability (reliability, Brier, PR-AUC vs base rate), and decision-threshold sweeps with a pre-set adoption rule.
- `src/evaluation.py` -- bootstrap, conformal-interval, calibration and threshold helpers shared by the notebook and the API (unit-tested in `mobile_app/backend/test_evaluation.py`).
- `figures/phase3/p3b_*` and `data/processed/phase3b_*` -- figures and evidence tables written by the notebook.

**Outcome:**

| Question | Result |
| --- | --- |
| Are model differences real? | Seven of nine candidates are reliably worse than persistence (paired 95 % CI above 0). The two change-predicting boosting models are statistically tied with it; the selected HistGB is the better of the two on validation, so choosing a trained model costs no reliable accuracy |
| Headline accuracy with uncertainty | Selected model: test MAE 41.7 RWF/kg, 95 % CI 32.7 to 51.7; persistence benchmark 41.2 (32.2 to 51.2) (date-block bootstrap, 50 forecast dates) |
| Is the app's price range honest? | The old "± typical error" band covered 68 % of test prices. The split-conformal **80 % range** covers **81 %** (relative radius ±11 to 20 % by crop and horizon). Phase 3c then widened it after recent price moves (see below) |
| Is "chance waiting pays" calibrated? | Yes on average (15.9 % predicted vs 16.2 % observed on test), but with little skill beyond the base rate (Brier skill 2 %, PR-AUC 0.26 vs 0.16), so it is shown as a historical frequency |
| Is the sell/wait threshold right? | No probability threshold or forecast margin beat "sell now" with a 95 % CI above 0 on validation, so the break-even rule (margin 0) is kept |

## Phase 3c: Error Analysis and Robustness Audit

- `phase3_modeling/notebooks/phase3c_error_analysis_robustness.ipynb` -- executed notebook: subgroup error slicing with 95 % CIs (40 subgroups over 9 dimensions), interval coverage by subgroup, failure-mode analysis of the worst misses, monthly error and market-panel shift, PSI and adversarial validation, unseen-market cohort, model ageing, input-noise / missing-history / staleness stress tests, 1,130 stress calls to the deployed advisor, and a table of concrete deployment limits.
- `figures/phase3/p3c_*` and `data/processed/phase3c_*` -- figures and evidence tables written by the notebook.

**Outcome:**

| Question | Result |
| --- | --- |
| Is the trained model weaker anywhere? | No: it ties persistence in all 40 subgroups (and is reliably better in none) |
| Where is the advisor worst? | Nyabugogo / Nyarugenge (MAE about 72 RWF/kg, 11 %), right after a price move (59 to 65), volatile weeks (68), March-May long rains (57) |
| Failure modes | 59 % of forecasts are exact; the worst 10 % (sudden market-wide swings of about 40 %, clustered on a few dates) cause 46 % of all error |
| Interval by subgroup | One radius under-covered after price moves (72 %). The deployed range is widened there and reaches 80 % (overall 85 %) |
| Temporal / cohort shift | Reporting markets fell from about 36 to about 10 per month and inputs drifted (adversarial AUC 0.93, driven by panel size), but the size of price changes did not (PSI 0.03), so persistence error stayed stable |
| Stress tests | No crashes or invalid outputs in 1,130 extreme calls; a 10 % error in the entered price doubles forecast error; missing history falls back cleanly; a price is about 12 % off after 7 days |
| Concrete limits | Enforced as API warnings: `STALE_PRICE` (> 7 days), `PRICE_FAR_FROM_REPORT` (> 30 %), `OUTSIDE_HISTORY`, `THIN_HISTORY` (< 30 reports), `RECENT_MOVE`, `VOLATILE_MARKET`; shown in the app and listed on its About screen |

## Phase 3d: Data Hygiene, Missingness, Collinearity and Shortcut Screen

- `phase3_modeling/notebooks/phase3d_data_hygiene_collinearity.ipynb` -- executed notebook: unit of analysis and error/decision cost in RWF, Little's MCAR test, Cramér's V for missingness, label-selection model with inverse-probability weighting, MNAR probes and tipping point, imputation comparison (native, crop median, MICE m = 5 with Rubin pooling, complete-case), generalized ESD and robust jump tests, training-fitted clipping sensitivity, |ρ| ≥ 0.85 pairs, VIF with pruning and a decorrelated re-parameterisation, PCA, mutual information with a permutation null, and a shortcut screen with a pre-set adoption rule.
- `src/data_quality.py` -- Little's test, Cramér's V, generalized ESD, VIF and correlation helpers (unit-tested in `mobile_app/backend/test_data_quality.py`).
- `figures/phase3/p3d_*` and `data/processed/phase3d_*` -- figures and evidence tables written by the notebook.

**Outcome:**

| Question | Result |
| --- | --- |
| Unit and cost | One forecast per crop, market, origin date and horizon; target = farmgate RWF/kg reported exactly on day t+h. All 7,076 records are kg / RWF / farmgate; 805 exact duplicates collapsed, 5 conflicting records quarantined. An error of about 40 RWF/kg costs about 4,000 RWF on 100 kg; a wrong 1-day tomato wait costs about 1,700 RWF |
| Are feature gaps MCAR? | No (Little's χ² = 4,992, 26 df, p < 0.001). They are **MAR by design**: missing exactly when the previous report is more than 7 days old (Cramér's V with region 0.14 to 0.36, with crop/horizon 0) |
| Are labels missing at random? | MAR given the market calendar: no market reports on Sundays (Cramér's V with target weekday 0.47). Re-weighting to all origins raises persistence MAE from **46.3 to 50.2** RWF/kg (CI 41.5 to 59.2), so both numbers are quoted. MNAR probes are negative for gaps up to 7 days, and the model ranking holds for any systematic shift of ±10 % |
| Does imputation matter? | No: crop median, MICE (m = 5, between-imputation sd 0.05) and complete-case are all within 0.1 RWF/kg of native handling. Complete-case would refuse 32 % of requests. The deployed forecast needs no imputation |
| Outliers | Generalized ESD flags 1 record (carrot, 2,000 RWF/kg). The robust jump test flags 9 jumps: 2 isolated spikes (likely errors, in no model row) and 7 level shifts after long gaps. Training-fitted clipping never helps, and IQR clipping erases zero-inflated features |
| Collinearity | 8 pairs with \|ρ\| ≥ 0.85, VIF up to 56, all from one price-level cluster (PC1, 31 %). Harmless to HistGB. For Ridge, VIF pruning costs 0.4 RWF/kg, while expressing levels relative to today's price removes every pair above 0.85 (max VIF 9.5) |
| Shortcuts | Calendar and reporting-process features are time proxies (adversarial AUC up to 0.94, no mutual information with direction). They cost Ridge 1.8 RWF/kg out of time and add nothing to HistGB, so the **deployed learned model now uses 10 features instead of 18** (API 1.4.0; Phase 3e then removed the same-day market context, leaving 8). The price-level shortcut is neutralised by modelling the change; the price-rounding artefact is documented |

## Phase 3e: Split Integrity and Leakage Audit

- `phase3_modeling/notebooks/phase3e_split_integrity_leakage.ipynb` -- executed notebook: split timeline, purge counts and 9 isolation checks (including row-hash disjointness), md5 hash-bucketed unseen-market evaluation, future-scramble and truncation tests with a planted look-ahead bug as positive control, corruption test of every learned object (including the Phase 2 `Pipeline`/`ColumnTransformer`), inner-CV fold checks and edge cases, publication-latency audit, training-serving parity, and an audit of which data each modelling decision saw.
- `src/leakage.py` -- the reusable proofs; `mobile_app/backend/test_leakage.py` runs eight of them in CI on every push.
- `figures/phase3/p3e_*` and `data/processed/phase3e_*` -- figures and evidence tables written by the notebook.

**Outcome:**

| Question | Result |
| --- | --- |
| Is the split isolated? | Yes: chronological on origin dates with a 3-day purge (16 + 20 rows removed); 9/9 checks pass, including disjoint row hashes across partitions |
| Group / hash-disjoint? | Markets are shared by design (forecasting known markets). In a supplementary md5 hash-bucketed hold-out, unseen markets score 46.7 vs 46.3 RWF/kg (not significant): no memorisation of market identity |
| Any future information in the features? | No: 11,204 feature rows are identical after scrambling all later data, and 220 rows rebuilt from truncated data match exactly. A planted `center=True` rolling mean is caught, and would have faked a 6 % win over persistence |
| Training-only fitting? | 8/8 learned objects (eligibility, Phase 2 Pipeline/ColumnTransformer with and without capping, fences, scaler, HistGB, conformal radii) are unchanged when every later price and label is scrambled |
| Inner-CV boundaries | All folds are forward-only and purged. Edge case found: capping fences fitted on the whole training period hid that fold-fitted capping is 42 % worse; the decision not to cap stands |
| Real-time availability | Prices reach the feed a median 1 day late (3.5 % same day). The same-day market context was removed from the learned model (no cost). **The headline accuracy (42 RWF/kg for the deployed model, 41 for persistence) needs an entered price**: using the newest published report gives about 78 for both (persistence 77.6, CI 64.7 to 92.7). The API now warns `PRICE_NOT_ENTERED` |
| Training-serving parity | Entered prices are now turned into features with the training code (`asof_feature_row`): 300/300 match, versus 82/97 mismatches in the old path (API 1.5.0) |
| Decisions that saw the test period | Re-checked on training CV and validation only (feature removal: −0.11, CI −0.44 to +0.15; move-aware interval: after-move coverage 78 % to 82 %); all hold |
| Deployed model, end to end | The 8-feature HistGB (API default since 1.6.0) scores 42.0 RWF/kg on test (CI 32.9 to 52.0) against 41.2 for persistence, paired +0.73 (CI −0.38 to +2.12): tied. Its out-of-sample-calibrated 80 % range covers 85 % of test prices |

## Deployed System

The advisor is served by a FastAPI backend and used through a cross-platform mobile app (Android, iOS, web). Full details are in [`mobile_app/README.md`](mobile_app/README.md).

| Item | Where |
| --- | --- |
| API service | `mobile_app/backend/main.py` (endpoints), `advisor.py` (reuses `src/` and `data/raw/`) |
| Model | The selected HistGB (absolute loss, predicting the change, 8 features) drives every forecast; `model="baseline"` returns the persistence benchmark for comparison |
| Model artifact | `python -m mobile_app.backend.build_artifact` fits once with `random_state=42` and saves `artifacts/advisor.joblib`. The Docker image does this at build time, so the server only loads the file (start-up in seconds) |
| Container | `mobile_app/backend/Dockerfile`: Python 3.12-slim, pinned dependencies, non-root user, health check |
| Hosting | Render web service (Docker, free tier) from `render.yaml`, kept warm by `.github/workflows/keepalive.yml`. `scripts/build_hf_space.py` packages the same image for Hugging Face Spaces |
| Input validation | Pydantic schema with numeric bounds and `extra="forbid"`: invalid input returns 422, an unknown crop or market returns 404 |
| Observability | One JSON log line per request (id, path, status, ms), plus `X-Request-ID` and `X-Process-Time-Ms` response headers; `/api/health` reports the model fingerprint, start-up time and uptime |
| Latency and cost | `scripts/benchmark_endpoint.py` writes `reports/latency_<label>.md`, with p50/p95/p99 per endpoint, concurrency, cold start and monthly cost |
| Secrets | None required. The service reads no credentials, CORS origins are configurable via `ALLOWED_ORIGINS`, and `.env` files are git-ignored |
| CI | `.github/workflows/ci.yml` runs the backend tests, builds the image, smoke-tests and benchmarks the container, and typechecks the app |

### Reproduce in four commands

```bash
python -m pip install -r mobile_app/backend/requirements-dev.txt
python -m pytest mobile_app/backend -q                                   # tests, including determinism
docker build -f mobile_app/backend/Dockerfile -t multicrop-api .         # fits the model at build time
docker run --rm -p 8000:8000 multicrop-api                               # then open http://localhost:8000/docs
```

Re-run every analysis notebook headlessly (Phase 2 to 3e, in order; needs the root `requirements.txt`):

```bash
python -m pip install -r requirements.txt
python scripts/run_notebooks.py                       # executes in place; regenerates figures/ and data/processed/
python scripts/run_notebooks.py 3d 3e --out build/nb  # selected notebooks, executed copies written elsewhere
```

Every model is seeded with `random_state=42` and every table is rebuilt from `data/raw/`, so a rerun reproduces the committed numbers and figures (checked: re-executing Phase 3e gives a byte-identical summary and figures).

Benchmark any running endpoint:

```bash
python scripts/benchmark_endpoint.py http://127.0.0.1:8000 --label local
```
