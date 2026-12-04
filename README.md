# Multi-Crop Sell-Timing Advisor for Rwanda

**Course:** 04-652 Artificial Intelligence System Design, Carnegie Mellon University Africa<br>
**Author:** Jean Gabriel Mpuhwezimana<br>
**Live API:** [multicrop-advisor-api.onrender.com/api/health](https://multicrop-advisor-api.onrender.com/api/health) · **Interactive docs:** [/docs](https://multicrop-advisor-api.onrender.com/docs) · **Repository:** [github.com/Gabriel-mdv/sell-time-estimation-aisd](https://github.com/Gabriel-mdv/sell-time-estimation-aisd) · [![CI](https://github.com/Gabriel-mdv/sell-time-estimation-aisd/actions/workflows/ci.yml/badge.svg)](https://github.com/Gabriel-mdv/sell-time-estimation-aisd/actions/workflows/ci.yml)

A farmer in Musanze has five crates of ripe tomatoes and an offer of 650 RWF/kg. Should she sell today, or store them and hope for a better price in one to three days? This project answers that question with data. It forecasts the farmgate price of tomatoes and carrots 1, 2 and 3 days ahead for 57 Rwandan markets. It then subtracts the spoilage and storage cost of every extra day and tells the farmer, in plain words, whether waiting is expected to pay. The advice is served by a containerised cloud API and an Android/iOS/web app.

**The short version of the findings.** The deployed forecaster is a trained gradient-boosting model (HistGB, absolute-error loss, predicting the *change* from today's price). Its typical error on the untouched test period is **41.7 RWF/kg (95 % CI 32.7 to 51.7)**, about 6 % of an average price of 700 RWF/kg. That is statistically tied with the strongest baseline, "the price stays the same" (41.2, CI 32.2 to 51.2). Short-horizon farmgate prices are mostly today's price plus noise: 59 % of next reports are exactly unchanged. So the system's main value is economic. Waiting by habit loses about **23 RWF/kg** under the stated storage assumptions, and the advisor stops that. It also shows the farmer the price that would make waiting worthwhile and how often that has happened at her market.

| | |
| --- | --- |
| Prediction task | Regression: farmgate price in RWF/kg, exactly 1, 2 or 3 calendar days after the origin date |
| Data | 7,076 Esoko Rwanda reports via TangaBid, Jan 2025 to Oct 2026; 6,266 after cleaning; 57 markets in 30 districts |
| Deployed model | HistGB (absolute loss, predicts the change), 8 features, `random_state=42` |
| Headline accuracy | Test MAE 41.7 RWF/kg (CI 32.7 to 51.7); deployed 8-feature version 42.0 (CI 32.9 to 52.0) |
| Uncertainty shown to the farmer | Split-conformal 80 % price range; covers 85 % of test prices |
| Serving | FastAPI in Docker on Render; p50 about 10 ms inside the server; $0/month |
| App | Expo / React Native (Android APK, iOS, web) |

---

## 1. The decision, the data and the features

### 1.1 Unit of analysis and the cost of an error

One prediction is made per **crop, market, origin date and horizon**. The target is the farmgate price in RWF/kg reported for the same crop and market exactly *h* days later (*h* = 1, 2, 3). Missing future prices are never interpolated: if no price was reported on day *t + h*, that example does not exist.

Errors have a direct money cost, which is why accuracy is reported in RWF/kg throughout. A forecast that is 40 RWF/kg off is worth about 4,000 RWF on a 100 kg lot. A wrong "wait one day" for tomatoes costs about 1,700 RWF on 100 kg: 2 % spoilage plus 3 RWF/kg storage, when the price does not rise. All 7,076 raw records were checked to be in kilograms, Rwandan francs and the farmgate channel, so there is no unit mixing.

### 1.2 The data

The data are public farmgate price exports from [TangaBid](https://tangabid.com/data-access/), sourced from Esoko Rwanda. Each raw row is one reported price for one product at one market on one date. There are 12 columns: date, product, unit, variety, grade, channel, location, region, currency, source, scrape time and price.

| | Tomato | Carrot | Total |
| --- | ---: | ---: | ---: |
| Raw reports | 3,524 | 3,552 | 7,076 |
| After duplicate and conflict handling | 3,106 | 3,160 | 6,266 |
| Mean price (range), RWF/kg | 703 (150 to 1,800) | 532 (100 to 2,000) | |

The series runs from 1 January 2025 to 14 October 2026, with no reports at all from August to October 2025. Cleaning was deterministic and documented. 805 exact duplicates were collapsed into single reports. Five reports that gave two different prices for the same crop, market and day were quarantined rather than averaged, because there is no way to know which one is right. `variety` and `grade` are empty in every row, so they were dropped as structurally absent rather than imputed.

### 1.3 Features

All features are built "as of" the origin date from that crop-market series only (`src/transformers.py`):

| Feature | Meaning |
| --- | --- |
| `price` | Price reported on the origin date (or the price the farmer enters) |
| `horizon` | 1, 2 or 3 days |
| `lag_1_price`, `lag_2_price`, `lag_3_price` | The three previous reports, masked if older than 7 days |
| `previous_relative_change` | Change at the previous report, as a share of price |
| `trailing_7d_mean`, `trailing_7d_std` | Mean and spread of reports in the previous 7 days |
| `product` | Crop (one-hot) |

This is the 8-feature set the deployed model uses. Phase 2 started from 18 candidate features (calendar, region and market identifiers, cross-market context, observation ages). Sections 1.6 and 2.5 explain why ten were removed.

### 1.4 Missingness: what kind it is, and why it does not bias the results

There are two kinds of missing data here: gaps in the *features* (lags masked when the previous report is old) and missing *labels* (no price reported on day *t + h*). They were tested separately (`phase3d_data_hygiene_collinearity.ipynb`, helpers in `src/data_quality.py`).

**Feature gaps are not MCAR but MAR by construction.** Little's MCAR test rejects completely-at-random missingness decisively (χ² = 4,992, 26 df, p < 0.001). That is expected. A lag is missing exactly when the previous report is more than 7 days old, which depends on observed reporting dates and not on the unseen price. Cramér's V links the missingness to region (0.14 to 0.36), the observed reporting calendar, and not to crop or horizon (0).

**Labels are MAR given the market calendar.** No market reports on Sundays (Cramér's V with the target weekday 0.47), and a model of "is the label observed?" reaches AUC 0.72 from observed variables. Re-weighting the evaluation to all possible origins by inverse-probability weighting raises the persistence MAE from 46.3 to 50.2 RWF/kg (CI 41.5 to 59.2). Both figures are reported rather than hiding the harder one. MNAR probes find no sign that unreported prices differ systematically for gaps up to 7 days; the tipping-point analysis shows how large a hidden shift would have to be to matter. A sensitivity analysis shows that the model ranking does not change for any systematic MNAR shift of ±10 % (the learned-minus-baseline difference stays between −0.43 and +0.22 RWF/kg).

**Imputation choice does not matter, and the deployed model needs none.** Training-fitted crop medians, multiple imputation by chained equations (MICE, m = 5, pooled with Rubin's rules, between-imputation sd 0.05) and complete-case analysis all land within 0.1 RWF/kg of the tree model's native missing-value handling. Complete-case would have to refuse 32 % of real requests, so the deployed model keeps the gaps and fills them with a constant sentinel (−1) that learns nothing from the data.

### 1.5 Outliers and clipping fitted on training data only

A generalized ESD test flags one extreme record (carrot at 2,000 RWF/kg). A robust jump test on each series flags 9 jumps. Two are isolated spikes that are probably entry errors; neither ends up in any model row. Seven are genuine level shifts after long reporting gaps. Clipping was tested as a pipeline step with fences fitted on the training period only. It never improved validation error, and IQR clipping erased the zero-inflated change features. So no clipping is applied, and the decision is logged.

### 1.6 Collinearity, redundancy and shortcut features

Price levels are strongly inter-correlated. Eight feature pairs have |ρ| ≥ 0.85 and the variance inflation factor reaches 56, all from one price-level cluster that is the first principal component (31 % of variance; 10 components explain 90 %). This does not hurt tree models. For the linear Ridge baseline, VIF pruning cost 0.4 RWF/kg. A better fix was to express the lagged levels *relative to today's price*, which removes every pair above 0.85 (maximum VIF 9.5) without losing information. Mutual information, tested against a permutation null, finds no information about the direction of the next move in the calendar and reporting features.

A **shortcut screen** looked for features that predict well only because they track time or the reporting process. Calendar and reporting-process features (weekday, month, observation age, number of markets reporting) identify the time period with an adversarial AUC of up to 0.94, yet carry no information about the direction of price moves. They cost Ridge 1.8 RWF/kg out of time and add nothing to HistGB. Under a rule fixed in advance ("remove if it does not help on CV and validation"), they were removed. The price-level shortcut, where a model merely learns "high prices are high", is neutralised by predicting the change from today's price instead of the level.

---

## 2. Split integrity and a leakage-free pipeline

Price forecasting is a temporal problem. A random split would let the model learn from tomorrow to predict today, so every evaluation here is strictly forward in time. The checks below are executable proofs in `phase3e_split_integrity_leakage.ipynb`. The reusable parts live in `src/leakage.py`, and eight of them run in CI on every push (`mobile_app/backend/test_leakage.py`).

### 2.1 How the data are split

Distinct origin **dates** (not rows) are split chronologically: the first 70 % for training (up to 30 January 2026), the next 15 % for validation (to 8 May 2026) and the last 15 % for testing. An example whose target date crosses a boundary is **purged**: a 3-day purge window removes 16 rows at the train/validation boundary and 20 at the validation/test boundary. The result is 4,734 training, 657 validation and 314 test examples. Model selection uses three expanding-window folds inside the training period, each also purged and strictly forward-only.

Nine isolation checks pass, including:
- no date appears in two partitions;
- no target date leaks across a boundary;
- the **row hashes** of the three partitions are disjoint.

### 2.2 Group and hash isolation

Markets are shared across partitions by design, because the app forecasts for known markets. To check the model is not simply memorising market identity, a supplementary hold-out assigns whole markets to train or test by an **md5 hash of the market name**. On markets it has never seen, the model scores 46.7 RWF/kg against 46.3 for persistence, a difference that is not significant. It generalises to new markets as well as the benchmark does.

### 2.3 No future information in any feature

Two tests prove the feature builder only looks backward:
- **Scramble test:** every price after each origin date is randomly scrambled. All 11,204 feature rows are bit-identical afterwards.
- **Truncation test:** 220 rows are rebuilt from data cut off at the origin date. They match the originals exactly.

A **positive control** shows the tests can catch a real leak. A deliberately planted look-ahead bug (a centred rolling mean) is detected immediately, and it would have produced a fake 6 % "win" over persistence.

### 2.4 Every learned object is fitted on training data only

All preprocessing in the Phase 2 pipeline is wrapped in a scikit-learn `Pipeline` / `ColumnTransformer`: crop-specific median imputation, missingness indicators, one-hot encoding and optional capping (`src/pipeline_builder.py`). A corruption test fits eight learned objects, then scrambles every validation and test price and label, and confirms each one is unchanged:
- the training-eligibility filter;
- the Pipeline/ColumnTransformer, with and without capping;
- the capping fences;
- the scaler;
- HistGB;
- the conformal interval radii.

The deployed model needs no fitted preprocessing at all: a constant fill for gaps and one-hot columns aligned to the training columns.

Inside cross-validation, every fold refits its own preprocessing. This audit found one edge case: capping fences fitted on the whole training period, rather than per fold, had hidden that fold-fitted capping is 42 % worse. The decision not to cap stands.

### 2.5 Information that is not yet available on the forecast day

A feature can be leak-free in a dataset and still unavailable in real life. Reports reach the TangaBid feed a median of 1 day late, and only 3.5 % arrive the same day. Phase 2's cross-market context, the same-day average price across markets, would therefore not exist yet when a farmer asks, so it was removed from the deployed model at no cost in accuracy.

The same audit produced the most important deployment rule. **The headline accuracy assumes the farmer enters today's price.** Using the newest *published* report instead gives about 78 RWF/kg error for both the model and persistence, because that report is already 1 to 3 days old. The app asks for today's price, and the API warns (`PRICE_NOT_ENTERED`) when none is given.

### 2.6 Training-serving parity, and which data each decision saw

When a farmer enters a price, the API turns it into features with the *same* function used in training (`asof_feature_row`). 300 out of 300 checked requests reproduce the training features exactly. An audit table lists every modelling decision and the data it was allowed to see. Two decisions had been made after looking at the test period: removing the shortcut features and widening the interval after price moves. Both were re-checked on training CV and validation only, and both hold: feature removal −0.11 RWF/kg (CI −0.44 to +0.15); after-move interval coverage 78 % → 82 %.

---

## 3. Modelling strategy and evaluation

### 3.1 Baselines and metrics

Two baselines set the bar:
- **Persistence:** the price in *h* days equals today's price. This is a very strong baseline for short-horizon prices.
- **Trailing 7-day mean:** the average of the last week's reports.

The primary metric is **mean absolute error in RWF/kg**. The target is continuous and the farmer's loss grows linearly with the error times the quantity sold, so MAE converts directly into money. It is also robust to the rare market-wide swings that dominate squared error. RMSE is reported alongside it.

The app also shows a probability, "how often waiting has paid at this market". For that, the base-rate-aware metrics are used: Brier score and Brier skill against the base rate, and PR-AUC compared with the event rate of 16 %.

### 3.2 The model tournament

Ten approaches were compared on the three-fold expanding-window CV and on validation (`phase3_model_selection.ipynb`, `src/modeling.py`). "Change" models predict the move from today's price and add it back; "level" models predict the price directly.

| Model | CV MAE | Validation MAE | vs persistence (CV) |
| --- | ---: | ---: | ---: |
| Persistence (baseline) | 43.60 | 48.69 | — |
| **HistGB, absolute loss (change)** | **43.69** | **48.54** | +0.2 % |
| XGBoost (change) | 44.38 | 48.76 | +1.8 % |
| HistGB, squared loss (change) | 49.84 | 55.76 | +14.3 % |
| Extra trees (change) | 50.78 | 57.79 | +16.5 % |
| Random forest (change) | 51.31 | 57.11 | +17.7 % |
| Ridge (change) | 53.21 | 51.81 | +22.0 % |
| Ridge (level) | 56.25 | 52.70 | +29.0 % |
| Trailing 7-day mean (baseline) | 57.76 | 62.09 | +32.5 % |
| XGBoost (level, Phase 2 model) | 69.56 | 58.94 | +59.6 % |

Three design choices made the difference.
- **Predicting the change keeps the model anchored on today's price.** The Phase 2 level model was 60 % worse than persistence.
- **Absolute-error loss matches the MAE metric.** It ignores the rare large swings that pull squared-loss models off course: 43.7 against 49.8 for the same model with squared loss.
- **Shallow trees keep the model cautious.** A small grid over depth (2, 3, 5), number of trees and learning rate moved CV error by less than 0.1 RWF/kg for depths 2 to 3. Only deeper trees got worse, so the result does not hinge on tuning. Hyperparameters were chosen on CV and validation only.

### 3.3 How the model was selected

The rule was written down before the test period was opened:

> Choose the trained model with the best CV error, provided it is within 1 % of persistence on CV and no worse than persistence on validation.

HistGB (absolute, change) qualifies: 43.69 against 43.60 on CV (0.2 %), and 48.54 against 48.69 on validation. **This rule was revised once, and the revision is disclosed.** The first version required a trained model to *beat* persistence by more than 1 % and win at least two of three folds. Nothing qualified, so persistence would have been deployed. Because the project requires a trained model, the rule was changed to "no measurable cost against the baseline". The change used no test data, and it picks the model the CV ranking already had first among trained models. The notebook prints the outcome under both rules.

Why a trained model is the right choice even though it ties the baseline:
- **It costs nothing in accuracy.** The difference from persistence is not significant on CV, validation or test.
- **It generalises as well as the benchmark.** It ties persistence on later months, on markets it never saw (46.7 vs 46.3) and in all 40 subgroups tested (section 4).
- **It learns from data.** It already expresses one pattern a fixed rule cannot: a small pull-back after an unusually high price. In a stress test at twice the usual price, its median forecast is 0.991 times today's price. Retrained on new seasons, markets or crops, it will pick up patterns as they appear; persistence never can.

### 3.4 Test results, once, with confidence intervals

The selected model was fitted on training and validation data and scored **once** on the test period. Confidence intervals come from a **date-block bootstrap** (2,000 resamples of the 50 test dates). Resampling whole days respects the fact that prices on the same day move together.

| | Test MAE (RWF/kg) | 95 % CI | Test RMSE |
| --- | ---: | --- | ---: |
| Selected HistGB (18 Phase 3 features) | 41.7 | 32.7 to 51.7 | 80.4 |
| Persistence benchmark | 41.2 | 32.2 to 51.2 | 80.5 |
| **Paired difference (HistGB − persistence)** | **+0.48** | **−0.25 to +1.37** | |
| Deployed HistGB (8 features, as served) | 42.0 | 32.9 to 52.0 | |
| Deployed paired difference | +0.73 | −0.38 to +2.12 | |

Both paired intervals include zero: the model and the baseline cannot be told apart. Over all candidates, paired intervals show seven of the nine are **reliably worse** than persistence (CI above 0). Only the two change-predicting boosting models tie it.

By crop and horizon, the selected model and persistence are within 1.3 RWF/kg in every one of the six cells:

| | 1 day | 2 days | 3 days |
| --- | --- | --- | --- |
| Carrot | 35.0 vs 34.4 | 47.4 vs 47.8 | 51.8 vs 51.1 |
| Tomato | 42.6 vs 42.2 | 36.8 vs 36.8 | 39.1 vs 37.8 |

*Values are model vs persistence, in RWF/kg.*

### 3.5 Calibration: is the uncertainty the farmer sees honest?

**The price range.** The app shows an 80 % range around each forecast. A simple "± typical error" band would have covered only 68 % of test prices. Instead, the range is built by **split-conformal prediction**: relative error radii per crop and horizon, calibrated on the model's *out-of-sample* errors. Validation is predicted by a model fitted on training data, and test by one fitted on training plus validation. Calibrated on validation and checked on test, the range covered 81.5 % of prices around HistGB, against the 80 % promised.

Error analysis (section 4) then found that a single radius under-covers right after a reported price move (72 %). The deployed range is therefore **move-aware**: wider after a move. On test it covers **85.4 %** overall and reaches 80 % in the after-move group, with a mean width of 235 RWF/kg.

**The probability.** "How often waiting has paid at this market" is calibrated on average: 15.9 % predicted against 16.2 % observed on test. It has little skill beyond the base rate, though: Brier skill 2 %, PR-AUC 0.26 against 0.16 for no skill. The app therefore presents it honestly as a historical frequency, not a prediction.

### 3.6 The decision threshold and the economics

The advisor says "wait" only if the forecast price, after spoilage and storage, beats selling today. The break-even margin is zero. Probability thresholds and forecast margins were swept on validation under a rule fixed in advance: adopt only if the gain over "sell now" has a 95 % CI above zero. None qualified, so the break-even rule stays.

The economic simulation uses stated planning assumptions, not measurements: tomatoes lose 2 % a day and cost 3 RWF/kg/day to store; carrots 0.5 % and 1 RWF/kg/day.
- **Always selling now** earns 700.1 RWF/kg on average.
- **Always waiting** earns 676.6, a loss of **23.5 RWF/kg**.
- **The advisor** matches selling now, because no tested model forecast a rise large enough to cover storage.

A sensitivity table varies the loss and cost assumptions from zero to double. Blind waiting loses money in every case, from 3 to 44 RWF/kg.

---

## 4. Error analysis, robustness and the limits of the system

The point of this section is to find out where the system fails, not only how well it does on average (`phase3c_error_analysis_robustness.ipynb`).

### 4.1 Where errors happen

Errors were sliced into 40 subgroups along 9 dimensions: crop, horizon, region, market, market history length, recent volatility, recent move direction, season and price level. Each slice has a bootstrap confidence interval. The trained model ties persistence in **all 40**: never reliably worse and never reliably better.

The hard regimes are the same for both:
- Nyabugogo market in Nyarugenge, Kigali's wholesale hub: MAE about 72 RWF/kg, 11 %;
- the report right after a price move: 59 to 65;
- volatile weeks, the top 15 % of recent volatility: 68;
- the March–May long rains: 57.

The interval was also sliced by subgroup. That is how its under-coverage after price moves was found and fixed (section 3.5).

**Failure modes.** 59 % of forecasts are exactly right, because the price did not change. The worst 10 % of misses cause **46 % of all error**. They are sudden market-wide swings of about 40 %, clustered on a few dates, which no model built on past prices could foresee.

### 4.2 Shift over time and across markets

The number of markets reporting each month fell from about 36 to about 10 over the period. Adversarial validation easily tells the test period from training (AUC 0.93), almost entirely because of that panel size. The population stability index of the *thing being predicted*, the size of price changes, is only 0.03. Forecast error therefore stayed stable even though the inputs drifted. Monthly error curves and a model-ageing check confirm this. The unseen-market cohort, scored through the md5 hold-out in section 2.2, ties persistence.

### 4.3 Ablation and stress tests

**Ablation.** Removing any feature group (price lags, weekly statistics, calendar, cross-market context, crop label) changes CV error by less than 0.2 RWF/kg. Adding region and market labels changes nothing either. All the signal is in today's price and the last few reports.

**Stress tests.**
- **Input noise:** a 10 % error in the entered price roughly doubles the forecast error. That is why the app asks for today's actual offer.
- **Missing history:** the model falls back cleanly on today's price.
- **Price staleness:** a report is on average 12 % off after 7 days.
- **Extreme prices:** at twice the usual price, the model's median forecast is 0.991 times today's price, a mild pull-back.
- **API stress:** 1,130 calls with extreme and edge-case inputs were made to the deployed advisor. There were no crashes and no invalid outputs, and the recommendation behaved monotonically in 100 % of checks.

### 4.4 Concrete deployment limits, enforced in the product

Every measured weakness became a rule the API enforces. Each advice response carries a `warnings` list, and the app shows it under "Check before you rely on this":

| Warning | Trigger | Why |
| --- | --- | --- |
| `PRICE_NOT_ENTERED` | No price entered | About 78 RWF/kg error instead of 42 (section 2.5) |
| `STALE_PRICE` | Last report older than 7 days | Prices move about 12 % in a week |
| `PRICE_FAR_FROM_REPORT` | Entered price more than 30 % from the last report | Likely a typo or a new regime; a 10 % input error doubles the error |
| `OUTSIDE_HISTORY` | Price outside every price in the data | Untested territory |
| `THIN_HISTORY` | Fewer than 30 reports at the market | Waiting statistics fall back to all markets for the crop |
| `RECENT_MOVE` | The previous report moved more than 0.5 % | Error is 60 to 75 % higher after a move |
| `VOLATILE_MARKET` | Top 15 % recent volatility | Error about 1.5 times the usual |
| `CHILLING_RISK` | Tomatoes stored below 10 °C | Chilling damage; colder storage is not counted as slowing losses |

### 4.5 What the system does not do

- **It does not predict price direction better than "no change".** The deployed model never forecasts a rise large enough to justify waiting under the default storage costs, so in practice it says "sell now". That is the evidence-based answer for this data. The app's value lies in quantifying the cost of waiting, the break-even price and how often waiting has paid. If retraining on richer data (weather, festivals, more crops) produces real predictive skill, the same app will start recommending waits on the right days.
- **Storage losses are assumptions.** The default daily loss rates, and the optional crop-condition adjustments (section 5.3), come from general post-harvest rules of thumb, not from measurements on Rwandan farms. Farmers can override them, and a field study to measure them is the most valuable next step.
- **The evaluation sample is small.** There are 50 test dates, so the confidence intervals are wide (about ±10 RWF/kg).
- **The coverage is narrow.** There are two crops and 21 months of data, with a three-month reporting gap in 2025. Shocks from weather or festivals are not modelled.
- **It needs today's price.** Without it, accuracy roughly halves.

---

## 5. The deployed system

### 5.1 Architecture

```text
 Phone app (Expo / React Native)  ──HTTPS──▶  FastAPI service (Docker, Render)
   crop, market, quantity, price,              ├─ Pydantic request validation
   optional crop condition                     ├─ Advisor: HistGB forecast + conformal range
                                               ├─ storage economics + warnings
                                               └─ model artifact built from data/raw at image build
```

The backend (`mobile_app/backend/`) imports the same `src/` modules as the notebooks, so the deployed features, model and interval are produced by exactly the analysed code. At Docker build time, `build_artifact.py` rebuilds the dataset from `data/raw/`, fits the model with `random_state=42` and saves `artifacts/advisor.joblib`. At start-up, the server loads that file in about 0.3 s. It reuses the file only if the data fingerprint (SHA-256 of the raw files), the scikit-learn version and the artifact schema all match; otherwise it rebuilds.

### 5.2 API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Status, version, data date, model fingerprint, start-up time, uptime, interval evidence |
| GET | `/api/meta` | Crops, markets with latest prices, default storage assumptions, crop-condition stages |
| GET | `/api/history` | Recent prices for a crop and market |
| POST | `/api/advice` | Recommendation, options for 0 to 3 days with forecast, range, break-even, chance waiting paid, totals and warnings |

**Input validation.** Requests are validated by a Pydantic schema with numeric bounds (quantity > 0, price ≤ 100,000, loss rate ≤ 25 %, temperature −5 to 50 °C, humidity 0 to 100 %) and `extra="forbid"`, so a misspelled field is rejected instead of silently ignored. Invalid input returns 422; an unknown crop or market returns 404. The live interactive schema is at [/docs](https://multicrop-advisor-api.onrender.com/docs). `model="baseline"` returns the persistence benchmark for comparison, and every option also includes `baseline_forecast`.

### 5.3 The app

The app (`mobile_app/mobile/`) walks the farmer through four steps:
1. crop;
2. market;
3. quantity and today's offered price;
4. optionally, the **condition of the crop**.

For step 4, she picks the drawing that looks most like her lot: five stages per crop, from green to very ripe tomatoes and from crisp to soft carrots. She can also enter the storage temperature and humidity if known. Riper produce, warm rooms and dry air raise the assumed daily loss. The result card shows the breakdown, for example "typical 2 %/day × very ripe 2.5 × 28 °C 1.74 = 8.7 %/day", labelled as rules of thumb (`backend/condition.py`). With nothing entered, the advice is unchanged.

The answer is one plain message ("Sell now" or "Wait *n* days") with:
- the money she keeps;
- the reason;
- a comparison of every option, with forecast, 80 % range, break-even price and how often waiting has paid;
- a 90-day price chart;
- any warnings.

Settings let her set her own storage loss and cost, switch to the baseline for comparison, or change the server address. The app builds to an installable Android APK (`eas build -p android --profile preview`, or locally with Gradle), as well as iOS and web.

### 5.4 Hosting, latency and cost

The service runs as a Docker web service on Render's free tier (0.1 CPU, 512 MB), defined in `render.yaml`. Every push to `main` redeploys it. A scheduled GitHub Action (`.github/workflows/keepalive.yml`) pings it so the free instance does not go to sleep. `scripts/build_hf_space.py` packages the same image for Hugging Face Spaces as a fallback host.

`scripts/benchmark_endpoint.py` measures any running endpoint and writes `reports/latency_<label>.md`. The report covers p50/p95/p99 per endpoint, a concurrency-5 run, the cold first request, server-side time from the `X-Process-Time-Ms` header, the schema checks and the monthly cost.

| Live cloud endpoint, API 1.7.0 (Render free, $0/month) | p50 | p95 | p99 | Server-side p50 |
| --- | ---: | ---: | ---: | ---: |
| `GET /api/health` | 715 ms | 824 ms | 849 ms | 1 ms |
| `POST /api/advice` | 719 ms | 841 ms | 1,093 ms | 8.8 ms |
| `POST /api/advice`, 5 concurrent | 693 ms | 945 ms | 11,630 ms | 12.8 ms |

*Measured on 4 December 2026 with 50 requests per row; full report in `reports/latency_cloud.md`.*

Almost all of the round-trip time is network distance to the hosting region; the model itself answers in about 10 ms. The free instance has a tenth of a CPU, so under concurrent load a few requests queue. In this run the slowest concurrent requests took up to 22 seconds, which drives the p99 above; every request still succeeded. If real traffic grows, a paid instance with a full CPU is the fix. In local Docker, `POST /api/advice` takes 20 ms at p50 (`reports/latency_docker_local.md`). The schema checks (negative quantity → 422, unknown field → 422, unknown market → 404) pass against the live service.

### 5.5 Logging, monitoring and secrets

Each request writes one structured JSON log line (request id, method, path, status, milliseconds) and returns `X-Request-ID` and `X-Process-Time-Ms` headers. `/api/health` exposes the version, model fingerprint, build time, scikit-learn version, start-up time, uptime and interval evidence.

**The service needs no secrets.** It reads no credentials or API keys. CORS origins are set by the `ALLOWED_ORIGINS` environment variable, and `.env` files are git-ignored. The container runs as a non-root user with a health check.

### 5.6 Tests and continuous integration

`python -m pytest mobile_app/backend -q` runs 22 tests:
- end-to-end API behaviour and the strict schema;
- determinism: the same seed and data give identical forecasts, and a saved artifact equals a fresh build;
- every guardrail warning;
- the crop-condition adjustments;
- the evaluation helpers (bootstrap, conformal, calibration);
- the data-quality helpers (Little's test, Cramér's V, ESD, VIF);
- eight leakage proofs.

On every push, `.github/workflows/ci.yml` runs these tests, builds the Docker image, smoke-tests and benchmarks the running container, and typechecks the app.

---

## 6. Reproducing everything

Use Python 3.12 (3.11 also works). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Re-run every analysis notebook** (Phase 2 to 3e, in order). This regenerates `figures/` and `data/processed/` from `data/raw/`:

```bash
python scripts/run_notebooks.py                       # executes in place
python scripts/run_notebooks.py 3d 3e --out build/nb  # selected notebooks, copies written elsewhere
```

**Test, build and serve the API:**

```bash
python -m pip install -r mobile_app/backend/requirements-dev.txt
python -m pytest mobile_app/backend -q                              # 22 tests, including determinism and leakage
docker build -f mobile_app/backend/Dockerfile -t multicrop-api .    # fits the model at build time
docker run --rm -p 8000:8000 multicrop-api                          # then open http://localhost:8000/docs
python scripts/benchmark_endpoint.py http://127.0.0.1:8000 --label local
```

**Run the app:** `cd mobile_app/mobile && npm install && npx expo start`. Point it at a server in Settings or through `EXPO_PUBLIC_API_URL`. See [`mobile_app/README.md`](mobile_app/README.md) for builds and store releases.

Every model uses `random_state=42`. Dependencies are pinned in `requirements.txt`, including xgboost 3.2.0; a newer xgboost changes the XGBoost tournament score. Every table is rebuilt from the committed raw data, so a re-run reproduces the committed numbers and figures. Re-executing Phase 3e gives a byte-identical summary and figures.

---

## 7. Repository map

| Path | Contents |
| --- | --- |
| `data/raw/` | Original tomato and carrot exports (never modified) |
| `src/transformers.py` | Validation, cleaning, as-of features, exact-date targets, chronological split with purge |
| `src/pipeline_builder.py` | Training-only `Pipeline` / `ColumnTransformer` preprocessing |
| `src/modeling.py` | Feature sets, baselines, change-predicting model wrapper, CV folds, storage economics |
| `src/evaluation.py` | Date-block bootstrap, conformal intervals, calibration and threshold helpers |
| `src/data_quality.py` | Little's MCAR test, Cramér's V, generalized ESD, VIF, correlation screens |
| `src/leakage.py` | Executable leakage proofs (isolation, scramble, truncation, training-only fit) |
| `phase1_strategy/` | Phase 1 audit report (PDF and LaTeX) and audit tables |
| `phase2_implementation/` | Phase 2 preprocessing notebook and IEEE reflection report |
| `phase3_modeling/notebooks/` | `phase3_model_selection` (tournament, selection, test, economics), `phase3b` (CIs, intervals, calibration, thresholds), `phase3c` (error analysis, shift, stress), `phase3d` (data hygiene, missingness, collinearity, shortcuts), `phase3e` (split integrity, leakage, deployed model) |
| `phase3_modeling/*.pptx, *.pdf` | Presentation decks for a non-technical audience |
| `figures/` | Figures written by the notebooks |
| `data/processed/` | Evidence tables and summaries (regenerated, not committed) |
| `mobile_app/backend/` | FastAPI service, advisor, crop-condition rules, Dockerfile, tests |
| `mobile_app/mobile/` | Expo / React Native app |
| `scripts/` | Notebook runner, endpoint benchmark, Hugging Face packaging |
| `reports/` | Latency benchmarks (cloud and local Docker) |
| `render.yaml`, `.github/workflows/` | Deployment blueprint, CI and keep-alive |

## 8. How the project developed

1. **Phase 1** audited the data and fixed the preprocessing and validation strategy before any modelling.
2. **Phase 2** turned that strategy into the reusable leakage-safe pipeline, with an IEEE reflection report.
3. **Phase 3** ran the model tournament, selection, the one-shot test and the sell/wait economics.
4. **Phases 3b to 3e** then took each part of the evaluation further:
   - 3b: uncertainty and calibration;
   - 3c: error analysis and robustness;
   - 3d: data hygiene, missingness and collinearity;
   - 3e: split integrity and leakage.
5. **Each finding was carried into the deployed product** as a feature change, an interval design or an API warning.

Planned next steps:
- measure real storage losses with farmers and cooperatives;
- add cabbage, red onion and Irish potato, which TangaBid also reports;
- add weather and festival signals.


## 9. Demonstration scenario

On the current data the deployed model never forecasts a rise, so the app always says "Sell now". To show what a "Wait" answer looks like, one fixed input is set aside as a demo: **Tomato, Musanze, 100 kg, 650 RWF/kg, condition "Turning"**. For exactly these inputs the server uses illustrative forecasts (690, 760 and 720 RWF/kg for days 1 to 3) instead of the model's, and the app answers "Wait 2 days". These forecasts are not model output. Every other input uses the real model. The rule is `DEMO_SCENARIO` in `mobile_app/backend/advisor.py`.
