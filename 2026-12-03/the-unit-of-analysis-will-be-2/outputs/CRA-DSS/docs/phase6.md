# Phase 6 · Provisional 2027 conflict forecasts

> Experimental prospective forecast. This research prototype has not been validated as an operational conflict early-warning system.

CRA-DSS generated the saved experimental forecast at **2026-12-08 21:49:18 UTC** using information available by **8 December 2026**. The forecast origin is 2026 and the target is next-year state-based armed conflict occurrence in 2027, including continuing conflicts. The year of origin was incomplete on the issue date, so the forecast is provisional. Eligibility uses the latest observed UCDP country roster from 2025.

[Architecture diagram](phase6-architecture.md) · [Forecast pipeline diagram](phase6-pipeline.md)

## Source and availability audit

| Input | Observation year | Verified release and evidence of availability | Licence |
| --- | --- | --- | --- |
| UCDP/PRIO Armed Conflict Dataset and UCDP Country-Year Dataset on Organized Violence within Country Borders | 2025 | Both v26.1 archives carry 8 June 2026 server modification dates. Uppsala University announced the 2025 results on 9 June 2026. [Provider download centre](https://ucdp.uu.se/downloads/) · [Announcement](https://www.uu.se/en/press/press-releases/2026/2026-06-09-ucdp-record-number-of-conflicts-between-states) | CC BY 4.0 |
| World Bank WDI GDP per capita in constant 2015 US dollars and total population | 2024 | Source 2 API responses report `lastupdated` 11 November 2026. The per-series responses each contain 266 entries before excluding aggregates, with 217 economy codes after filtering. [GDP per capita](https://data.worldbank.org/indicator/NY.GDP.PCAP.KD) · [Population](https://data.worldbank.org/indicator/SP.POP.TOTL) | CC BY 4.0 with [World Bank dataset terms](https://data.worldbank.org/summary-terms-of-use) |
| V-Dem Electoral Democracy Index and Judicial Constraints on the Executive Index | 2024 | Country-Year Core v16, March 2026. The pinned archive reports a 16 March server modification date and contains 179 coding units in 2024. [V-Dem documentation and release](https://v-dem.net/data/the-v-dem-dataset/) · [Coppedge et al. (2026)](https://doi.org/10.23696/vdemds26) | CC BY-SA 4.0 |

Each Phase 6 provider file was retrieved on 8 December 2026. The [forecast manifest](phase6-reference/forecast-manifest.json) records its URL, release evidence, UTC retrieval time, HTTP dates, and SHA-256. Publication evidence and HTTP retrieval dates serve different purposes. The World Bank economy metadata bytes match the Phase 2 snapshot. Both World Bank transforms use natural logs, and V-Dem scores use their original scale.

The archived Phase 2 crosswalk is checked by hash and used at indicator year 2024. The Phase 1 rules map UCDP conflict types 2–4 through `gwno_loc`. The forecasting panel uses the 2025 conflict flag at origin minus one and the 2024 external indicators at origin minus two. Unmapped rows, absent provider records, unavailable values and unresolved UCDP mappings retain missing-data reasons. Coverage depends on the 2025 roster and dated provider crosswalk. [Original outcome definition](baseline.md#population-and-outcome) · [Phase 2 mapping and timing](phase2.md#sources-and-timing)

## Model and inference

The main estimate uses **Random Forest** `cra-dss-rf-2027-v1` with the verified Phase 3 full-feature configuration. It has 300 trees, maximum depth 5, minimum leaf size 20, random seed 42 and one thread. The five ordered inputs are `lag_activity`, `log_gdp_per_capita`, `log_population`, `v2x_polyarchy` and `v2x_jucon`. The fit uses complete cases and requires no fitted scaler or imputer. The model and transformation settings are available in the reference directory and the manifest.

The original training block is target years 1991–2012. Its matched complete-case rows span 1992–2012 and contain **3,418 observations**, including 573 positives, across 170 countries. The project verifies the historical panel, matched cohort and crosswalk hashes before training. The refit repeats the previous model and settings without incorporating the earlier test block or 2027 labels. Logistic Regression, XGBoost and persistence remain in the historical comparisons. This single model produces the archived 2027 probabilities.

The [versioned model](phase6-reference/random-forest-2027.joblib) was reloaded for inference on the [validated features](phase6-reference/features-2027.csv). A separate replay reproduced the released probabilities exactly. Keep serialized estimators in trusted local checkouts. The public-facing dashboard reads verified CSV and JSON records.

### Uncertainty and explanations

The range is the 5th to 95th percentile of **200 refits**. Each refit draws complete histories for 170 training countries with replacement using seed 1706 and applies the same forest settings to the fixed 2027 features. This descriptive 90% range measures resampling variation conditional on the model, frozen predictors and training cohort. It gives no estimate of future distribution shifts or changes to source data. Correlated shocks across countries can reduce the information available from resampling.

TreeSHAP explains the same Random Forest class-1 probability in probability units. The five signed local contributions plus the expected probability reconstruct all 168 scored probabilities with a maximum absolute difference of approximately **1.61 × 10⁻¹⁵**. Global importance averages absolute contributions across those cases. This measure describes model associations. Causal or intervention effects require independent evidence. [Global attributions](phase6-reference/shap-global-2027.csv) · [Local attributions](phase6-reference/shap-local-2027.csv)

## Forecast coverage and released results

| UCDP region | Eligible | Scored |
| --- | ---: | ---: |
| Africa | 53 | 51 |
| Americas | 35 | 27 |
| Asia | 44 | 33 |
| Europe | 49 | 44 |
| Middle East | 15 | 13 |
| **Total** | **196** | **168** |

All 196 countries had a known UCDP lag. GDP per capita was observed for 187 countries, population for 194, and both governance indicators for 174. Missing inputs overlap, leaving 28 unavailable forecasts. The map represents 166 scored countries. The CSV retains each eligible country and reports 130 Low, 4 Moderate, 34 High and 28 Unavailable cases. Cutpoints of 20% and 50% are display categories. [Forecast CSV](phase6-reference/forecast-2027.csv) · [Data-quality report](phase6-reference/data-quality.json)

The derived Phase 6 reference data, forecasts, model and explanations are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) with acknowledgement to UCDP, the World Bank and V-Dem and their respective source terms. The World Bank indicator pages provide attribution to the original GDP and population contributors. Map boundaries use Natural Earth. [Dataset citations and attribution](../deploy/data-attribution.md)

## Evaluation and interpretation

| Scope | Evidence and limit |
| --- | --- |
| Historical validation, 2014–2018 | The refit reproduces all 854 archived probabilities. Average Precision is **0.871967** and Brier score **0.059707**. The block informed project development and its source snapshots can postdate individual historical origins. [Replay metrics](phase6-reference/historical-validation.json) |
| Previously examined Phase 1 test, 2020–2025 | This previously examined fixed-vintage baseline remains documented in Phase 1. Its results describe the Phase 1 model. [Phase 1 protocol](baseline.md#reference-run) |
| Experimental prospective forecast, 2027 | The model predicts probabilities using inputs available by the December 2026 cutoff. It leaves 28 probabilities blank. Any use requires human review and independent evidence. |
| Future evaluation | Once a UCDP release covers 2027, align its observed outcomes to the frozen country list and evaluate the archived forecasts. Report event prevalence, coverage, Average Precision, Brier score and calibration with the existing thresholds and scoring scope. |

The 2027 forecasts estimate annual country-level occurrence using lagged features. Incident-level prediction and intervention assessment require separate evidence. Coverage exclusions, source revisions, regional dependence, and unobserved changes during 2026–2027 limit generalisation. The previously examined historical model ranking should be read with the [Phase 5 paired uncertainty analysis](phase5.md#paired-random-forest-and-xgboost-uncertainty).

## Reproduce the run

From the nested project directory, create a Python 3.12 environment and install both research dependency sets for the full test suite.

```powershell
python -m venv .venv-phase6
.\.venv-phase6\Scripts\python.exe -m pip install -r requirements-phase3.txt -r requirements-phase6.txt
.\.venv-phase6\Scripts\python.exe -m pip install -e .
.\.venv-phase6\Scripts\python.exe -m unittest discover -s tests -v
```

To replay inference from a trusted checkout of the published artifacts:

```powershell
.\.venv-phase6\Scripts\python.exe -m cra_dss.phase6 --verify-saved-run docs/phase6-reference
```

To refit, supply the completed original [Phase 2 panel run](phase2.md#reproduction-and-attribution) as `artifacts/phase2-for-phase3`. If necessary, regenerate that panel with the exact archived Phase 2 input snapshots and `cra_dss.phase2 --audit-only`. Phase 6 checks it against the published SHA-256. Create the new run in a separate directory:

```powershell
.\.venv-phase6\Scripts\python.exe -m cra_dss.phase6 --download --phase2-run artifacts/phase2-for-phase3 --output-dir artifacts/phase6-2027
```

The command uses cached source files when present in `data/raw/phase6`. Preserve those six files and `retrievals.json` locally. If a provider updates a live endpoint, restore the exact pinned snapshot recorded in the manifest. A later replay records its actual creation date and keeps the 8 December information cutoff.

## Run the dashboard

```powershell
.\.venv-phase6\Scripts\python.exe -m streamlit run deploy/prospective_app.py --server.address 127.0.0.1
```

The four historical views remain available through the original entrypoint. The prospective entrypoint adds **2027 Experimental Forecast**. It also works with the lighter Python 3.12 dependencies in `deploy/requirements.txt` and the checked-in bundles. From the Git root, use `2026-12-03/the-unit-of-analysis-will-be-2/outputs/CRA-DSS/deploy/prospective_app.py` as the main file.

[Scored country screenshot](phase6-reference/screenshots/2027-scored-country.jpg) · [Unavailable country screenshot](phase6-reference/screenshots/2027-unavailable-country.jpg)

## Verification on 8 December 2026

All 70 Python 3.12 tests passed, including the 57 existing tests and 13 Phase 6 tests. The tests cover release cutoff, feature timing, mapping, missingness, probability bounds, resampling reproducibility, reordered columns, same-model SHAP and the five-tab UI. Historical metric hashes matched the archived values. The separate read-only Streamlit 1.54 runtime passed the four Phase 6 bundle and dashboard tests. A WebKit check confirmed startup, historical model attribution, the scored and missing 2027 states, both map and SHAP displays, and an exact byte match for the downloaded forecast CSV. The screenshots capture those two 2027 states.

## Dissertation changes

| Chapter | Recommended evidence |
| --- | --- |
| Introduction | Describe the added prospective research question, year offsets and provisional scope. |
| Methodology | Record the date cutoff, pinned licences and hashes, 2025 roster denominator, historical training cohort, unchanged preprocessing, and model bootstrap. |
| Results | Report archived historical validation, prior Phase 1 test, and prospective outputs with a separate table for each scope. Report the 28 unscored cases. |
| Explainability and implementation | Pair the Random Forest forecast and SHAP contributions. Use the new screenshot for 2027 and the existing figures for historical XGBoost and validation. |
| Discussion | Discuss vintage and exclusion limits, ethical interpretation, uncertainty, and the plan to score the frozen outputs once 2027 outcomes are available. |
