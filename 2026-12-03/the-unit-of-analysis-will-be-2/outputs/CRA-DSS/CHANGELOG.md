# Changelog

Record research design and implementation changes that could affect the dissertation. For each entry, include the decision, rationale, affected dissertation section and any prior outputs that need to be regenerated.

## Phase 6 · 2026-12-08

| Decision | Rationale and dissertation impact |
| --- | --- |
| Added a provisional 2027 experiment using the 2025 roster and conflict flag, 2024 socioeconomic and governance measures, and an explicit 8 December 2026 cutoff. | Methods and Results can report the fixed source vintages and 168 scored out of 196 eligible countries. |
| Refit the frozen Random Forest settings and checked the archived validation probabilities before running inference. | Historical metrics remain the dissertation evidence for chronological validation. The prospective forecast has its own manifest, country-bootstrap ranges and Random Forest TreeSHAP. |
| Added a prospective entrypoint with a fifth tab for the 2027 experiment. | The demonstration can show missing cases and model attribution in the new tab, alongside the four historical views. |

[Phase 6 documentation and reproduction instructions](docs/phase6.md)

## Dashboard responsiveness · 2026-12-05

| Decision | Rationale and dissertation impact |
| --- | --- |
| Attached geometry after composing the map and limited model-filter and acknowledgment updates to their own panels. | The demonstration appendix can describe faster interaction with the same country-year outputs and SHAP values. |

## Community Cloud deployment · 2026-12-04

| Decision | Rationale and dissertation impact |
| --- | --- |
| Added a read-only Community Cloud entrypoint and a separate Python 3.12 runtime with Streamlit 1.54.0 and Pillow 12.3.0. | The demonstration appendix can cite the GitHub entrypoint and setup steps. The Streamlit version includes the fix for local Windows previews. The original research environment remains available. |
| Published a verified display bundle with the saved Random Forest and XGBoost probabilities, exact XGBoost SHAP export, missing-input labels and UCDP outcome history. | The implementation appendix can report 854 scored and 126 unscored validation rows. The methodology and evaluation evidence still refer to the original Phase 1–5 outputs. |
| Recorded original data vintages, upstream attribution and CC BY-SA 4.0 terms for the derived bundle. | The data appendix can document the scope of public distribution. The demonstration continues to use fixed-vintage retrospective data. |

## Phase 5 · 2026-12-04

| Decision | Rationale and dissertation impact |
| --- | --- |
| Replayed the Phase 1–3 validation outputs and checked both dashboard startup modes from a clean checkout. | The replication appendix can cite the saved comparison and browser checks. The earlier reference outputs remain the dissertation evidence. |
| Added paired country-resampled uncertainty for the saved Random Forest and XGBoost predictions and a leave-one-target-year-out check. | The Results chapter should report the observed validation ordering with both intervals crossing zero and describe the reused validation period. |
| Audited 35 pinned GDELT 1.0 exports for Africa country-years. A post-origin archive modification date blocks the planned tuning fit. | The Data and Future Work sections should document the publication screen and the media coverage gaps. The Streamlit dashboard uses the verified fixed-vintage inputs. |
| Added the evidence register, demonstration checklist and chapter-by-section report-change register. | The dissertation’s figures, screenshots and reproducibility appendix can cite immutable sources and the verified scope of the research prototype. |

All 53 tests passed. The GDELT feasibility audit reported coverage and retained sentiment analysis as a future extension. [Phase 5 verification and results](docs/phase5.md)

## Phase 4 · 2026-12-04

| Decision | Rationale and dissertation impact |
| --- | --- |
| Lead the Streamlit country view with full-feature Random Forest, and label all TreeSHAP contributions and local probabilities as XGBoost. | The Implementation and Results chapters should distinguish the selected validation learner from the explained fit. The original Phase 1–3 scores and figures provide the reference. |
| Verify the frozen panel, predictions, and SHAP values against the published manifests, hashes, ordered keys, and reconstruction checks. | The replication appendix should record the run paths and package versions. The interface reads saved validation outputs and shows missing predictions as unavailable. |
| Use descriptive bands of below 20%, 20% to below 50%, and 50% or above. Map countries through the dated World Bank codes and public-domain Natural Earth geometry. | The Methods chapter should describe the bands as display choices and report geographic coverage separately from model eligibility. |
| Gate cited prevention discussion prompts on a session acknowledgment of human review. | The Decision Support section should explain how independent local evidence and human judgement inform any interpretation or action. Predictive contributions do not establish intervention effects. |

The dashboard uses fixed-vintage data on target years 2014–2018. Source releases postdate the forecast origins. The verified panel contains 980 eligible validation rows, with 854 predictions and 854 local XGBoost explanations. The map renders 844 scored country-years across the five years. All 47 unit tests passed and the browser checks confirmed model attribution, the unavailable state and the human-review acknowledgment. [Dashboard protocol and verification](docs/phase4.md) · [Dissertation screenshots](docs/phase4.md#dissertation-screenshots)

## 0.4.0 · 2026-12-04

| Decision | Rationale and dissertation impact |
| --- | --- |
| Fit XGBoost alongside the fixed Logistic Regression and Random Forest models on the verified Phase 2 matched panel. Retain the seven feature sets and the persistence and training-prevalence controls. | The Methods chapter should cite the original outcome, complete-case restriction, year offsets and validation years. The Phase 1 and 2 reference records remain valid. |
| Select one grid configuration for all feature sets with three expanding 1991–2012 training folds and one-year buffers. Rank candidates by mean fold AP with Brier score and grid order as tie-breakers. | The Evaluation chapter should distinguish internal tuning folds from the original 2014–2018 validation block and the excluded 2020–2025 test block. |
| Report AP, Brier score and fixed-bin reliability with support, mean probability and expected calibration error. | The Results chapter should treat the metrics as complementary and discuss sparse bins and complete-case coverage. |
| Explain the full-feature XGBoost with tree-path-dependent TreeSHAP in log-odds and choose two validation examples by predicted probability rank. | The Explainability chapter should document the background distribution, additivity checks and limits on causal interpretation. The replication appendix should cite the input hashes, pinned XGBoost and SHAP versions, and vector figures. |

The matched validation block contained 854 rows and 168 positives. With the full feature set, XGBoost scored 0.8663 AP and 0.0599 Brier, Logistic Regression scored 0.8358 and 0.0611, and Random Forest scored 0.8720 and 0.0597. Persistence scored 0.7110 and 0.0691. The Phase 2 comparison scores reproduced exactly, all 40 tests passed, and SHAP reconstructed the model probabilities within `2.67e-7` on the validation cohort. These scores reflect revised, fixed-vintage data and a known validation period. [Phase 3 reference run](docs/phase3.md#reference-run)

## 0.3.1 · 2026-12-04

- Reverified the clean Phase 1 tree and its published reference files before running Phase 2. Git bundle delivery files are now ignored by the workspace.
- Added separate audit, Logistic Regression and Random Forest runs. The manifest records the selected learner and a digest of the matched country-year keys, so the dissertation can cite the same cohort for each learner.
- Designated the four UCDP-centred comparisons as the primary results. The original outcome, split years and feature definitions still govern the experiment.

### Release verification

The World Bank and V-Dem integration rerun reproduced the reference coverage and all validation scores. All 33 tests passed. On the 854 matched validation rows, adding both indicator groups to UCDP gave Logistic Regression 0.8358 Average Precision and 0.0611 Brier score, and Random Forest 0.8720 and 0.0597. The corresponding UCDP-only scores were 0.7110 and 0.0653 for Logistic Regression and 0.7110 and 0.0651 for Random Forest. The dissertation should report the complete-case coverage and the retrospective release timing. The publication checks for two World Bank archive years remain unresolved, and the previous test block was excluded. [Phase 2 results](docs/phase2.md#reference-run)

## 0.3.0 · 2026-12-04

| Decision | Rationale and dissertation impact |
| --- | --- |
| Removed 22,006 tracked scratch paths, including duplicate data, run directories and virtual environments. Preserved the canonical Phase 1 references and added local ignore rules. | The replication appendix should link to the versioned reference records and document the separately acquired source files. |
| Added lag-two WDI GDP per capita and population and two V-Dem Core governance indices. Joined through a dated state crosswalk and retained explicit missingness reasons. | The Data and Methods chapters should specify the exact year, identifiers, geographic transitions and complete-case attrition. |
| Compared socioeconomic-only, political-only, combined and incremental feature sets with refitted UCDP controls on one matched cohort. Used fixed Logistic Regression and Random Forest settings and the original validation period. | The Results chapter should report paired validation scores and coverage. Previously examined test years fall outside this run. |
| Audited selected historical World Bank archives and the public V-Dem release schedule. | The Limitations chapter should distinguish archive presence from availability of the exact revised values used in the experiment. |

## 0.2.0 · 2026-12-03

| Decision | Rationale and dissertation impact |
| --- | --- |
| Validate the two official v26.1 CSV payloads by SHA-256. Use the downloaded roster headers `country_id` and `year` for the codebook's corresponding fields. | The Data chapter should document the exact archive members, checksums and naming discrepancy. Country names and regions support the audit. |
| Resolve conflict locations using exact Gleditsch and Ward codes and calendar years. An unresolved location sets otherwise negative activity to missing for that year and blocks scoring. | The Methods chapter should specify the audit and document the treatment of potential false negatives. Source corrections require a new manifest and a rerun. |
| Report missing exact-year joins by reason, including state entry and exit, years beyond the release, and unresolved activity. Retain all origin rows in the full panel. | The Methods and Results chapters should describe cohort exclusions and reproduce their counts from the audit. |
| Fit only the prescribed binary lag on the original training years and reuse that fit for the two holdouts. Score Logistic Regression, training prevalence and persistence on paired rows with AP and Brier score. | The Evaluation chapter should cite the chosen outcome, split windows and comparators. Interpret scores as a retrospective, fixed-vintage benchmark. |

### Reference run verification · 2026-12-04

Reran the full Phase 1 baseline on the pinned archives and passed all 24 unit tests. The fitted model, predictions and scores reproduced byte for byte. The aggregate metrics, archive hashes and resolved dependencies are versioned for the dissertation's Evaluation and Results chapters. [Reference results](README.md#phase-1-reference-results)

## 0.1.0 · 2026-12-03

| Decision | Rationale and dissertation impact |
| --- | --- |
| Defined next-year occurrence on the Gleditsch and Ward state roster. Use UCDP/PRIO conflict types 2–4 and the state attribution in `gwno_loc`. | The Methods chapter should specify inclusion, interstate attribution and the treatment of continuing conflicts. |
| Pinned UCDP v26.1 for annual labels and the roster. Reserved WDI and V-Dem for structural-feature experiments, GDELT for a media-feature study, and ACLED for use within its applicable access and consent terms. | The Data chapter should document each source’s role, coverage, licence and version. Report join losses when measured. |
| Proposed one binary predictor from `t−1` for a target at `t+1`, whole-year splits and two publication buffers. | The Evaluation chapter should state the lag, held-out years and comparators. The Limitations chapter should describe the use of revised, fixed-vintage data in a retrospective design. |
| Created the Python package scaffold, dependency lists, development plan and unit tests for the target-year boundaries. | The Implementation chapter can describe the modular layout. Empirical results and performance claims await the phase 1 run. |
