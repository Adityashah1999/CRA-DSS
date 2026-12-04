# Development plan

## Phase 0 · Requirements and feasibility

This phase established the project scaffold, source assessment and study protocol.

## Phase 1 · Reproduce the UCDP baseline

1. Acquire the two pinned UCDP archives and record provenance. Implement the country-year roster and the conflict-to-country mapping in `cra_dss.data`.
2. Audit source schema, date ranges, state membership, unmatched location codes, duplicate keys and exclusions. Review the mapping and eligibility decisions before scoring. Check class support during development on training and validation rows and report test class counts with the frozen evaluation.
3. Build the exact-year lag and target in `cra_dss.features`. Add tests for interstate rows with multiple country codes, duplicate keys, missing years, the final year without a next-year outcome, and exclusions. Check that evaluation consumes the chronological split and the predictor allowlist.
4. Fit and evaluate the fixed Logistic Regression and comparators in `cra_dss.models` and `cra_dss.evaluation`. Save the manifest, cohort audit and held-out outputs. Close the phase after a clean rerun reproduces the recorded evaluation.

The [Phase 1 commands](../README.md#run-phase-1) expose audit, validation and test stages. Each stage writes a separate run record. Phase 1 is complete for the pinned retrospective experiment. The [reference run](baseline.md#reference-run) was reproduced from the recorded environment.

## Phase 2 · Assess incremental data value

Audit one World Bank indicator and one V-Dem Core indicator before expanding the feature set. Record their country crosswalks, release dates, missingness and usable years. Choose transformations using pre-test years and compare each addition with the UCDP baseline on identical eligible rows. Once the phase 1 test is scored, use those years for exploratory comparisons and reserve an untouched later block for any confirmatory comparison. Work with archived releases to assess sensitivity to revisions and to define a point-in-time subset. Scope GDELT as an optional media feature. Any ACLED experiment depends on the access and consent described in the feasibility assessment.

The [Phase 2 reference run](phase2.md#reference-run) completes the fixed-vintage validation comparison. The publication audit checked three November WDI editions. A point-in-time evaluation of earlier V-Dem and UCDP releases remains a separate study design.

## Phase 3 · Compare models and explain predictions

The [Phase 3 reference run](phase3.md#reference-run) compares XGBoost with the Phase 2 learners and historical persistence on the same matched cohort. Tuning uses expanding folds entirely within the original training years. The original validation block supplies the ranking and probability metrics, reliability diagnostics and global and local SHAP summaries.

## Phase 4 · Build the Streamlit interface

The [Phase 4 dashboard](phase4.md) uses the recorded Phase 3 validation run. It shows Random Forest probabilities and a geographic view, displays the XGBoost SHAP results in their own tab, and provides cited prompts for human review. The dissertation can use the verified screenshots to describe the fixed-vintage interface. A real-time forecast display depends on a verified point-in-time data pipeline.

## Phase 5 · Research validation and close-out

The [Phase 5 verification](phase5.md) replays the published validation outputs and checks the dashboard from a clean checkout. It adds conditional, paired uncertainty intervals and an archived GDELT coverage audit. The audit leaves sentiment modelling as a future extension. The [evidence register](final-evidence-register.md), [demonstration checklist](demonstration-checklist.md), and [report-change register](report-change-register.md) support the dissertation write-up and demonstration.

## Dissertation record

Update the [changelog](../CHANGELOG.md) when a change affects the study population, outcome definition, predictor timing, licence, evaluation or interpretation. Record the rationale, affected dissertation section and whether an earlier table, figure or result needs regeneration.
