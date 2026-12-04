# CRA-DSS dissertation evidence register

## Code and verification

| Evidence | Revision or record |
| --- | --- |
| Executable Phase 1–4 project verified in the clean checkout | [Published Phase 4 revision `347ca5b95274adc62597ba89d0b9d770474d98b1`](https://github.com/Adityashah1999/Codex/commit/347ca5b95274adc62597ba89d0b9d770474d98b1) |
| Frozen Phase 3 evaluation code and reference outputs | [Phase 3 revision `a5e23785ea8feeea0a512984b4c539f8b0ed5efa`](https://github.com/Adityashah1999/Codex/commit/a5e23785ea8feeea0a512984b4c539f8b0ed5efa) |
| Phase 5 analysis source | [Research code revision `ecf9d22a8f718733b5149d136072d62fd2e24ded`](https://github.com/Adityashah1999/Codex/commit/ecf9d22a8f718733b5149d136072d62fd2e24ded) |
| Reproduction and test evidence | [Clean-checkout record](phase5-reference/clean-checkout.json) · [Phase 5 protocol and verification](phase5.md) |

The clean checkout reproduced the uncertainty JSON and all three GDELT audit outputs byte for byte.

## Datasets and timing

| Source | Release and role | Evidence |
| --- | --- | --- |
| UCDP/PRIO Armed Conflict Dataset | v26.1. Types 2–4 mapped to the country-year roster. Binary activity at `t−1` and occurrence at `t+1`, including continuing conflicts. | [Phase 1 manifest and citations](phase1-reference/manifest.json) · [Outcome definition](baseline.md#population-and-outcome) |
| UCDP Country-Year Dataset on Organized Violence | v26.1. 7,132 roster rows across 199 states from 1989–2025. | [Phase 1 roster audit summary](baseline.md#reference-run) |
| World Bank WDI | 11 November 2026 snapshot. Real GDP per capita and total population at `t−2`, both log-transformed. | [Phase 2 source hashes](phase2-reference/manifest.json) · [Publication and coverage audit](phase2.md#sources-and-timing) |
| V-Dem Core | v16, March 2026. Electoral democracy (`v2x_polyarchy`) and judicial constraints (`v2x_jucon`) at `t−2`. | [Phase 2 source hashes](phase2-reference/manifest.json) |
| Natural Earth | v5.1.2 country polygons and tiny-country points for context. The dashboard map displays 844 of 854 scored validation country-years. | [Map method and attribution](phase4.md#views-and-coverage) |
| GDELT Event Database | 1.0 Daily Updates, 1–7 November at origin years 2013–2017. Archive audit of 35 files in the UCDP Africa region. The publication screen exposed a missing tuning fit year. | [Archive provenance and coverage](gdelt-tone-feasibility.md) |

## Model settings

| Forecast | Frozen settings or rule |
| --- | --- |
| Phase 1 Logistic Regression | Binary historical activity. Intercept, L2 regularization, `C=1`, `lbfgs`, 1,000 iterations, tolerance `1e−4`. |
| Phase 2–3 Logistic Regression | Same fit settings. Continuous predictors scaled on training only. |
| Random Forest | 300 trees, maximum depth 5, minimum leaf size 20 and seed 42. |
| XGBoost | 100 trees, maximum depth 3, learning rate 0.03, `hist`, binary logistic objective, minimum child weight 5, row subsampling 0.8, L2 penalty 1, seed 42 and one CPU thread. The configuration was selected on expanding training folds. |
| Benchmarks | A constant equal to training prevalence, and historical persistence from the binary `t−1` activity indicator. |

The original outcome-year blocks are training 1991–2012, validation 2014–2018, and Phase 1 test 2020–2025. Target years 2013 and 2019 are release buffers. Phase 2 and 3 use the original training and validation blocks with one matched complete-case cohort. [Phase 1 protocol](baseline.md#temporal-split) · [Phase 2 protocol](phase2.md#fixed-comparisons) · [Phase 3 tuning and parameters](phase3-reference/manifest.json)

## Sample and results

| Analysis | Fit rows (positives) | Evaluation rows (positives) | Result |
| --- | ---: | ---: | --- |
| Phase 1 validation | 4,186 (636) | 980 (169) | Logistic Regression AP 0.6982, Brier 0.0589. Persistence AP 0.6982, Brier 0.0622. |
| Phase 1 frozen test | 4,186 (636) | 1,176 (219) | Logistic Regression AP 0.7986, Brier 0.0453. Persistence AP 0.7986, Brier 0.0442. |
| Phase 2 full-feature validation | 3,418 (573) | 854 (168) | Logistic Regression AP 0.8358, Brier 0.0611. Random Forest AP 0.8720, Brier 0.0597. |
| Phase 3 full-feature validation | 3,418 (573) | 854 (168) | XGBoost AP 0.8663, Brier 0.0599. Persistence AP 0.7110, Brier 0.0691. Both Phase 2 learners' scores reproduced. |
| Phase 5 paired uncertainty | Saved Phase 3 fits | 854 (168) | Forest minus XGBoost AP +0.00564 and Brier −0.00017. Both country-resampled intervals include zero. |

Full metrics, feature-set comparisons, benchmarks and calibration are preserved in these records. [Phase 1 metrics](phase1-reference/metrics.json) · [Phase 2 metrics](phase2-reference/metrics.json) · [Phase 3 metrics](phase3-reference/metrics.json) · [Phase 3 calibration bins](phase3-reference/calibration.csv) · [Phase 5 uncertainty](phase5-reference/rf-vs-xgb-uncertainty.json)

## Figures and dissertation screenshots

| Item | Path |
| --- | --- |
| Precision–recall and probability reliability | [Precision–recall](phase3-reference/figures/precision-recall.svg) · [Reliability](phase3-reference/figures/reliability.svg) |
| XGBoost TreeSHAP | [Global SHAP](phase3-reference/figures/shap-global.svg) · [Local SHAP](phase3-reference/figures/shap-local.svg) · [Consistency checks](phase3-reference/shap-checks.json) |
| Country-year overview and geographic context | [Country overview](phase4-reference/screenshots/country-overview.png) |
| Matched validation charts | [Model validation](phase4-reference/screenshots/model-validation.png) |
| XGBoost contributions in the dashboard | [XGBoost SHAP](phase4-reference/screenshots/xgboost-shap.png) |
| Human review and prevention citations | [Human review](phase4-reference/screenshots/human-review.png) |

## Interpretation limits

- Fixed-vintage source values and labels can contain revisions made after each forecast origin. The historical validation block has informed development. Real-time performance and an independent new holdout remain unverified.
- Complete-case selection removes 126 of 980 validation rows. Map coverage omits 10 scored country-years from Cabo Verde and Seychelles. Their scores remain visible through country selection.
- Phase 5 resamples the saved country histories and conditions on the two fitted models. Common time shocks, spatial dependence and fitting variability remain unquantified.
- Random Forest supplies the country and map probabilities. TreeSHAP describes XGBoost’s fitted predictions. Human-review prompts cover evidence and local context. Intervention effects require independent evaluation. [Dashboard interpretation](phase4.md#scope-and-model-attribution)
- The GDELT audit supports a bounded feasibility finding. Temporal archive gaps prevent the planned model comparison, and event-tone sentiment modelling remains an extension. [Feasibility decision](gdelt-tone-feasibility.md#observed-availability-and-feasibility-decision)
