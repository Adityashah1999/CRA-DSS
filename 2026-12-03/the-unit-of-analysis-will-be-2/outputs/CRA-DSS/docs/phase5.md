# Phase 5 · Research validation

## Clean-checkout replay

The checkout matched the published Phase 4 tree. A fresh Python 3.12.13 environment installed the documented full requirements, including Streamlit 1.51.0 and Altair 5.5.0. The dependency check passed. The Phase 1 replay matched the published train and validation metrics. The Phase 2 audit reproduced the feature-panel bytes. Phase 3 reproduced the metrics, ordered validation predictions, SHAP values, tuning scores and SHAP consistency checks byte for byte. The Phase 1 2020–2025 test results remain archived.

The dashboard started in reference-only mode and with the regenerated Phase 2 and 3 artifacts. The end-to-end check verified the fixed-vintage label, source dates, map rendering and Natural Earth credit. Ethiopia’s target-2016 overview used 78.76% from Random Forest, and the XGBoost tab displayed 77.48% and its TreeSHAP contributions. Selecting Bahamas for 2016 showed an unavailable probability and unavailable local explanation. The prevention prompts and source links appeared after a human-review acknowledgment, and changing the case reset that state. All 47 original tests and all 53 tests with Phase 5 included passed. [Verification record](phase5-reference/clean-checkout.json) · [Demonstration checklist](demonstration-checklist.md)

## Paired Random Forest and XGBoost uncertainty

Use the full-feature predictions already saved for 854 matched validation rows, 168 positives, and 172 country clusters in target years 2014–2018. Resample whole countries with replacement 5,000 times using seed 1705. Each selected country brings all its observed validation rows and both forecasts. Calculate AP and Brier score for each model and their paired difference in each draw. Use the 2.5th and 97.5th percentiles as descriptive 95% intervals. All 5,000 replicates contained both outcome classes. [Country-cluster resampling methodology](https://doi.org/10.1111/j.1467-9868.2007.00593.x) · [Full results](phase5-reference/rf-vs-xgb-uncertainty.json)

| Metric | Random Forest | XGBoost | Forest minus XGBoost | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Average Precision | 0.87197 | 0.86633 | +0.00564 | [−0.01311, +0.02568] |
| Brier score | 0.05971 | 0.05988 | −0.00017 | [−0.00149, +0.00107] |

Both intervals include zero. Omitting target year 2014 reverses the pooled AP difference, and omitting 2016 gives a Brier difference of approximately +0.00000024. These checks support using “leading on the observed validation scores” for Random Forest. The historical validation period has already informed development. The intervals describe variation conditional on the saved fits and vintage. Training variance, shared shocks across countries, geographic dependence and future data revisions remain outside this analysis. Five target years provide limited evidence about variation across time.

~~~powershell
.\.venv\Scripts\python.exe -m cra_dss.research.uncertainty --phase2-run artifacts/phase2-for-phase3 --phase3-run artifacts/phase3-validation --output-dir artifacts/phase5-uncertainty
~~~

## GDELT feasibility

The archival audit screened 265 eligible Africa country-years from 35 verified GDELT 1.0 daily exports. It found 251 rows with both the Phase 2 predictors and sufficient dated media records. The currently served November 2013 files have post-origin modification dates. Screening for publication evidence leaves zero rows for the planned 2014 tuning fit, so sentiment modelling remains a future research extension. [Archive and coverage assessment](gdelt-tone-feasibility.md)

Use the [final evidence register](final-evidence-register.md) for the pinned code, datasets, scores and illustrations. The [report-change register](report-change-register.md) identifies the corresponding dissertation sections.
