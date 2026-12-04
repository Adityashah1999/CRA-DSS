# Phase 3 · Models and explanations

## Study design

Compare XGBoost, Logistic Regression, Random Forest and historical persistence for next-year UCDP state-based armed conflict occurrence. Use the same Phase 2 matched country-year panel and seven feature sets. The anchor comparison combines the historical UCDP predictor with both World Bank and both V-Dem indicators. Each learner and benchmark uses the same matched training and validation rows for every feature set. The target remains conflict occurrence at `t+1`, historical conflict activity uses `t−1`, and all four external indicators use `t−2`. Training targets span 1991–2012 and validation targets span 2014–2018. This run excludes the previously examined 2020–2025 test years and the original buffer years. [Phase 1 protocol](baseline.md) · [Phase 2 protocol and coverage audit](phase2.md)

The runner checks target-year assignments and the exact observation-year offsets, eligible binary outcomes and UCDP lags, and complete-case flags. It verifies the matched-key SHA-256 against the completed Phase 2 run's manifest and records the input panel and manifest hashes. Keep the original Phase 2 input snapshots for a reference rerun. The Phase 2 coverage and publication audit applies to the same cohort.

## Training and chronological tuning

Refit the Phase 2 Logistic Regression and Random Forest configurations. Logistic Regression fits its scaler on the training block. Random Forest uses the fixed 300-tree configuration, depth 5 and minimum leaf size 20. Historical persistence assigns the binary lag as the probability, and the prevalence benchmark uses the positive fraction of the matched training cohort.

Tune one XGBoost configuration on the full feature set using expanding, whole-target-year folds within 1991–2012. Each fold skips one year after its fit window. Each grid candidate uses depths 2 or 3, 100 or 200 trees, and learning rates 0.03 or 0.08. Other settings are fixed, including `hist`, a binary logistic objective, minimum child weight 5, row subsampling 0.8, all columns, L2 penalty 1, seed 42 and one CPU thread.

| Fold | Fit target years | Buffer year | Score target years |
| --- | --- | ---: | --- |
| 1 | 1991–2000 | 2001 | 2002–2004 |
| 2 | 1991–2004 | 2005 | 2006–2008 |
| 3 | 1991–2008 | 2009 | 2010–2012 |

Select by the largest unweighted mean fold Average Precision, then the lowest mean Brier score and the declared grid order. Refit on all matched training rows and reuse the chosen settings across feature sets to keep feature comparisons consistent. The grid is small and settings optimised for the combined features may be suboptimal for subsets. The validation block is for scoring after the fit. The runner uses no early stopping, probability recalibration or validation-driven tuning.

## Evaluation

Report pooled Average Precision (AP, higher is better), Brier score (lower is better), matched sample sizes and positives. The reliability diagram compares mean forecast probability with the observed event fraction in each of ten fixed-width bins. Bins start at their lower edge, and the final bin includes 1. Report the count in each bin, the overall mean probability and its difference from observed prevalence, and expected calibration error (ECE), the mean absolute bin gap weighted by bin support. These diagnostics are descriptive. Sparse bins and dependence among repeated country-year observations limit interpretation of small gaps. [scikit-learn calibration guide](https://scikit-learn.org/1.7/modules/calibration.html)

## SHAP interpretation

Explain the full-feature XGBoost fit with tree-path-dependent TreeSHAP in raw log-odds. The training path frequencies define the reference distribution. The base margin plus the signed contributions reconstructs the model margin, and applying the logistic function recovers the predicted probability. The runner checks both reconstructions and rejects any change to the fitted feature order or validation prediction alignment. [TreeExplainer reference](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

Global importance is the mean absolute contribution over matched validation rows. Larger values indicate greater average influence on this model's margin, with direction omitted. For local examples, sort all validation predictions by probability, then country ID and target year to resolve ties. Use the nearest ranks to the 10th and 90th percentiles, with ranks measured across the sorted observations. Signed local contributions show which inputs move those forecasts above or below the base margin. Correlated predictors can share or redistribute attribution. SHAP describes this fitted model and its background distribution. Causal inferences require a separate research design.

## Reproduction

Install the Phase 3 dependencies and pass the path to a completed Phase 2 audit or validation run. The output directory must be new. [Commands](../README.md#run-phase-3)

The manifest records the input hashes, original sources, software and fitting settings. `metrics.json` contains scores and supports. `tuning.csv` contains every training-fold score and selected configuration. `calibration.csv` records counts and rates, and `shap-checks.json`, `shap-global.csv` and `shap-local.csv` record the explanation summaries. The CLI writes validation predictions, all-row SHAP values, and figures as SVG and 300 dpi PNG under the local ignored run directory.

## Limits on interpretation

This is a fixed-vintage retrospective study. UCDP v26.1, the 2026 WDI snapshot and V-Dem v16 include revisions from after the validation forecast origins. The lags enforce observation-year ordering, and the Phase 2 release audit shows gaps in point-in-time availability. Coverage excludes country-years without all four external indicators. Validation was previously used to report Phase 2, so these are comparative historical scores on a known validation block. A verified operational early warning claim would require archived information sets, a prespecified evaluation on new years and separate operational testing.

## Reference run

The 4 December 2026 run used 3,418 matched training rows of 4,186 eligible (573 matched positives) and 854 matched validation rows of 980 eligible (168 matched positives). The validation prevalence was 19.67%. The Phase 2 cohort digest reproduced, and the Logistic Regression, Random Forest and control AP and Brier scores matched the Phase 2 reference exactly. [Coverage by year](phase2-reference/availability-by-year.csv) · [Run manifest](phase3-reference/manifest.json)

The grid selected depth 3, 100 trees and learning rate 0.03. This configuration averaged 0.7756 AP and 0.0579 Brier across the three training folds. The validation table reports pooled scores on the identical 854 observations. [All fold results](phase3-reference/tuning.csv)

| Feature set | Logistic AP | Logistic Brier | Forest AP | Forest Brier | XGBoost AP | XGBoost Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UCDP only | 0.7110 | 0.0653 | 0.7110 | 0.0651 | 0.7110 | 0.0662 |
| UCDP plus socioeconomic | 0.8318 | 0.0614 | 0.8474 | 0.0608 | 0.8427 | 0.0599 |
| UCDP plus political | 0.7764 | 0.0652 | 0.7941 | 0.0695 | 0.7879 | 0.0671 |
| UCDP plus combined | 0.8358 | 0.0611 | 0.8720 | 0.0597 | 0.8663 | 0.0599 |
| Socioeconomic only | 0.5568 | 0.1177 | 0.5519 | 0.1149 | 0.5646 | 0.1155 |
| Political only | 0.2987 | 0.1484 | 0.3361 | 0.1423 | 0.3499 | 0.1418 |
| Combined external only | 0.5798 | 0.1138 | 0.6378 | 0.1041 | 0.6664 | 0.1041 |

Historical persistence recorded 0.7110 AP and 0.0691 Brier. Training prevalence recorded 0.1967 AP and 0.1589 Brier. In the full-feature comparison, Random Forest had the highest observed AP and lowest Brier score. The differences from XGBoost were 0.0056 AP and 0.00017 Brier, and the run gives no uncertainty estimate for those differences. [Scores at recorded precision](phase3-reference/metrics.json) · [Precision–recall figure](phase3-reference/figures/precision-recall.svg)

| Forecast | Mean probability | Difference from prevalence (percentage points) | ECE |
| --- | ---: | ---: | ---: |
| Logistic Regression, full features | 0.1708 | −2.59 | 0.0318 |
| Random Forest, full features | 0.1693 | −2.74 | 0.0428 |
| XGBoost, full features | 0.1706 | −2.61 | 0.0327 |
| Historical persistence | 0.1792 | −1.76 | 0.0691 |
| Training prevalence | 0.1676 | −2.91 | 0.0291 |

The full-feature models all predicted lower mean probabilities than the observed prevalence. For XGBoost, the lowest bin contains 649 rows, with a mean probability of 3.46% and an observed rate of 3.08%. The 0.10–0.20 bin has 45 rows, with a mean probability of 12.53% and an observed rate of 31.11%. The 0.20–0.30 bin has three rows, so its rate is sensitive to a single outcome. [Calibration bins](phase3-reference/calibration.csv) · [Reliability figure](phase3-reference/figures/reliability.svg)

Historical conflict activity ranked first globally at 1.479 mean absolute log-odds, followed by log population (0.446) and log GDP per capita (0.371). The rank-based local cases were Malta, target 2018 (1.24% model probability), and Ethiopia, target 2016 (77.48%). Historical conflict activity contributed −1.200 and +2.116 log-odds to those predictions, respectively. The largest reconstruction errors across the 854 cases were `2.053e-6` in log-odds and `2.663e-7` in probability. [Global summary](phase3-reference/shap-global.csv) · [Global SHAP figure](phase3-reference/figures/shap-global.svg) · [Local contributions](phase3-reference/shap-local.csv) · [Local SHAP figure](phase3-reference/figures/shap-local.svg) · [Consistency checks](phase3-reference/shap-checks.json)

All 40 unit tests passed from the isolated checkout. A fresh Phase 2 audit reproduced the input panel byte for byte, and the subsequent Phase 3 replay reproduced 18 outputs, including both figure formats. The manifests record their run times and Phase 2 manifest provenance separately. An independent calculation from the validation predictions verified AP, Brier score and ECE for all 23 forecasts.
