# Phase 1 Logistic Regression baseline

## Population and outcome

The observation is a Gleditsch and Ward country at forecast origin year `t`. Set the forecast origin at the end of 31 December `t` in UTC. The outcome is whether at least one state-based armed conflict is coded as active for that country in calendar year `t+1`. Occurrence includes both continuing and newly active conflicts.

Use UCDP/PRIO’s conflict-year activity definition, which requires fighting over government or territory with at least one state government as a party and at least 25 battle-related deaths in the calendar year. The study population includes interstate, intrastate and internationalised intrastate conflict (types 2, 3 and 4). Record any excluded extrasystemic rows, whose disputed locations can fall outside the state system. Attribute intrastate cases to the state whose government or territory is disputed and interstate cases to each primary state listed in `gwno_loc`. [UCDP/PRIO v26.1 codebook](https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-261.pdf)

## Inputs and panel construction

| Pinned input | Fields used | Purpose |
| --- | --- | --- |
| [UCDP/PRIO Armed Conflict Dataset v26.1 CSV archive](https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-261-csv.zip) | `conflict_id`, `year`, `type_of_conflict`, `gwno_loc`, `version` | Source of qualifying activity between 1989 and 2025 and release verification |
| [UCDP Country-Year Dataset on Organized Violence within Country Borders v26.1 CSV archive](https://ucdp.uu.se/downloads/organizedviolencecy/organizedviolencecy-261-csv.zip) | `country_id`, `year`, `Version`, `country`, `region` | State and calendar-year keys, release verification and descriptive audit fields |

The published roster CSV uses `country_id` and `year` for the codebook's `country_id_cy` and `year_cy`. The loader checks the exact CSV member and its SHA-256 and records both archive hashes. The roster retains each provider-listed state-year. Spot checks compare Czechoslovakia's last roster year (1992), the Czech and Slovak entries (1993) and South Sudan's entry (2011) with historical records. [Roster codebook](https://ucdp.uu.se/downloads/organizedviolencecy/UCDP_OrganizedViolenceCY_Codebook_261.pdf) · [UN record on Czechoslovakia](https://www.un.org/en/node/123300) · [UN record on South Sudan](https://www.un.org/en/about-us/member-states/south-sudan)

First record the archive hashes and extracted file names. Cite both datasets with version numbers and the works required by UCDP. [UCDP attribution and download centre](https://ucdp.uu.se/downloads/) · [Gleditsch et al. (2002)](https://doi.org/10.1177/0022343302039005007) · [Sundberg and Melander (2013)](https://doi.org/10.1177/0022343313484347) · [Davies, Pettersson and Öberg (2026)](https://doi.org/10.1093/jopres/xjag046)

1. Check required fields, key types, released year ranges and uniqueness of the country-year roster and conflict-year keys. Verify that the roster respects state entry and exit years before using it to define eligibility. Split comma-separated `gwno_loc` values, trim them, and parse each code as an integer. Collapse multiple qualifying conflicts in the same country-year to a single active flag.
2. Compare positive keys with the roster. Log any extrasystemic conflicts excluded from the study and each missing, invalid or unmatched location. Unresolved locations preserve known positives and leave other activity values unknown in the affected year. Run outputs include the audits, and fitting requires resolution. Assign `1` for a mapped qualifying conflict or `0` for a covered country-year with none.
3. Start with each eligible roster key in origin year `t`. Join the same country’s activity at exactly `t−1` for the sole predictor and exactly `t+1` for the target. Require an observed lag and a covered outcome for scored rows, and report exclusions by reason and year. Outcome-year roster membership determines whether an evaluated label exists. It is never a model feature. A gap in membership or label coverage remains missing.

The single binary predictor is lagged UCDP activity. The additional year of lag allows the annual release to arrive before a December forecast in the intended timing design. Both the predictor and the target come from v26.1, so revisions in features, roster membership or training labels can benefit the historical benchmark. The scores measure retrospective performance. A point-in-time follow-up must reconstruct the feature and training-label vintages available by each forecast origin and retain the chosen final outcome release for scoring. [UCDP historical versions](https://ucdp.uu.se/downloads/olddw.html)

## Temporal split

Define split membership using `target_year = t + 1` and assign whole calendar years together.

| Split | Target years, inclusive | Origin years, inclusive |
| --- | --- | --- |
| Train | 1991–2012 | 1990–2011 |
| Validation | 2014–2018 | 2013–2017 |
| Test | 2020–2025 | 2019–2024 |

Leave target years 2013 and 2019 unused as one-year publication buffers between blocks. These gaps allow for the annual-release timing assumed above. Only dated archived releases can establish actual availability. Fit once on training rows, review validation results for protocol or implementation issues, and freeze the pipeline before scoring the test block. Keep the same fit for the final test.

## Model and evaluation

- Fit scikit-learn Logistic Regression with an intercept, L2 penalty, `C=1.0`, `solver="lbfgs"`, `max_iter=1000`, `tol=1e-4` and `class_weight=None`. Use one binary predictor and its estimated probability of class `1`. Require both classes in training and a converged fit. [scikit-learn LogisticRegression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html)
- On the same evaluation rows, compare Logistic Regression with the constant training-set prevalence and a persistence rule that outputs the lagged activity flag. The one binary predictor gives the model at most two scores. If the coefficient is positive, the model and persistence order countries the same way and tie on AP. Brier score captures differences in their probability estimates.
- Use average precision (AP) as the primary ranking metric and Brier score for probability error. Report pooled validation and test scores, row counts and prevalence, plus annual coverage and positive counts. Where an evaluation split has only one class, report the class support and Brier score and mark AP unavailable. [Average precision](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html) · [Brier score](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.brier_score_loss.html)

## Reproduction record

Use the [README commands](../README.md#run-phase-1) to create a run. Validation writes scores and predictions only for its own holdout. The test-stage run fits once on the train block and uses that fit for both holdouts. Each run has a status record. Use scores from a completed run.

| Output | Contents |
| --- | --- |
| `manifest.json`, `requirements-resolved.txt` | Provider URLs, release, archive and CSV hashes, date of processing, coverage, code hash, environment and timing policy |
| `mapping-audit.csv`, `roster-audit.csv` | Location mapping exceptions and state membership by code |
| `cohort-audit.csv` | Counts by origin year and region, with separate reasons for missing lag, missing target and excluded split years. Reason counts can overlap. |
| `country-year-panel.csv` | Test-stage export with every roster origin, eligibility, exact lag and target, and missing-value reasons |
| `model.json`, `held-out-predictions.csv`, `metrics.json` | Fit settings and coefficients, per-row forecasts from all three methods, and pooled metrics with annual class support |
| `run-status.json` | Run stage, completion status and any failure message |

With the same archives and environment, a clean rerun should reproduce the panel and metrics within numerical tolerance. The manifest records a new processing timestamp for each invocation. Record changes to the population, lag, sources, splits or evaluation in the [changelog](../CHANGELOG.md) before generating replacement results.

## Reference run

The 3 December 2026 run processed 7,132 roster country-years across 199 states. It found zero missing or malformed conflict locations, zero unmatched location codes and zero unknown activity labels. Within the split windows, 27 origins lacked the exact lag country-year and 3 lacked the exact target country-year. The first 172 origins require a lag before the release starts, and the final 196 require a label beyond it. The final eligible cohort has 6,342 rows.

| Split | Eligible rows | Positives | Prevalence |
| --- | ---: | ---: | ---: |
| Train | 4,186 | 636 | 15.19% |
| Validation | 980 | 169 | 17.24% |
| Test | 1,176 | 219 | 18.62% |

| Forecast | Validation AP | Validation Brier | Test AP | Test Brier |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6982 | 0.0589 | 0.7986 | 0.0453 |
| Training prevalence | 0.1724 | 0.1431 | 0.1862 | 0.1527 |
| Persistence | 0.6982 | 0.0622 | 0.7986 | 0.0442 |

On the 2020–2025 test block, Logistic Regression and persistence ranked the two lag groups identically. Persistence had the lower Brier score on that block. Compare both measures when judging the value of additional predictors.

All 24 unit tests passed in the reference environment and in a fresh Python 3.12 environment built from the saved dependency versions. The clean rerun reproduced every output byte for byte except the manifest's processing timestamp. The fitted model record also matched the validation-stage fit.
