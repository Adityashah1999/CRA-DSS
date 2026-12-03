# Proposed Logistic Regression baseline

## Population and outcome

The observation is a Gleditsch and Ward country at forecast origin year `t`. Set the forecast origin at the end of 31 December `t` in UTC. The outcome is whether at least one state-based armed conflict is coded as active for that country in calendar year `t+1`. Occurrence includes both continuing and newly active conflicts.

Use UCDP/PRIO’s conflict-year activity definition, which requires fighting over government or territory with at least one state government as a party and at least 25 battle-related deaths in the calendar year. The study population includes interstate, intrastate and internationalised intrastate conflict (types 2, 3 and 4). Record any excluded extrasystemic rows, whose disputed locations can fall outside the state system. Attribute intrastate cases to the state whose government or territory is disputed and interstate cases to each primary state listed in `gwno_loc`. [UCDP/PRIO v26.1 codebook](https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-261.pdf)

## Inputs and panel construction

| Pinned input | Fields used | Purpose |
| --- | --- | --- |
| [UCDP/PRIO Armed Conflict Dataset v26.1 CSV archive](https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-261-csv.zip) | `conflict_id`, `year`, `type_of_conflict`, `gwno_loc` | Source of qualifying activity between 1989 and 2025 |
| [UCDP Country-Year Dataset on Organized Violence within Country Borders v26.1 CSV archive](https://ucdp.uu.se/downloads/organizedviolencecy/organizedviolencecy-261-csv.zip) | `country_id_cy`, `year_cy` | State roster and calendar-year keys for the same period |

First record the archive hashes and extracted file names. Cite both datasets with version numbers and the works required by UCDP. [UCDP attribution and download centre](https://ucdp.uu.se/downloads/) · [Gleditsch et al. (2002)](https://doi.org/10.1177/0022343302039005007) · [Sundberg and Melander (2013)](https://doi.org/10.1177/0022343313484347) · [Davies, Pettersson and Öberg (2026)](https://doi.org/10.1093/jopres/xjag046)

1. Check required fields, key types, released year ranges and uniqueness of the country-year roster and conflict-year keys. Verify that the roster respects state entry and exit years before using it to define eligibility. Split comma-separated `gwno_loc` values, trim them, and parse each code as an integer. Collapse multiple qualifying conflicts in the same country-year to a single active flag.
2. Compare positive keys with the roster. Log clearly out-of-population records and reasons. Resolve unexpected unmatched keys and incomplete location fields before assigning zeros to potentially affected states. Set an eligible, covered country-year to `1` if it has a mapped qualifying conflict and `0` if it has none.
3. Start with each eligible roster key in origin year `t`. Join the same country’s activity at exactly `t−1` for the sole predictor and exactly `t+1` for the target. Require an observed lag and a covered outcome for scored rows, and report exclusions by reason and year. Outcome-year roster membership determines whether an evaluated label exists. It is never a model feature. A gap in membership or label coverage remains missing.

The single binary predictor is lagged UCDP activity. The additional year of lag allows the annual release to arrive before a December forecast in the intended timing design. This experiment reads both the predictor and the target from v26.1, so revisions in features, roster membership or training labels can benefit the historical benchmark. The result will measure retrospective performance. A point-in-time follow-up must reconstruct the feature and training-label vintages available by each forecast origin and retain the chosen final outcome release for scoring. [UCDP historical versions](https://ucdp.uu.se/downloads/olddw.html)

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

Save the input manifest, code version, split boundaries, Python and resolved package versions, cohort audit, fitted coefficients and per-row held-out probabilities with the run. Include country code, origin year and target year with each prediction. A clean rerun using the same archives and environment should reproduce the panel and evaluation within numerical tolerance. Record any change to the population, lag, sources, split or evaluation in the [changelog](../CHANGELOG.md) before generating a replacement result.
