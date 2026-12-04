# Phase 2 chronological validation

## Question and cohort

Assess whether lagged socioeconomic and governance information adds predictive value for next-year UCDP state-based conflict occurrence. Phase 2 uses the original target years 1991–2012 for training and 2014–2018 for validation. Whole years stay together, and the 2013 buffer stays excluded. The runner stops before the previously examined 2020–2025 test block. A future comparison on those test years would be exploratory. [Phase 1 target and split](baseline.md)

The denominator includes each Phase 1 eligible country-origin. The primary comparison uses complete cases across all four new variables, including for the refitted UCDP comparator. This keeps countries, target years and class support identical across models. Coverage outputs show how the complete-case restriction changes the cohort.

The four primary feature sets are UCDP only, UCDP plus socioeconomic indicators, UCDP plus governance indicators, and UCDP plus all four indicators. The external-only comparisons show how much predictive signal those sources have on the same cohort.

## Sources and timing

Real GDP per capita measures a country's income level, and population captures demographic scale. Electoral democracy and judicial constraints capture distinct aspects of governance. Using two indicators from each provider keeps the country mappings and publication gaps manageable to audit.

| Source and indicator | Observation year | Processing |
| --- | --- | --- |
| UCDP v26.1 active conflict | `t−1` | Original Phase 1 binary predictor |
| WDI `NY.GDP.PCAP.KD`, real GDP per capita in constant 2015 USD | `t−2` | Natural log of positive values |
| WDI `SP.POP.TOTL`, total population | `t−2` | Natural log of positive values |
| V-Dem Core v16 `v2x_polyarchy`, Electoral Democracy Index | `t−2` | Published score on its 0–1 scale |
| V-Dem Core v16 `v2x_jucon`, Judicial Constraints on the Executive Index | `t−2` | Published score on its 0–1 scale |

Use source-specific identifiers from the dated crosswalk and require the state to appear in the UCDP roster in the indicator year. The crosswalk covers alternate spellings and separately coded political units. It keeps the early Germany, Yugoslavia/Serbia, Soviet Union/Russia and North/unified Yemen transition periods unmapped for the modern series. East Germany and South Yemen can use their separate V-Dem units where estimates exist. World Bank aggregates are excluded. Each join uses an exact year, with no interpolation or carry-forward.

The two-year indicator lag provides a publication buffer. The fitted Phase 2 experiment still uses revised, fixed-vintage observations. WDI API `lastupdated` is a snapshot date, while the V-Dem v16 release is from March 2026. Both vintages postdate the validation origins. V-Dem's first public download was in January 2016. This rules out public V-Dem use at the 2013–2015 validation origins, and availability of an earlier edition in 2016 or 2017 cannot establish which v16 estimates were known then. [WDI revisions](https://datahelpdesk.worldbank.org/knowledgebase/articles/114939-how-are-revisions-managed) · [V-Dem Core v16](https://www.v-dem.net/data/the-v-dem-dataset/country-year-v-dem-core-v16/) · [V-Dem v16 codebook](https://www.v-dem.net/documents/70/codebook_v16.pdf)

The publication audit checks whether the matching `t−2` World Bank observation was present in each available November archive of validation origin year `t`. This checks historical presence only. GDP base years and provider values can differ between editions. Failed or missing archive downloads remain unchecked. The manifest records file hashes and the availability tables distinguish observations present in the archive from those found only in the retrospective snapshot. [WDI Archive API](https://datahelpdesk.worldbank.org/knowledgebase/articles/1886686-advanced-data-api-queries) · [World Bank DataBank archives](https://databank.worldbank.org/databases/archives)

## Fixed comparisons

Fit Logistic Regression and Random Forest for each feature set.

| Set | Inputs |
| --- | --- |
| UCDP | Lagged conflict activity |
| Socioeconomic only | Both WDI indicators |
| Political only | Both V-Dem indicators |
| Combined external only | Both WDI and both V-Dem indicators |
| UCDP plus socioeconomic | Lagged conflict and both WDI indicators |
| UCDP plus political | Lagged conflict and both V-Dem indicators |
| UCDP plus combined | Lagged conflict and all four external indicators |

Logistic Regression keeps the Phase 1 fit settings. The scaler fits only on training rows and applies only to the continuous predictors. Random Forest uses 300 trees, maximum depth 5, minimum leaf size 20 and random seed 42. The training prevalence and persistence controls use the matched cohort. Average Precision and Brier Score are pooled over matched validation rows. The experiment uses fixed configurations, so neither model selection nor parameter tuning uses the prior test block.

## Reproduction and attribution

Run the input audit first, then score Logistic Regression and Random Forest separately. Compare the matched-cohort digest in each manifest to verify that the stages used the same training and validation keys. [Stage commands](../README.md#run-phase-2)

The run stores the feature panel, validation predictions, metrics, source hashes, installed dependencies, and coverage tables by target year and by region. Counts distinguish absent roster membership, missing mappings, missing source rows, and source rows with null values. Source snapshots and per-row outputs are kept under Git-ignored paths. A new WDI extraction can contain revisions, so match the recorded hashes when repeating the reference run.

Attribute the World Bank and the providers named on each indicator page. V-Dem Core v16 is CC BY-SA 4.0. The compact concordance uses provider identifiers and is distributed under CC BY-SA 4.0 with attribution to UCDP, the World Bank and the V-Dem Project. The reference artifacts contain summary statistics and provenance. [GDP per capita](https://data.worldbank.org/indicator/NY.GDP.PCAP.KD) · [Population](https://data.worldbank.org/indicator/SP.POP.TOTL) · [World Bank data terms](https://data.worldbank.org/summary-terms-of-use) · [V-Dem v16 citation](https://doi.org/10.23696/vdemds26) · [V-Dem licensing](https://www.v-dem.net/about/faq/) · [UCDP downloads](https://ucdp.uu.se/downloads/)

## Reference run

The 4 December 2026 run fit on 3,418 of 4,186 eligible training rows and scored 854 of 980 eligible validation rows. The matched validation cohort had 168 positives, compared with 169 across the full eligible cohort. The complete-case restriction changes class prevalence, so compare models with the refitted UCDP baseline on the same rows.

| Feature set | Logistic AP | Logistic Brier | Forest AP | Forest Brier |
| --- | ---: | ---: | ---: | ---: |
| UCDP | 0.7110 | 0.0653 | 0.7110 | 0.0651 |
| Socioeconomic only | 0.5568 | 0.1177 | 0.5519 | 0.1149 |
| Political only | 0.2987 | 0.1484 | 0.3361 | 0.1423 |
| Combined external only | 0.5798 | 0.1138 | 0.6378 | 0.1041 |
| UCDP plus socioeconomic | 0.8318 | 0.0614 | 0.8474 | 0.0608 |
| UCDP plus political | 0.7764 | 0.0652 | 0.7941 | 0.0695 |
| UCDP plus combined | 0.8358 | 0.0611 | 0.8720 | 0.0597 |

Adding all four indicators to lagged conflict gave the highest observed validation AP and lowest Brier score for both learners. Every external-only set had lower AP and higher Brier error than its matched UCDP comparator. Persistence scored 0.7110 AP and 0.0691 Brier. Training prevalence scored 0.1967 AP and 0.1589 Brier.

| Validation feature | Observed | Unmapped | Null provider value |
| --- | ---: | ---: | ---: |
| Real GDP per capita | 955 | 10 | 15 |
| Population | 970 | 10 | 0 |
| Electoral democracy | 870 | 110 | 0 |
| Judicial constraints | 870 | 110 | 0 |

The reference WDI snapshot is dated 11 November 2026. November archives for 2014, 2016 and 2017 contain GDP for 181, 181 and 183 of the 194 mapped Phase 1 validation states in each corresponding origin year. Population is present for 193 of 194 in each. Archive retrieval for the November 2013 and 2015 editions did not return usable data, so those origin-year checks remain unknown. Of the 980 validation rows, 588 had origins before V-Dem's first public release. Every validation origin predates the fixed WDI and V-Dem vintages used to fit and score the models.

The repository records the run's full aggregate results, availability summaries, input hashes and dependency versions. [Metrics](phase2-reference/metrics.json) · [Availability by year](phase2-reference/availability-by-year.csv) · [Availability by region](phase2-reference/availability-by-region.csv) · [Manifest](phase2-reference/manifest.json) · [Recorded dependencies](phase2-reference/requirements-resolved.txt)

All 32 automated tests passed. A fresh run reproduced seven output files byte for byte. The manifests differed only in the run timestamp. An independent check reconstructed the feature joins and recalculated every validation score.

## Staged verification in 0.3.1

All 24 Phase 1 tests passed from the cleanup commit, and a replay of Phase 1 training and validation reproduced its published metrics. The Phase 2 audit ran before Logistic Regression, followed by Random Forest on the same rows. All 33 current tests passed. Independent calculations matched the published Phase 2 scores for both learners.

The audit and both learner runs shared the cohort digest `84ecef78135bf436d55a98a30bcd850fc8f7e502ccc2b6d6d6f9d7e744b96ff1`. Their train and validation sample sizes match the reference run above.
