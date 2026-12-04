# Phase 4 · Retrospective dashboard

## Scope and model attribution

The Streamlit dashboard displays the Phase 3 country-year validation release for state-based armed conflict occurrence, including continuing conflicts. Target years 2014–2018 correspond to forecast origins at the end of 2013–2017. The UCDP v26.1, WDI snapshot of 11 November 2026, and V-Dem Core v16 releases postdate those origins. The dashboard is a fixed-vintage retrospective research interface. Operational early-warning performance remains unverified. [Target definition](baseline.md#population-and-outcome) · [Publication audit](phase2.md#sources-and-timing) · [Phase 3 evaluation](phase3.md#reference-run)

Full-feature Random Forest led the observed validation comparison with 0.8720 Average Precision and 0.0597 Brier score. Its recorded model version is Phase 3 v0.4.0. XGBoost has a separate probability and TreeSHAP explanation on the SHAP tab. The dashboard keeps the observed target-year UCDP label distinct from the probability. [Reference metrics](phase3-reference/metrics.json) · [Model settings](phase3-reference/manifest.json)

## Views and coverage

- **Country overview** uses the selected country and target year. The Random Forest map and history display probabilities from the same full-feature fit. The observed history represents the eligible UCDP-based panel from 1991–2018, including the gap for omitted target year 2013. A gap in forecast coverage remains blank and is listed beneath the probability chart.
- **Model validation** compares all seven Phase 3 feature sets on the original matched validation rows. It includes Logistic Regression, Random Forest, XGBoost, historical persistence and training prevalence. The reliability diagram uses the full feature set.
- **XGBoost SHAP** shows global mean absolute contributions and signed local contributions in log-odds, with the XGBoost probability and base and predicted margins. If the selected case lacks row-level SHAP, the page identifies the unavailable explanation and labels each published reference example separately. Contributions describe the fitted model. Effects of potential interventions require independent evidence. [Phase 3 SHAP protocol](phase3.md#shap-interpretation)
- **Human review** offers optional questions about local evidence, participation and mediation context. The session acknowledgment applies to the selected country and year. These prompts apply across probability bands. Any use in decisions requires independent local evidence and human review. [UN and World Bank, *Pathways for Peace* (2018)](https://www.worldbank.org/en/topic/fragilityconflictviolence/publication/pathways-for-peace-inclusive-approaches-to-preventing-violent-conflict) · [UN Guidance for Effective Mediation (2012)](https://peacemaker.un.org/en/documents/united-nations-guidance-effective-mediation)

The visual bands are **Lower** below 20%, **Moderate** from 20% up to 50%, and **Higher** at 50% or above. They provide a consistent visual scale across years, with no intervention rule attached. **Unavailable** covers absent or unscored country-years and areas outside the eligible study population. The interface distinguishes unavailable values from recorded zero probabilities.

The offline map uses generalized Natural Earth 1:110m country polygons and tiny-country points. Features retain only WDI-compatible identifiers, display names and coordinates rounded to three decimal places. The join matches the Phase 2 year-specific World Bank economy code, with the Natural Earth Kosovo feature linked to the project’s `XKX` code. Where available the Natural Earth World Bank code takes precedence, followed by its extended ISO code and administrative code. Geographic boundaries are generalized and reflect the source cartography. Across all five validation years, 844 of 854 scored country-years appear on the map. Cabo Verde and Seychelles remain accessible through country selection. [Natural Earth v5.1.2 source tag](https://github.com/nvkelso/natural-earth-vector/tree/v5.1.2/geojson) · [Natural Earth terms](https://www.naturalearthdata.com/about/terms-of-use/)

## Reproduction and review

The country views require a completed Phase 2 run and a completed Phase 3 validation run. The loader validates the Phase 2 panel and cohort hashes, the recorded prediction and SHAP file hashes, and alignment by country, target year and outcome. Local SHAP contributions must reconstruct the saved XGBoost probabilities within the Phase 3 tolerances. The per-row files stay in Git-ignored run directories. Running the app without local artifacts opens the checked-in Phase 3 comparison and SHAP summaries. [Launch commands](../README.md#run-phase-4) · [Row artifact hashes](phase4-reference/row-artifacts.json)

The dashboard is read-only and uses the recorded 3,418 matched training rows and 854 matched validation rows. Of 980 eligible validation country-years, 126 lacked at least one external input and have no model probability. Keep the archived releases and the Phase 3 reference environment when regenerating the exact per-row files. Streamlit 1.51 requires Pillow below 13, so the Phase 3 lock with Pillow 13 and the dashboard dependencies can be installed in separate environments.

## Verification

The isolated checkout passed all 47 unit tests with Python 3.12.13, Streamlit 1.51.0 and Altair 5.5.0. The live browser check confirmed that Ethiopia’s 2016 target year displayed 78.76% on the Random Forest overview and 77.48% on the XGBoost SHAP tab. Selecting Bahamas for 2016 showed the unavailable probability and explanation states. The review acknowledgment reset for the new case. Both the predictions and the 854 local explanations came from the verified Phase 3 run.

## Dissertation screenshots

The PNGs are browser captures from the running Streamlit app on the verified Phase 3 artifacts. The overview and explanation captures use Ethiopia with target year 2016 and forecast origin 2015. The human-review capture shows the prompts after the acknowledgment. The captures used a 1520 × 1240 viewport at 2× pixel density in WebKit 27.2.

| Capture | Content |
| --- | --- |
| [Country overview](phase4-reference/screenshots/country-overview.png) | Random Forest probability, year controls, risk map and historical profile |
| [Model validation](phase4-reference/screenshots/model-validation.png) | Matched Average Precision, Brier score and calibration summary |
| [XGBoost SHAP](phase4-reference/screenshots/xgboost-shap.png) | Global importance and local XGBoost explanation |
| [Human review](phase4-reference/screenshots/human-review.png) | Acknowledgment and cited questions for independent review |
