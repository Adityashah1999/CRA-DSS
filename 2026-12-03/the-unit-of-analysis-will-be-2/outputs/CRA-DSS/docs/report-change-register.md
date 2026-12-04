# Dissertation report-change register

Use these topic headings to locate the corresponding sections in the dissertation.

| Chapter | Section | Revision and evidence |
| --- | --- | --- |
| Introduction | Research question and scope | Define the outcome as next-year state-based armed conflict occurrence, including continuing activity. Position CRA-DSS as a fixed-vintage retrospective prototype. [Outcome protocol](baseline.md#population-and-outcome) |
| Literature review | Media data and prevention | Distinguish GDELT event-record tone from population sentiment. Present prevention and mediation sources as background for human review. [GDELT assessment](gdelt-tone-feasibility.md) · [Review design](phase4.md#views-and-coverage) |
| Data | Sources, vintages and country crosswalks | Record UCDP v26.1, WDI 11 November 2026 and V-Dem Core v16. Include the original eligibility counts, complete-case attrition and geographic mapping coverage. [Evidence register](final-evidence-register.md) |
| Methods | Temporal alignment and model selection | Specify `t−1` UCDP, `t−2` external features and `t+1` outcome. Describe the original buffers and XGBoost training-only folds. [Temporal split](baseline.md#temporal-split) · [Tuning protocol](phase3.md#training-and-chronological-tuning) |
| Results | Matched model performance and calibration | Use the Phase 1 frozen test table and the Phase 2–3 matched validation tables. State the paired RF–XGBoost differences and uncertainty, including the sensitivity to omitted years. [Evaluation evidence](final-evidence-register.md#sample-and-results) · [Paired uncertainty](phase5.md#paired-random-forest-and-xgboost-uncertainty) |
| Explainability | Global and local SHAP | Attribute TreeSHAP and the signed log-odds contributions to XGBoost. Explain reconstruction and limits on causal interpretation. [SHAP verification](phase3-reference/shap-checks.json) |
| Implementation | Dashboard and decision support | Describe Random Forest as the country forecast layer and show a separate XGBoost example. Document the unavailable state, descriptive bands and human review. Include the actual screenshot captures. [Dashboard guide and screenshots](phase4.md#dissertation-screenshots) |
| Discussion | Validity and future work | Report fixed-vintage revisions, complete-case selection, shared geographic/time dependence and reuse of validation evidence. Present the GDELT timing gap and sentiment modelling as future work. [Phase 5 limitations](phase5.md) |
| Reproducibility appendix | Evidence and demonstration | Cite the pinned code revisions, input hashes, resolved environments, tests, figures and walkthrough. [Evidence register](final-evidence-register.md) · [Demo checklist](demonstration-checklist.md) |
