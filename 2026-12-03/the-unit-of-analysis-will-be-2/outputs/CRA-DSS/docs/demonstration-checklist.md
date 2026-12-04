# CRA-DSS demonstration checklist

## Before the demonstration

- Open the pinned dashboard release and verify the Python 3.12 environment. Install `requirements.txt` and the project, run the tests, and check that the Phase 2 and Phase 3 run directories contain the documented manifests and verified exports. [Launch instructions](../README.md#run-phase-4) · [Phase 5 verification](phase5.md)
- Start Streamlit on loopback with both artifact paths. Keep the four published screenshots available for an offline presentation. [Dissertation screenshots](phase4.md#dissertation-screenshots)

## Demonstrate the research workflow

1. Point out the fixed-vintage label and the UCDP, WDI and V-Dem versions. Explain that the forecast origin precedes the target year and that the experiment assesses historical predictions on validation targets 2014–2018.
2. Select Ethiopia and target year 2016. Confirm forecast origin 2015, Random Forest probability 78.76%, and the Higher display band. Show historical probabilities, observed outcomes, the geographic coverage count and the Natural Earth attribution.
3. Open Model validation and compare the full-feature learners on the same 854 rows. Point out AP and Brier score, the persistence comparator, and the reliability diagram.
4. Open XGBoost SHAP for the same country-year. Identify the separate XGBoost probability of 77.48%. Explain global importance and the signed local contribution in model log-odds.
5. Select Bahamas for target year 2016. Confirm that the country view marks the probability unavailable and that the SHAP view marks the selected case unavailable. Published examples identify their own case.
6. Open Human review. Confirm the prompts appear after acknowledgment and link to the UN–World Bank prevention study and UN mediation guidance. Explain that any decision requires independent contextual evidence and human judgment. Switch the case and confirm the acknowledgment resets.
7. Finish with the uncertainty results and the GDELT feasibility decision. The validation period has informed development, real-time performance remains unverified, and future sentiment modelling needs better publication evidence and a longer comparable chronology.
