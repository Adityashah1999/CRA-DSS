# CRA-DSS

Conflict Risk Assessment and Decision Support System is an MSc Data Science research prototype. The initial objective is to estimate the probability of state-based armed conflict in the next calendar year for each eligible country-year.

The Phase 6 branch adds a separate provisional 2027 experiment with a dated forecast bundle. [Phase 6 methods, results and dashboard launch instructions](docs/phase6.md)

Phase 1 constructs the pinned UCDP panel and fits the Logistic Regression baseline. Phase 2 adds World Bank and V-Dem indicators and a Random Forest comparison. Phase 3 compares XGBoost on the same matched observations and reports calibration and SHAP explanations. Phase 4 presents the verified retrospective results in Streamlit. Phase 5 verifies the release, quantifies paired validation uncertainty and audits historical media-tone feasibility.

## Research documents

- [Data availability and feasibility](docs/data-feasibility.md) covers UCDP, World Bank, V-Dem, ACLED and GDELT.
- [Logistic Regression baseline protocol](docs/baseline.md) defines the population, target, feature, split and evaluation.
- [Phase 2 protocol and results](docs/phase2.md) documents the World Bank and V-Dem joins, chronological validation and publication audit.
- [Phase 3 protocol and results](docs/phase3.md) documents training-only tuning, matched model comparisons, calibration and SHAP.
- [Phase 4 dashboard](docs/phase4.md) documents the country views, model attribution, risk bands and human review.
- [Phase 5 research validation](docs/phase5.md) records the clean-checkout replay, model uncertainty and GDELT decision.
- [Development plan](docs/development-plan.md) gives the work sequence and acceptance criteria.
- [Changelog](CHANGELOG.md) records design decisions that affect the dissertation.

## Project layout

~~~text
CRA-DSS/
  data/
    raw/                Local provider archives
    processed/          Reserved for later shared data products
  artifacts/            Local run directories with panels, audits and scores
  deploy/               Community Cloud entrypoint, dependencies and verified display bundle
  docs/                 Feasibility, protocol and development plan
  src/cra_dss/
    data/               Dataset access, mapping and panel construction
    features/           Feature timing and validation
    models/             Estimator fitting and prediction
    evaluation/         Temporal splitting, metrics and scientific figures
    explainability/     XGBoost SHAP explanations
    dashboard/          Retrospective Streamlit interface
    research/           Phase 5 uncertainty and media feasibility audit
  tests/                Standard-library unit tests
  requirements-baseline.txt
  requirements-phase3.txt
  requirements-dashboard.txt
  requirements.txt
  pyproject.toml
~~~

## Set up and test

Use Python 3.12. From the project directory on Windows PowerShell, create an environment, install the baseline dependencies and the package, and run its unit tests. The tests use small fixtures and run independently of the provider archives. Install the Phase 3 dependencies to run the XGBoost and SHAP tests.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

## Run Phase 1

Place the two original UCDP v26.1 ZIPs linked in the [baseline protocol](docs/baseline.md#inputs-and-panel-construction) in `data/raw/`. Each invocation writes a new directory. Run through validation to review the input audit and pre-test assessment, then run the frozen specification through test.

~~~powershell
.\.venv\Scripts\python.exe -m cra_dss.baseline --through validation --output-dir artifacts/ucdp-26.1-validation
.\.venv\Scripts\python.exe -m cra_dss.baseline --output-dir artifacts/ucdp-26.1-baseline
~~~

Use `--through audit` for schema, mapping and cohort checks without fitting. Use `--raw-dir` if the archives live elsewhere. Read `run-status.json` first. A completed test-stage run includes the country-year panel, model coefficients and three sets of held-out probabilities, with average precision and Brier score in `metrics.json`. [Output definitions](docs/baseline.md#reproduction-record)

## Phase 1 reference results

The reference run used target years 2020–2025 for the final test block. The repository includes the aggregate scores for all three forecasts, the input and code hashes, and the resolved Python package versions. [Metrics](docs/phase1-reference/metrics.json) · [Manifest](docs/phase1-reference/manifest.json) · [Recorded dependencies](docs/phase1-reference/requirements-resolved.txt)

To reproduce the run, create a fresh environment using the Python version in the manifest and install the recorded dependencies with `pip install -r docs/phase1-reference/requirements-resolved.txt` before installing the project. Compare the resulting `metrics.json` with the reference. The project keeps the source ZIPs, country-year panels and per-row predictions in local Git-ignored paths.

## Run Phase 2

Use the same Python environment and the two UCDP archives in `data/raw/`. Audit the inputs and matched coverage before fitting Logistic Regression, then score Random Forest on the same cohort. Use a new output directory for each stage.

~~~powershell
.\.venv\Scripts\python.exe -m cra_dss.phase2 --download-indicators --audit-only --output-dir artifacts/phase2-audit
.\.venv\Scripts\python.exe -m cra_dss.phase2 --learner logistic_regression --output-dir artifacts/phase2-logistic
.\.venv\Scripts\python.exe -m cra_dss.phase2 --learner random_forest --output-dir artifacts/phase2-forest
~~~

The download option fills missing World Bank and V-Dem inputs under `data/raw/phase2/` and reuses existing snapshots. Omit both stage flags to score both learners in one validation run. The manifests record the learner choice and a SHA-256 digest of the matched training and validation keys. Check the digest and the input hashes when comparing separately scored runs. [Phase 2 reference results](docs/phase2.md#reference-run)

### Phase 2 validation results

Phase 2 joins World Bank real GDP per capita and population and V-Dem Core v16 electoral democracy and judicial constraints to the UCDP panel through a dated country crosswalk. It uses the indicators from year `t−2`, UCDP conflict activity from `t−1`, and the original occurrence outcome in `t+1`.

All models used the same 3,418 training rows from target years 1991–2012 and 854 validation rows from 2014–2018, including 168 validation positives.

| Features | Logistic AP | Logistic Brier | Forest AP | Forest Brier |
| --- | ---: | ---: | ---: | ---: |
| UCDP only | 0.7110 | 0.0653 | 0.7110 | 0.0651 |
| UCDP + socioeconomic | 0.8318 | 0.0614 | 0.8474 | 0.0608 |
| UCDP + political | 0.7764 | 0.0652 | 0.7941 | 0.0695 |
| UCDP + both | 0.8358 | 0.0611 | 0.8720 | 0.0597 |

The complete-case restriction excluded 126 of 980 eligible validation rows. The selected World Bank and V-Dem releases postdate the forecast origins, so these results measure retrospective validation. The World Bank publication audit verified three archive editions, with November 2013 and 2015 still unchecked. Phase 2 excludes the previously examined 2020–2025 test block. [Full metrics](docs/phase2-reference/metrics.json) · [Coverage audit](docs/phase2-reference/availability-by-year.csv)

## Run Phase 3

Pass an existing completed Phase 2 run directory containing `feature-panel.csv`, `manifest.json` and `run-status.json`. The example uses a fresh Phase 2 audit built from the locally pinned inputs. To repeat the reference scores, use the exact input vintages and environment recorded in the Phase 3 manifest.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase3.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m cra_dss.phase2 --audit-only --output-dir artifacts/phase2-for-phase3
.\.venv\Scripts\python.exe -m cra_dss.phase3 --phase2-run artifacts/phase2-for-phase3 --output-dir artifacts/phase3-validation
~~~

For the reference environment, use `docs/phase3-reference/requirements-resolved.txt` in a fresh environment with the Python version in the manifest. The local run directory includes per-row predictions and SHAP contributions, aggregate scores and calibration bins, and figures in SVG and 300 dpi PNG. [Manifest](docs/phase3-reference/manifest.json) · [Recorded dependencies](docs/phase3-reference/requirements-resolved.txt)

### Phase 3 validation results

All three learners used 3,418 matched training rows (573 positives, target years 1991–2012) and 854 matched validation rows (168 positives, 2014–2018). Chronological folds within training selected the XGBoost settings. The validation block was used for evaluation, and the previously examined test block was excluded.

| Forecast | Average Precision | Brier score | Calibration error (ECE) |
| --- | ---: | ---: | ---: |
| Logistic Regression, UCDP + both indicator groups | 0.8358 | 0.0611 | 0.0318 |
| Random Forest, UCDP + both indicator groups | 0.8720 | 0.0597 | 0.0428 |
| XGBoost, UCDP + both indicator groups | 0.8663 | 0.0599 | 0.0327 |
| Historical persistence | 0.7110 | 0.0691 | 0.0691 |

The full-feature XGBoost averaged 0.1706 predicted probability against 0.1967 observed prevalence. Historical conflict activity had the largest mean absolute SHAP contribution. The scores and explanations describe a fixed-vintage retrospective experiment using revised data, with 126 of 980 eligible validation rows excluded for missing external predictors. All 40 unit tests passed. [Seven feature-set comparisons and figures](docs/phase3.md#reference-run) · [Machine-readable metrics](docs/phase3-reference/metrics.json)

## Run Phase 4

From the project directory, install the dashboard dependencies and the project into a Python 3.12 environment. Supply the completed Phase 2 and Phase 3 directories from the commands above. The dashboard verifies the local panel and country-year exports against the published reference.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m streamlit run src/cra_dss/dashboard/app.py --server.address 127.0.0.1 -- --phase2-run artifacts/phase2-for-phase3 --phase3-run artifacts/phase3-validation
~~~

Launch without the two run arguments to browse the published validation comparison, global XGBoost SHAP summary and two local examples. For country selection, the probability map and country trends, use the pinned runs or replay them in the Phase 3 reference environment. Keep that replay environment separate if its resolved dependencies conflict with Streamlit. Use `requirements.txt` for the full unit suite.

The country overview uses full-feature Random Forest probabilities. The XGBoost SHAP tab shows XGBoost's own probability and contributions. The dashboard labels the data vintage, flags unavailable country-year estimates, and offers cited discussion prompts after a human-review acknowledgment. [Dashboard methods and screenshots](docs/phase4.md)

## Deploy to Streamlit Community Cloud

Deploy the five-tab app from the Phase 6 feature branch. The 2027 estimates are provisional and the four historical tabs retain the fixed-vintage 2014–2018 evidence.

| Setting | Value |
| --- | --- |
| Repository | `Adityashah1999/CRA-DSS` |
| Branch | `feature/prospective-2027` |
| Main file path | `2026-12-03/the-unit-of-analysis-will-be-2/outputs/CRA-DSS/deploy/prospective_app.py` |
| Python version | `3.12` |
| Dependencies, detected automatically | `2026-12-03/the-unit-of-analysis-will-be-2/outputs/CRA-DSS/deploy/requirements.txt` |
| Suggested app subdomain, subject to availability | `cra-dss-2027` |
| Secrets | Leave empty |

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with access to the GitHub repository. Choose **Create app**, then **Yup, I have an app**.
2. Enter the repository, branch, main file path and subdomain. Open **Advanced settings**, select **Python 3.12**, leave secrets empty and save. Choose **Deploy**. Community Cloud runs from the Git root and reads its `.streamlit/config.toml`. [Deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [File organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization)
3. Open the assigned public URL in a signed-out browser. For Ethiopia’s historical 2016 target, check **78.76%** in **Country overview** and **77.48%** in **XGBoost SHAP**. Open **Model validation**, then confirm that **Human review** gates its prompts behind an acknowledgment. [Historical demonstration checklist](docs/demonstration-checklist.md)
4. Open **2027 Experimental Forecast** and verify the provisional label. Select Ethiopia to check the probability, bootstrap range and Random Forest attribution. Select Bahamas to check the unavailable state. Confirm the interactive map and that **Download forecast CSV** returns the 196-country file. [Forecast methods and coverage](docs/phase6.md)

The dashboard verifies the checked-in historical and forecast bundles and reads their saved predictions and explanations. It uses 854 scored historical validation country-years, 126 unavailable historical rows and 5,166 historical outcome rows. The 2027 forecast covers 196 eligible countries, with 168 estimates and 28 unavailable cases. The 2027 map represents 166 scored countries using the included Natural Earth geometry. The selector and CSV include all 196. The dashboard needs no provider downloads, local run folders or estimator loading. [Historical publication scope and attribution](deploy/data-attribution.md) · [Phase 6 attribution and licence](docs/phase6.md#forecast-coverage-and-released-results)

To run the same read-only app locally from the **Git repository root**, install the deployment requirements in a fresh Python 3.12 environment and launch the entrypoint.

~~~bash
CRA_DSS_PROJECT=2026-12-03/the-unit-of-analysis-will-be-2/outputs/CRA-DSS
python -m pip install -r "$CRA_DSS_PROJECT/deploy/requirements.txt"
PYTHONPATH="$CRA_DSS_PROJECT/src" python -m unittest discover -s "$CRA_DSS_PROJECT/tests" -p test_deployment.py
PYTHONPATH="$CRA_DSS_PROJECT/src" python -m unittest discover -s "$CRA_DSS_PROJECT/tests" -p test_phase6_dashboard.py
python -m streamlit run "$CRA_DSS_PROJECT/deploy/prospective_app.py" --server.address 127.0.0.1
~~~

To regenerate the historical bundle, run this command from the project directory in the Phase 3 environment with the project installed.

~~~bash
python -m cra_dss.dashboard.bundle --phase2-run artifacts/phase2-for-phase3 --phase3-run artifacts/phase3-validation --output-dir artifacts/community-cloud-bundle
~~~

## Phase 5 dissertation evidence

The clean checkout reproduced the Phase 1 train and validation metrics and the Phase 2 and 3 inputs and validation outputs. The paired Random Forest–XGBoost intervals include zero for AP and Brier differences on the already examined validation block. The dated GDELT audit found a publication gap at the first pilot training origin. Sentiment modelling remains a future research extension.

- [Final evidence register](docs/final-evidence-register.md) lists code revisions, data vintages, model settings, metrics, figures and screenshots.
- [Demonstration checklist](docs/demonstration-checklist.md) covers the actual dashboard views and their interpretation.
- [Report-change register](docs/report-change-register.md) maps evidence and limitations to dissertation sections.
- [Reproduction commands](docs/phase5.md) and [GDELT archive and feasibility audit](docs/gdelt-tone-feasibility.md) document the standalone Phase 5 analyses.
