# CRA-DSS

Conflict Risk Assessment and Decision Support System is an MSc Data Science research prototype. The initial objective is to estimate the probability of state-based armed conflict in the next calendar year for each eligible country-year.

Phase 1 uses Pandas to construct and audit the pinned UCDP panel and scikit-learn to fit and score the Logistic Regression baseline. XGBoost, SHAP and Streamlit belong to later phases.

## Research documents

- [Data availability and feasibility](docs/data-feasibility.md) covers UCDP, World Bank, V-Dem, ACLED and GDELT.
- [Logistic Regression baseline protocol](docs/baseline.md) defines the population, target, feature, split and evaluation.
- [Development plan](docs/development-plan.md) gives the work sequence and acceptance criteria.
- [Changelog](CHANGELOG.md) records design decisions that affect the dissertation.

## Project layout

~~~text
CRA-DSS/
  data/
    raw/                Local provider archives
    processed/          Reserved for later shared data products
  artifacts/            Local run directories with panels, audits and scores
  docs/                 Feasibility, protocol and development plan
  src/cra_dss/
    data/               Dataset access, mapping and panel construction
    features/           Feature timing and validation
    models/             Estimator fitting and prediction
    evaluation/         Temporal splitting and metrics
    explainability/     Coefficients and later SHAP explanations
    dashboard/          Later Streamlit interface
  tests/                Standard-library unit tests
  requirements-baseline.txt
  requirements.txt
  pyproject.toml
~~~

## Set up and test

Use Python 3.12. From the project directory on Windows PowerShell, create an environment, install the baseline dependencies and the package, and run its unit tests. The tests use small fixtures and run independently of the provider archives.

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

`requirements.txt` includes the later-phase stack.

## Phase 1 reference results

The reference run used target years 2020–2025 for the final test block. The repository includes the aggregate scores for all three forecasts, the input and code hashes, and the resolved Python package versions. [Metrics](docs/phase1-reference/metrics.json) · [Manifest](docs/phase1-reference/manifest.json) · [Recorded dependencies](docs/phase1-reference/requirements-resolved.txt)

To reproduce the run, create a fresh environment using the Python version in the manifest and install the recorded dependencies with `pip install -r docs/phase1-reference/requirements-resolved.txt` before installing the project. Compare the resulting `metrics.json` with the reference. The project keeps the source ZIPs, country-year panels and per-row predictions in local Git-ignored paths.
