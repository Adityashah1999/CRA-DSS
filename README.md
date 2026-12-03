# CRA-DSS

Conflict Risk Assessment and Decision Support System is an MSc Data Science research prototype. The initial objective is to estimate the probability of state-based armed conflict in the next calendar year for each eligible country-year.

This release contains the feasibility assessment, experiment protocol, Python scaffold and tests for the proposed temporal split. The baseline remains unrun. The planned stack is Pandas for panel construction, scikit-learn for the Logistic Regression baseline, XGBoost and SHAP for later model comparison and explanation, and Streamlit for the decision-support interface.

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
    processed/          Local country-year panels
  artifacts/            Local audit and evaluation outputs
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

Use Python 3.12. From the project directory on Windows PowerShell, create an environment, install the scaffold in editable mode, and run its tests.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

For the baseline implementation phase, install only Pandas and scikit-learn.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-baseline.txt
~~~

To install the planned stack, use `requirements.txt`. Its direct pins specify the initial environment. The first empirical run will also record the resolved dependency versions and input hashes. Keep input archives, credentials, processed panels and run outputs local. The project’s Git ignore rules cover those paths.
