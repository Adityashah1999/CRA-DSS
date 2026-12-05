"""Streamlit Community Cloud entrypoint for the nested CRA-DSS project."""

from pathlib import Path
import sys

DEPLOY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEPLOY_DIR.parent / "src"))

from cra_dss.dashboard.app import main

if __name__ == "__main__":
    main(deployment_bundle=DEPLOY_DIR)
