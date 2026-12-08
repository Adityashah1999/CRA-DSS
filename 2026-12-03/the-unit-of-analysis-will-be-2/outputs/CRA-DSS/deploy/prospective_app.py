"""Launch the historical dashboard with the separate provisional forecast tab."""

from pathlib import Path
import sys

DEPLOY_DIR = Path(__file__).resolve().parent
PROJECT_SOURCE = str(DEPLOY_DIR.parent / "src")
if PROJECT_SOURCE not in sys.path:
    sys.path.insert(0, PROJECT_SOURCE)

from cra_dss.dashboard.app import main

if __name__ == "__main__":
    main(deployment_bundle=DEPLOY_DIR, forecast_directory=DEPLOY_DIR.parent / "docs" / "phase6-reference")
