"""
state.py

Loads the donor pool and your exported Cox model ONCE at startup, and
holds them in memory for the life of the process. For a real deployment
you'd swap donor_pool for a real database query -- the matching functions
just need a pandas DataFrame with the right columns, so that swap doesn't
touch pipeline code at all.
"""
import os
import joblib
import pandas as pd

# Registers backend/app/pipeline on sys.path AND imports matching_pipeline
# under its bare module name ("matching_pipeline", not "app.pipeline.
# matching_pipeline") -- this must happen before joblib.load() below, so
# that the FittedCoxModel class pickle resolves to is the SAME class
# object the rest of the app uses for isinstance checks. See matching_
# service.py for the long version of why this matters.
from app import pipeline as _pipeline_bootstrap  # noqa: F401
import matching_pipeline as _mp  # noqa: F401

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
DONOR_POOL_PATH = os.path.join(DATA_DIR, "donor_pool.csv")
COX_MODEL_PATH = os.path.join(DATA_DIR, "cox_model.pkl")


class AppState:
    donor_pool: pd.DataFrame
    cox_model: object
    cox_model_loaded: bool

    def load(self):
        if not os.path.exists(DONOR_POOL_PATH):
            raise FileNotFoundError(
                f"Donor pool not found at {DONOR_POOL_PATH}. Run "
                f"`python data/generate_donor_pool.py` (or replace it with your "
                f"real donor data using the same column schema) before starting the server."
            )
        self.donor_pool = pd.read_csv(DONOR_POOL_PATH)

        if os.path.exists(COX_MODEL_PATH):
            self.cox_model = joblib.load(COX_MODEL_PATH)
            self.cox_model_loaded = True
        else:
            self.cox_model = None
            self.cox_model_loaded = False
            print(
                f"[WARN] No Cox model found at {COX_MODEL_PATH}. "
                f"/api/match will still return combined_score rankings, but "
                f"predicted-survival fields and the survival-curve chart data "
                f"will be omitted until you drop your exported cox_model.pkl there."
            )


state = AppState()
