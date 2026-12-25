"""
config.py: central configuration for the ITSM high-priority ticket pipeline.

Dataset: ABC Tech ITSM incidents (46,606 tickets, Feb 2012 to Mar 2014).
Task A: flag Priority 1-2 tickets at intake time (binary, ~1.5% positive).
Task B: forecast weekly incident volume for staffing.
Everything tunable (paths, columns, splits, tuning budget, MLflow names) lives here.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

RAW_CSV = DATA_DIR / "itsm_incidents.csv"
DATE_FORMAT = "%d-%m-%Y %H:%M"
RANDOM_STATE = 42
TEST_SIZE = 0.20   # of all labelled tickets
VAL_SIZE = 0.25    # of the remaining train split -> 60/20/20 overall

TARGET = "high_priority"   # Priority 1 or 2

# ---- Feature policy: only what is known when the ticket is opened ----
# Impact and Urgency are excluded on purpose: they determine Priority through the
# priority matrix (>99% of combinations map to one Priority), so using them would
# just re-derive the lookup table. Post-resolution fields (closure code, handle
# time, reassignments, related records, reopen) are excluded because they are only
# known after the ticket has been worked on.
RAW_INPUT_COLS = ["CI_Name", "CI_Cat", "CI_Subcat", "WBS", "Category", "Open_Time"]
LOW_CARD_CATEGORICAL = ["CI_Cat", "CI_Subcat", "Category"]   # one-hot
HIGH_CARD_CATEGORICAL = ["CI_Name", "WBS"]                    # frequency-encoded (fit on train only)
TIME_FEATURES = ["open_hour", "open_dayofweek", "open_month"]

LEAKY_OR_POST_HOC_COLS = [
    "Impact", "Urgency", "Priority", "Status", "Alert_Status", "KB_number",
    "No_of_Reassignments", "Reopen_Time", "Resolved_Time", "Close_Time",
    "Handle_Time_hrs", "Closure_Code", "No_of_Related_Interactions",
    "Related_Interaction", "No_of_Related_Incidents", "No_of_Related_Changes",
    "Related_Change", "number_cnt", "Incident_ID",
]

# ---- Hyperparameter tuning (Optuna, stratified CV on the training split only) ----
CV_FOLDS = 3          # tuning folds (final comparisons use 5-fold CV)
TUNING_TRIALS = {"lightgbm": int(os.environ.get("LGBM_TRIALS", 30)),
                 "xgboost": int(os.environ.get("XGB_TRIALS", 15))}
TUNING_METRIC = "average_precision"   # PR-AUC: the right ranking metric for a 1.5% class

# Decision threshold policy, chosen on the validation split (never on test):
# the highest-precision threshold that still catches at least this share of
# high-priority tickets. Missing a P1/P2 ticket costs more than an extra review.
MIN_RECALL = 0.80

# ---- Forecasting ----
FORECAST_START = "2013-10-01"   # system fully adopted; earlier months are pilot/backfill
FORECAST_HORIZON = 4            # weeks
BACKTEST_ORIGINS = 6            # rolling-origin evaluation points

# ---- MLflow ----
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT = "itsm_high_priority"
MLFLOW_FORECAST_EXPERIMENT = "itsm_volume_forecast"
REGISTERED_MODEL = "itsm_high_priority_classifier"
