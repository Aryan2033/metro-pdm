"""All fixed settings for the project live here.
Other files import from this file instead of hard-coding numbers."""

from pathlib import Path

# ---------- Paths ----------
# __file__ is this file: metro-pdm/src/pdm/config.py
# .parents[0] = pdm, [1] = src, [2] = metro-pdm  (the project root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_CSV = PROJECT_ROOT / "data" / "raw" / "MetroPT3(AirCompressor).csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------- Columns ----------
TIME_COL = "timestamp"

ANALOG_COLS = [
    "TP2", "TP3", "H1", "DV_pressure",
    "Reservoirs", "Oil_temperature", "Motor_current",
]

DIGITAL_COLS = [
    "COMP", "DV_eletric", "Towers", "MPG", "LPS",
    "Pressure_switch", "Oil_level", "Caudal_impulses",
]

# ---------- Known air-leak failures (start, end) ----------
# Stored as plain strings here; we convert them to timestamps where we use them.
FAILURES = [
    ("2020-04-18 00:00", "2020-04-18 23:59"),
    ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"),
    ("2020-07-15 14:30", "2020-07-15 19:00"),
]

# ---------- Training ----------
TRAIN_END = "2020-04-01"      # train only on data BEFORE this date (assumed normal)
RESAMPLE_RULE = "1min"        # 10-second data -> 1-minute averages
RANDOM_SEED = 42

# ---------- Alarm rule ----------
ALARM_PERCENTILE = 99.9       # threshold = 99.9th percentile of training scores
ALARM_WINDOW = 10             # look at the last 10 minutes...
ALARM_MIN_HITS = 5            # ...alarm if at least 5 of them are above threshold

# ---------- Evaluation ----------
EARLY_WARNING_HOURS = 6       # an alarm up to 6 h before a failure counts as a hit

# ---------- Features ----------
FEATURE_WINDOWS = ["30min", "60min"]   # rolling window lengths
MOTOR_OFF_AMPS = 1.0                   # Motor_current below this = motor off

# ---------- Training data cleaning ----------
# Leak-like episodes found INSIDE the training period (see scripts/inspect_train_episodes.py):
# compressor pumped nonstop for a long time without reaching cutoff pressure.
# Not documented as failures, but physically not normal operation -> removed from training.
TRAIN_EXCLUDE = [
    ("2020-03-06 22:36", "2020-03-06 23:04"),
    ("2020-03-11 06:09", "2020-03-11 06:15"),
    ("2020-03-12 01:10", "2020-03-12 11:54"),
    ("2020-03-27 08:06", "2020-03-27 11:43"),
    ("2020-03-28 08:16", "2020-03-28 08:49"),
    ("2020-03-28 23:34", "2020-03-29 19:49"),
]
TRAIN_EXCLUDE_BUFFER = "2h"   # also remove 2 h before and after each episode

# ---------- Alarm episodes & evaluation ----------
ALARM_MERGE_GAP = "30min"     # alarm minutes closer than this = same alarm episode
POST_FAILURE_BUFFER = "3h"    # alarms up to 3 h after a failure ends are not counted as false

# ---------- Data quality ----------
FROZEN_MIN_MINUTES = 30   # Oil_temperature exactly constant this long = frozen logger, drop it

# ---------- MLflow and serving ----------
MLFLOW_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
MLFLOW_EXPERIMENT = "metro-pdm-baselines"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_BUNDLE = MODELS_DIR / "model_bundle.joblib"
MODEL_INFO = MODELS_DIR / "model_info.json"