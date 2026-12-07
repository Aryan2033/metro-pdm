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