"""Load the raw MetroPT-3 CSV, clean it, cache it, and resample it to 1 minute."""

import numpy as np

import pandas as pd

from pdm import config

# Where the cached versions are saved
RAW_PARQUET = config.PROCESSED_DIR / "raw.parquet"
MINUTE_PARQUET = config.PROCESSED_DIR / "minute.parquet"

SENSOR_COLS = config.ANALOG_COLS + config.DIGITAL_COLS


def load_raw_csv(path=config.RAW_CSV) -> pd.DataFrame:
    """Read the original CSV and clean it. Slow (reads 208 MB of text)."""
    df = pd.read_csv(path)

    # 1. Drop the unnamed old index column (pandas names it "Unnamed: 0")
    unnamed_cols = [col for col in df.columns if col.startswith("Unnamed")]
    df = df.drop(columns=unnamed_cols)

    # 2. Text -> real datetime
    df[config.TIME_COL] = pd.to_datetime(df[config.TIME_COL])

    # 3. Sort by time, remove duplicate timestamps, use time as the index
    df = df.sort_values(config.TIME_COL)
    df = df.drop_duplicates(subset=config.TIME_COL)
    df = df.set_index(config.TIME_COL)

    # 4. Check that every column we expect is there
    missing = [col for col in SENSOR_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"These columns are missing from the CSV: {missing}")

    # 5. Keep only the sensor columns, as float32 to save memory
    df = df[SENSOR_COLS].astype("float32")
    return df


def load_raw(use_cache: bool = True) -> pd.DataFrame:
    """Return the cleaned 10-second data. Uses the parquet cache if it exists."""
    if use_cache and RAW_PARQUET.exists():
        return pd.read_parquet(RAW_PARQUET)

    df = load_raw_csv()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)  # make folder if needed
    df.to_parquet(RAW_PARQUET)
    return df


def resample_to_minutes(df: pd.DataFrame, rule: str = config.RESAMPLE_RULE) -> pd.DataFrame:
    """Average the readings inside each minute. Drop minutes with no data at all."""
    out = df.resample(rule).mean()
    out = out.dropna(how="all")  # "all" = drop a row only if EVERY column is NaN
    return out


def load_minute_data(use_cache: bool = True) -> pd.DataFrame:
    """Return the 1-minute data. Uses the parquet cache if it exists."""
    if use_cache and MINUTE_PARQUET.exists():
        return pd.read_parquet(MINUTE_PARQUET)

    raw = load_raw(use_cache=use_cache)
    minute = resample_to_minutes(raw)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    minute.to_parquet(MINUTE_PARQUET)
    return minute

def in_periods(index: pd.DatetimeIndex, periods, buffer: str = "0min") -> np.ndarray:
    """True for every timestamp inside any (start, end) period, widened by 'buffer' on both sides."""
    buffer = pd.Timedelta(buffer)
    mask = np.zeros(len(index), dtype=bool)
    for start, end in periods:
        mask |= (index >= pd.Timestamp(start) - buffer) & (index <= pd.Timestamp(end) + buffer)
    return mask


def split_train_test(feats: pd.DataFrame, exclude=None):
    """Train = before TRAIN_END minus the excluded episodes. Test = from TRAIN_END on.

    exclude: list of (start, end) periods to remove from training.
             None = use config.TRAIN_EXCLUDE, [] = remove nothing.
    """
    if exclude is None:
        exclude = config.TRAIN_EXCLUDE
    train_end = pd.Timestamp(config.TRAIN_END)

    train = feats[feats.index < train_end]
    excluded = in_periods(train.index, exclude, config.TRAIN_EXCLUDE_BUFFER)
    train = train[~excluded]

    test = feats[feats.index >= train_end]
    return train, test


def find_frozen(minute: pd.DataFrame, col: str = "Oil_temperature",
                min_minutes: int = None) -> np.ndarray:
    """True for minutes inside a run where `col` stays exactly the same for >= min_minutes."""
    if min_minutes is None:
        min_minutes = config.FROZEN_MIN_MINUTES

    values = minute[col]
    changed = values.diff().ne(0)                                   # value differs from previous minute
    gap = minute.index.to_series().diff() != pd.Timedelta("1min")   # time gap also ends a run
    run_id = (changed | gap).cumsum()                               # each run gets its own number

    run_length = values.groupby(run_id).transform("size")           # length of the run each minute is in
    return (run_length >= min_minutes).to_numpy()


def remove_frozen(minute: pd.DataFrame) -> pd.DataFrame:
    """Drop minutes where the logger seems frozen (sensor values stuck at one exact value)."""
    frozen = find_frozen(minute)
    return minute[~frozen]