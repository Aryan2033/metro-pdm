"""Turn 1-minute sensor data into rolling-window features.

All windows look BACKWARDS only (no future data), so the same code
can run on a live stream later.
"""

import pandas as pd

from pdm import config


def add_helper_signals(minute: pd.DataFrame) -> pd.DataFrame:
    """Make simple per-minute signals that the rolling features are built from."""
    helper = pd.DataFrame(index=minute.index)

    # COMP = 0 means the compressor is pumping, so flip it: 1 = pumping
    helper["pumping"] = 1.0 - minute["COMP"]

    # 1 if the motor is (almost) off in this minute, else 0
    helper["motor_off"] = (minute["Motor_current"] < config.MOTOR_OFF_AMPS).astype(float)

    # How much 'pumping' changed since the previous minute (summed later = number of switches)
    step = helper["pumping"].diff().abs()

    # If the previous row is not exactly 1 minute earlier, there was a gap: don't count a switch
    time_since_prev = minute.index.to_series().diff()
    no_gap = time_since_prev == pd.Timedelta("1min")
    helper["pump_switch"] = step.where(no_gap, 0.0)

    # Raw signals we also want to summarise
    helper["Reservoirs"] = minute["Reservoirs"]
    helper["Motor_current"] = minute["Motor_current"]
    helper["Oil_temperature"] = minute["Oil_temperature"]

    return helper


def make_features(minute: pd.DataFrame, windows=None) -> pd.DataFrame:
    """Return one row per minute with rolling-window features for each window length."""
    if windows is None:
        windows = config.FEATURE_WINDOWS

    helper = add_helper_signals(minute)
    parts = []

    for w in windows:
        # e.g. "30min" -> 30 ; require at least half the window to have data
        window_minutes = pd.Timedelta(w) // pd.Timedelta("1min")
        roll = helper.rolling(w, min_periods=window_minutes // 2)

        feats = pd.DataFrame({
            f"pump_frac_{w}":          roll["pumping"].mean(),
            f"pump_switches_{w}":      roll["pump_switch"].sum(),
            f"motor_off_frac_{w}":     roll["motor_off"].mean(),
            f"motor_current_mean_{w}": roll["Motor_current"].mean(),
            f"reservoirs_max_{w}":     roll["Reservoirs"].max(),
            f"reservoirs_min_{w}":     roll["Reservoirs"].min(),
            f"oil_temp_mean_{w}":      roll["Oil_temperature"].mean(),
        })
        parts.append(feats)

    features = pd.concat(parts, axis=1)
    features = features.dropna()   # drop minutes where a window had too little data
    return features