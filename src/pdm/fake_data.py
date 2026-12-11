"""Generate a small fake MetroPT-3-like dataset with one known air leak.

Used by tests and demos, so they run in seconds without the real 208 MB file.
"""

import numpy as np
import pandas as pd

FAKE_START = "2020-01-01"
FAKE_LEAK_START = "2020-01-02 12:00"
FAKE_LEAK_END = "2020-01-02 18:00"


def make_fake_raw(days: int = 3, start: str = FAKE_START,
                  leak_start: str = FAKE_LEAK_START, leak_end: str = FAKE_LEAK_END,
                  seed: int = 0) -> pd.DataFrame:
    """Return raw 10-second data in the same format as the real CSV (incl. 'Unnamed: 0')."""
    rng = np.random.default_rng(seed)     # random numbers, but the same every run (seed)

    times = pd.date_range(start, periods=days * 24 * 360, freq="10s")   # 360 steps per hour
    n = len(times)
    leaking = (times >= pd.Timestamp(leak_start)) & (times <= pd.Timestamp(leak_end))

    pressure = np.zeros(n)
    pumping = np.zeros(n, dtype=bool)
    oil = np.zeros(n)

    p, pump, temp = 9.0, False, 60.0      # starting state
    for i in range(n):
        if p <= 8.2:
            pump = True                   # pressure low -> compressor on
        if p >= 10.0:
            pump = False                  # pressure full -> compressor off

        air_used = 0.01 + (0.05 if leaking[i] else 0.0)   # leak = extra air loss
        p += (0.06 if pump else 0.0) - air_used

        target_temp = 75.0 if pump else 55.0
        temp += (target_temp - temp) * 0.01                # slowly move toward target

        pressure[i], pumping[i], oil[i] = p, pump, temp

    def noise(scale):
        return rng.normal(0.0, scale, n)

    df = pd.DataFrame({
        "timestamp": times,
        "TP2": np.where(pumping, pressure, -0.01) + noise(0.01),
        "TP3": pressure + noise(0.01),
        "H1": np.where(pumping, -0.01, pressure) + noise(0.01),
        "DV_pressure": -0.02 + noise(0.002),
        "Reservoirs": pressure + noise(0.01),
        "Oil_temperature": oil + noise(0.1),
        "Motor_current": np.where(pumping, 5.8, 0.04) + noise(0.02),
        "COMP": np.where(pumping, 0.0, 1.0),
        "DV_eletric": np.where(pumping, 1.0, 0.0),
        "Towers": 1.0,
        "MPG": np.where(pumping, 0.0, 1.0),
        "LPS": 0.0,
        "Pressure_switch": 1.0,
        "Oil_level": 1.0,
        "Caudal_impulses": 1.0,
    })
    df.insert(0, "Unnamed: 0", np.arange(n) * 10)   # mimic the useless index column
    return df