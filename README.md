# Predictive maintenance on a metro train air compressor (MetroPT-3)

Early detection of air leaks in the air production unit of a Porto metro train,
using unsupervised anomaly detection on real sensor data.

This is Phase 1 of a larger project. The goal is an end-to-end MLOps system
(model service, live stream, monitoring, retraining). Phase 1 is the core:
data, features, two baseline models and an honest evaluation.

## The problem

The compressor fills the train's air tanks. Normally it works in a regular
cycle: pump until about 10 bar, stop, wait for the pressure to drop to about
8.2 bar, pump again. When there is an air leak, air escapes about as fast as
the compressor can push it in. The compressor runs nonstop and the pressure
never reaches 10 bar.

![Sensor signals around an air leak](docs/leak_signals.png)

The dataset has 4 documented air leaks between April and July 2020.
The question: can a model trained only on normal data raise an alarm for
these leaks, ideally before they are reported, without too many false alarms?

## Data

- MetroPT-3 dataset, UCI Machine Learning Repository (dataset 791)
- 1.5 million rows, one every ~10 seconds, 1 Feb to 1 Sep 2020
- 7 analog sensors (pressures, oil temperature, motor current) and 8 digital signals
- The data is not in this repo. Download it from UCI and put the CSV in `data/raw/`.

## Approach

1. **Resample** to 1-minute averages. For digital signals, the average is the
   share of the minute the signal was on.
2. **Features** over rolling windows of 30 and 60 minutes, looking backwards
   only (no future data):
   share of time pumping, number of on/off switches, share of time motor off,
   mean motor current, max and min tank pressure, mean oil temperature.
   These come from what a leak does physically, which I looked at in plots first.
3. **Two baseline models**, trained only on data before 1 April 2020:
   Isolation Forest and PCA reconstruction error.
4. **Alarm rule:** threshold = 99.9th percentile of the training scores.
   An alarm is raised when at least 5 of the last 10 minutes are above it.
5. **Event-level evaluation:** for each leak, was it caught (alarm from 6 h
   before the start until the end), and how early or late was the first alarm.
   Plus false alarm episodes per week.

## What I found in the data

These findings changed the results more than the choice of model did.

**1. The "normal" training data contained leak-like episodes.**
My first models caught only 1–3% of leak minutes. When I looked at the training
data, I found 6 episodes in March 2020 with the leak signature: the compressor
running nonstop for up to 20 hours without reaching cutoff pressure. None of
them is documented as a failure. The models had learned that this is normal.
After removing these episodes (with a 2 h buffer) from training, both models
caught about 98% of leak minutes.

I found these episodes because I already knew what a leak looks like from the
documented failures. A maintenance engineer would know this signature too,
but it is still a small use of knowledge from the test period, so I mention it here.

**2. The data logger sometimes freezes.**
In about 4% of the data, all analog values stay at exactly the same number for
hours (for example oil temperature at exactly 65.0 °C for 2.5 days). Real sensors
always show small changes. I remove runs where the oil temperature is exactly
constant for 30 minutes or more, in training and test. This removed several
false alarms, mostly for PCA.

**3. The leak symptom appears weeks before some documented failures.**
The three longest "false alarms" (12 April, 13 May, 19/20 May) all show the leak
signature, 6 to 16 days before a documented leak. Together with the March
episodes, this suggests the leaks came and went for weeks before maintenance
was recorded. This is a hypothesis. I don't have maintenance records to confirm it,
so these episodes still count as false alarms in the results below.

![Leak-like episode counted as a false alarm](docs/hidden_leak_example.png)

## Results

Test period: 1 April to 1 September 2020 (about 22 weeks), 4 documented leaks.

| | Isolation Forest | PCA reconstruction |
|---|---|---|
| Leaks caught | 4 / 4 | 4 / 4 |
| Leak 1 (18 Apr) | 56 min after start | 56 min after start |
| Leak 2 (29 May) | 18 min after start | 32 min after start |
| Leak 3 (5 Jun) | 22 min after start | 42 min after start |
| Leak 4 (15 Jul) | short alarm 6 h before, sustained alarm ~35 min before | 33 min before start |
| False alarm episodes per week | 0.96 | 0.87 |

How to read this honestly:

- **Leaks 1–3 start suddenly.** Both models detect them within about an hour,
  not before. The delay comes mostly from the 30/60-minute feature windows.
  For leak 1 there is also no data in the hours before it, so the first alarm
  can only come after the features have enough data again.
- **Leak 4 builds up slowly.** Both anomaly scores rise for about 12 hours
  before the documented start, but the fixed threshold only reacts near the end.
  The 6-hour alarm of Isolation Forest is a short alarm right at the threshold,
  so I don't count it as a reliable early warning.
- **About one false alarm episode per week.** Three of the longest ones show the
  leak signature (see finding 3), so the real false alarm rate is probably lower.

![Anomaly scores before and during leak 4](docs/scores_failure_4.png)

With only 4 documented failures, these numbers are a first estimate, not a
reliable benchmark. I stopped tuning at this point on purpose, to avoid fitting
the method to these 4 events.

## How to run

Python 3.12, macOS or Linux.

```bash
git clone https://github.com/Aryan2033/metro-pdm.git
cd metro-pdm
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download the MetroPT-3 CSV from UCI into `data/raw/`, then:

```bash
python3 scripts/run_baseline.py        # train, alarm, evaluate (results/ folder)
python3 scripts/plot_scores.py         # score plots around each failure
python3 scripts/explore_failures.py    # raw sensor plots around each failure
```

Tests run without the real data. They use a small generated dataset with one
fake leak:

```bash
pytest -v
```

## Project structure

```
src/pdm/
  config.py       all settings: paths, failure dates, windows, alarm rule
  data.py         loading, cleaning, 1-minute resampling, frozen-data removal
  features.py     rolling-window features (backward-looking only)
  models.py       Isolation Forest and PCA detectors, threshold
  evaluate.py     alarm rule, alarm episodes, per-failure evaluation, false alarms
  fake_data.py    small simulated dataset for tests
scripts/          run_baseline.py and exploration / plotting scripts
tests/            17 pytest tests, incl. a "no future data" test and an end-to-end test
```

## Next steps

Ideas for improving detection (not done yet):
- Alarm on a rising score trend, not only on a fixed threshold, for slow leaks like leak 4
- Shorter feature windows (e.g. 10 minutes) for faster detection, and measure the extra false alarms
- A simple rule baseline ("pumping more than 80% of the last hour") to check whether ML adds value
- A separate "logger frozen" alert instead of silently removing that data

Planned MLOps phases:
2. MLflow experiment tracking, FastAPI model service, Docker
3. Replay the data as a live stream, store predictions in Postgres
4. Drift monitoring with Evidently, Grafana dashboard
5. Scheduled retraining with Prefect, GitHub Actions CI, SHAP explanation for each alarm

## Data source

Davari, N., Veloso, B., Ribeiro, R. P., & Gama, J. MetroPT-3 Dataset.
UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/791