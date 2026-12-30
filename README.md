<div align="center">

# Air leak detection for a Porto metro train compressor

**An end-to-end anomaly detection system on real sensor data from a metro train:
it finds air leaks, explains every alarm, runs as an API, is monitored in Grafana,
and retrains itself every month, but only when the new model passes a gate.**

![tests](https://github.com/Aryan2033/metro-pdm/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-dashboard-F46800?logo=grafana&logoColor=white)
![Prefect](https://img.shields.io/badge/Prefect-retraining-070E10?logo=prefect&logoColor=white)

| 🎯 **4 / 4** | 🔔 **0.87** | 🔁 **0** | ✅ **55** |
|:---:|:---:|:---:|:---:|
| documented leaks detected | false alarms per week | alarm differences, live stream vs offline | tests in CI, incl. Postgres |

</div>

<p align="center">
  <img src="docs/grafana_scores.png" alt="Grafana dashboard: anomaly score, alarm minutes and sensors" width="100%">
</p>

---

## Contents

- [Air leak detection for a Porto metro train compressor](#air-leak-detection-for-a-porto-metro-train-compressor)
  - [Contents](#contents)
  - [The problem](#the-problem)
  - [How it fits together](#how-it-fits-together)
  - [What I found in the data](#what-i-found-in-the-data)
  - [Results](#results)
    - [Effect of the training cleanup](#effect-of-the-training-cleanup)
  - [Why each alarm fired](#why-each-alarm-fired)
  - [Retraining that can't make things worse](#retraining-that-cant-make-things-worse)
  - [Monitoring](#monitoring)
  - [Serving and live stream](#serving-and-live-stream)
  - [How to run](#how-to-run)
  - [Project structure](#project-structure)
  - [Next steps](#next-steps)
  - [Data source](#data-source)

---

## The problem

The compressor fills the train's air tanks. Normally it runs in a regular cycle:
pump until about 10 bar, stop, wait for the pressure to drop to about 8.2 bar,
pump again. During an **air leak**, air escapes about as fast as the compressor can
push it in. The compressor runs nonstop and the pressure never reaches 10 bar.

<p align="center">
  <img src="docs/leak_signals.png" alt="Sensor signals around an air leak" width="90%">
</p>

The dataset has 1.5 million sensor readings from February to September 2020 and
**4 documented air leaks**. The question: does a model trained only on normal data
raise an alarm during these leaks, or even before them, without too many false alarms?

I hoped for early warnings. That only happened for one of the four leaks.
The results below explain why.

## How it fits together

```mermaid
flowchart LR
    S["Sensor data<br/>replayed minute by minute"] --> API["FastAPI /score<br/>PCA model + alarm explanations"]
    API --> DB[("Postgres<br/>readings, predictions, drift")]
    DB --> G["Grafana dashboard"]
    T["Training scripts"] --> M["MLflow<br/>runs and model files"]
    M -->|export| B["models/<br/>served model"]
    B --> API
    P["Prefect flow<br/>monthly retraining"] --> M
    P -->|"only if the gate passes"| R["models/retrain_sim/"]
```

| Phase | What I built |
|---|---|
| **1** | data pipeline, 14 features, Isolation Forest and PCA, event-level evaluation |
| **2** | MLflow tracking, FastAPI model service, Docker |
| **3** | the data replayed as a live stream, predictions stored in Postgres |
| **4** | Grafana dashboard and weekly data drift monitoring |
| **5** | GitHub Actions CI, an explanation for each alarm, gated retraining with Prefect |

**The pipeline in one line:** 1-minute averages → remove frozen logger data → 14
features over 30- and 60-minute windows, looking backwards only (share of time
pumping, on/off switches, motor off time, motor current, tank pressure min/max,
oil temperature) → PCA trained on February–March → threshold at the 99.9th
percentile of training scores → alarm when 5 of the last 10 minutes are above it.

---

## What I found in the data

These three findings changed the results more than the choice of model did.

> **1. The "normal" training data contained leak-like episodes.**
> My first models flagged only 1–3% of leak minutes. In the March training data I
> found 6 episodes with the leak signature: the compressor running nonstop for up
> to 20 hours without reaching cutoff pressure, none of them documented as a
> failure. Removing them (±2 h) from training was the most important decision in
> the project. It wasn't independent of the test data: I recognised these episodes
> because I had already looked at the documented failures. The ablation below shows
> both versions.

> **2. The data logger sometimes freezes.**
> In about 4% of the data, the analog values stay at exactly the same number for
> hours, for example oil temperature at exactly 65.0 °C for 2.5 days. Real sensors
> always change a little. I treat these runs as missing data. Before I found this,
> it produced a fake 6-hour "early warning".

> **3. The leak symptom appears weeks before some documented failures.**
> The three longest "false alarms" (12 April, 13 May, 19/20 May) all show the leak
> signature, 6 to 16 days before a documented leak. My guess is that the leaks came
> and went for weeks before maintenance recorded them. Without maintenance records
> I can't confirm it, so they still count as false alarms.

<p align="center">
  <img src="docs/hidden_leak_example.png" alt="Leak-like episode counted as a false alarm" width="90%">
</p>

---

## Results

Test period: 1 April to 1 September 2020 (21.9 calendar weeks, 16.4 with usable data).

| | Isolation Forest | PCA reconstruction ⭐ served |
|---|:---:|:---:|
| Documented leaks detected | 4 / 4 | **4 / 4** |
| Leak 1 (18 Apr): first alarm | 56 min after start | 56 min after start |
| Leak 2 (29 May): first alarm | 18 min after | 32 min after |
| Leak 3 (5 Jun): first alarm | 22 min after | 42 min after |
| Leak 4 (15 Jul): first alarm | 6 h before (short, at the threshold) | **33 min before** |
| Alarm episodes | 31 | 25 |
| False alarm episodes | 21 | 19 |
| False alarms per calendar week | 0.96 | **0.87** |
| False alarms per week with data | 1.28 | 1.16 |

**Detecting all four leaks doesn't mean the models predicted them.** Leaks 1–3 start
suddenly, and both models raise the alarm 18 to 56 minutes *after* the documented
start, mostly because of the 30/60-minute feature windows. That's detection, not
early warning. Leak 4 is the only one where the scores rise for hours beforehand,
and PCA's alarm 33 minutes before the start is the clearest early warning I got.

<p align="center">
  <img src="docs/scores_failure_4.png" alt="Anomaly scores before and during leak 4" width="90%">
</p>

### Effect of the training cleanup

Same pipeline, same test data. The only difference: whether the 6 leak-like March
episodes are removed from training.

| Training data | Model | Leak minutes above threshold | Leaks detected | False alarms / week |
|---|---|:---:|:---:|:---:|
| Not cleaned | Isolation Forest | 4.8% | 2 / 4 | 0.46 |
| Not cleaned | PCA | 1.1% | 2 / 4 | 0.59 |
| **Cleaned** | Isolation Forest | **98.9%** | **4 / 4** | 0.96 |
| **Cleaned** | PCA | **98.7%** | **4 / 4** | 0.87 |

Without the cleanup, each model misses half of the leaks. With it, the false alarm
rate roughly doubles, mostly because the leak-like episodes of finding 3 now raise
alarms too.

> ⚠️ **The cleaned results are not an unbiased benchmark.** The cleanup was informed by
> knowing what the leaks look like. With only 4 documented leaks, every number here is
> a first estimate, and I stopped tuning on purpose so I wouldn't fit the method to
> these 4 events.

<details>
<summary><b>Exact definitions: alarm episodes, detection, false alarms</b></summary>
<br>

- **Alarm episode:** alarm minutes less than 30 minutes apart are merged into one episode.
- **Leak detected:** at least one alarm minute between 6 hours before the documented start and the documented end.
- **Time of first alarm:** first alarm minute in that window, relative to the documented start. If an episode was already running when the window opened, the time is capped at 6 h before.
- **False alarm episode:** an episode that doesn't overlap any window from 6 hours before a documented leak to 3 hours after its end.
- **False alarms per week** = false alarm episodes / calendar weeks (21.9). Time without data is included. Divided by weeks with data (16.4), the rates are about a third higher.

First alarm per leak in hours (+ = before the start):

| | Leak 1 | Leak 2 | Leak 3 | Leak 4 |
|---|:---:|:---:|:---:|:---:|
| IF, not cleaned | missed | missed | −6.78 | −2.43 |
| PCA, not cleaned | missed | −0.10 | −0.25 | missed |
| IF, cleaned | −0.93 | −0.30 | −0.37 | +6.00 |
| PCA, cleaned | −0.93 | −0.53 | −0.70 | +0.55 |

</details>

---

## Why each alarm fired

The PCA score is the average of 14 squared reconstruction errors, one per feature.
So each feature's share of the error **is** its share of the score: an exact split,
not an approximation like SHAP. Checked on the real data: score / sum of feature
errors is exactly 1/14 for all 175,140 minutes.

The API returns the top 3 features for every alarm minute. This is the first alarm
minute of leak 4:

```json
"top_features": [
  {"feature": "pump_switches_60min",  "share": 0.246, "value": 14.0,  "normal": 4.489},
  {"feature": "motor_off_frac_30min", "share": 0.184, "value": 0.0,   "normal": 0.634},
  {"feature": "pump_frac_60min",      "share": 0.143, "value": 0.625, "normal": 0.087}
]
```

🔍 **A leak changes its fingerprint as it develops.** At the start, the tank still
reaches full pressure, but the compressor switches on and off three times as often
as normal and the motor never rests. Later the pressure can't keep up, and the tank
pressure features take over.

🔍 **All 6 alarm episodes during documented leaks look the same:** `reservoirs_max`
first (about 28% + 23%), then `pump_frac_60min` (about 18%). Pressure stays low
while the compressor keeps pumping.

🔍 **The 19 "false" alarms are three different things** (my reading of the top 3
features, not a formal clustering):

| Group | Top features | Episodes | Max score | What it looks like |
|---|---|:---:|:---:|---|
| 🔴 Leak fingerprint | `reservoirs_max`, `pump_frac` | 6 | 7–57 | exactly like a leak. Two come 1–2 days after a documented one |
| 🟡 Pumping only | `pump_frac_60min` | 6 | 2.5–3.2 | compressor working harder, pressure fine. Borderline alarms |
| 🔵 Motor / switching | `pump_switches`, `motor_current` | 7 | 4–13 | unusual motor behaviour, not the leak pattern |

The highest score of the whole test period (57, about 50× the threshold) is on
17 July, two days after leak 4, with the full leak fingerprint. It still counts as
a false alarm, because the dataset doesn't document it.

---

## Retraining that can't make things worse

A Prefect flow retrains the model every month. A new model (the candidate) only
replaces the current one if it passes a gate:

```mermaid
flowchart TD
    A["Data before train_end"] --> B["Remove documented failures ±6 h<br/>and the March cleanup episodes"]
    B --> C["Remove the current model's own<br/>alarm episodes ±2 h"]
    C --> D["Train candidate"]
    D --> E{"Gate"}
    E -->|"catches every leak this month<br/>still catches every past leak<br/>false alarms within the limit"| F["✅ Promote<br/>old model archived"]
    E -->|"any check fails"| K["❌ Keep current model<br/>reasons logged to MLflow"]
```

The false-alarm limit comes from the better of the current model and a fixed
reference model (× 1.10, or + 0.25 per week). I replayed May → August, and the flow
needed three versions to get there:

| Version | What it does | What happened |
|---|---|---|
| **1. Naive** | train on all new data | ❌ **every candidate missed known leaks**, and the gate blocked all 4. Their false-alarm rates looked *better*, so without the gate this would have looked like an improvement |
| **2. Cleaned** | the current model removes its own alarm episodes from the training data first (2–5% of minutes) | ✅ every candidate caught every leak. 2 promoted, 2 rejected for too many false alarms |
| **3. Fixed reference** | the limit also comes from the hand-validated model | ✅ a rerun of August used to promote a worse model (0.68 vs 0.45 false alarms/week). Now it's blocked (1.13 vs a limit of 0.48) |

The naive version failed for the same reason as finding 1: undocumented leak-like
episodes in the new data taught PCA that leaks are normal. In June, the candidate
even had a *lower* threshold than the current model and still missed a leak. So it's
not only the threshold rising: the model itself learns the leak pattern.

<p align="center">
  <img src="docs/prefect_runs.png" alt="Retraining runs in the Prefect UI" width="80%">
</p>

In the Prefect run list, runs with 6 tasks include `promote`. Runs with 5 were
rejected by the gate.

<details>
<summary><b>Limits of the retraining</b></summary>
<br>

- One month has about 4.4 weeks, so 1 false alarm episode ≈ 0.23 per week. The gate decides on a handful of episodes, which is noisy.
- The gate never demotes. One promotion just inside the tolerance left a model with 1.81 false alarms/week in July against the reference's 0.90, and it stayed.
- Cleaning with the current model means a new model can only learn "normal" behaviour the old one already accepts.
- The data ends in 2020, so the scheduled run uses a fixed `train_end`. In production it would be today's date.
- A promoted model doesn't reach the API by itself: the Docker image contains the model and has to be rebuilt.
- `serve` only runs while its terminal is open, so on a laptop this is a demo.

</details>

---

## Monitoring

The Grafana dashboard reads predictions, sensor readings and drift results straight
from Postgres. The dashboard and its data source are files in `grafana/provisioning/`,
loaded at startup, so there's no manual setup in the UI.

<p align="center">
  <img src="docs/grafana_drift.png" alt="Grafana dashboard: alarm episodes and weekly drift" width="100%">
</p>

**How drift is measured:** for each feature and week, the Wasserstein distance to the
training data, divided by the training standard deviation. A fixed threshold of 0.1
flagged 13 of 14 features one week after training, so the thresholds are calibrated
instead: the highest score a normal training week reached against the rest of the
training data (0.5–1.8). I first tried Evidently, but it doesn't work with pandas 3,
so the measure is my own, built on scipy.

**What it shows:**

- The compressor works harder in summer: oil temperature 58.7 → 65.1 °C, share of
  time pumping 0.087 → 0.114, on/off switches per hour 4.5 → 5.9.
- **Drift doesn't explain the false alarms.** The false alarms *caused* the drift
  spikes in April–June, and the real summer drift came with almost no alarms. The
  model reacts to broken relationships between features. Summer shifted the values
  but kept the relationships.

**Limits:** two months of training data can't separate normal weekly variation from
slow seasonal change. The calibrated thresholds miss the August drift (scores about
1.5, thresholds about 1.5), so the scores over time are more useful than the yes/no flag.

---

## Serving and live stream

**One scoring path.** `serving.score_minutes()` does frozen-data removal, features,
scoring and the alarm rule. Scripts, tests and the API all call it, so what I
evaluate and what I serve can't drift apart. On the real test period: 164,722
minutes compared, score difference 0, alarm differences 0.

| Endpoint | What it does |
|---|---|
| `GET /health` | service is up and the model is loaded |
| `GET /model-info` | deployed model, MLflow run id, git commit, threshold, feature columns |
| `POST /score` | 1-minute readings in, score / above_threshold / alarm per minute out, plus `top_features` for alarm minutes |

The API is stateless: each request needs at least the last 60 minutes of readings,
because the features look back 60 minutes. With less, it answers
`422 Not enough history` instead of guessing.

**Live stream.** The data is replayed minute by minute as if it were arriving live:
reading → Postgres → API → prediction → Postgres.

| 14–15 July 2020 | Live (stream → API → Postgres) | Offline |
|---|:---:|:---:|
| Minutes scored | 1,993 | 1,993 |
| Alarm episode 1 | 14 Jul 02:19–03:36 | 14 Jul 02:19–03:36 |
| Alarm episode 2 (leak 4) | 15 Jul 13:57–19:31 | 15 Jul 13:57–19:31 |
| Alarm minutes that differ | **0** | |
| Largest score difference | 1.1e-14 | |

<details>
<summary><b>More details: MLflow, Docker, Postgres, CI</b></summary>
<br>

- **MLflow** tracks every training run: settings, results, evaluation files, the model file and the git commit. The newest PCA run is exported to `models/model_bundle.joblib` and `models/model_info.json`.
- **Why PCA is served:** with 4 leaks neither model is clearly better. PCA has no randomness, is small and fast, and its error splits exactly per feature.
- **Docker:** the image contains only the serving packages (exact versions in `requirements-serve.txt`), runs as a non-root user and has a health check. Compose starts the API, Postgres 17 and Grafana together.
- **Postgres:** writes use `ON CONFLICT`, so replaying a period again updates rows instead of duplicating them. The tiny score difference in the stream is rounding: rolling sums start at each 120-minute buffer in the stream, but on 1 February offline.
- **CI:** GitHub Actions runs all 55 tests on every push, with a Postgres service container. Locally the database tests skip without Postgres. In CI, `PDM_REQUIRE_DB=1` makes them fail instead, so a broken database setup can't hide. The first CI run failed before any test ran: the lock file was older than the Postgres code, so the clean machine had no `psycopg`. My laptop had it because I'd installed it by hand. That's exactly what CI is for.

</details>

---

## How to run

**Setup** (tested with Python 3.12.14 on macOS):

```bash
git clone https://github.com/Aryan2033/metro-pdm.git
cd metro-pdm
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .
```

**Data:** download the dataset from https://archive.ics.uci.edu/dataset/791 and put
the CSV at `data/raw/MetroPT3(AirCompressor).csv`.

**Main scripts:**

```bash
python3 scripts/run_baseline.py        # train, alarm, evaluate
python3 scripts/run_ablation.py        # with vs. without training cleanup
python3 scripts/explain_alarms.py      # top features behind every alarm episode
pytest -v                              # 55 tests, no real data needed
```

<details>
<summary><b>MLflow, API, Docker, live stream, Grafana</b></summary>
<br>

```bash
python3 scripts/train_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
python3 scripts/export_model.py

docker compose up -d                       # API (8000), Postgres, Grafana (3000)
python3 scripts/try_api.py                 # real data around leak 4
python3 scripts/replay_stream.py           # live replay of 14–15 July
python3 scripts/compare_live_offline.py
python3 scripts/backfill_predictions.py    # predictions for the whole test period
python3 scripts/compute_weekly_drift.py    # weekly drift -> Postgres
```

The credentials in `docker-compose.yml` (`pdm`/`pdm`, Grafana `admin`/`admin`) are
for local development only.

</details>

<details>
<summary><b>Retraining with Prefect</b></summary>
<br>

Prefect 3.9 needs FastAPI below 0.166, and the API uses 0.168.1, so the flow has its
own environment. The ML packages there have the same versions as the API, because
the flow writes the model file the API loads.

```bash
python3.12 -m venv .venv-flows
source .venv-flows/bin/activate
pip install -r requirements-flows.txt
pip install -e .

prefect server start                                          # terminal 1, UI: http://127.0.0.1:4200
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api  # terminal 2, once
python flows/retrain_flow.py replay                           # monthly replay May -> August
python flows/retrain_flow.py serve                            # schedule: 03:00 on the 1st of each month
prefect deployment run 'retrain-pca/monthly-retrain'          # terminal 3: start a run now
```

Promoted models go to `models/retrain_sim/`. The served model in `models/` is never touched.

</details>

All settings (windows, thresholds, failure dates, excluded episodes, seed 42) are in
`src/pdm/config.py`.

---

## Project structure

```
metro-pdm/
├── src/pdm/
│   ├── config.py      settings: paths, failure dates, windows, alarm rule
│   ├── data.py        loading, 1-minute resampling, frozen-data removal, split
│   ├── features.py    rolling-window features (backward-looking only)
│   ├── models.py      Isolation Forest and PCA detectors, threshold
│   ├── evaluate.py    alarm rule, alarm episodes, per-leak evaluation
│   ├── serving.py     model bundle, score_minutes(), explain_minutes()
│   ├── api.py         FastAPI: /health, /model-info, /score
│   ├── client.py      helpers for programs that call the API
│   ├── db.py          readings, predictions and drift in Postgres
│   ├── drift.py       drift per feature, calibrated thresholds
│   ├── explain.py     exact per-feature split of the PCA error
│   ├── retrain.py     date split, evaluation, promotion gate (no Prefect)
│   └── fake_data.py   small simulated dataset for the tests
├── scripts/           training, evaluation, checks, plots, stream, backfill, drift
├── flows/             Prefect retraining flow (runs in .venv-flows)
├── tests/             55 pytest tests
├── grafana/           provisioned data source and dashboard
├── db/init.sql        database tables
├── .github/workflows/ CI
├── Dockerfile
├── docker-compose.yml
└── requirements-lock.txt / -serve.txt / -flows.txt
```

---

## Next steps

| Area | Idea |
|---|---|
| Detection | alarm on a rising score trend, for slow leaks like leak 4 |
| Detection | shorter feature windows for faster alarms, and count the extra false alarms |
| Detection | a simple rule baseline ("pumping more than 80% of the last hour") to check whether ML adds value |
| Data | a separate "logger frozen" alert instead of silently dropping that data |
| Evaluation | failure labels I didn't look at while building the method |
| Monitoring | a full year as drift reference, drift computed only on non-alarm minutes |
| Retraining | automatic rollback when the current model is clearly worse than the reference |
| Retraining | a two-month evaluation window, and let the API load promoted models without a rebuild |

---

## Data source

Veloso, B., Gama, J., Ribeiro, R., & Pereira, P. (2023). *MetroPT-3 Dataset* [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R (CC BY 4.0)

Described in: B. Veloso, J. Gama, R. P. Ribeiro, P. M. Pereira,
*A Benchmark dataset for predictive maintenance*, arXiv:2207.05466 (2022).