Anomaly detection for air leaks in a Porto metro train compressor (MetroPT-3)

I built this to detect air leaks in the air compressor of a Porto metro train, using unsupervised anomaly detection on real sensor data. I hoped for early warnings, meaning alarms before a leak is documented. That only happened for one of the four leaks, and the results below explain why.

The project is built in phases towards a complete MLOps system:

Phase 1: data pipeline, features, two baseline models, event-level evaluation
Phase 2: MLflow tracking, FastAPI model service, Docker
Phase 3: the data replayed as a live stream, predictions stored in Postgres
Phase 4: Grafana dashboard and weekly data drift monitoring
Phase 5: GitHub Actions CI, an explanation for each alarm, scheduled retraining with Prefect and a promotion gate
The problem

The compressor fills the train's air tanks. Normally it runs in a regular cycle: pump until about 10 bar, stop, wait for the pressure to drop to about 8.2 bar, pump again. During an air leak, air escapes about as fast as the compressor can push it in. The compressor runs nonstop and the pressure never reaches 10 bar.

Sensor signals around an air leak

The dataset has 4 documented air leaks between April and July 2020. The question: does a model trained only on normal data raise an alarm during these leaks (or before them), without too many false alarms?

Data
MetroPT-3 dataset, UCI Machine Learning Repository (dataset 791)
1.5 million rows, one every ~10 seconds, 1 Feb to 1 Sep 2020
7 analog sensors (pressures, oil temperature, motor current) and 8 digital signals
The data is not in this repo (see "How to run")
Approach
Resample to 1-minute averages. For digital signals, the average is the share of the minute the signal was on. Minutes without any data are dropped.
Remove frozen data: runs where the oil temperature stays at exactly the same value for 30 minutes or more (see finding 2).
Features over rolling windows of 30 and 60 minutes, looking backwards only (no future data): share of time pumping, number of on/off switches, share of time motor off, mean motor current, max and min tank pressure, mean oil temperature. I chose these after plotting the leaks and seeing what a leak does physically.
Two baseline models, trained only on data before 1 April 2020: Isolation Forest and PCA reconstruction error.
Alarm rule: threshold = 99.9th percentile of the training scores. A minute is an alarm minute when at least 5 of the last 10 minutes are above it.
Event-level evaluation against the 4 documented leaks (exact definitions under "Results").
What I found in the data

These three findings changed the results more than the choice of model did.

1. The "normal" training data contained leak-like episodes. My first models flagged only 1–3% of leak minutes. When I looked into the training data, I found 6 episodes in March 2020 with the leak signature: the compressor running nonstop for up to 20 hours without reaching cutoff pressure. None of them is documented as a failure. I removed them (plus 2 hours on each side) from training. This was the most important decision in the project, and it wasn't independent of the test data: I recognised these episodes because I had already looked at the documented failures. "Effect of the training cleanup" below shows the results with and without it.

2. The data logger sometimes freezes. In about 4% of the data, the analog values stay at exactly the same number for hours, for example oil temperature at exactly 65.0 °C for 2.5 days. Real sensors always show small changes. I treat these runs as missing data, in training and test.

3. The leak symptom appears weeks before some documented failures. The three longest "false alarms" (12 April, 13 May, 19/20 May) all show the leak signature, 6 to 16 days before a documented leak. Together with the March episodes, this suggests the leaks came and went for weeks before maintenance recorded them. That's a hypothesis. I don't have maintenance records to confirm it, so these episodes still count as false alarms in the results.

Leak-like episode counted as a false alarm

Results

Test period: 1 April 2020 00:00 to 1 September 2020 04:00. That is 21.9 calendar weeks, of which 16.4 weeks have usable data (the rest is logger off, or frozen data removed in step 2).

How events and false alarms are counted
Alarm episode: alarm minutes less than 30 minutes apart are merged into one episode.
Event detected: at least one alarm minute between 6 hours before the documented start and the documented end of a leak.
Time of first alarm: first alarm minute in that window, relative to the documented start. If an alarm episode was already running when the window opened, the time is capped at 6 h before.
False alarm episode: an alarm episode that doesn't overlap any window from 6 hours before a documented leak to 3 hours after its end. The 3 hours after cover leaks that kept going past their documented end.
False alarms per week = false alarm episodes divided by calendar weeks (21.9). Time without data is included in the denominator. Divided by weeks with data (16.4) instead, the rates are about a third higher (see table).
Main results (with training cleanup)
	Isolation Forest	PCA reconstruction
Documented events detected	4 / 4	4 / 4
Leak 1 (18 Apr): first alarm	56 min after documented start	56 min after documented start
Leak 2 (29 May): first alarm	18 min after	32 min after
Leak 3 (5 Jun): first alarm	22 min after	42 min after
Leak 4 (15 Jul): first alarm	6 h before (short alarm at the threshold), sustained alarm about 35 min before	33 min before
Alarm episodes in total	31	25
False alarm episodes	21	19
False alarms per calendar week	0.96	0.87
False alarms per week with data	1.28	1.16

Detecting all four events doesn't mean the models predicted them. Leaks 1–3 start suddenly. Both models raise the alarm 18 to 56 minutes after the documented start. That's detection, not early warning. The delay comes mostly from the 30/60-minute feature windows. For leak 1 there's also no data in the hours before it, so the first alarm can only come once the features have enough data again.

Leak 4 is the only case with a warning before the documented start. Both anomaly scores rise for about 12 hours before it, but the fixed threshold only reacts near the end. The 6-hour alarm of Isolation Forest is a short alarm right at the threshold, so I don't count it as a reliable early warning. PCA's alarm 33 minutes before the start is the clearest early warning I got.

Anomaly scores before and during leak 4

Effect of the training cleanup

Same pipeline, same test data. The only difference is whether the 6 leak-like episodes are removed from training.

Training data	Model	Leak minutes above threshold	Events detected	First alarm per event (h, + = before start)	False alarms per calendar week
Not cleaned	Isolation Forest	4.8%	2 / 4	missed, missed, −6.78, −2.43	0.46
Not cleaned	PCA	1.1%	2 / 4	missed, −0.10, −0.25, missed	0.59
Cleaned	Isolation Forest	98.9%	4 / 4	−0.93, −0.30, −0.37, +6.00	0.96
Cleaned	PCA	98.7%	4 / 4	−0.93, −0.53, −0.70, +0.55	0.87

Without the cleanup, each model misses half of the leaks. The cleanup roughly doubles the false alarm rate, mostly because the leak-like episodes in April and May (finding 3) now raise alarms too.

The cleaned results are not an unbiased benchmark. The cleanup was informed by knowing what the documented leaks look like. A maintenance engineer would know this signature too, but a fully independent evaluation would need failure labels that I didn't look at while building the method.

With only 4 documented leaks, all numbers here are a first estimate. I stopped tuning at this point on purpose, so I wouldn't fit the method to these 4 events.

How to run

Tested with Python 3.12.14 on macOS. Exact package versions are in requirements-lock.txt.

bash
git clone https://github.com/Aryan2033/metro-pdm.git
cd metro-pdm
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .

Data: download the MetroPT-3 dataset from https://archive.ics.uci.edu/dataset/791, unzip it, and put the CSV here:

data/raw/MetroPT3(AirCompressor).csv

Expected columns: an unnamed index column, timestamp, TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current, COMP, DV_eletric, Towers, MPG, LPS, Pressure_switch, Oil_level, Caudal_impulses. The first run caches the cleaned data as parquet in data/processed/.

Run:

bash
python3 scripts/run_baseline.py        # train, alarm, evaluate
python3 scripts/run_ablation.py        # with vs. without training cleanup
python3 scripts/plot_scores.py         # score plots around each leak
python3 scripts/explore_failures.py    # raw sensor plots around each leak
python3 scripts/explain_alarms.py      # top features behind every alarm episode

All outputs go to results/:

File	Content
<model>_events.csv	one row per documented leak: detected, first alarm, lead time, alarm episode start
<model>_false_alarms.csv	all false alarm episodes (start, end, alarm minutes)
<model>_scores.parquet	anomaly score, threshold and alarm flag for every test minute
ablation_train_cleaning.csv	the cleanup comparison table
alarm_explanations.csv	one row per alarm episode: top 3 features, their share, value and normal value
scores_failure_<n>.png, failure_<n>.png	plots

Randomness: Isolation Forest uses a fixed seed (RANDOM_SEED = 42 in src/pdm/config.py). PCA has no random part here. All settings (windows, thresholds, failure dates, excluded episodes) are in src/pdm/config.py.

Tests run without the real data. They use a small generated dataset with one fake leak:

bash
pytest -v                       # all tests
pytest -m "not integration"     # skip the tests that need Postgres
Serving the model (Phase 2)

The trained model is tracked with MLflow, exported to a single file, and served by a FastAPI service that runs in Docker.

1. Track training runs with MLflow. Every run records its settings, results, evaluation files, the model bundle and the git commit of the code.

bash
python3 scripts/train_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # http://127.0.0.1:5001

2. Export the model for serving. This takes the newest MLflow run of the chosen model (PCA, see below) and writes models/model_bundle.joblib (detector, threshold, feature column order) and models/model_info.json (model, MLflow run id, git commit).

bash
python3 scripts/export_model.py

3. One scoring path. pdm.serving.score_minutes() does frozen-data removal, features, scoring, threshold and alarm rule. The check scripts, the tests and the API all call this one function, so what I evaluate and what I serve can't drift apart. scripts/check_bundle.py confirms it on the real test period: 164,722 minutes compared, largest score difference 0, alarm minutes that differ 0.

Why PCA is served: with 4 documented leaks neither model is clearly better. PCA has no randomness, is small and fast, and its error splits exactly per feature, which is what the alarm explanations in Phase 5 are built on.

4. The API.

Endpoint	What it does
GET /health	service is up and the model is loaded
GET /model-info	deployed model, MLflow run id, git commit, threshold, feature columns
POST /score	1-minute readings in (timestamp, COMP, Motor_current, Reservoirs, Oil_temperature), score / above_threshold / alarm per minute out. Alarm minutes also get top_features (see Phase 5)

The API is stateless: each request has to contain at least the last 60 minutes of readings, because the features look back 60 minutes. With less, it answers 422 Not enough history instead of guessing.

bash
uvicorn pdm.api:app --port 8000      # docs and a test page: http://127.0.0.1:8000/docs
python3 scripts/try_api.py           # sends real data around leak 4

Sending 15 July 06:00–16:00 gives the first alarm at 13:57, the same as the offline evaluation.

5. Docker. The image contains Python 3.12, only the packages needed for serving (exact versions in requirements-serve.txt, including the scikit-learn version the model was saved with), the code and the model. It runs as a non-root user and has a health check on /health.

bash
docker build -t metro-pdm-api:0.1.0 .
docker run --rm -p 8000:8000 --name metro-pdm-api metro-pdm-api:0.1.0

The container gives the same result (first alarm 13:57 on 15 July).

Live stream and database (Phase 3)

The historical data is replayed minute by minute, as if it were arriving live. Each minute goes through the API, and both the input and the prediction are stored in Postgres. Docker Compose starts the API and the database together.

bash
docker compose up -d                   # API + Postgres (tables created from db/init.sql)
python3 scripts/replay_stream.py       # replays 14–15 July 2020 by default
python3 scripts/compare_live_offline.py

How the replay works. For every minute: add it to a buffer holding the last 120 minutes, store the reading in sensor_readings, send the buffer to POST /score, keep the result for the newest minute and store it in predictions. The buffer is 120 minutes because the features look back 60 minutes and the alarm rule needs the scores of the last 10. The API stays stateless and never writes to the database. The replayer does that.

Tables. sensor_readings has one row per minute of input. predictions has one row per minute per model run: score, threshold, above_threshold, alarm, and the MLflow run id. Writes use ON CONFLICT, so replaying the same period again updates rows instead of duplicating them.

Result for 14–15 July 2020 (one PCA false alarm and leak 4):

	Live (stream → API → Postgres)	Offline (Phase 1)
Minutes scored	1,993	1,993
Alarm episode 1	14 Jul 02:19–03:36	14 Jul 02:19–03:36
Alarm episode 2 (leak 4)	15 Jul 13:57–19:31	15 Jul 13:57–19:31
Alarm minutes that differ	0	
Largest score difference	1.1e-14	

The tiny score difference comes from rounding: the rolling features keep a running sum, which starts at the beginning of each 120-minute buffer in the stream but on 1 February offline. The 29 minutes right after a data gap aren't scored, because the features need 30 minutes of data first.

The database credentials in docker-compose.yml (pdm/pdm) are for local development only. The database tests are marked as integration tests and are skipped when Postgres isn't running (but not in CI, see Phase 5).

Monitoring (Phase 4)

A Grafana dashboard reads the predictions, readings and drift results straight from Postgres. Data drift is measured weekly against the training data.

bash
docker compose up -d                          # API, Postgres, Grafana (http://localhost:3000)
python3 scripts/backfill_predictions.py       # predictions for the whole test period
python3 scripts/compute_weekly_drift.py       # weekly drift per feature -> Postgres

Backfill. Replaying five months through the API would take about an hour, so the predictions for 1 April – 1 September are written in one batch with serving.score_minutes(), the same function the API uses. Phase 3 showed both give the same alarms (0 differences), so the backfill is equivalent to the live stream. The dashboard shows the same 25 alarm episodes as the Phase 1 evaluation.

Dashboard as code. The Postgres data source and the dashboard are files in grafana/provisioning/, loaded by Grafana at startup. No manual setup in the UI. Panels: anomaly score vs threshold, alarm minutes per day, tank pressure and oil temperature, alarm episodes, drift score per week, and drifted features vs alarm minutes per week. Times are shown in UTC, matching the data.

How drift is measured. For each of the 14 features, the distribution of one week is compared with the training data (Feb–Mar) using the Wasserstein distance, divided by the training standard deviation. A score of 1 means the distribution moved by about one standard deviation. I first tried Evidently, but it imports pandas internals that no longer exist in pandas 3, so I implemented the measure with scipy.

Thresholds. A fixed threshold of 0.1 flagged 13 of 14 features one week after training, so it said nothing. Instead, each training week is compared with the rest of the training data, and the highest score a normal training week reached becomes the threshold for that feature (0.5–1.8). This uses training data only.

What the drift shows.

The compressor works harder in summer. From training to August, oil temperature rises from 58.7 to 65.1 °C, the share of time pumping from 0.087 to 0.114, and on/off switches per hour from 4.5 to 5.9. Why it uses more air in summer, the data can't tell.
Drift spikes in April–June (reservoirs_max, pump_frac) come from the leaks and leak-like episodes themselves. They change the weekly feature distributions.
Does drift explain the false alarms? No. The false alarms caused the drift spikes, not the other way round. The real summer drift in July and August came with almost no alarms, because the model reacts to broken relationships between features, and summer shifted the values but kept the relationships.

Limits. With only two months of training data, normal week-to-week variation and slow seasonal change can't be separated well. The calibrated thresholds miss the August drift (scores about 1.5, thresholds about 1.5), even though the drift scores show a clear plateau from July on. The scores over time are more useful than the yes/no flag. Better: a longer reference period (a full year), drift computed only on non-alarm minutes, and a high percentile instead of the maximum once there are more reference weeks.

CI, alarm explanations and retraining (Phase 5)
Continuous integration

Every push to main and every pull request runs all 55 tests on a fresh Ubuntu machine with GitHub Actions (.github/workflows/ci.yml). A Postgres 17 service container runs next to the job, so the database tests run too. On my laptop they skip when Postgres isn't running, which is convenient. In CI that would hide a broken database setup, so CI sets PDM_REQUIRE_DB=1 and a missing database makes those tests fail instead of skip.

The first CI run failed before any test ran: the lock file had been created before I added Postgres support, so the clean machine had no psycopg. My laptop had it because I'd installed it by hand. That's exactly the kind of problem CI is for.

An explanation for each alarm

The PCA score is the average of the 14 squared reconstruction errors, one per feature. So each feature's error divided by the total is its share of the score. The split is exact, not an approximation like SHAP would be for a model whose score doesn't split this way. scripts/check_explain.py confirms it on the real data: score / sum of feature errors is exactly 1/14 for all 175,140 minutes checked.

pdm/explain.py does the split. serving.explain_minutes() uses the same features as score_minutes(), so an explanation always describes the score that was served (explain_alarms.py checks this: largest difference 0). The API adds the top 3 features to every alarm minute:

json
"top_features": [
  {"feature": "pump_switches_60min",  "share": 0.246, "value": 14.0,  "normal": 4.489},
  {"feature": "motor_off_frac_30min", "share": 0.184, "value": 0.0,   "normal": 0.634},
  {"feature": "pump_frac_60min",      "share": 0.143, "value": 0.625, "normal": 0.087}
]

That's the first alarm minute of leak 4 (15 July 13:57). Normal minutes get null, and if a model without a per-feature split is served (Isolation Forest), /score still works, just without explanations.

What the explanations show.

Leaks change their fingerprint as they develop. At the start of leak 4, the compressor still reaches full pressure, but it switches on and off three times as often as normal and the motor never rests (example above). Later in the episode the pressure can't keep up, and the tank pressure features take over.
All 6 alarm episodes during documented leaks share one fingerprint: reservoirs_max (about 28% + 23% for the 60- and 30-minute windows), then pump_frac_60min (about 18%). Maximum pressure stays low while the compressor keeps pumping.
The 19 undocumented alarm episodes fall into three groups (my reading of the top 3 features, not a formal clustering):
Group	Top features	Episodes	Max score	Reading
Leak fingerprint	reservoirs_max, then pump_frac	6 (12 Apr, 13 May, 19 May 23:28, 3 Jun, 8 Jun, 17 Jul)	7–57	looks exactly like a leak, two of them 1–2 days after a documented one
Pumping only	pump_frac_60min (about 40%)	6	2.5–3.2	compressor works harder, pressure fine. Borderline alarms just over the threshold
Motor / switching	pump_switches_30min, motor_current_mean	7	4–13	a different kind of unusual behaviour, not the leak pattern

The highest score in the whole test period (57, about 50× the threshold) is on 17 July, two days after leak 4, and it has the full leak fingerprint. So "19 false alarms" isn't one thing: some look like real air-system trouble the dataset doesn't document, some are the model being a bit too sensitive. I still count all 19 as false alarms, because the dataset can't confirm otherwise.

Scheduled retraining with a promotion gate

flows/retrain_flow.py is a Prefect flow: load data, train a new PCA model (the candidate) on everything before a date, evaluate it, and only replace the current model if it passes a gate. The logic (date split, evaluation, gate) is in pdm/retrain.py without Prefect or MLflow, so it's tested with plain pytest in CI.

The data ends in 2020, so the flow takes a parameter train_end ("pretend today is this date"). Training data: everything before train_end, minus documented failures (±6 h) and the March cleanup episodes. The candidate is evaluated on the following month, and so are the current and the reference model.

The gate. The candidate is promoted only if all of these hold:

threshold is a positive number and the feature columns match the served model
it catches every documented leak in the evaluation month
it still catches every documented leak before train_end
false alarms per week ≤ the better of current and reference model × 1.10, or + 0.25, whichever allows more

Every run, promoted or not, goes to MLflow (experiment metro-pdm-retraining) with the numbers of all three models and the reasons. A promoted model is written to models/retrain_sim/, and the old one is archived first so it can be rolled back. The served model in models/ is never touched by the replay.

What happened in a monthly replay (May → August). The flow went through three versions, and each one was a response to what the previous replay showed.

Naive retraining: every candidate was blind to some leaks. The gate blocked all four. Each candidate missed at least one documented past leak (0/1, 1/2, 2/3, 0/4), and the July candidate also missed leak 4 in its evaluation month. At the same time, their false alarm rates looked better than the current model's, so without the gate this would have looked like an improvement. The cause was the same as finding 1: undocumented leak-like episodes in the new training data taught PCA that leaks are normal. In June the candidate even had a lower threshold (1.14 vs 1.15) and still missed a leak, so it isn't only the threshold rising. The model itself learns the leak pattern.
Training data cleaned by the current model. Before training, the current model scores the training data and its alarm episodes (±2 h) are removed, 2–5% of the minutes. After that, every candidate caught every leak, past and present. The gate promoted July and August and rejected May and June for too many false alarms (1.86 vs 1.40 and 1.40 vs 0.93 per week).
A fixed reference model. Rerunning August promoted a model with more false alarms (0.68 vs 0.45), because the limit was only "current + 0.25". Each retraining could make things a bit worse, without end. In August, the original model had 0.23. Now the limit comes from the better of the current model and the hand-validated model in models/, so it can't drift below "reference + tolerance". In the next replay, the August candidate (1.13) was blocked against a limit of 0.48.

One month is about 4.4 weeks, so 1 false alarm episode ≈ 0.23 per week. The gate decides on a handful of episodes, which is noisy. A two-month evaluation window would be steadier, at the cost of waiting longer.

Prefect setup. Prefect 3.9 needs FastAPI below 0.166, and the API uses 0.168.1. So the flow has its own environment, .venv-flows, from requirements-flows.txt. The ML packages there are pinned to the same versions as requirements-serve.txt, because the flow writes the model file the API loads.

bash
python3.12 -m venv .venv-flows
source .venv-flows/bin/activate
pip install -r requirements-flows.txt
pip install -e .

prefect server start                                          # terminal 1, UI at http://127.0.0.1:4200
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api  # terminal 2, once
python flows/retrain_flow.py replay      # monthly replay May -> August
python flows/retrain_flow.py serve       # schedule: 03:00 on the 1st of every month
prefect deployment run 'retrain-pca/monthly-retrain'          # terminal 3: start a run now

Retraining runs in the Prefect UI

In the run list you can see the gate's decisions: runs with 6 tasks include promote, runs with 5 were rejected.

Limits. The scheduled run uses a fixed train_end, because the data ends in 2020. In production it would be the current date. serve only runs while its terminal is open, so on a laptop this is a demo. A promoted model doesn't reach the API by itself: the Docker image contains the model, so it has to be rebuilt. The gate never demotes a model. After one promotion that was just inside the tolerance, the current model had 1.81 false alarms per week in July against the reference's 0.90, and it stayed in place. Cleaning the training data with the current model also means a new model can only learn "normal" behaviour the old one already accepts.

Project structure
src/pdm/
  config.py       all settings: paths, failure dates, excluded episodes, windows, alarm rule, MLflow
  data.py         loading, cleaning, 1-minute resampling, frozen-data removal, train/test split
  features.py     rolling-window features (backward-looking only)
  models.py       Isolation Forest and PCA detectors, threshold
  evaluate.py     alarm rule, alarm episodes, per-event evaluation, false alarms
  serving.py      save/load the model bundle, score_minutes(): the one scoring path, explain_minutes()
  api.py          FastAPI service: /health, /model-info, /score (with top features for alarms)
  client.py       helpers for programs that call the API (table <-> JSON)
  db.py           write and read readings, predictions and drift results in Postgres
  drift.py        data drift per feature, thresholds calibrated on training weeks
  explain.py      exact per-feature split of the PCA reconstruction error
  retrain.py      retraining logic: date split, evaluation, promotion gate (no Prefect)
  fake_data.py    small simulated dataset for tests
scripts/          baseline, ablation, MLflow training, model export, checks, plots,
                  API demo, stream replay, live vs offline comparison, backfill, drift,
                  alarm explanations
flows/            Prefect retraining flow (runs in .venv-flows)
tests/            55 pytest tests: data, features (no future data), evaluation,
                  end-to-end pipeline, model bundle, API (incl. bad input), client,
                  drift, explanations, retraining gate, database (integration)
.github/workflows/  CI: all tests incl. database on every push
grafana/            provisioned data source and dashboard (configuration as code)
db/init.sql         database tables
Dockerfile          serving image
docker-compose.yml  API + Postgres + Grafana
requirements-lock.txt   exact versions for development and CI
requirements-serve.txt  exact versions for the API image
requirements-flows.txt  exact versions for the retraining flow
Next steps

Ideas for improving detection (not done yet):

Alarm on a rising score trend, not only on a fixed threshold, for slow leaks like leak 4
Shorter feature windows (e.g. 10 minutes) for faster detection, and measure the extra false alarms
A simple rule baseline ("pumping more than 80% of the last hour") to check whether ML adds value
A separate "logger frozen" alert instead of silently removing that data
An evaluation on failure labels I didn't use while building the method

Ideas for better monitoring:

A longer reference period (a full year) and drift computed only on non-alarm minutes
Re-evaluate Evidently once it supports pandas 3

Ideas for better retraining:

A rollback rule: switch back to the reference model when the current one is clearly worse on the latest month
A two-month evaluation window, so the gate decides on more than a handful of episodes
Let the API load the promoted model (from a mounted volume or the MLflow model registry) instead of rebuilding the image
Have a person review the alarm episodes that are removed from training, so real changes in normal behaviour can be learned

MLOps phases:

Data, features, baseline models, event-level evaluation Done
MLflow experiment tracking, FastAPI model service, Docker Done
Replay the data as a live stream, store predictions in Postgres Done
Drift monitoring and Grafana dashboard Done (my own drift measure instead of Evidently, see "Monitoring")
GitHub Actions CI, explanation for each alarm, scheduled retraining with Prefect Done (exact PCA split instead of SHAP, see Phase 5)
Data source

Veloso, B., Gama, J., Ribeiro, R., & Pereira, P. (2023). MetroPT-3 Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VW3R

Licensed under CC BY 4.0.

The data and its collection are described in: B. Veloso, J. Gama, R. P. Ribeiro, P. M. Pereira, "A Benchmark dataset for predictive maintenance", arXiv:2207.05466 (2022).