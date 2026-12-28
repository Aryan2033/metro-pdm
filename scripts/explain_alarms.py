"""One explanation per alarm episode: which features made the PCA score high."""

import pandas as pd

from pdm import config, data, evaluate, explain, features, serving

TOP_K = 3

bundle = serving.load_bundle()
detector = bundle["detector"]
cols = bundle["feature_columns"]

# 1. score the test period the same way the API does
minute = data.remove_frozen(data.load_minute_data())
scores = serving.score_minutes(bundle, minute).loc[config.TRAIN_END:]

# check: explanations must describe exactly the served scores
feats = features.make_features(minute)[cols].loc[scores.index]
diff = (detector.score(feats) - scores["score"]).abs().max()
print(f"check: max difference vs served scores = {diff:.2e}")

errors = explain.feature_errors(detector, feats)
normal = explain.normal_values(detector, cols)

# 2. the alarm episodes, and which ones are not documented leaks
episodes = evaluate.alarm_episodes(scores["alarm"])
false_eps = evaluate.false_alarm_episodes(episodes)
print(f"episodes: {len(episodes)}, not documented: {len(false_eps)}\n")

# 3. one explanation per episode
rows = []
for i, ep in episodes.iterrows():
    window = scores.loc[ep["start"]:ep["end"]]
    hot = window.index[window["above_threshold"]]       # minutes above threshold
    if len(hot) == 0:
        hot = window.index

    mean_err = errors.loc[hot].mean()                   # average error per feature
    shares = mean_err / mean_err.sum()

    row = {
        "start": ep["start"],
        "end": ep["end"],
        "documented_leak": i not in false_eps.index,
        "max_score": round(window["score"].max(), 2),
    }
    for k, (feat, share) in enumerate(shares.nlargest(TOP_K).items(), start=1):
        row[f"feature_{k}"] = feat
        row[f"share_{k}"] = round(share, 3)
        row[f"value_{k}"] = round(feats.loc[hot, feat].mean(), 3)
        row[f"normal_{k}"] = round(normal[feat], 3)
    rows.append(row)

table = pd.DataFrame(rows)

# 4. print a short version and save the full table
for _, r in table.iterrows():
    label = "LEAK " if r["documented_leak"] else "other"
    tops = ", ".join(f"{r[f'feature_{k}']} {r[f'share_{k}']:.0%}" for k in range(1, TOP_K + 1))
    print(f"{r['start']}  {label}  max {r['max_score']:6.2f}  {tops}")

out = config.RESULTS_DIR / "alarm_explanations.csv"
out.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(out, index=False)
print(f"\nsaved {out}")