"""Check: do the per-feature errors add up to the model's own score?"""

from pdm import config, data, explain, features, serving

bundle = serving.load_bundle(config.MODEL_BUNDLE)
detector = bundle["detector"]
cols = bundle["feature_columns"]

minutes = data.load_minute_data()
feats = features.make_features(minutes)[cols].dropna()
X = feats.loc[config.TRAIN_END:]          # test period only

score = detector.score(X)
errors = explain.feature_errors(detector, X)
ratio = score / errors.sum(axis=1)

print(f"minutes checked: {len(X):,}")
print(f"score / sum of feature errors: min {ratio.min():.6f}, max {ratio.max():.6f}")

# explain the 3 highest-scoring minutes
shares = explain.feature_shares(errors)
normal = explain.normal_values(detector, cols)
for ts in score.nlargest(3).index:
    print(f"\n{ts}  score {score[ts]:.2f}  (threshold {bundle['threshold']:.2f})")
    for feat in shares.loc[ts].nlargest(3).index:
        print(f"  {feat:28s} {shares.loc[ts, feat]:6.1%}   "
              f"value {X.loc[ts, feat]:8.3f}   normally {normal[feat]:8.3f}")