"""Compare the features of two test weeks with the training features (data drift).

Run from the project root:
    python3 scripts/drift_report.py
Tables and plots are saved to results/drift/.
"""

import matplotlib.pyplot as plt
import pandas as pd

from pdm import config, data, drift, features

pd.set_option("display.width", 200)

WEEKS = {
    "april_week": ("2020-04-02", "2020-04-09"),    # right after training ended
    "august_week": ("2020-08-03", "2020-08-10"),   # high summer, months later
}
TOP_N_PLOTS = 3   # plot the distributions of the 3 most drifted features per week


def plot_distributions(reference, current, columns, title, path):
    """Histograms of reference vs current for a few features, side by side."""
    fig, axes = plt.subplots(1, len(columns), figsize=(5 * len(columns), 4))
    for ax, col in zip(axes, columns):
        ax.hist(reference[col], bins=50, density=True, alpha=0.5, label="reference (Feb–Mar)")
        ax.hist(current[col], bins=50, density=True, alpha=0.5, label="current")
        ax.set_title(col)
    axes[0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    minute = data.remove_frozen(data.load_minute_data())
    feats = features.make_features(minute)
    reference, test = data.split_train_test(feats)

    out_dir = config.RESULTS_DIR / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, (start, end) in WEEKS.items():
        current = test.loc[start:end]
        result = drift.feature_drift(reference, current)

        print(f"\n=== {name}: {start} to {end} ({len(current)} rows) ===")
        print(f"Drifted features: {result['drifted'].sum()} of {len(result)}")
        print(result.round(3).to_string(index=False))

        result.to_csv(out_dir / f"drift_{name}.csv", index=False)
        top = list(result["feature"].head(TOP_N_PLOTS))
        plot_distributions(reference, current, top, f"Most drifted features, {name}",
                           out_dir / f"drift_{name}.png")


if __name__ == "__main__":
    main()