"""Write a small fake dataset to data/fake/fake_metropt.csv.

Run from the project root:
    python3 scripts/make_fake_data.py
"""

from pdm import config, fake_data


def main():
    out_dir = config.PROJECT_ROOT / "data" / "fake"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "fake_metropt.csv"

    df = fake_data.make_fake_raw()
    df.to_csv(path, index=False)
    print(f"saved {len(df)} rows to {path}")
    print(f"fake leak: {fake_data.FAKE_LEAK_START} to {fake_data.FAKE_LEAK_END}")


if __name__ == "__main__":
    main()