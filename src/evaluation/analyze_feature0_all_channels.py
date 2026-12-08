
import numpy as np
import pandas as pd

from pathlib import Path

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

labels = pd.read_csv(LABEL_PATH)

# P-2 has duplicate annotations, but only one telemetry file.
labels = labels.drop_duplicates(subset="chan_id", keep="first")

results = []

for _, row in labels.iterrows():

    channel = row["chan_id"]
    spacecraft = row["spacecraft"]

    train_path = TRAIN_DIR / f"{channel}.npy"
    test_path = TEST_DIR / f"{channel}.npy"

    if not train_path.exists() or not test_path.exists():
        continue

    train = np.load(train_path)
    test = np.load(test_path)

    # Inspect only the first feature.
    train_f0 = train[:, 0]
    test_f0 = test[:, 0]

    binary_fraction = np.mean(
        np.isclose(train_f0, 0) |
        np.isclose(train_f0, 1)
    )

    results.append({
        "channel": channel,
        "spacecraft": spacecraft,
        "feature_count": train.shape[1],

        "train_mean": np.mean(train_f0),
        "train_std": np.std(train_f0),
        "train_min": np.min(train_f0),
        "train_max": np.max(train_f0),
        "train_unique_values": len(np.unique(train_f0)),

        "train_zero_fraction": np.mean(np.isclose(train_f0, 0)),
        "train_binary_fraction": binary_fraction,

        "test_mean": np.mean(test_f0),
        "test_std": np.std(test_f0),
    })

df = pd.DataFrame(results)

output_path = Path(
    "experiments/feature0_channel_statistics.csv"
)

df.to_csv(output_path, index=False)

print("=" * 65)
print("FEATURE 0: ALL-CHANNEL STATISTICS")
print("=" * 65)

print("Channels inspected:", len(df))

print("\nOverall statistics:")
print(
    df[[
        "train_mean",
        "train_std",
        "train_unique_values",
        "train_zero_fraction",
        "train_binary_fraction"
    ]].describe().round(4)
)

print("\n" + "=" * 65)
print("BY SPACECRAFT")
print("=" * 65)

summary = df.groupby("spacecraft").agg(
    channels=("channel", "count"),
    average_std=("train_std", "mean"),
    average_unique_values=("train_unique_values", "mean"),
    average_zero_fraction=("train_zero_fraction", "mean"),
    average_binary_fraction=("train_binary_fraction", "mean")
)

print(summary.round(4).to_string())

print("\n" + "=" * 65)
print("LOWEST VARIABILITY CHANNELS")
print("=" * 65)

print(
    df.sort_values("train_std")
    [["channel", "spacecraft", "train_std",
      "train_unique_values", "train_binary_fraction"]]
    .head(10)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("HIGHEST VARIABILITY CHANNELS")
print("=" * 65)

print(
    df.sort_values("train_std", ascending=False)
    [["channel", "spacecraft", "train_std",
      "train_unique_values", "train_binary_fraction"]]
    .head(10)
    .to_string(index=False)
)

print("\nSaved:", output_path)
