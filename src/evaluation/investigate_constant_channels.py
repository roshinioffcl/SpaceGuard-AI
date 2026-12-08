
import numpy as np
import pandas as pd

from pathlib import Path

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

WINDOW = 30
PERCENTILE = 0.95

labels = pd.read_csv(LABEL_PATH)

# Exclude channels with conflicting annotations.
duplicate_channels = labels.loc[
    labels.duplicated("chan_id", keep=False),
    "chan_id"
].unique()

labels = labels[
    ~labels["chan_id"].isin(duplicate_channels)
]

results = []

def calculate_change(values):
    series = pd.Series(values)

    rolling_std = series.rolling(WINDOW).std()

    change = (
        rolling_std - rolling_std.shift(WINDOW)
    ).abs()

    return change


for _, row in labels.iterrows():

    channel = row["chan_id"]

    train_path = TRAIN_DIR / f"{channel}.npy"
    test_path = TEST_DIR / f"{channel}.npy"

    if not train_path.exists() or not test_path.exists():
        continue

    train = np.load(train_path)[:, 0]
    test = np.load(test_path)[:, 0]

    split = int(len(train) * 0.8)

    training = train[:split]
    validation = train[split:]

    validation_change = calculate_change(validation)

    threshold = validation_change.quantile(PERCENTILE)

    test_change = calculate_change(test)

    valid = test_change.notna()

    predictions = (
        test_change[valid].to_numpy() > threshold
    )

    results.append({
        "channel": channel,

        "training_std": np.std(training),
        "validation_std": np.std(validation),
        "training_unique": len(np.unique(training)),
        "validation_unique": len(np.unique(validation)),

        "threshold": threshold,

        "test_std": np.std(test),
        "test_unique": len(np.unique(test)),

        "alerts": int(predictions.sum()),
        "alert_percentage": predictions.mean() * 100
    })


df = pd.DataFrame(results)

print("=" * 65)
print("CONSTANT AND LOW-VARIABILITY CHANNEL INVESTIGATION")
print("=" * 65)

print("Channels inspected:", len(df))

print(
    "\nChannels with constant training feature 0:",
    (df["training_std"] == 0).sum()
)

print(
    "Channels with constant validation feature 0:",
    (df["validation_std"] == 0).sum()
)

print(
    "Channels with zero detection threshold:",
    (df["threshold"] == 0).sum()
)

print(
    "Channels with 5 or fewer training values:",
    (df["training_unique"] <= 5).sum()
)

print("\n" + "=" * 65)
print("ZERO-THRESHOLD CHANNELS")
print("=" * 65)

zero_threshold = df[df["threshold"] == 0].sort_values(
    "alert_percentage",
    ascending=False
)

print(
    zero_threshold.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\n" + "=" * 65)
print("CHANNELS WITH CONSTANT TRAINING FEATURE")
print("=" * 65)

constant_channels = df[
    df["training_std"] == 0
].sort_values("test_std", ascending=False)

print(
    constant_channels[
        [
            "channel",
            "training_unique",
            "validation_unique",
            "threshold",
            "test_std",
            "alerts",
            "alert_percentage"
        ]
    ].to_string(index=False)
)

output_path = Path(
    "experiments/constant_channel_investigation.csv"
)

df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
