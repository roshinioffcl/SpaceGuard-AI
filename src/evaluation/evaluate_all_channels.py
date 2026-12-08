import ast
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

# Dataset locations
DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

# Candidate detector configuration
WINDOW = 30
PERCENTILE = 0.95

labels = pd.read_csv(LABEL_PATH)

# Step 1: identify channels with conflicting duplicate annotations
duplicate_channels = labels.loc[
    labels.duplicated("chan_id", keep=False),
    "chan_id"
].unique()

print("Channels excluded due to annotation conflicts:", duplicate_channels)

results = []

total_tp = 0
total_fp = 0
total_fn = 0
total_tn = 0

for _, row in labels.iterrows():

    channel = row["chan_id"]

    # Step 2: skip channels with conflicting annotations (e.g. P-2)
    if channel in duplicate_channels:
        continue

    train_path = TRAIN_DIR / f"{channel}.npy"
    test_path = TEST_DIR / f"{channel}.npy"

    if not train_path.exists() or not test_path.exists():
        print(f"Skipping missing channel: {channel}")
        continue

    train = np.load(train_path)
    test = np.load(test_path)

    # Use feature 0
    train_values = train[:, 0]
    test_values = test[:, 0]

    # Chronological training/validation split
    split = int(len(train_values) * 0.8)
    validation = train_values[split:]

    def calculate_change(values):

        series = pd.Series(values)

        rolling_std = series.rolling(WINDOW).std()

        change = (
            rolling_std - rolling_std.shift(WINDOW)
        ).abs()

        return change

    # Calibrate threshold on validation data
    validation_change = calculate_change(validation)

    threshold = validation_change.quantile(PERCENTILE)

    if pd.isna(threshold):
        print(f"Skipping insufficient validation data: {channel}")
        continue

    # Generate test predictions
    test_change = calculate_change(test_values)

    valid = test_change.notna()

    predictions = (
        test_change[valid].to_numpy() > threshold
    ).astype(int)

    # Ground-truth labels
    actual = np.zeros(len(test), dtype=int)

    if pd.notna(row["anomaly_sequences"]):

        intervals = ast.literal_eval(
            row["anomaly_sequences"]
        )

        for start, end in intervals:

            if start < 0 or end >= len(test) or start > end:
                continue

            actual[start:end + 1] = 1

    actual = actual[valid.to_numpy()]

    # Confusion matrix components
    tp = int(np.sum((actual == 1) & (predictions == 1)))
    fp = int(np.sum((actual == 0) & (predictions == 1)))
    fn = int(np.sum((actual == 1) & (predictions == 0)))
    tn = int(np.sum((actual == 0) & (predictions == 0)))

    total_tp += tp
    total_fp += fp
    total_fn += fn
    total_tn += tn

    precision = precision_score(
        actual, predictions, zero_division=0
    )

    recall = recall_score(
        actual, predictions, zero_division=0
    )

    f1 = f1_score(
        actual, predictions, zero_division=0
    )

    results.append({
        "channel": channel,
        "spacecraft": row["spacecraft"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "alerts": int(predictions.sum()),
        "anomaly_points": int(actual.sum())
    })

    print(
        f"{channel:12} "
        f"Precision={precision:.3f} "
        f"Recall={recall:.3f} "
        f"F1={f1:.3f}"
    )

# Overall results
print("\n" + "=" * 65)
print("ALL-CHANNEL EVALUATION")
print("=" * 65)

overall_precision = (
    total_tp / (total_tp + total_fp)
    if total_tp + total_fp else 0
)

overall_recall = (
    total_tp / (total_tp + total_fn)
    if total_tp + total_fn else 0
)

overall_f1 = (
    2 * overall_precision * overall_recall /
    (overall_precision + overall_recall)
    if overall_precision + overall_recall else 0
)

print(f"Channels evaluated: {len(results)}")
print(f"True positives: {total_tp}")
print(f"False positives: {total_fp}")
print(f"False negatives: {total_fn}")
print(f"True negatives: {total_tn}")

print(f"\nMicro Precision: {overall_precision:.4f}")
print(f"Micro Recall: {overall_recall:.4f}")
print(f"Micro F1: {overall_f1:.4f}")

# Save individual channel results
results_df = pd.DataFrame(results)

# Step 3: new output filename for the clean primary evaluation
output_path = Path("experiments/all_channel_results_clean.csv")

results_df.to_csv(output_path, index=False)

print(f"\nResults saved to: {output_path}")