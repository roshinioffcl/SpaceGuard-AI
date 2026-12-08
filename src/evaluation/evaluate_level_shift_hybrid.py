
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.statistical_detector import detect_anomalies

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

# Load P-1 telemetry.
train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

split = int(len(train) * 0.8)
validation = train[split:]

# Reproduce the statistical detector.
stat_result = detect_anomalies(
    validation_telemetry=validation,
    test_telemetry=test,
    window_size=30,
    percentile=99
)

stat_flags = np.asarray(
    stat_result["anomaly_flags"],
    dtype=bool
)

# Load level-shift predictions already calibrated
# using validation data.
level_flags = np.load(
    "experiments/p1_level_shift_predictions.npy"
).astype(bool)

# Load NASA labels.
labels_df = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

actual = np.zeros(len(test), dtype=bool)

for start, end in intervals:
    actual[start:end + 1] = True

# Statistical scores are valid from timestep 59.
# Level-shift scores are valid from timestep 29.
# Use the common valid region.
common_start = 59

actual = actual[common_start:]
stat_flags = stat_flags[common_start:]
level_flags = level_flags[common_start:]

if not (
    len(actual) == len(stat_flags) == len(level_flags)
):
    raise ValueError("Prediction arrays are not aligned.")

# Four detector strategies.
strategies = {
    "Statistical only": stat_flags,
    "Level shift only": level_flags,
    "OR hybrid": stat_flags | level_flags,
    "AND hybrid": stat_flags & level_flags,
}

print("========== DETECTOR COMPARISON ==========")
print("Common evaluation points:", len(actual))

for name, predictions in strategies.items():

    tp = np.sum(actual & predictions)
    fp = np.sum(~actual & predictions)
    fn = np.sum(actual & ~predictions)
    tn = np.sum(~actual & ~predictions)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\n{name}")
    print("Alerts:", np.sum(predictions))
    print("TP:", tp, "FP:", fp)
    print("FN:", fn, "TN:", tn)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))

print("\n========== ALERT OVERLAP ==========")

print(
    "Statistical alerts:",
    np.sum(stat_flags)
)

print(
    "Level-shift alerts:",
    np.sum(level_flags)
)

print(
    "Alerts from both:",
    np.sum(stat_flags & level_flags)
)

print(
    "Statistical-only alerts:",
    np.sum(stat_flags & ~level_flags)
)

print(
    "Level-shift-only alerts:",
    np.sum(level_flags & ~stat_flags)
)

print("\n========== COMPLETE ==========")
