
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.level_shift_detector import (
    calculate_level_shift_scores
)

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

LABEL_PATH = "data/external/labeled_anomalies.csv"

WINDOW_SIZE = 30
PERCENTILE = 99

# Load telemetry.
train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

# Chronological training split.
split = int(len(train) * 0.8)

reference = train[:split]
validation = train[split:]

# Calculate validation and test scores.
validation_result = calculate_level_shift_scores(
    reference,
    validation,
    window_size=WINDOW_SIZE
)

test_result = calculate_level_shift_scores(
    reference,
    test,
    window_size=WINDOW_SIZE
)

# Strongest feature score at each timestep.
validation_scores = np.max(
    validation_result["scores"],
    axis=1
)

test_scores = np.max(
    test_result["scores"],
    axis=1
)

# Calibrate threshold using validation only.
threshold = np.percentile(
    validation_scores,
    PERCENTILE
)

predictions = test_scores > threshold

# NASA anomaly labels.
labels_df = pd.read_csv(LABEL_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

anomaly_intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

actual = np.zeros(len(test), dtype=bool)

for start, end in anomaly_intervals:
    actual[start:end + 1] = True

# Each rolling score represents a window ending at
# WINDOW_SIZE - 1 + its score-array index.
predicted_full = np.zeros(len(test), dtype=bool)

score_indices = (
    np.arange(len(test_scores))
    + WINDOW_SIZE - 1
)

predicted_full[score_indices] = predictions

# Evaluate only timesteps for which a score exists.
actual_eval = actual[score_indices]
predicted_eval = predicted_full[score_indices]

tp = np.sum(actual_eval & predicted_eval)
fp = np.sum(~actual_eval & predicted_eval)
fn = np.sum(actual_eval & ~predicted_eval)
tn = np.sum(~actual_eval & ~predicted_eval)

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("========== LEVEL SHIFT EVALUATION: P-1 ==========")

print("\nCalibration:")
print("Validation observations:", len(validation_scores))
print("Threshold percentile:", PERCENTILE)
print("Threshold:", threshold)

print("\nTest evaluation:")
print("Evaluated observations:", len(score_indices))
print("Actual labelled anomalies:", np.sum(actual_eval))
print("Predicted anomalies:", np.sum(predicted_eval))

print("\nConfusion matrix:")
print("TP:", tp)
print("FP:", fp)
print("FN:", fn)
print("TN:", tn)

print("\nMetrics:")
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)

# Save predictions for future hybrid comparison.
np.save(
    "experiments/p1_level_shift_predictions.npy",
    predicted_full
)

np.save(
    "experiments/p1_level_shift_test_scores.npy",
    test_scores
)

print("\nSaved predictions and scores.")
