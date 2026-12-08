
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "detection")
)

from statistical_detector import detect_anomalies


DATA_PATH = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

validation_size = int(len(train) * 0.20)
validation = train[-validation_size:]

# Run the detector once with the existing feature calibration.
results = detect_anomalies(
    validation,
    test,
    window_size=30,
    percentile=99
)
print(
    "Detector's original threshold:",
    results["final_threshold"]
)
scores = results["anomaly_scores"]
validation_scores = results["validation_scores"]

# Load NASA's P-1 annotations.
labels = pd.read_csv("data/external/labeled_anomalies.csv")
row = labels[labels["chan_id"] == "P-1"].iloc[0]

intervals = ast.literal_eval(row["anomaly_sequences"])

actual = np.zeros(len(test), dtype=int)

for start, end in intervals:
    actual[start:end + 1] = 1

# Use finite validation scores to calculate candidate thresholds.
split_index = len(validation_scores) // 2

final_calibration_scores = validation_scores[split_index:]

finite_validation_scores = final_calibration_scores[
    np.isfinite(final_calibration_scores)
]

print("Validation score count:", len(finite_validation_scores))
print("Test score count:", np.isfinite(scores).sum())

print("\n========== THRESHOLD DIAGNOSTIC ==========")

for percentile in [95, 97, 98, 99, 99.5]:

    threshold = np.percentile(
        finite_validation_scores,
        percentile
    )

    predicted = (
        np.isfinite(scores) & (scores > threshold)
    ).astype(int)

    precision = precision_score(
        actual, predicted, zero_division=0
    )

    recall = recall_score(
        actual, predicted, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    print(f"\nValidation percentile: {percentile}")
    print("Threshold:", round(threshold, 5))
    print("Alert points:", predicted.sum())
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
