
import numpy as np
import pandas as pd
import ast

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Load actual labels and detector predictions.
labels = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

row = labels[labels["chan_id"] == "P-1"].iloc[0]

anomaly_sequences = ast.literal_eval(
    row["anomaly_sequences"]
)

predictions = np.load(
    "experiments/p1_statistical_flags.npy"
)

events_df = pd.read_csv(
    "experiments/p1_statistical_events.csv"
)

# Construct ground-truth labels.
actual = np.zeros(len(predictions), dtype=int)

for start, end in anomaly_sequences:
    actual[start:end + 1] = 1

predicted = predictions.astype(int)

# Point-level metrics.
precision = precision_score(
    actual, predicted, zero_division=0
)

recall = recall_score(
    actual, predicted, zero_division=0
)

f1 = f1_score(
    actual, predicted, zero_division=0
)

matrix = confusion_matrix(
    actual, predicted, labels=[0, 1]
)

print("\n========== P-1 POINT-LEVEL EVALUATION ==========")

print("Actual anomaly points:", actual.sum())
print("Predicted anomaly points:", predicted.sum())

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 score:", round(f1, 4))

print("\nConfusion matrix:")
print(matrix)

tn, fp, fn, tp = matrix.ravel()

print("\nTrue positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)
print("True negatives:", tn)


# Event-level overlap evaluation.
print("\n========== EVENT-LEVEL EVALUATION ==========")

matched_intervals = 0

for i, (start, end) in enumerate(anomaly_sequences, 1):

    overlapping = events_df[
        (events_df["start"] <= end) &
        (events_df["end"] >= start)
    ]

    # Count predicted alert points inside this interval.
    interval_predictions = predicted[start:end + 1]

    coverage = interval_predictions.sum() / len(
        interval_predictions
    )

    if len(overlapping) > 0:
        matched_intervals += 1

    print(f"\nNASA anomaly interval {i}: {start}-{end}")

    print("Overlapping detected events:", len(overlapping))
    print("Detected alert points:", interval_predictions.sum())
    print("Interval coverage:", round(coverage, 4))

    if len(overlapping) > 0:
        print("Detected event IDs:",
              overlapping["event_id"].tolist())
    else:
        print("No overlapping events detected")


print("\nLabelled intervals detected:",
      matched_intervals, "/", len(anomaly_sequences))

print(
    "Labelled interval detection rate:",
    round(matched_intervals / len(anomaly_sequences), 4)
)
