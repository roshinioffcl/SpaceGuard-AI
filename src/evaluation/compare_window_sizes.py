
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

# Load P-1 telemetry
test = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\test\P-1.npy"
)

train = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\train\P-1.npy"
)

# Load anomaly labels
labels = pd.read_csv("data/external/labeled_anomalies.csv")
row = labels[labels["chan_id"] == "P-1"].iloc[0]

import ast
intervals = ast.literal_eval(row["anomaly_sequences"])

# Ground truth
actual_full = np.zeros(len(test), dtype=int)

for start, end in intervals:
    actual_full[start:end + 1] = 1

# Chronological validation split
split = int(len(train) * 0.8)
validation = train[split:, 0]

test_series = pd.Series(test[:, 0])

window_sizes = [15, 20, 30, 45]

print("\nWINDOW SIZE EXPERIMENT")
print("=" * 65)

for window in window_sizes:

    # Calculate rolling standard deviation
    val_std = validation_series = pd.Series(validation).rolling(
        window
    ).std()

    val_change = (val_std - val_std.shift(window)).abs()

    test_std = test_series.rolling(window).std()
    test_change = (test_std - test_std.shift(window)).abs()

    # Calibrate threshold using validation data
    threshold = val_change.quantile(0.95)

    # Generate test predictions
    valid = test_change.notna()

    scores = test_change[valid].to_numpy()
    predictions = (scores > threshold).astype(int)

    actual = actual_full[valid.to_numpy()]

    precision = precision_score(
        actual, predictions, zero_division=0
    )

    recall = recall_score(
        actual, predictions, zero_division=0
    )

    f1 = f1_score(
        actual, predictions, zero_division=0
    )

    predicted_indices = np.flatnonzero(
        predictions
    ) + np.flatnonzero(valid.to_numpy())[0]

    # Event-level detection delay
    print(f"\nWINDOW SIZE: {window}")
    print("-" * 45)

    print(f"Threshold: {threshold:.6f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Total alerts: {predictions.sum()}")

    for i, (start, end) in enumerate(intervals, 1):

        event_alerts = predicted_indices[
            (predicted_indices >= start) &
            (predicted_indices <= end)
        ]

        print(f"\nEvent {i}:")

        if len(event_alerts) > 0:
            first_detection = event_alerts.min()
            delay = first_detection - start

            print(f"First detection: {first_detection}")
            print(f"Detection delay: {delay} points")
        else:
            print("No detection inside event")
