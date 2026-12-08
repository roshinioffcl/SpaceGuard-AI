
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

# Load data
test = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\test\P-1.npy"
)

train = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\train\P-1.npy"
)

labels = pd.read_csv("data/external/labeled_anomalies.csv")
row = labels[labels["chan_id"] == "P-1"].iloc[0]

import ast
intervals = ast.literal_eval(row["anomaly_sequences"])

# Ground truth
actual = np.zeros(len(test), dtype=int)

for start, end in intervals:
    actual[start:end + 1] = 1

window = 30

def calculate_std_change(values):
    series = pd.Series(values)
    rolling_std = series.rolling(window).std()
    return (rolling_std - rolling_std.shift(window)).abs()

# Validation calibration
split = int(len(train) * 0.8)
validation = train[split:, 0]

val_change = calculate_std_change(validation)

# Test scores
test_change = calculate_std_change(test[:, 0])

valid = test_change.notna()

actual = actual[valid.to_numpy()]
scores = test_change[valid].to_numpy()

print("\nSTANDARD DEVIATION THRESHOLD EXPERIMENT")
print("=" * 55)

for percentile in [95, 97, 98, 99]:

    threshold = val_change.quantile(percentile / 100)

    predictions = (scores > threshold).astype(int)

    precision = precision_score(
        actual, predictions, zero_division=0
    )

    recall = recall_score(
        actual, predictions, zero_division=0
    )

    f1 = f1_score(
        actual, predictions, zero_division=0
    )

    print(f"\nPercentile: {percentile}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Detected points: {predictions.sum()}")
