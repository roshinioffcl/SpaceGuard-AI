
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

# Load test data
test = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\test\P-1.npy"
)

# Load training data
train = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\train\P-1.npy"
)

# Load labels
labels = pd.read_csv("data/external/labeled_anomalies.csv")
row = labels[labels["chan_id"] == "P-1"].iloc[0]

import ast
intervals = ast.literal_eval(row["anomaly_sequences"])

# Create ground-truth labels
actual = np.zeros(len(test), dtype=int)

for start, end in intervals:
    actual[start:end + 1] = 1

# Statistical features
window = 30

def calculate_changes(values):
    series = pd.Series(values)

    rolling_mean = series.rolling(window).mean()
    rolling_std = series.rolling(window).std()

    mean_change = (rolling_mean - rolling_mean.shift(window)).abs()
    std_change = (rolling_std - rolling_std.shift(window)).abs()

    return mean_change, std_change

# Validation calibration
split = int(len(train) * 0.8)
validation = train[split:, 0]

val_mean, val_std = calculate_changes(validation)

mean_threshold = val_mean.quantile(0.99)
std_threshold = val_std.quantile(0.99)

# Test signals
mean_change, std_change = calculate_changes(test[:, 0])

valid = mean_change.notna() & std_change.notna()

actual = actual[valid.to_numpy()]

mean_scores = mean_change[valid].to_numpy()
std_scores = std_change[valid].to_numpy()

# Three separate detectors
mean_predictions = (mean_scores > mean_threshold).astype(int)
std_predictions = (std_scores > std_threshold).astype(int)

combined_predictions = (
    (mean_scores > mean_threshold) |
    (std_scores > std_threshold)
).astype(int)

def evaluate(name, predictions):
    print(f"\n{name}")
    print("-" * 35)

    print("Precision:", precision_score(actual, predictions, zero_division=0))
    print("Recall:", recall_score(actual, predictions, zero_division=0))
    print("F1:", f1_score(actual, predictions, zero_division=0))

evaluate("MEAN CHANGE ONLY", mean_predictions)
evaluate("STANDARD DEVIATION CHANGE ONLY", std_predictions)
evaluate("COMBINED DETECTOR", combined_predictions)
