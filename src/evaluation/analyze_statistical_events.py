
import numpy as np
import pandas as pd

# Load P-1 test telemetry
test_path = r"C:\Users\roshi\Downloads\archive\data\data\test\P-1.npy"
test_data = np.load(test_path)

# Load anomaly labels
labels = pd.read_csv("data/external/labeled_anomalies.csv")
p1 = labels[labels["chan_id"] == "P-1"].iloc[0]

import ast
anomaly_intervals = ast.literal_eval(p1["anomaly_sequences"])

# Recreate statistical change signals
series = pd.Series(test_data[:, 0])

window = 30

rolling_mean = series.rolling(window).mean()
rolling_std = series.rolling(window).std()

previous_mean = rolling_mean.shift(window)
previous_std = rolling_std.shift(window)

mean_change = (rolling_mean - previous_mean).abs()
std_change = (rolling_std - previous_std).abs()

# Validation calibration
train = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\train\P-1.npy"
)
split = int(len(train) * 0.8)
validation = pd.Series(train[split:, 0])

val_mean = validation.rolling(window).mean()
val_std = validation.rolling(window).std()

val_mean_change = (val_mean - val_mean.shift(window)).abs()
val_std_change = (val_std - val_std.shift(window)).abs()

mean_threshold = val_mean_change.quantile(0.99)
std_threshold = val_std_change.quantile(0.99)

# Generate predictions
valid = mean_change.notna() & std_change.notna()

predictions = (
    (mean_change > mean_threshold) |
    (std_change > std_threshold)
).to_numpy()

predictions = predictions[valid.to_numpy()]

# Original test indices corresponding to valid predictions
valid_indices = np.flatnonzero(valid.to_numpy())

print("\nEVENT-BY-EVENT ANALYSIS")
print("=" * 40)

for i, (start, end) in enumerate(anomaly_intervals, 1):

    event_mask = (
        (valid_indices >= start) &
        (valid_indices <= end)
    )

    event_predictions = predictions[event_mask]

    total_points = end - start + 1
    detected_points = event_predictions.sum()

    detection_rate = detected_points / total_points

    print(f"\nEVENT {i}")
    print("-" * 30)
    print(f"Interval: {start} - {end}")
    print(f"Total points: {total_points}")
    print(f"Detected points: {detected_points}")
    print(f"Detection rate: {detection_rate:.2%}")

    # First detected point within the event
    detected_indices = valid_indices[event_mask][event_predictions]

    if len(detected_indices) > 0:
        print(f"First detected index: {detected_indices.min()}")
    else:
        print("First detected index: None")
