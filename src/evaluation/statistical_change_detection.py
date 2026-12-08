
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ast

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

# -----------------------------------
# 1. Load telemetry
# -----------------------------------

test_data = np.load(
    DATA_ROOT / "test" / "P-1.npy"
)

feature0 = test_data[:, 0]

df = pd.DataFrame({"value": feature0})

# -----------------------------------
# 2. Calculate rolling statistics
# -----------------------------------

WINDOW = 30

df["rolling_mean"] = (
    df["value"]
    .rolling(WINDOW)
    .mean()
)

df["rolling_std"] = (
    df["value"]
    .rolling(WINDOW)
    .std()
)

# Reference statistics from the preceding window.
df["previous_mean"] = (
    df["rolling_mean"]
    .shift(WINDOW)
)

df["previous_std"] = (
    df["rolling_std"]
    .shift(WINDOW)
)

# Difference between current and previous behaviour.
df["mean_change"] = (
    df["rolling_mean"] - df["previous_mean"]
).abs()

df["std_change"] = (
    df["rolling_std"] - df["previous_std"]
).abs()

# -----------------------------------
# 3. Load validation data
# -----------------------------------

train_data = np.load(
    DATA_ROOT / "train" / "P-1.npy"
)

split_index = int(len(train_data) * 0.8)

validation = train_data[split_index:, 0]

val_df = pd.DataFrame({"value": validation})

val_df["rolling_mean"] = (
    val_df["value"].rolling(WINDOW).mean()
)

val_df["rolling_std"] = (
    val_df["value"].rolling(WINDOW).std()
)

val_df["previous_mean"] = (
    val_df["rolling_mean"].shift(WINDOW)
)

val_df["previous_std"] = (
    val_df["rolling_std"].shift(WINDOW)
)

val_df["mean_change"] = (
    val_df["rolling_mean"] - val_df["previous_mean"]
).abs()

val_df["std_change"] = (
    val_df["rolling_std"] - val_df["previous_std"]
).abs()

# -----------------------------------
# 4. Calibrate thresholds on validation
# -----------------------------------

mean_threshold = val_df["mean_change"].quantile(0.99)

std_threshold = val_df["std_change"].quantile(0.99)

print("Mean change threshold:", mean_threshold)

print("Standard deviation change threshold:", std_threshold)

# -----------------------------------
# 5. Detect changes
# -----------------------------------

valid = df["mean_change"].notna() & df["std_change"].notna()

mean_flags = df["mean_change"] > mean_threshold

std_flags = df["std_change"] > std_threshold

# A point is flagged if either statistic changes unusually.
predicted = (
    (mean_flags | std_flags) & valid
).to_numpy()

print("\nPREDICTION RESULTS")
print("==================")

print("Predicted change points:", predicted.sum())

# -----------------------------------
# 6. Load labelled anomaly intervals
# -----------------------------------

labels = pd.read_csv(
    PROJECT_ROOT / "data" / "external"
    / "labeled_anomalies.csv"
)

p1 = labels[labels["chan_id"] == "P-1"].iloc[0]

intervals = ast.literal_eval(
    p1["anomaly_sequences"]
)

actual = np.zeros(len(feature0), dtype=int)

for start, end in intervals:
    actual[start:end + 1] = 1

# -----------------------------------
# 7. Evaluate
# -----------------------------------

actual = actual[valid.to_numpy()]
predicted = predicted[valid.to_numpy()]

print("\nDETECTION METRICS")
print("=================")

print(
    "Precision:",
    precision_score(actual, predicted, zero_division=0)
)

print(
    "Recall:",
    recall_score(actual, predicted, zero_division=0)
)

print(
    "F1:",
    f1_score(actual, predicted, zero_division=0)
)

print("\nConfusion matrix:")
print(confusion_matrix(actual, predicted, labels=[0, 1]))

# -----------------------------------
# 8. Plot
# -----------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    df.index,
    df["mean_change"],
    label="Rolling mean change",
    linewidth=0.8
)

plt.plot(
    df.index,
    df["std_change"],
    label="Rolling standard deviation change",
    linewidth=0.8
)

plt.axhline(
    mean_threshold,
    linestyle="--",
    label="Mean change threshold"
)

plt.axhline(
    std_threshold,
    linestyle=":",
    label="Std change threshold"
)

for start, end in intervals:

    plt.axvspan(
        start,
        end,
        color="red",
        alpha=0.15
    )

plt.title("P-1 Statistical Change Detection")

plt.xlabel("Timestep")

plt.ylabel("Change magnitude")

plt.legend()

plt.tight_layout()

plt.savefig(
    PROJECT_ROOT / "experiments"
    / "p1_statistical_change_detection.png",
    dpi=300
)

plt.show()

print("\nStatistical change detection completed!")
