
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import pandas as pd
import ast


# -----------------------------------------
# 1. Paths and configuration
# -----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TEST_PATH = DATA_ROOT / "test" / "P-1.npy"

MODEL_PATH = (
    PROJECT_ROOT / "experiments"
    / "p1_feature0_lstm.pth"
)

LABELS_PATH = (
    PROJECT_ROOT / "data" / "external"
    / "labeled_anomalies.csv"
)

OUTPUT_PATH = PROJECT_ROOT / "experiments"

WINDOW_SIZE = 30


# -----------------------------------------
# 2. Load test data
# -----------------------------------------

test_data = np.load(TEST_PATH)

# Extract only Feature 0.
test_data = test_data[:, [0]]

print("Test data shape:", test_data.shape)


# -----------------------------------------
# 3. Create test windows
# -----------------------------------------

def create_sequences(data, window_size):

    X = []
    y = []

    for i in range(len(data) - window_size):

        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)


X_test, y_test = create_sequences(
    test_data, WINDOW_SIZE
)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


# -----------------------------------------
# 4. Load model
# -----------------------------------------

import sys

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src" / "models")
)

from lstm_model import TelemetryLSTM

model = TelemetryLSTM(
    input_size=1,
    hidden_size=64,
    output_size=1
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)

model.eval()


# -----------------------------------------
# 5. Calculate prediction errors
# -----------------------------------------

with torch.no_grad():

    predictions = model(X_test)

feature0_errors = (
    (predictions - y_test) ** 2
).numpy().flatten()


print("\nPrediction results")
print("------------------")

print("Predictions:", predictions.shape)
print("Errors:", feature0_errors.shape)

print("Mean error:", np.mean(feature0_errors))
print("Median error:", np.median(feature0_errors))
print("95th percentile:", np.percentile(feature0_errors, 95))
print("99th percentile:", np.percentile(feature0_errors, 99))
print("Maximum error:", np.max(feature0_errors))


# -----------------------------------------
# 6. Load validation data for threshold
# -----------------------------------------

train_data = np.load(
    DATA_ROOT / "train" / "P-1.npy"
)

split_index = int(len(train_data) * 0.8)

val_data = train_data[split_index:, [0]]

X_val, y_val = create_sequences(
    val_data, WINDOW_SIZE
)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)


with torch.no_grad():

    val_predictions = model(X_val)

val_errors = (
    (val_predictions - y_val) ** 2
).numpy().flatten()


# Calibrate using validation errors only.
threshold = np.percentile(val_errors, 99)

print("\nValidation error statistics")
print("----------------------------")

print("Mean:", np.mean(val_errors))
print("Median:", np.median(val_errors))
print("99th percentile threshold:", threshold)


# -----------------------------------------
# 7. Predict anomalies
# -----------------------------------------

predicted_anomalies = (
    feature0_errors > threshold
)

print(
    "\nPredicted anomaly points:",
    predicted_anomalies.sum()
)


# -----------------------------------------
# 8. Load anomaly labels
# -----------------------------------------

labels_df = pd.read_csv(LABELS_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

anomaly_intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)


# -----------------------------------------
# 9. Build ground truth
# -----------------------------------------

timesteps = np.arange(
    WINDOW_SIZE,
    WINDOW_SIZE + len(feature0_errors)
)

actual_anomalies = np.zeros(
    len(feature0_errors),
    dtype=int
)

for start, end in anomaly_intervals:

    mask = (
        (timesteps >= start) &
        (timesteps <= end)
    )

    actual_anomalies[mask] = 1


# -----------------------------------------
# 10. Evaluate
# -----------------------------------------

precision = precision_score(
    actual_anomalies,
    predicted_anomalies,
    zero_division=0
)

recall = recall_score(
    actual_anomalies,
    predicted_anomalies,
    zero_division=0
)

f1 = f1_score(
    actual_anomalies,
    predicted_anomalies,
    zero_division=0
)

matrix = confusion_matrix(
    actual_anomalies,
    predicted_anomalies,
    labels=[0, 1]
)

tn, fp, fn, tp = matrix.ravel()


print("\nFEATURE 0 DETECTION RESULTS")
print("============================")

print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print(matrix)

print("\nTrue Positives:", tp)
print("False Positives:", fp)
print("True Negatives:", tn)
print("False Negatives:", fn)


# -----------------------------------------
# 11. Event-by-event analysis
# -----------------------------------------

print("\nEVENT-BY-EVENT RESULTS")
print("----------------------")

for event_number, (start, end) in enumerate(
    anomaly_intervals, start=1
):

    mask = (
        (timesteps >= start) &
        (timesteps <= end)
    )

    event_errors = feature0_errors[mask]

    event_predictions = predicted_anomalies[mask]

    print(f"\nEvent {event_number}: {start}-{end}")

    print("Mean error:", np.mean(event_errors))

    print("Detected points:", event_predictions.sum())

    print("Total points:", mask.sum())

    print("Detection rate:", event_predictions.mean())


# -----------------------------------------
# 12. Plot prediction errors
# -----------------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    timesteps,
    feature0_errors,
    label="Feature 0 prediction error",
    linewidth=0.8
)

plt.axhline(
    threshold,
    linestyle="--",
    label="99th percentile validation threshold"
)

for start, end in anomaly_intervals:

    plt.axvspan(
        start,
        end,
        alpha=0.2,
        color="red"
    )

plt.title("P-1 Feature 0 Anomaly Detection")

plt.xlabel("Timestep")
plt.ylabel("Mean Squared Prediction Error")

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "p1_feature0_errors.png",
    dpi=300
)

plt.show()


# -----------------------------------------
# 13. Save errors
# -----------------------------------------

np.save(
    OUTPUT_PATH / "p1_feature0_test_errors.npy",
    feature0_errors
)

print("\nFeature 0 evaluation completed!")
