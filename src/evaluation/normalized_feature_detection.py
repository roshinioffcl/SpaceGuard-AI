
from pathlib import Path
import sys
import ast

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_PATH = DATA_ROOT / "train" / "P-1.npy"
TEST_PATH = DATA_ROOT / "test" / "P-1.npy"

LABELS_PATH = (
    PROJECT_ROOT / "data" / "external"
    / "labeled_anomalies.csv"
)

MODEL_PATH = PROJECT_ROOT / "experiments" / "p1_lstm.pth"

WINDOW_SIZE = 30

FEATURE_PERCENTILE = 99
GLOBAL_PERCENTILE = 99


# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

train_data = np.load(TRAIN_PATH)
test_data = np.load(TEST_PATH)

split_index = int(len(train_data) * 0.8)

val_data = train_data[split_index:]

print("Validation data:", val_data.shape)
print("Test data:", test_data.shape)


# --------------------------------------------------
# 3. Create sliding windows
# --------------------------------------------------

def create_sequences(data, window_size):

    X = []
    y = []

    for i in range(len(data) - window_size):

        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)


X_val, y_val = create_sequences(
    val_data, WINDOW_SIZE
)

X_test, y_test = create_sequences(
    test_data, WINDOW_SIZE
)


X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


# --------------------------------------------------
# 4. Load trained model
# --------------------------------------------------

MODEL_FOLDER = PROJECT_ROOT / "src" / "models"
sys.path.insert(0, str(MODEL_FOLDER))

from lstm_model import TelemetryLSTM

feature_count = train_data.shape[1]

model = TelemetryLSTM(
    input_size=feature_count,
    hidden_size=64,
    output_size=feature_count
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)

model.eval()


# --------------------------------------------------
# 5. Calculate feature-wise errors
# --------------------------------------------------

with torch.no_grad():

    val_predictions = model(X_val)
    test_predictions = model(X_test)


val_errors = (
    (val_predictions - y_val) ** 2
).numpy()

test_errors = (
    (test_predictions - y_test) ** 2
).numpy()


print("\nFeature error shapes:")
print("Validation:", val_errors.shape)
print("Test:", test_errors.shape)


# --------------------------------------------------
# 6. Calculate individual feature thresholds
# --------------------------------------------------

feature_thresholds = np.percentile(
    val_errors,
    FEATURE_PERCENTILE,
    axis=0
)

# Avoid division by zero.
feature_thresholds = np.maximum(
    feature_thresholds,
    1e-10
)


# --------------------------------------------------
# 7. Calculate normalized feature scores
# --------------------------------------------------

val_normalized = (
    val_errors / feature_thresholds
)

test_normalized = (
    test_errors / feature_thresholds
)

# The maximum score represents the most unusual
# feature at each timestep.

val_scores = np.max(
    val_normalized,
    axis=1
)

test_scores = np.max(
    test_normalized,
    axis=1
)


# --------------------------------------------------
# 8. Calibrate global threshold using validation
# --------------------------------------------------

global_threshold = np.percentile(
    val_scores,
    GLOBAL_PERCENTILE
)

print("\nNORMALIZED SCORE DISTRIBUTION")
print("--------------------------------")

print("Validation score median:", np.median(val_scores))
print("Validation score 95th percentile:", np.percentile(val_scores, 95))
print("Validation score 99th percentile:", np.percentile(val_scores, 99))
print("Validation score maximum:", np.max(val_scores))

print("\nGlobal threshold:", global_threshold)


# --------------------------------------------------
# 9. Predict test anomalies
# --------------------------------------------------

predicted_anomalies = (
    test_scores > global_threshold
)

print(
    "\nPredicted anomaly points:",
    predicted_anomalies.sum()
)


# --------------------------------------------------
# 10. Load labelled anomaly intervals
# --------------------------------------------------

labels_df = pd.read_csv(LABELS_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

anomaly_intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)


# --------------------------------------------------
# 11. Build ground-truth labels
# --------------------------------------------------

timesteps = np.arange(
    WINDOW_SIZE,
    WINDOW_SIZE + len(test_scores)
)

actual_anomalies = np.zeros(
    len(test_scores),
    dtype=int
)

for start, end in anomaly_intervals:

    mask = (
        (timesteps >= start) &
        (timesteps <= end)
    )

    actual_anomalies[mask] = 1


# --------------------------------------------------
# 12. Evaluate detector
# --------------------------------------------------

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


print("\nNORMALIZED FEATURE DETECTION RESULTS")
print("================================")

print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print(matrix)

print("\nTrue Positives:", tp)
print("False Positives:", fp)
print("True Negatives:", tn)
print("False Negatives:", fn)


# --------------------------------------------------
# 13. Event-by-event retrospective analysis
# --------------------------------------------------

print("\nEVENT-BY-EVENT DETECTION")
print("--------------------------------")

for event_number, (start, end) in enumerate(
    anomaly_intervals, start=1
):

    mask = (
        (timesteps >= start) &
        (timesteps <= end)
    )

    event_predictions = predicted_anomalies[mask]

    print(f"\nEvent {event_number}: {start}-{end}")

    print("Total points:", mask.sum())

    print(
        "Detected points:",
        event_predictions.sum()
    )

    print(
        "Detection rate:",
        event_predictions.mean()
    )


# --------------------------------------------------
# 14. Save results
# --------------------------------------------------

OUTPUT_PATH = PROJECT_ROOT / "experiments"

np.save(
    OUTPUT_PATH / "p1_normalized_feature_scores.npy",
    test_scores
)

np.save(
    OUTPUT_PATH / "p1_normalized_feature_predictions.npy",
    predicted_anomalies
)

print("\nNormalized feature experiment completed!")
