
from pathlib import Path
import sys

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
COUNT_PERCENTILE = 99


# --------------------------------------------------
# 2. Load model
# --------------------------------------------------

MODEL_FOLDER = PROJECT_ROOT / "src" / "models"
sys.path.insert(0, str(MODEL_FOLDER))

from lstm_model import TelemetryLSTM


train_data = np.load(TRAIN_PATH)
test_data = np.load(TEST_PATH)

split_index = int(len(train_data) * 0.8)

val_data = train_data[split_index:]

print("Training data:", train_data.shape)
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
# 4. Load trained LSTM
# --------------------------------------------------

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
# 5. Calculate feature-wise prediction errors
# --------------------------------------------------

with torch.no_grad():

    val_predictions = model(X_val)
    test_predictions = model(X_test)


val_feature_errors = (
    (val_predictions - y_val) ** 2
).numpy()

test_feature_errors = (
    (test_predictions - y_test) ** 2
).numpy()


print("\nFEATURE ERROR SHAPES")
print("--------------------------------")
print("Validation:", val_feature_errors.shape)
print("Test:", test_feature_errors.shape)


# --------------------------------------------------
# 6. Calculate individual feature thresholds
# --------------------------------------------------

# One threshold per feature.
# Thresholds are calculated ONLY from validation errors.

feature_thresholds = np.percentile(
    val_feature_errors,
    FEATURE_PERCENTILE,
    axis=0
)

print("\nINDIVIDUAL FEATURE THRESHOLDS")
print("--------------------------------")

for i, threshold in enumerate(feature_thresholds):

    print(
        f"Feature {i:2d}: {threshold:.8f}"
    )


# --------------------------------------------------
# 7. Count unusual features at each timestep
# --------------------------------------------------

val_exceedances = (
    val_feature_errors > feature_thresholds
)

test_exceedances = (
    test_feature_errors > feature_thresholds
)

val_anomaly_scores = val_exceedances.sum(axis=1)

test_anomaly_scores = test_exceedances.sum(axis=1)


print("\nANOMALY SCORE DISTRIBUTION")
print("--------------------------------")

print(
    "Validation score mean:",
    np.mean(val_anomaly_scores)
)

print(
    "Validation score maximum:",
    np.max(val_anomaly_scores)
)

print(
    "Test score mean:",
    np.mean(test_anomaly_scores)
)

print(
    "Test score maximum:",
    np.max(test_anomaly_scores)
)


# --------------------------------------------------
# 8. Calibrate overall threshold
# --------------------------------------------------

# The overall threshold is learned from validation
# anomaly scores, not from test labels.

score_threshold = np.percentile(
    val_anomaly_scores,
    COUNT_PERCENTILE
)

print("\nOVERALL ANOMALY THRESHOLD")
print("--------------------------------")

print("Count threshold:", score_threshold)


# --------------------------------------------------
# 9. Predict anomalies in test data
# --------------------------------------------------

predicted_anomalies = (
    test_anomaly_scores > score_threshold
)


print(
    "\nPredicted anomaly points:",
    predicted_anomalies.sum()
)

# --------------------------------------------------
# INVESTIGATION: Feature exceedance patterns
# --------------------------------------------------

print("\nFEATURE EXCEEDANCE INVESTIGATION")
print("--------------------------------")

for name, mask in [
    ("Labelled anomalies", None),
    ("Other regions", None)
]:
    pass

# We will build the masks using the same timeline
# alignment as the test predictions.

investigation_timesteps = np.arange(
    WINDOW_SIZE,
    WINDOW_SIZE + len(test_anomaly_scores)
)

label_mask = np.zeros(
    len(test_anomaly_scores),
    dtype=bool
)

# Load labels only for retrospective analysis.
# Do NOT use these results to tune thresholds.

labels_for_analysis = pd.read_csv(LABELS_PATH)

p1_analysis_row = labels_for_analysis[
    labels_for_analysis["chan_id"] == "P-1"
].iloc[0]

import ast

analysis_intervals = ast.literal_eval(
    p1_analysis_row["anomaly_sequences"]
)

for start, end in analysis_intervals:

    label_mask |= (
        (investigation_timesteps >= start) &
        (investigation_timesteps <= end)
    )


for name, mask in [
    ("Labelled anomalies", label_mask),
    ("Other regions", ~label_mask)
]:

    scores = test_anomaly_scores[mask]

    print(f"\n{name}")
    print("Mean unusual features:", scores.mean())
    print("Median unusual features:", np.median(scores))
    print("Maximum unusual features:", scores.max())

    for count in range(0, 6):

        percentage = np.mean(scores == count) * 100

        print(
            f"Timesteps with {count} unusual features: "
            f"{percentage:.2f}%"
        )


# --------------------------------------------------
# 10. Load actual anomaly intervals
# --------------------------------------------------

labels_df = pd.read_csv(LABELS_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

import ast

anomaly_intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)


# --------------------------------------------------
# 11. Create ground-truth labels
# --------------------------------------------------

timesteps = np.arange(
    WINDOW_SIZE,
    WINDOW_SIZE + len(test_anomaly_scores)
)

actual_anomalies = np.zeros(
    len(test_anomaly_scores),
    dtype=int
)

for start, end in anomaly_intervals:

    mask = (
        (timesteps >= start) &
        (timesteps <= end)
    )

    actual_anomalies[mask] = 1


# --------------------------------------------------
# 12. Evaluate detection performance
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


# --------------------------------------------------
# 13. Display results
# --------------------------------------------------

tn, fp, fn, tp = matrix.ravel()

print("\nFEATURE-BASED DETECTION RESULTS")
print("================================")

print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print(matrix)

print("\nDetailed Counts")
print("--------------------------------")

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print(
    "\nLabelled anomaly points:",
    actual_anomalies.sum()
)

print(
    "Detected anomaly points:",
    predicted_anomalies.sum()
)


# --------------------------------------------------
# 14. Save experiment results
# --------------------------------------------------

OUTPUT_PATH = PROJECT_ROOT / "experiments"

np.save(
    OUTPUT_PATH / "p1_feature_thresholds.npy",
    feature_thresholds
)

np.save(
    OUTPUT_PATH / "p1_feature_anomaly_scores.npy",
    test_anomaly_scores
)

np.save(
    OUTPUT_PATH / "p1_feature_predictions.npy",
    predicted_anomalies
)

print("\nExperiment results saved!")
