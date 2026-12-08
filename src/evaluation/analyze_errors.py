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
# 1. Project paths and model import
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FOLDER = PROJECT_ROOT / "src" / "models"
sys.path.insert(0, str(MODEL_FOLDER))

from lstm_model import TelemetryLSTM


# Dataset location
DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_PATH = DATA_ROOT / "train" / "P-1.npy"
LABELS_PATH = PROJECT_ROOT / "data" / "external" / "labeled_anomalies.csv"

MODEL_PATH = PROJECT_ROOT / "experiments" / "p1_lstm.pth"
TEST_ERRORS_PATH = PROJECT_ROOT / "experiments" / "p1_test_errors.npy"


# --------------------------------------------------
# 2. Load training data and recreate validation split
# --------------------------------------------------

train_data = np.load(TRAIN_PATH)

split_index = int(len(train_data) * 0.8)

val_data = train_data[split_index:]

print("Validation data shape:", val_data.shape)


# --------------------------------------------------
# 3. Create sliding windows
# --------------------------------------------------

window_size = 30


def create_sequences(data, window_size):
    X = []
    y = []

    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)


X_val, y_val = create_sequences(val_data, window_size)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)

print("Validation windows:", X_val.shape)
print("Validation targets:", y_val.shape)


# --------------------------------------------------
# 4. Load trained LSTM model
# --------------------------------------------------

model = TelemetryLSTM(
    input_size=train_data.shape[1],
    hidden_size=64,
    output_size=train_data.shape[1]
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)

model.eval()


# --------------------------------------------------
# 5. Calculate validation prediction errors
# --------------------------------------------------

with torch.no_grad():
    val_predictions = model(X_val)

    val_errors = torch.mean(
        (val_predictions - y_val) ** 2,
        dim=1
    ).numpy()


print("\nVALIDATION ERROR DISTRIBUTION")
print("--------------------------------")
print("Mean:", np.mean(val_errors))
print("Median:", np.median(val_errors))
print("95th percentile:", np.percentile(val_errors, 95))
print("99th percentile:", np.percentile(val_errors, 99))
print("Maximum:", np.max(val_errors))


# --------------------------------------------------
# 6. Calculate anomaly threshold
# --------------------------------------------------

threshold = np.percentile(val_errors, 99)

print("\nANOMALY THRESHOLD")
print("--------------------------------")
print("99th percentile threshold:", threshold)


# --------------------------------------------------
# 7. Load test prediction errors
# --------------------------------------------------

test_errors = np.load(TEST_ERRORS_PATH)

print("\nTest errors:", test_errors.shape)


# --------------------------------------------------
# 8. Predict anomalies using the threshold
# --------------------------------------------------

predicted_anomalies = test_errors > threshold


# --------------------------------------------------
# 9. Create actual labels from the CSV
# --------------------------------------------------

labels_df = pd.read_csv(LABELS_PATH)

p1_row = labels_df[labels_df["chan_id"] == "P-1"].iloc[0]

anomaly_intervals = ast.literal_eval(p1_row["anomaly_sequences"])

# Each test error corresponds to the timestep after
# its 30-step input window.
timesteps = np.arange(
    window_size,
    window_size + len(test_errors)
)

actual_anomalies = np.zeros(len(test_errors), dtype=int)

for start, end in anomaly_intervals:

    # Current assumption: both endpoints are inclusive.
    mask = (timesteps >= start) & (timesteps <= end)

    actual_anomalies[mask] = 1


# --------------------------------------------------
# 10. Evaluate the detector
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
# 11. Display results
# --------------------------------------------------

print("\nANOMALY DETECTION RESULTS")
print("================================")

print("Threshold:", threshold)

print("\nPrecision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print(matrix)

tn, fp, fn, tp = matrix.ravel()

print("\nDetailed Counts")
print("--------------------------------")
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nPredicted anomaly points:", np.sum(predicted_anomalies))
print("Labelled anomaly points:", np.sum(actual_anomalies))
