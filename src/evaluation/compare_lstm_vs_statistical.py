
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.models.lstm_model import TelemetryLSTM


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

MODEL_PATH = Path("experiments/p1_lstm.pth")

STAT_FLAGS_PATH = Path(
    "experiments/p1_statistical_flags.npy"
)

LABEL_PATH = Path(
    "data/external/labeled_anomalies.csv"
)

WINDOW_SIZE = 30
PERCENTILE = 99

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

split_index = int(len(train) * 0.8)

validation = train[split_index:]

print("\n========== DATA INFORMATION ==========")
print("Training:", train[:split_index].shape)
print("Validation:", validation.shape)
print("Test:", test.shape)


# --------------------------------------------------
# 3. CREATE SEQUENCES
# --------------------------------------------------

def create_windows(data, window_size):

    X = np.array([
        data[i - window_size:i]
        for i in range(window_size, len(data))
    ])

    y = data[window_size:]

    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32)
    )


X_val, y_val = create_windows(
    validation,
    WINDOW_SIZE
)

X_test, y_test = create_windows(
    test,
    WINDOW_SIZE
)


# --------------------------------------------------
# 4. LOAD TRAINED LSTM
# --------------------------------------------------

model = TelemetryLSTM(
    input_size=25,
    hidden_size=64,
    output_size=25
).to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()


# --------------------------------------------------
# 5. CALCULATE PREDICTION ERRORS
# --------------------------------------------------

def calculate_prediction_errors(X, y):

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X), 256):

            batch = X[start:start + 256].to(DEVICE)

            output = model(batch)

            predictions.append(
                output.cpu().numpy()
            )

    predictions = np.concatenate(predictions)

    targets = y.numpy()

    errors = np.mean(
        (predictions - targets) ** 2,
        axis=1
    )

    return errors


validation_errors = calculate_prediction_errors(
    X_val,
    y_val
)

test_errors = calculate_prediction_errors(
    X_test,
    y_test
)


# --------------------------------------------------
# 6. CALIBRATE LSTM THRESHOLD
# --------------------------------------------------

lstm_threshold = np.percentile(
    validation_errors,
    PERCENTILE
)

print("\n========== LSTM CALIBRATION ==========")

print("Validation error mean:", np.mean(validation_errors))
print("Validation error median:", np.median(validation_errors))
print("Validation 99th percentile:", lstm_threshold)

lstm_test_flags = test_errors > lstm_threshold


# --------------------------------------------------
# 7. LOAD STATISTICAL DETECTOR RESULTS
# --------------------------------------------------

statistical_flags = np.load(
    STAT_FLAGS_PATH
).astype(bool)

if len(statistical_flags) != len(test):
    raise ValueError(
        "Statistical flags length does not match test data."
    )

# LSTM predictions begin at test index 30.
# Statistical signals first become valid at index 59.
# Compare both detectors on exactly the same observations.

COMMON_START = 2 * WINDOW_SIZE - 1

lstm_flags_aligned = lstm_test_flags[
    COMMON_START - WINDOW_SIZE:
]

stat_flags_aligned = statistical_flags[COMMON_START:]


if len(lstm_flags_aligned) != len(stat_flags_aligned):
    raise ValueError("Detector alignment mismatch.")


# --------------------------------------------------
# 8. CREATE NASA GROUND-TRUTH LABELS
# --------------------------------------------------

labels_df = pd.read_csv(LABEL_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

import ast

intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

ground_truth = np.zeros(len(test), dtype=bool)

for start, end in intervals:
    ground_truth[start:end + 1] = True

y_true = ground_truth[COMMON_START:]


# --------------------------------------------------
# 9. EVALUATE BOTH DETECTORS
# --------------------------------------------------

def evaluate_detector(name, predictions):

    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[False, True]
    ).ravel()

    print(f"\n{name}")
    print("-" * 50)

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 score:", round(f1, 4))

    print("True positives:", tp)
    print("False positives:", fp)
    print("True negatives:", tn)
    print("False negatives:", fn)

    print("Predicted observations:", int(np.sum(predictions)))

    return {
        "detector": name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    }


print("\n========== FAIR DETECTOR COMPARISON ==========")

print("Common evaluation observations:", len(y_true))
print("NASA-labelled observations:", int(np.sum(y_true)))

lstm_result = evaluate_detector(
    "LSTM PREDICTION-ERROR DETECTOR",
    lstm_flags_aligned
)

stat_result = evaluate_detector(
    "STATISTICAL DETECTOR",
    stat_flags_aligned
)


# --------------------------------------------------
# 10. SAVE COMPARISON
# --------------------------------------------------

comparison = pd.DataFrame([
    lstm_result,
    stat_result
])

output_path = Path(
    "experiments/p1_lstm_vs_statistical.csv"
)

comparison.to_csv(output_path, index=False)

print("\n========== COMPARISON COMPLETE ==========")
print(comparison.to_string(index=False))
print("\nSaved:", output_path)
