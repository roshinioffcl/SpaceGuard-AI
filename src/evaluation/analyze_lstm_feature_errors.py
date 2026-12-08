
import ast
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score

from src.models.lstm_model import TelemetryLSTM


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

MODEL_PATH = Path("experiments/p1_lstm.pth")
LABEL_PATH = Path("data/external/labeled_anomalies.csv")

WINDOW_SIZE = 30
COMMON_START = 59

device = torch.device("cpu")


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

split_index = int(len(train) * 0.8)
validation = train[split_index:]


# --------------------------------------------------
# CREATE WINDOWS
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


X_val, y_val = create_windows(validation, WINDOW_SIZE)
X_test, y_test = create_windows(test, WINDOW_SIZE)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = TelemetryLSTM(
    input_size=25,
    hidden_size=64,
    output_size=25
).to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()


# --------------------------------------------------
# CALCULATE PER-FEATURE ERRORS
# --------------------------------------------------

def calculate_feature_errors(X, y):

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X), 256):

            batch = X[start:start + 256].to(device)

            output = model(batch)

            predictions.append(output.cpu().numpy())

    predictions = np.concatenate(predictions)

    targets = y.numpy()

    return (predictions - targets) ** 2


validation_errors = calculate_feature_errors(X_val, y_val)
test_errors = calculate_feature_errors(X_test, y_test)


# --------------------------------------------------
# CREATE LABELS
# --------------------------------------------------

labels_df = pd.read_csv(LABEL_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

ground_truth = np.zeros(len(test), dtype=bool)

for start, end in intervals:
    ground_truth[start:end + 1] = True


# Both approaches are evaluated on the same region.
errors = test_errors[COMMON_START - WINDOW_SIZE:]

y_true = ground_truth[COMMON_START:]

assert len(errors) == len(y_true)

# Evaluation labels are used only for analysis.
# They are NOT used to calibrate thresholds or train the model.


# --------------------------------------------------
# EVALUATE EACH FEATURE
# --------------------------------------------------

results = []

for feature in range(errors.shape[1]):

    scores = errors[:, feature]

    anomaly_scores = scores[y_true]
    other_scores = scores[~y_true]

    auc = roc_auc_score(y_true, scores)

    ap = average_precision_score(y_true, scores)

    results.append({
        "feature": feature,
        "anomaly_mean": np.mean(anomaly_scores),
        "other_mean": np.mean(other_scores),
        "error_ratio": (
            np.mean(anomaly_scores) /
            (np.mean(other_scores) + 1e-12)
        ),
        "anomaly_median": np.median(anomaly_scores),
        "other_median": np.median(other_scores),
        "roc_auc": auc,
        "average_precision": ap
    })


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "roc_auc",
    ascending=False
)

print("\n========== LSTM FEATURE ERROR ANALYSIS ==========")

print("Evaluation observations:", len(y_true))
print("Labelled observations:", int(np.sum(y_true)))
print("Unlabelled observations:", int(np.sum(~y_true)))

print("\nRandom-ranking ROC-AUC baseline: 0.500")
print(
    "Random-ranking AP baseline:",
    round(np.mean(y_true), 4)
)

print("\nTOP FEATURES BY ROC-AUC")

print(
    results_df.head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nBOTTOM FEATURES BY ROC-AUC")

print(
    results_df.tail(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# --------------------------------------------------
# GLOBAL SCORE ANALYSIS
# --------------------------------------------------

global_mean_score = np.mean(errors, axis=1)
global_max_score = np.max(errors, axis=1)

print("\n========== GLOBAL ERROR SCORES ==========")

for name, scores in [
    ("Mean feature error", global_mean_score),
    ("Maximum feature error", global_max_score)
]:

    print(f"\n{name}")

    print(
        "Anomaly mean:",
        round(np.mean(scores[y_true]), 6)
    )

    print(
        "Unlabelled mean:",
        round(np.mean(scores[~y_true]), 6)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_true, scores), 5)
    )

    print(
        "Average Precision:",
        round(average_precision_score(y_true, scores), 5)
    )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_path = Path(
    "experiments/p1_lstm_feature_error_analysis.csv"
)

results_df.to_csv(output_path, index=False)

print("\nSaved:", output_path)
