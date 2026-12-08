
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.statistical_detector import detect_anomalies

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

# Load P-1 telemetry.
train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

split = int(len(train) * 0.8)
validation = train[split:]

# Run our existing statistical detector.
result = detect_anomalies(
    validation_telemetry=validation,
    test_telemetry=test,
    window_size=30,
    percentile=99
)

predictions = np.asarray(
    result["anomaly_flags"],
    dtype=bool
)

# Load NASA anomaly labels.
labels_df = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

actual = np.zeros(len(test), dtype=bool)

for start, end in intervals:
    actual[start:end + 1] = True

# Compare only the common valid evaluation region.
start_index = 59

actual = actual[start_index:]
predictions = predictions[start_index:]

def remove_short_runs(flags, min_run_length):
    """
    Keep only consecutive alert sequences that meet
    the minimum required duration.
    """
    filtered = np.zeros(len(flags), dtype=bool)

    padded = np.concatenate([
        [False],
        flags,
        [False]
    ])

    changes = np.diff(padded.astype(int))

    run_starts = np.where(changes == 1)[0]
    run_ends = np.where(changes == -1)[0]

    for start, end in zip(run_starts, run_ends):
        run_length = end - start

        if run_length >= min_run_length:
            filtered[start:end] = True

    return filtered

print("========== ALERT PERSISTENCE EXPERIMENT ==========")
print("Evaluation observations:", len(actual))

for min_run in [1, 2, 3, 5, 10]:

    filtered = remove_short_runs(
        predictions,
        min_run
    )

    tp = np.sum(actual & filtered)
    fp = np.sum(~actual & filtered)
    fn = np.sum(actual & ~filtered)
    tn = np.sum(~actual & ~filtered)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(f"\nMinimum consecutive alerts: {min_run}")
    print("Alerts:", np.sum(filtered))
    print("TP:", tp, "FP:", fp)
    print("FN:", fn, "TN:", tn)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))

print("\n========== COMPLETE ==========")
