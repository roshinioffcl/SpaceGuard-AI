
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

LABEL_PATH = "data/external/labeled_anomalies.csv"

WINDOW_SIZE = 30
PERCENTILE = 99
RUN_LENGTHS = [1, 3, 5, 10]


def remove_short_runs(flags, min_run_length):
    filtered = np.zeros(len(flags), dtype=bool)

    padded = np.concatenate([[False], flags, [False]])
    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    for start, end in zip(starts, ends):
        if end - start >= min_run_length:
            filtered[start:end] = True

    return filtered


def calculate_metrics(actual, predicted):
    tp = np.sum(actual & predicted)
    fp = np.sum(~actual & predicted)
    fn = np.sum(actual & ~predicted)
    tn = np.sum(~actual & ~predicted)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


labels = pd.read_csv(LABEL_PATH)

# Exclude P-2 because its annotation rows conflict.
labels = labels[labels["chan_id"] != "P-2"]
labels = labels.drop_duplicates(subset=["chan_id"])

totals = {
    run: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for run in RUN_LENGTHS
}

channel_results = []
skipped = []

for _, row in labels.iterrows():
    channel = row["chan_id"]

    try:
        train = np.load(DATA_PATH / "train" / f"{channel}.npy")
        test = np.load(DATA_PATH / "test" / f"{channel}.npy")

        split = int(len(train) * 0.8)
        validation = train[split:]

        if len(validation) < 4 * WINDOW_SIZE:
            skipped.append((channel, "short validation"))
            continue

        result = detect_anomalies(
            validation_telemetry=validation,
            test_telemetry=test,
            window_size=WINDOW_SIZE,
            percentile=PERCENTILE,
        )

        predictions = np.asarray(
            result["anomaly_flags"],
            dtype=bool,
        )

        if len(predictions) != len(test):
            skipped.append((channel, "prediction length mismatch"))
            continue

        actual = np.zeros(len(test), dtype=bool)

        intervals = ast.literal_eval(row["anomaly_sequences"])

        for start, end in intervals:
            actual[start:end + 1] = True

        # Exclude the first 59 positions to match
        # the common evaluation convention.
        start_index = 59

        actual = actual[start_index:]
        predictions = predictions[start_index:]

        channel_row = {
            "channel": channel,
            "spacecraft": row["spacecraft"],
        }

        for run in RUN_LENGTHS:
            filtered = remove_short_runs(predictions, run)
            metrics = calculate_metrics(actual, filtered)

            for key in ["tp", "fp", "fn", "tn"]:
                totals[run][key] += metrics[key]

            channel_row[f"f1_run_{run}"] = metrics["f1"]

        channel_results.append(channel_row)

    except Exception as error:
        skipped.append((channel, str(error)))


print("========== ALL-CHANNEL PERSISTENCE RESULTS ==========")
print("Successfully evaluated:", len(channel_results))
print("Skipped:", len(skipped))

if channel_results:
    results_df = pd.DataFrame(channel_results)

    for run in RUN_LENGTHS:
        counts = totals[run]

        micro = calculate_metrics(
            np.array(
                [True] * counts["tp"]
                + [True] * counts["fn"]
                + [False] * counts["fp"]
                + [False] * counts["tn"],
                dtype=bool,
            ),
            np.array(
                [True] * counts["tp"]
                + [False] * counts["fn"]
                + [True] * counts["fp"]
                + [False] * counts["tn"],
                dtype=bool,
            ),
        )

        macro_f1 = results_df[f"f1_run_{run}"].mean()
        median_f1 = results_df[f"f1_run_{run}"].median()

        print(f"\nMinimum run length: {run}")
        print("TP:", counts["tp"], "FP:", counts["fp"])
        print("FN:", counts["fn"], "TN:", counts["tn"])
        print("Micro precision:", round(micro["precision"], 4))
        print("Micro recall:", round(micro["recall"], 4))
        print("Micro F1:", round(micro["f1"], 4))
        print("Macro F1:", round(macro_f1, 4))
        print("Median channel F1:", round(median_f1, 4))

    results_df.to_csv(
        "experiments/all_channel_persistence_results.csv",
        index=False,
    )

    print("\nSaved per-channel results.")

if skipped:
    print("\nSkipped channels:")
    for channel, reason in skipped:
        print(channel, "-", reason)

print("\n========== COMPLETE ==========")
