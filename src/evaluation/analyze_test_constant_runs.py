from pathlib import Path
import ast
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

LABEL_FILE = ROOT / "data" / "external" / "labeled_anomalies.csv"

CHANNELS = ["P-4", "M-7", "D-16"]

MIN_RUN_LENGTH = 20
TOLERANCE = 1e-10


def find_constant_runs(values):

    runs = []
    start = 0

    for i in range(1, len(values)):

        if abs(values[i] - values[i - 1]) > TOLERANCE:

            length = i - start

            if length >= MIN_RUN_LENGTH:
                runs.append((start, i - 1, length, values[start]))

            start = i

    length = len(values) - start

    if length >= MIN_RUN_LENGTH:
        runs.append(
            (start, len(values) - 1, length, values[start])
        )

    return runs


labels = pd.read_csv(LABEL_FILE)

for channel in CHANNELS:

    print("\n" + "=" * 75)
    print(f"CHANNEL: {channel}")
    print("=" * 75)

    test = np.load(
        DATASET_ROOT / "test" / f"{channel}.npy"
    )

    rows = labels[labels["chan_id"] == channel]

    anomaly_mask = np.zeros(len(test), dtype=bool)

    for _, row in rows.iterrows():

        intervals = ast.literal_eval(row["anomaly_sequences"])

        for start, end in intervals:
            anomaly_mask[start:end + 1] = True

    runs = find_constant_runs(test[:, 0])

    print(f"Test observations: {len(test)}")
    print(f"Long constant runs: {len(runs)}")

    print("\nRUN DETAILS")
    print("-" * 75)

    for start, end, length, value in runs:

        overlap = np.sum(anomaly_mask[start:end + 1])

        print(
            f"{start:5d}–{end:5d} | "
            f"Length: {length:5d} | "
            f"Value: {value: .8f} | "
            f"Labelled points: {overlap:5d}"
        )

    print("\nSUMMARY")
    print("-" * 75)

    print(
        "Total points in constant runs:",
        sum(run[2] for run in runs)
    )

    print(
        "Labelled points inside constant runs:",
        sum(
            np.sum(anomaly_mask[start:end + 1])
            for start, end, _, _ in runs
        )
    )