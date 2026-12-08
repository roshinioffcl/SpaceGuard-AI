from pathlib import Path
import ast
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

LABEL_FILE = ROOT / "data" / "external" / "labeled_anomalies.csv"

CHANNELS = {
    "P-4": [1027, 1033, 2182, 2185, 2265, 2266, 2314, 2315, 4812, 4813],
    "M-7": [930, 932, 952, 957, 1003, 1005],
    "D-16": [590, 600, 602, 610]
}

labels = pd.read_csv(LABEL_FILE)

for channel, positions in CHANNELS.items():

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

    for position in positions:

        print(f"\nAround index {position}:")
        print("-" * 55)

        start = max(0, position - 5)
        end = min(len(test), position + 6)

        for i in range(start, end):

            value = test[i, 0]
            label = "ANOMALY" if anomaly_mask[i] else "unlabelled"

            print(
                f"Index {i:5d} | "
                f"Feature 0: {value: .8f} | "
                f"{label}"
            )