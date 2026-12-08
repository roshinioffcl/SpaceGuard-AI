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

labels = pd.read_csv(LABEL_FILE)

for channel in CHANNELS:

    print("\n" + "=" * 75)
    print(f"CHANNEL: {channel}")
    print("=" * 75)

    train = np.load(DATASET_ROOT / "train" / f"{channel}.npy")
    test = np.load(DATASET_ROOT / "test" / f"{channel}.npy")

    rows = labels[labels["chan_id"] == channel]

    anomaly_mask = np.zeros(len(test), dtype=bool)

    for _, row in rows.iterrows():
        intervals = ast.literal_eval(row["anomaly_sequences"])

        for start, end in intervals:
            anomaly_mask[start:end + 1] = True

    print(
        f"{'FEATURE':<10}"
        f"{'Q01':>12}"
        f"{'Q99':>12}"
        f"{'OUTSIDE':>12}"
        f"{'IN EVENTS':>12}"
        f"{'OUTSIDE EVT':>14}"
    )

    for feature in range(train.shape[1]):

        train_values = train[:, feature]
        test_values = test[:, feature]

        unique = np.unique(train_values)

        # Identify binary or constant 0/1 features.
        is_binary = np.isin(unique, [0, 1]).all()

        if is_binary:
            continue

        lower = np.quantile(train_values, 0.01)
        upper = np.quantile(train_values, 0.99)

        outside_bounds = (
            (test_values < lower) |
            (test_values > upper)
        )

        total_outside = np.sum(outside_bounds)

        inside_events = np.sum(outside_bounds & anomaly_mask)
        outside_events = np.sum(outside_bounds & ~anomaly_mask)

        print(
            f"F{feature:<9}"
            f"{lower:>12.4f}"
            f"{upper:>12.4f}"
            f"{total_outside:>12}"
            f"{inside_events:>12}"
            f"{outside_events:>14}"
        )

    print("\nAnalysis complete.")