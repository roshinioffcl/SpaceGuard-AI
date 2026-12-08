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

    print("\n" + "=" * 70)
    print(f"CHANNEL: {channel}")
    print("=" * 70)

    train = np.load(DATASET_ROOT / "train" / f"{channel}.npy")
    test = np.load(DATASET_ROOT / "test" / f"{channel}.npy")

    # Use all training observations to identify known values.
    known_values = [
        set(np.unique(train[:, feature]).tolist())
        for feature in range(train.shape[1])
    ]

    novelty_by_feature = np.zeros(
        (len(test), test.shape[1]), dtype=bool
    )

    for feature in range(test.shape[1]):
        novelty_by_feature[:, feature] = ~np.isin(
            test[:, feature],
            list(known_values[feature])
        )

    novelty = np.any(novelty_by_feature, axis=1)

    rows = labels[labels["chan_id"] == channel]

    print(f"Training shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    print(f"Novel-value points: {np.sum(novelty)}")

    print("\nNovel values by feature:")

    for feature in range(train.shape[1]):
        count = np.sum(novelty_by_feature[:, feature])

        if count > 0:
            print(f"Feature {feature}: {count}")

    anomaly_mask = np.zeros(len(test), dtype=bool)

    for _, row in rows.iterrows():

        intervals = ast.literal_eval(row["anomaly_sequences"])

        for start, end in intervals:
            anomaly_mask[start:end + 1] = True

    tp = np.sum(novelty & anomaly_mask)
    fp = np.sum(novelty & ~anomaly_mask)
    fn = np.sum(~novelty & anomaly_mask)

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    print("\nComparison with NASA labels:")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")