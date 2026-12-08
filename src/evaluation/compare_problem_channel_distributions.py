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


def inspect_segment(name, data):

    feature0 = data[:, 0]

    print(f"\n{name}")
    print("-" * 60)

    print(f"Shape: {data.shape}")

    print(
        f"Feature 0: "
        f"mean={np.mean(feature0):.5f}, "
        f"std={np.std(feature0):.5f}, "
        f"min={np.min(feature0):.5f}, "
        f"max={np.max(feature0):.5f}, "
        f"unique={len(np.unique(feature0))}"
    )

    binary_features = []

    for feature in range(1, data.shape[1]):

        values = np.unique(data[:, feature])

        if np.isin(values, [0, 1]).all():
            binary_features.append(feature)

    active_features = []

    for feature in binary_features:

        if np.count_nonzero(data[:, feature] == 1) > 0:
            active_features.append(feature)

    print(f"Binary features: {len(binary_features)}")
    print(f"Active binary features: {len(active_features)}")
    print(f"Active feature IDs: {active_features}")


for channel in CHANNELS:

    print("\n" + "=" * 75)
    print(f"CHANNEL: {channel}")
    print("=" * 75)

    train_file = DATASET_ROOT / "train" / f"{channel}.npy"
    test_file = DATASET_ROOT / "test" / f"{channel}.npy"

    train = np.load(train_file)
    test = np.load(test_file)

    split_index = int(len(train) * 0.8)

    training_data = train[:split_index]
    validation_data = train[split_index:]

    inspect_segment("TRAINING", training_data)
    inspect_segment("VALIDATION", validation_data)
    inspect_segment("TEST", test)

    rows = labels[labels["chan_id"] == channel]

    print("\nNASA ANNOTATIONS")
    print("-" * 60)

    if rows.empty:
        print("No annotations found.")
    else:
        for _, row in rows.iterrows():
            print(f"Spacecraft: {row['spacecraft']}")
            print(
                "Anomaly intervals:",
                ast.literal_eval(row["anomaly_sequences"])
            )
            print(f"Class: {row['class']}")