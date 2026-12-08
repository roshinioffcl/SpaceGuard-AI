
import numpy as np
import pandas as pd
import ast

from pathlib import Path

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

CHANNELS = ["C-2", "M-6", "D-16", "M-7"]

labels = pd.read_csv(LABEL_PATH)

for channel in CHANNELS:

    print("\n" + "=" * 65)
    print("CHANNEL:", channel)
    print("=" * 65)

    train = np.load(
        DATA_ROOT / "train" / f"{channel}.npy"
    )

    test = np.load(
        DATA_ROOT / "test" / f"{channel}.npy"
    )

    split = int(len(train) * 0.8)

    training = train[:split]
    validation = train[split:]

    print("Training shape:", training.shape)
    print("Validation shape:", validation.shape)
    print("Test shape:", test.shape)

    print("\nFEATURE-WISE TRAINING AND TEST VARIATION")
    print("-" * 65)

    for feature in range(train.shape[1]):

        train_values = training[:, feature]
        test_values = test[:, feature]

        train_unique = len(np.unique(train_values))
        test_unique = len(np.unique(test_values))

        train_std = np.std(train_values)
        test_std = np.std(test_values)

        if train_unique > 1 or test_unique > 1:

            print(
                f"Feature {feature:2d} | "
                f"Train unique: {train_unique:4d} | "
                f"Test unique: {test_unique:4d} | "
                f"Train std: {train_std:.5f} | "
                f"Test std: {test_std:.5f}"
            )

    print("\nFEATURE 0 TEST VALUE QUANTILES")
    print("-" * 65)

    for percentile in [0, 25, 50, 75, 90, 95, 99, 100]:

        value = np.percentile(test[:, 0], percentile)

        print(f"{percentile:3d}th percentile: {value:.6f}")

    channel_row = labels[labels["chan_id"] == channel]

    if not channel_row.empty:

        intervals = ast.literal_eval(
            channel_row.iloc[0]["anomaly_sequences"]
        )

        print("\nLABELLED ANOMALY INTERVALS")
        print("-" * 65)

        for start, end in intervals:

            print(
                f"{start} - {end} | "
                f"Feature 0 mean: {np.mean(test[start:end+1, 0]):.5f} | "
                f"Feature 0 std: {np.std(test[start:end+1, 0]):.5f}"
            )
