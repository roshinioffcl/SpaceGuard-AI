from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

CHANNELS = ["P-4", "M-7", "D-16"]

for channel in CHANNELS:

    print("\n" + "=" * 85)
    print(f"CHANNEL: {channel}")
    print("=" * 85)

    train = np.load(DATASET_ROOT / "train" / f"{channel}.npy")
    test = np.load(DATASET_ROOT / "test" / f"{channel}.npy")

    print(
        f"{'FEATURE':<10}"
        f"{'TYPE':<14}"
        f"{'TRAIN MIN':>12}"
        f"{'TRAIN MAX':>12}"
        f"{'TEST MIN':>12}"
        f"{'TEST MAX':>12}"
        f"{'OUT RANGE':>12}"
    )

    for feature in range(train.shape[1]):

        train_values = train[:, feature]
        test_values = test[:, feature]

        unique = np.unique(train_values)

        is_binary = np.isin(unique, [0, 1]).all()

        if is_binary:
            feature_type = "Binary"
            outside = np.sum(
                ~np.isin(test_values, unique)
            )
        else:
            feature_type = "Continuous"
            outside = np.sum(
                (test_values < np.min(train_values)) |
                (test_values > np.max(train_values))
            )

        print(
            f"F{feature:<9}"
            f"{feature_type:<14}"
            f"{np.min(train_values):>12.4f}"
            f"{np.max(train_values):>12.4f}"
            f"{np.min(test_values):>12.4f}"
            f"{np.max(test_values):>12.4f}"
            f"{outside:>12}"
        )