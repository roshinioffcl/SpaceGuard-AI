from pathlib import Path
import numpy as np
import pandas as pd

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

CHANNELS = ["P-4", "M-7", "D-16"]

WINDOW_SIZE = 50

for channel in CHANNELS:

    print("\n" + "=" * 75)
    print(f"CHANNEL: {channel}")
    print("=" * 75)

    train = np.load(
        DATASET_ROOT / "train" / f"{channel}.npy"
    )

    feature = train[:, 0]

    rolling_mean = (
        pd.Series(feature)
        .rolling(WINDOW_SIZE)
        .mean()
    )

    rolling_std = (
        pd.Series(feature)
        .rolling(WINDOW_SIZE)
        .std(ddof=0)
    )

    stats = pd.DataFrame({
        "mean": rolling_mean,
        "std": rolling_std
    })

    # Inspect consecutive windows at 50-point intervals.
    print("\nRolling statistics at selected positions:")

    for start in range(0, len(feature) - WINDOW_SIZE + 1, WINDOW_SIZE):

        end = start + WINDOW_SIZE

        mean = np.mean(feature[start:end])
        std = np.std(feature[start:end])

        print(
            f"{start:5d}–{end - 1:5d} | "
            f"Mean: {mean: .5f} | "
            f"Std: {std: .5f}"
        )