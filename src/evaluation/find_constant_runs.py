from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

CHANNELS = ["P-4", "M-7", "D-16"]

MIN_RUN_LENGTH = 50
TOLERANCE = 1e-10


def find_constant_runs(values, min_length=50, tolerance=1e-10):

    runs = []

    start = 0

    for i in range(1, len(values)):

        if abs(values[i] - values[i - 1]) > tolerance:

            length = i - start

            if length >= min_length:
                runs.append((start, i - 1, length, values[start]))

            start = i

    # Check the final run.
    length = len(values) - start

    if length >= min_length:
        runs.append(
            (start, len(values) - 1, length, values[start])
        )

    return runs


for channel in CHANNELS:

    print("\n" + "=" * 70)
    print(f"CHANNEL: {channel}")
    print("=" * 70)

    train = np.load(
        DATASET_ROOT / "train" / f"{channel}.npy"
    )

    feature = train[:, 0]

    runs = find_constant_runs(
        feature,
        MIN_RUN_LENGTH,
        TOLERANCE
    )

    print(f"Training observations: {len(feature)}")
    print(f"Constant runs of at least {MIN_RUN_LENGTH} points:")

    if not runs:
        print("No qualifying runs found.")

    for start, end, length, value in runs:

        print(
            f"{start:5d}–{end:5d} | "
            f"Length: {length:5d} | "
            f"Value: {value:.8f}"
        )