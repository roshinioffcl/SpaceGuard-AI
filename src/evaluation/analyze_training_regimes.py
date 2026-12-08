from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

CHANNELS = ["P-4", "M-7", "D-16"]

SEGMENTS = 5

for channel in CHANNELS:

    print("\n" + "=" * 75)
    print(f"CHANNEL: {channel}")
    print("=" * 75)

    train = np.load(
        DATASET_ROOT / "train" / f"{channel}.npy"
    )

    feature = train[:, 0]

    chunks = np.array_split(feature, SEGMENTS)

    print(
        f"{'SEGMENT':<12}"
        f"{'LENGTH':>10}"
        f"{'MEAN':>12}"
        f"{'STD':>12}"
        f"{'Q01':>12}"
        f"{'Q99':>12}"
        f"{'UNIQUE':>12}"
    )

    for index, chunk in enumerate(chunks, start=1):

        print(
            f"{index:<12}"
            f"{len(chunk):>10}"
            f"{np.mean(chunk):>12.4f}"
            f"{np.std(chunk):>12.4f}"
            f"{np.quantile(chunk, 0.01):>12.4f}"
            f"{np.quantile(chunk, 0.99):>12.4f}"
            f"{len(np.unique(chunk)):>12}"
        )