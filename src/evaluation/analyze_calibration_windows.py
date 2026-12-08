from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

CHANNELS = ["P-4", "M-7", "D-16"]

for channel in CHANNELS:

    print("\n" + "=" * 65)
    print(f"CHANNEL: {channel}")
    print("=" * 65)

    path = DATASET_ROOT / "train" / f"{channel}.npy"
    data = np.load(path)

    segments = np.array_split(data, 5)

    for index, segment in enumerate(segments, start=1):

        feature0 = segment[:, 0]

        print(
            f"Segment {index}: "
            f"length={len(segment):4d}, "
            f"mean={np.mean(feature0): .5f}, "
            f"std={np.std(feature0):.5f}, "
            f"unique={len(np.unique(feature0))}"
        )