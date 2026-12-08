
from pathlib import Path

import numpy as np


DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

# Each interval is inclusive.
EVENTS = {
    "D-3": [
        (79, 134, "early_event_1"),
        (413, 418, "early_event_2"),
        (5300, 8639, "labelled_event"),
    ],
    "D-4": [
        (79, 134, "early_event_1"),
        (413, 415, "early_event_2"),
        (5237, 8472, "labelled_event"),
    ],
    "E-6": [
        (5615, 5686, "labelled_event"),
    ],
    "G-2": [
        (4024, 4054, "labelled_event"),
    ],
}


def describe_segment(data, start, end):
    segment = data[start:end + 1]

    print(f"\n  Timesteps: {start}–{end}")
    print(f"  Shape: {segment.shape}")

    # Feature 0: continuous telemetry candidate.
    feature0 = segment[:, 0]

    print("\n  Feature 0:")
    print(f"    Mean: {feature0.mean():.6f}")
    print(f"    Std:  {feature0.std():.6f}")
    print(f"    Min:  {feature0.min():.6f}")
    print(f"    Max:  {feature0.max():.6f}")

    # Inspect features that dominated earlier detections.
    for feature in [2, 21, 0]:
        if feature >= data.shape[1]:
            continue

        values = segment[:, feature]

        print(f"\n  Feature {feature}:")
        print(f"    Mean: {values.mean():.6f}")
        print(f"    Std:  {values.std():.6f}")
        print(f"    Unique values: {np.unique(values).size}")


for channel, events in EVENTS.items():

    print("\n" + "=" * 60)
    print(f"CHANNEL: {channel}")
    print("=" * 60)

    train = np.load(DATA_PATH / "train" / f"{channel}.npy")
    test = np.load(DATA_PATH / "test" / f"{channel}.npy")

    print(f"Training shape: {train.shape}")
    print(f"Testing shape:  {test.shape}")

    print("\nTRAINING BASELINE")

    describe_segment(
        train,
        0,
        len(train) - 1
    )

    for start, end, name in events:

        print("\n" + "-" * 45)
        print(f"EVENT: {name}")

        # Compare the detected interval with its surroundings.
        before_start = max(0, start - 50)
        before_end = start - 1

        after_start = end + 1
        after_end = min(len(test) - 1, end + 50)

        if before_start <= before_end:
            print("\nBEFORE EVENT")
            describe_segment(test, before_start, before_end)

        print("\nDURING EVENT")
        describe_segment(test, start, end)

        if after_start <= after_end:
            print("\nAFTER EVENT")
            describe_segment(test, after_start, after_end)
