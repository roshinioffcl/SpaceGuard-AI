
from pathlib import Path

import numpy as np


DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

EVENTS = {
    "D-3": (5225, 8500),
    "D-4": (5225, 8472),
    "E-6": (5610, 5675),
    "G-2": (4030, 4070),
}

WINDOW = 30


def describe_feature0(data, start, end, name):
    segment = data[start:end + 1, 0]

    print(f"\n{name}: {start}–{end}")
    print(f"  Count: {len(segment)}")
    print(f"  Mean:  {np.mean(segment):.6f}")
    print(f"  Std:   {np.std(segment):.6f}")
    print(f"  Min:   {np.min(segment):.6f}")
    print(f"  Max:   {np.max(segment):.6f}")


for channel, (label_start, label_end) in EVENTS.items():

    test = np.load(DATA_PATH / "test" / f"{channel}.npy")

    print("\n" + "=" * 60)
    print(f"CHANNEL: {channel}")
    print("=" * 60)

    # Examine the beginning of the labelled event.
    describe_feature0(
        test,
        max(0, label_start - 60),
        label_start - 1,
        "BEFORE LABEL"
    )

    describe_feature0(
        test,
        label_start,
        min(len(test) - 1, label_start + 59),
        "FIRST 60 LABELLED POINTS"
    )

    # Examine the end of the labelled event.
    describe_feature0(
        test,
        label_end - 59,
        label_end,
        "LAST 60 LABELLED POINTS"
    )

    if label_end + 1 < len(test):
        describe_feature0(
            test,
            label_end + 1,
            min(len(test) - 1, label_end + 60),
            "AFTER LABEL"
        )

    # Examine rolling standard deviation around the label endpoint.
    print("\nROLLING STANDARD DEVIATION NEAR END")

    end = min(len(test), label_end + 91)
    start = max(0, label_end - 60)

    for index in range(start, end, 10):

        window_start = max(0, index - WINDOW + 1)
        values = test[window_start:index + 1, 0]

        if len(values) < WINDOW:
            continue

        print(
            f"  Timestep {index}: "
            f"mean={np.mean(values):.6f}, "
            f"std={np.std(values):.6f}"
        )
