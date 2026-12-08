
from pathlib import Path

import numpy as np

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

TOLERANCE = 1e-8

TARGETS = {
    "D-16": {0: -1.0},
    "A-5": {5: 0.0, 6: 0.0},
    "M-7": {0: -0.9991},
    "G-2": {14: 0.0},
    "T-9": {19: 0.0},
}

print("========== EXACT TRANSITION BOUNDARIES ==========")

for channel, features in TARGETS.items():

    telemetry = np.load(
        DATA_PATH / "train" / f"{channel}.npy"
    )

    print(f"\n{'=' * 50}")
    print("Channel:", channel)

    for feature, baseline in features.items():

        values = telemetry[:, feature]

        deviations = np.flatnonzero(
            np.abs(values - baseline) > TOLERANCE
        )

        print(f"\nFeature {feature}")
        print("Final baseline:", baseline)
        print("Total samples:", len(values))
        print("Samples different from baseline:", len(deviations))

        if len(deviations) == 0:
            print("Entire sequence matches baseline.")
            continue

        first = int(deviations[0])
        last = int(deviations[-1])

        stable_suffix_start = last + 1

        print("First deviation:", first)
        print("Last deviation:", last)
        print("Stable suffix starts:", stable_suffix_start)
        print(
            "Stable suffix length:",
            len(values) - stable_suffix_start
        )

        print(
            "First deviation values:",
            values[first:min(first + 10, len(values))]
        )

        print(
            "Last deviation values:",
            values[max(0, last - 9):last + 1]
        )

print("\n========== COMPLETE ==========")
