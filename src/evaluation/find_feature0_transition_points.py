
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
    "D-3": (5225, 8500, 0.02),
    "D-4": (5225, 8472, 0.02),
    "E-6": (5610, 5675, 0.01),
    "G-2": (4030, 4070, 1e-8),
}


def find_runs(indices):
    if len(indices) == 0:
        return []

    runs = []
    start = previous = int(indices[0])

    for index in indices[1:]:
        index = int(index)

        if index != previous + 1:
            runs.append((start, previous))
            start = index

        previous = index

    runs.append((start, previous))
    return runs


for channel, (label_start, label_end, tolerance) in EVENTS.items():

    test = np.load(
        DATA_PATH / "test" / f"{channel}.npy"
    )

    feature0 = test[:, 0]

    # Estimate baseline from the 60 points immediately
    # before the NASA-labelled interval.
    baseline_start = max(0, label_start - 60)
    baseline = np.median(
        feature0[baseline_start:label_start]
    )

    deviation = np.abs(feature0 - baseline) > tolerance

    changed_indices = np.flatnonzero(deviation)

    print("\n" + "=" * 55)
    print(f"CHANNEL: {channel}")
    print(f"Baseline: {baseline:.8f}")
    print(f"Tolerance: {tolerance}")
    print(f"NASA interval: {label_start}–{label_end}")

    print("\nALL DEVIATION RUNS")

    for start, end in find_runs(changed_indices):
        print(
            f"{start}–{end} "
            f"(duration: {end - start + 1})"
        )

    print("\nDEVIATIONS NEAR LABEL")

    local_start = max(0, label_start - 100)
    local_end = min(len(test), label_end + 101)

    local_indices = np.flatnonzero(
        deviation[local_start:local_end]
    ) + local_start

    for start, end in find_runs(local_indices):
        print(f"{start}–{end}")

    print("\nFEATURE 0 SAMPLES AROUND LABEL BOUNDARIES")

    for index in [
        label_start - 2,
        label_start - 1,
        label_start,
        label_start + 1,
        label_end - 1,
        label_end,
        label_end + 1,
        label_end + 2,
    ]:
        if 0 <= index < len(test):
            print(
                f"  {index}: {feature0[index]:.8f}"
            )
