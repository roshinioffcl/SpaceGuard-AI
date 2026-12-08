from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

CHANNELS = {
    "P-4": (950, 1080),
    "M-7": (940, 1040),
    "D-16": (600, 1250)
}

BLOCK_SIZE = 100

for channel, (event_start, event_end) in CHANNELS.items():

    print("\n" + "=" * 85)
    print(f"CHANNEL: {channel}")
    print("=" * 85)

    test = np.load(
        DATASET_ROOT / "test" / f"{channel}.npy"
    )

    baseline_start = max(0, event_start - 100)
    baseline = test[baseline_start:event_start, 0]

    baseline_mean = np.mean(baseline)
    baseline_std = np.std(baseline)

    print(
        f"Baseline: {baseline_start}–{event_start - 1}"
    )
    print(
        f"Baseline mean: {baseline_mean:.5f} | "
        f"Baseline std: {baseline_std:.5f}"
    )

    print("\nABSOLUTE TEST INDICES")
    print("-" * 85)

    start = max(0, event_start - 100)

    for block_start in range(start, len(test), BLOCK_SIZE):

        block_end = min(
            block_start + BLOCK_SIZE,
            len(test)
        )

        values = test[block_start:block_end, 0]

        mean = np.mean(values)
        std = np.std(values)

        distance = abs(mean - baseline_mean)

        print(
            f"{block_start:5d}–{block_end - 1:5d} | "
            f"Mean: {mean: .4f} | "
            f"Std: {std:.4f} | "
            f"Distance from baseline: {distance:.4f}"
        )