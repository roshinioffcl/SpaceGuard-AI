
from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

CHANNELS = {
    "P-4": (850, 950),
    "M-7": (840, 940),
    "D-16": (500, 600),
}

MINIMUM_THRESHOLD = 0.05
THRESHOLD_MULTIPLIER = 3
MAX_GAP = 5
MIN_RUN_LENGTH = 3


def merge_short_gaps(mask, max_gap):
    mask = mask.copy()

    true_indices = np.flatnonzero(mask)

    if len(true_indices) == 0:
        return mask

    for left, right in zip(true_indices[:-1], true_indices[1:]):
        gap = right - left - 1

        if 0 < gap <= max_gap:
            mask[left:right + 1] = True

    return mask


def find_runs(mask, min_length):
    runs = []
    start = None

    for i, changed in enumerate(mask):

        if changed and start is None:
            start = i

        elif not changed and start is not None:
            end = i - 1

            if end - start + 1 >= min_length:
                runs.append((start, end))

            start = None

    if start is not None:
        end = len(mask) - 1

        if end - start + 1 >= min_length:
            runs.append((start, end))

    return runs


for channel, (baseline_start, baseline_end) in CHANNELS.items():

    print("\n" + "=" * 75)
    print(f"CHANNEL: {channel}")
    print("=" * 75)

    telemetry = np.load(
        DATASET_ROOT / "test" / f"{channel}.npy"
    )

    feature = telemetry[:, 0]

    baseline_values = feature[baseline_start:baseline_end]

    baseline_mean = np.mean(baseline_values)
    baseline_std = np.std(baseline_values)

    threshold = max(
        MINIMUM_THRESHOLD,
        THRESHOLD_MULTIPLIER * baseline_std
    )

    print(f"Baseline mean: {baseline_mean:.6f}")
    print(f"Baseline std: {baseline_std:.6f}")
    print(f"Deviation threshold: {threshold:.6f}")

    deviations = np.abs(feature - baseline_mean) > threshold

    merged = merge_short_gaps(deviations, MAX_GAP)

    runs = find_runs(merged, MIN_RUN_LENGTH)

    print("\nDISTURBANCE EVENTS")
    print("-" * 75)

    for start, end in runs:

        segment = feature[start:end + 1]

        print(
            f"{start:5d}–{end:5d} | "
            f"Duration: {end - start + 1:4d} | "
            f"Mean: {np.mean(segment): .4f} | "
            f"Min: {np.min(segment): .4f} | "
            f"Max: {np.max(segment): .4f} | "
            f"Max deviation: "
            f"{np.max(np.abs(segment - baseline_mean)):.4f}"
        )
