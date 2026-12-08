from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

test = np.load(DATASET_ROOT / "test" / "P-4.npy")

feature0 = test[:, 0]

anomaly_intervals = [
    (950, 1080),
    (2150, 2350),
    (4770, 4880),
]

print("P-4 FEATURE 0 TEST INVESTIGATION")
print("=" * 65)

unique, counts = np.unique(feature0, return_counts=True)

print("\nFeature 0 value distribution:")

for value, count in zip(unique, counts):
    print(f"Value {value}: {count} points")

# Find continuous runs of the value 1.
active = feature0 == 1

padded = np.concatenate(([False], active, [False]))
changes = np.diff(padded.astype(int))

starts = np.where(changes == 1)[0]
ends = np.where(changes == -1)[0] - 1

print("\nContinuous runs where Feature 0 = 1:")
print("-" * 65)

for start, end in zip(starts, ends):
    print(f"{start}–{end} | Length: {end - start + 1}")

print("\nComparison with NASA anomaly intervals:")
print("-" * 65)

for start, end in anomaly_intervals:

    event_values = feature0[start:end + 1]

    active_count = np.count_nonzero(event_values == 1)
    total = len(event_values)

    print(
        f"{start}–{end}: "
        f"{active_count}/{total} points have Feature 0 = 1"
    )

print("\nFeature 0 activity outside annotated intervals:")

mask = np.ones(len(feature0), dtype=bool)

for start, end in anomaly_intervals:
    mask[start:end + 1] = False

outside_values = feature0[mask]

print(f"Outside points: {len(outside_values)}")
print(f"Outside points equal to 1: {np.count_nonzero(outside_values == 1)}")