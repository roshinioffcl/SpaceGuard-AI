from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = Path.home() / "Downloads" / "archive" / "data" / "data"

TRAIN_FILE = DATASET_ROOT / "train" / "E-7.npy"
TEST_FILE = DATASET_ROOT / "test" / "E-7.npy"

train = np.load(TRAIN_FILE)
test = np.load(TEST_FILE)

# NASA annotation: provisionally treating both endpoints as inclusive.
event_start = 5394
event_end = 5674

segments = {
    "TRAIN": train,
    "BEFORE EVENT": test[:event_start],
    "DURING EVENT": test[event_start:event_end + 1],
    "AFTER EVENT": test[event_end + 1:],
}

print("E-7 FEATURE ACTIVITY ANALYSIS")
print("=" * 75)

print(f"Training shape: {train.shape}")
print(f"Testing shape:  {test.shape}")

print("\nFeature 0 (continuous telemetry)")
for name, data in segments.items():
    values = data[:, 0]
    print(
        f"{name:15} "
        f"mean={np.mean(values): .4f} "
        f"std={np.std(values):.4f} "
        f"min={np.min(values): .4f} "
        f"max={np.max(values): .4f}"
    )

print("\nBinary feature activity")
print("-" * 75)
print(
    f"{'FEATURE':<10}"
    f"{'TRAIN ACTIVE':>14}"
    f"{'BEFORE':>12}"
    f"{'DURING':>12}"
    f"{'AFTER':>12}"
)

for feature in range(1, train.shape[1]):

    # Only include features whose training values are binary.
    unique_values = np.unique(train[:, feature])

    if not np.isin(unique_values, [0, 1]).all():
        continue

    counts = []

    for name, data in segments.items():
        active_count = np.count_nonzero(data[:, feature] == 1)
        counts.append(active_count)

    print(
        f"F{feature:<9}"
        f"{counts[0]:>14}"
        f"{counts[1]:>12}"
        f"{counts[2]:>12}"
        f"{counts[3]:>12}"
    )