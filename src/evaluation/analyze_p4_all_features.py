from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

train = np.load(DATASET_ROOT / "train" / "P-4.npy")
test = np.load(DATASET_ROOT / "test" / "P-4.npy")

anomaly_intervals = [
    (950, 1080),
    (2150, 2350),
    (4770, 4880),
]

# Build a mask for labelled test points.
anomaly_mask = np.zeros(len(test), dtype=bool)

for start, end in anomaly_intervals:
    anomaly_mask[start:end + 1] = True

normal_mask = ~anomaly_mask

print("P-4 MULTIVARIATE FEATURE INVESTIGATION")
print("=" * 100)

print(f"Training shape: {train.shape}")
print(f"Testing shape: {test.shape}")
print(f"Annotated points: {np.sum(anomaly_mask)}")

print("\nFEATURE-BY-FEATURE ANALYSIS")
print("-" * 100)

print(
    f"{'FEATURE':<10}"
    f"{'TRAIN UNIQUE':>14}"
    f"{'TEST UNIQUE':>13}"
    f"{'EVENT ACTIVE':>15}"
    f"{'OUTSIDE ACTIVE':>17}"
    f"{'EVENT MEAN':>13}"
)

for feature in range(test.shape[1]):

    train_values = np.unique(train[:, feature])
    test_values = np.unique(test[:, feature])

    event_values = test[anomaly_mask, feature]
    outside_values = test[normal_mask, feature]

    # Count non-zero values in both regions.
    event_active = np.count_nonzero(event_values)
    outside_active = np.count_nonzero(outside_values)

    print(
        f"F{feature:<9}"
        f"{len(train_values):>14}"
        f"{len(test_values):>13}"
        f"{event_active:>15}"
        f"{outside_active:>17}"
        f"{np.mean(event_values):>13.5f}"
    )

    # Highlight features that are constant during training
    # but become variable during testing.
    if len(train_values) == 1 and len(test_values) > 1:
        print(" " * 4 + ">>> TRAIN-CONSTANT, TEST-VARIABLE FEATURE")

print("\nINVESTIGATION COMPLETE")