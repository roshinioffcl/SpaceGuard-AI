from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

train = np.load(DATASET_ROOT / "train" / "P-4.npy")
test = np.load(DATASET_ROOT / "test" / "P-4.npy")

events = [
    ("Event 1", 950, 1080),
    ("Event 2", 2150, 2350),
    ("Event 3", 4770, 4880),
]

print("P-4 EVENT SIGNATURE COMPARISON")
print("=" * 75)

# Identify binary features using training data.
binary_features = []

for feature in range(1, train.shape[1]):
    values = np.unique(train[:, feature])

    if np.isin(values, [0, 1]).all():
        binary_features.append(feature)

for name, start, end in events:

    event_data = test[start:end + 1]
    feature0 = event_data[:, 0]

    print(f"\n{name}: {start}–{end}")
    print("-" * 75)

    print(f"Length: {len(event_data)}")
    print(f"Feature 0 mean: {np.mean(feature0):.5f}")
    print(f"Feature 0 standard deviation: {np.std(feature0):.5f}")
    print(f"Feature 0 values: {np.unique(feature0)}")
    print(f"Feature 0 positive activations: {np.count_nonzero(feature0 == 1)}")

    active_binary = []

    for feature in binary_features:
        count = np.count_nonzero(event_data[:, feature] == 1)

        if count > 0:
            active_binary.append((feature, count))

    print(f"Binary features with activations: {active_binary}")

    # Compare against a 200-point window immediately before the event.
    before_start = max(0, start - 200)
    before = test[before_start:start]

    print("\nPre-event comparison:")

    print(
        f"Feature 0 mean: {np.mean(before[:, 0]):.5f}"
    )

    print(
        f"Feature 0 standard deviation: {np.std(before[:, 0]):.5f}"
    )

    before_active = []

    for feature in binary_features:
        count = np.count_nonzero(before[:, feature] == 1)

        if count > 0:
            before_active.append((feature, count))

    print(f"Active binary features: {before_active}")

print("\nCOMPARISON COMPLETE")