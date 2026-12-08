from pathlib import Path
import numpy as np

DATASET_ROOT = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

train = np.load(DATASET_ROOT / "train" / "P-4.npy")
test = np.load(DATASET_ROOT / "test" / "P-4.npy")

events = [
    (950, 1080),
    (2150, 2350),
    (4770, 4880),
]

# Learn observed values from training.
known_values = [
    set(np.unique(train[:, feature]).tolist())
    for feature in range(train.shape[1])
]

# Detect test values that were never observed in training.
novelty = np.zeros(test.shape[0], dtype=bool)

for feature in range(test.shape[1]):

    feature_novelty = ~np.isin(
        test[:, feature],
        list(known_values[feature])
    )

    novelty |= feature_novelty

print("P-4 VALUE-NOVELTY DETECTION")
print("=" * 65)

print(f"Total test points: {len(test)}")
print(f"Novel-value points: {np.sum(novelty)}")

for feature in range(test.shape[1]):

    feature_novelty = ~np.isin(
        test[:, feature],
        list(known_values[feature])
    )

    print(
        f"Feature {feature}: "
        f"{np.count_nonzero(feature_novelty)} novel values"
    )

print("\nEVENT-LEVEL RESULTS")
print("-" * 65)

for start, end in events:

    event_flags = novelty[start:end + 1]

    print(
        f"{start}–{end}: "
        f"{np.sum(event_flags)}/{len(event_flags)} "
        f"points flagged "
        f"({np.mean(event_flags) * 100:.2f}%)"
    )

outside_mask = np.ones(len(test), dtype=bool)

for start, end in events:
    outside_mask[start:end + 1] = False

print("\nOUTSIDE ANNOTATED INTERVALS")
print("-" * 65)

print(
    f"Novel points outside events: "
    f"{np.sum(novelty[outside_mask])}"
)

print(
    f"Total outside points: "
    f"{np.sum(outside_mask)}"
)