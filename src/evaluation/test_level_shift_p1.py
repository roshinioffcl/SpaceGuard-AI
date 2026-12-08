
from pathlib import Path

import numpy as np

from src.detection.level_shift_detector import (
    calculate_level_shift_scores
)

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

WINDOW_SIZE = 30

train = np.load(
    DATA_PATH / "train" / "P-1.npy"
)

test = np.load(
    DATA_PATH / "test" / "P-1.npy"
)

split = int(len(train) * 0.8)

reference = train[:split]
validation = train[split:]

validation_result = calculate_level_shift_scores(
    reference,
    validation,
    window_size=WINDOW_SIZE
)

test_result = calculate_level_shift_scores(
    reference,
    test,
    window_size=WINDOW_SIZE
)

validation_scores = validation_result["scores"]
test_scores = test_result["scores"]

print("========== REVISED LEVEL SHIFT DETECTOR ==========")

print("\nFeature types:")

for feature in range(train.shape[1]):

    feature_type = (
        "BINARY"
        if test_result["is_binary"][feature]
        else "CONTINUOUS"
    )

    print(
        f"Feature {feature}: {feature_type}, "
        f"baseline={test_result['baseline'][feature]:.5f}, "
        f"MAD scale={test_result['robust_scale'][feature]:.6f}"
    )

print("\n========== FEATURE SCORE ANALYSIS ==========")

feature_stats = []

for feature in range(train.shape[1]):

    val = validation_scores[:, feature]
    tst = test_scores[:, feature]

    feature_stats.append({
        "feature": feature,
        "type": (
            "binary"
            if test_result["is_binary"][feature]
            else "continuous"
        ),
        "validation_mean": np.mean(val),
        "validation_p99": np.percentile(val, 99),
        "test_mean": np.mean(tst),
        "test_p99": np.percentile(tst, 99),
        "test_max": np.max(tst)
    })

feature_stats.sort(
    key=lambda item: item["test_mean"],
    reverse=True
)

for item in feature_stats[:10]:

    print(
        f"Feature {item['feature']:2d} "
        f"({item['type']:10s}) | "
        f"val mean={item['validation_mean']:.5f} | "
        f"val p99={item['validation_p99']:.5f} | "
        f"test mean={item['test_mean']:.5f} | "
        f"test p99={item['test_p99']:.5f}"
    )

validation_max = np.max(validation_scores, axis=1)
test_max = np.max(test_scores, axis=1)

print("\n========== OVERALL SCORE DISTRIBUTION ==========")

print(
    "Validation 99th percentile:",
    np.percentile(validation_max, 99)
)

print(
    "Test 99th percentile:",
    np.percentile(test_max, 99)
)

np.save(
    "experiments/p1_level_shift_scores.npy",
    test_max
)

print("\nSaved: experiments/p1_level_shift_scores.npy")
