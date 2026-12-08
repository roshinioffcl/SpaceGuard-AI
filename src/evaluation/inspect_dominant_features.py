
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "src" / "detection")
)

from statistical_detector import detect_anomalies


DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

CHANNELS = ["D-4", "E-7"]

WINDOW_SIZE = 30
PERCENTILE = 95


def inspect_channel(channel):
    print("\n" + "=" * 60)
    print("CHANNEL:", channel)
    print("=" * 60)

    train_data = np.load(
        DATA_ROOT / "train" / f"{channel}.npy"
    )

    test_data = np.load(
        DATA_ROOT / "test" / f"{channel}.npy"
    )

    split_index = int(len(train_data) * 0.8)

    validation_data = train_data[split_index:]

    results = detect_anomalies(
        validation_telemetry=validation_data,
        test_telemetry=test_data,
        window_size=WINDOW_SIZE,
        percentile=PERCENTILE
    )

    scores = results["anomaly_scores"]
    flags = results["anomaly_flags"]
    dominant_features = results["dominant_features"]
    dominant_signals = results["dominant_signals"]

    # Divide test telemetry into five equal chunks.
    boundaries = np.linspace(
        0,
        len(test_data),
        6,
        dtype=int
    )

    # Inspect the fourth chunk, where the score burst occurred.
    start = boundaries[3]
    end = boundaries[4]

    chunk_scores = scores[start:end]
    chunk_flags = flags[start:end]

    chunk_features = dominant_features[start:end]
    chunk_signals = dominant_signals[start:end]

    valid = (
        np.isfinite(chunk_scores)
        & (chunk_features >= 0)
    )

    flagged = chunk_flags & valid

    print("\nSCORE BURST REGION")
    print("Timesteps:", start, "to", end - 1)
    print("Total points:", len(chunk_scores))
    print("Finite scores:", np.isfinite(chunk_scores).sum())
    print("Predicted anomalies:", flagged.sum())

    if not np.any(valid):
        print("No valid dominant-feature information.")
        return

    print("\nDOMINANT FEATURE COUNTS — ALL VALID POINTS")

    features, counts = np.unique(
        chunk_features[valid],
        return_counts=True
    )

    ranking = np.argsort(counts)[::-1]

    for index in ranking[:10]:
        print(
            f"Feature {features[index]:2d}: "
            f"{counts[index]} points"
        )

    if np.any(flagged):
        print("\nDOMINANT FEATURES — FLAGGED POINTS")

        features, counts = np.unique(
            chunk_features[flagged],
            return_counts=True
        )

        ranking = np.argsort(counts)[::-1]

        for index in ranking[:10]:
            print(
                f"Feature {features[index]:2d}: "
                f"{counts[index]} alerts"
            )

        print("\nDOMINANT SIGNAL TYPES — FLAGGED POINTS")

        signals, counts = np.unique(
            chunk_signals[flagged],
            return_counts=True
        )

        for signal, count in zip(signals, counts):
            print(f"{signal}: {count}")

    else:
        print("No flagged points in this region.")


for channel in CHANNELS:
    inspect_channel(channel)
