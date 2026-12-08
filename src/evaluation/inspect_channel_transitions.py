
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "src" / "detection"))

from statistical_detector import detect_anomalies

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

CHANNELS = ["D-4", "E-7"]

WINDOW_SIZE = 30
PERCENTILE = 95


def inspect_channel(channel):
    print("\n" + "=" * 65)
    print("CHANNEL:", channel)
    print("=" * 65)

    train = np.load(
        DATA_ROOT / "train" / f"{channel}.npy"
    )

    test = np.load(
        DATA_ROOT / "test" / f"{channel}.npy"
    )

    validation = train[int(len(train) * 0.8):]

    results = detect_anomalies(
        validation_telemetry=validation,
        test_telemetry=test,
        window_size=WINDOW_SIZE,
        percentile=PERCENTILE
    )

    scores = results["anomaly_scores"]
    flags = results["anomaly_flags"]

    dominant_features = results["dominant_features"]
    dominant_signals = results["dominant_signals"]

    boundaries = np.linspace(
        0, len(test), 6, dtype=int
    )

    print("\nFIVE-CHUNK COMPARISON")

    for i in range(5):
        start = boundaries[i]
        end = boundaries[i + 1]

        data = test[start:end]
        chunk_scores = scores[start:end]
        chunk_flags = flags[start:end]

        finite = np.isfinite(chunk_scores)

        print(f"\nCHUNK {i + 1}: {start}–{end - 1}")
        print("Score median:",
              np.median(chunk_scores[finite]))
        print("Score P95:",
              np.percentile(chunk_scores[finite], 95))
        print("Predicted points:", chunk_flags.sum())

        # Feature 0 statistics
        print(
            "Feature 0 mean:",
            round(float(np.mean(data[:, 0])), 5)
        )
        print(
            "Feature 0 std:",
            round(float(np.std(data[:, 0])), 5)
        )

        # Count active binary features.
        if data.shape[1] > 1:
            binary = data[:, 1:]

            active_features = np.sum(
                np.any(binary != 0, axis=0)
            )

            print(
                "Active binary features:",
                int(active_features),
                "out of",
                binary.shape[1]
            )

        valid = (
            finite
            & (dominant_features[start:end] >= 0)
        )

        if np.any(valid):
            features, counts = np.unique(
                dominant_features[start:end][valid],
                return_counts=True
            )

            order = np.argsort(counts)[::-1]

            print("Top dominant features:")

            for j in order[:5]:
                print(
                    f"  Feature {features[j]}: {counts[j]}"
                )

            signals, counts = np.unique(
                dominant_signals[start:end][valid],
                return_counts=True
            )

            print(
                "Dominant signal counts:",
                dict(zip(signals.tolist(), counts.tolist()))
            )


for channel in CHANNELS:
    inspect_channel(channel)
