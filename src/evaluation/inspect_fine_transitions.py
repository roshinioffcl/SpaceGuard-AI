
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
CHUNK_SIZE = 100


def inspect_channel(channel):
    print("\n" + "=" * 75)
    print("CHANNEL:", channel)
    print("=" * 75)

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

    print(
        "\nWindow | Feature0 Mean | Feature0 Std | "
        "Active Binary | Median Score | Alerts"
    )

    print("-" * 85)

    for start in range(0, len(test), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(test))

        data = test[start:end]
        chunk_scores = scores[start:end]
        chunk_flags = flags[start:end]

        finite = np.isfinite(chunk_scores)

        median_score = (
            np.median(chunk_scores[finite])
            if np.any(finite)
            else np.nan
        )

        active_binary = np.sum(
            np.any(data[:, 1:] != 0, axis=0)
        )

        print(
            f"{start:5d}-{end-1:5d} | "
            f"{np.mean(data[:, 0]):12.4f} | "
            f"{np.std(data[:, 0]):11.4f} | "
            f"{active_binary:13d} | "
            f"{median_score:12.4f} | "
            f"{np.sum(chunk_flags):6d}"
        )


for channel in CHANNELS:
    inspect_channel(channel)
