from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "src" / "detection")
)

from statistical_detector import detect_anomalies


def inspect_time_chunks(name, scores, chunks=5):

    scores = np.asarray(scores, dtype=np.float64)

    print(f"\n{name} — TIME-BASED SCORE DISTRIBUTION")

    boundaries = np.linspace(
        0,
        len(scores),
        chunks + 1,
        dtype=int
    )

    for i in range(chunks):

        start = boundaries[i]
        end = boundaries[i + 1]

        chunk_scores = scores[start:end]
        chunk_scores = chunk_scores[np.isfinite(chunk_scores)]

        print(f"\nChunk {i + 1}: {start} to {end - 1}")

        if len(chunk_scores) == 0:
            print("No finite scores")
            continue

        print("Count:", len(chunk_scores))
        print("Median:", np.median(chunk_scores))
        print("P95:", np.percentile(chunk_scores, 95))
        print("P99:", np.percentile(chunk_scores, 99))
        print("Maximum:", np.max(chunk_scores))


DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

CHANNELS = ["P-4", "M-7", "D-16", "D-4", "E-7", "T-13"]

WINDOW_SIZE = 30
PERCENTILE = 95

print("\n========== MULTIVARIATE CALIBRATION DIAGNOSTICS ==========")

for channel in CHANNELS:

    print(f"\n{'=' * 55}")
    print(f"CHANNEL: {channel}")
    print("=" * 55)

    train_path = DATA_ROOT / "train" / f"{channel}.npy"
    test_path = DATA_ROOT / "test" / f"{channel}.npy"

    train_data = np.load(train_path)
    test_data = np.load(test_path)

    split_index = int(len(train_data) * 0.8)

    validation_data = train_data[split_index:]

    try:
        results = detect_anomalies(
            validation_telemetry=validation_data,
            test_telemetry=test_data,
            window_size=WINDOW_SIZE,
            percentile=PERCENTILE
        )

        scores = results["anomaly_scores"]
        threshold = results["final_threshold"]

        validation_scores = np.asarray(results["validation_scores"])
        test_scores = np.asarray(results["anomaly_scores"])

        half_index = len(validation_scores) // 2

        inspect_time_chunks(
            "SECOND HALF OF VALIDATION",
            validation_scores[half_index:]
        )

        inspect_time_chunks(
            "TEST TELEMETRY",
            test_scores
        )

        finite_scores = scores[np.isfinite(scores)]

        print("\nTrain shape:", train_data.shape)
        print("Validation shape:", validation_data.shape)
        print("Test shape:", test_data.shape)

        print("\nCalibration:")
        print("Final threshold:", threshold)

        print(
            "Valid mean features:",
            np.sum(results["valid_mean_features"])
        )

        print(
            "Valid std features:",
            np.sum(results["valid_std_features"])
        )

        print("\nTest anomaly scores:")

        if len(finite_scores) > 0:

            print("Finite scores:", len(finite_scores))
            print("Minimum:", np.min(finite_scores))
            print("Median:", np.median(finite_scores))
            print("95th percentile:", np.percentile(finite_scores, 95))
            print("99th percentile:", np.percentile(finite_scores, 99))
            print("Maximum:", np.max(finite_scores))

            predicted = np.isfinite(scores) & (scores > threshold)

            print("\nPredictions:")
            print("Predicted points:", np.sum(predicted))
            print(
                "Scores above threshold:",
                np.sum(finite_scores > threshold)
            )

        else:
            print("No finite test scores!")

    except Exception as error:
        print("ERROR:", error)